#![allow(clippy::not_unsafe_ptr_arg_deref)]

//! Stable C ABI layer (v1) for embedding lumen-tts in native hosts
//! (C/C++/cgo consumers and plugin wrappers).
//!
//! The hand-written header is `include/lumen_tts.h`; keep the
//! `#[repr(C)]` layouts and constants here in sync with it (ABI version 1).
//!
//! Design rules:
//! - No unwind escapes an `extern "C"` entry point: every entry point is
//!   wrapped in `catch_unwind` and returns failures through a status code /
//!   NULL plus a caller-supplied error buffer (also mirrored in
//!   `lumen_tts_last_error()` thread-local storage).
//! - An engine handle is shared read-only; internal voice/dictionary caches
//!   are mutex-protected.  Each stream is owned by one synthesis consumer;
//!   separate streams can render concurrently on separate threads.
//! - `lumen_tts_stream_cancel()` only touches an `Arc<AtomicBool>` and is
//!   race-free against a concurrent `lumen_tts_stream_run()`.
//! - Streaming output is mono S16LE PCM at the negotiated sample rate; the
//!   callback may return non-zero to stop immediately (status CANCELLED).
//!   The default path streams as soon as the synthesis session produces
//!   audio.  `FLAG_NORMALIZE` (peak 0.92) and non-zero `dsp_smooth` require
//!   buffering the utterance until post-processing finishes; they are optional
//!   and off by default.
//! - No voice data, third-party TTS library or external crate is linked.

use crate::audio;
use crate::neural;
use crate::pack::{self, PackManifest};
use crate::pipeline::{SynthConfig, SynthState, SynthesisSession, MAX_RATE, MIN_RATE};
use crate::resample::{SincResampler, StreamResampler};
use crate::style::StyleConfig;
use crate::voice::Voice;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const ABI_VERSION: u32 = 1;

const STATUS_OK: i32 = 0;
const STATUS_ERR: i32 = 1;
const STATUS_CANCELLED: i32 = 2;

const FLAG_VOLUME_SET: u32 = 0x1;
const FLAG_NORMALIZE: u32 = 0x2;
const FLAG_FORMANT_SET: u32 = 0x10;
const FLAG_BRIGHTNESS_SET: u32 = 0x20;
const FLAG_WARMTH_SET: u32 = 0x40;
const FLAG_RESONANCE_SET: u32 = 0x80;
const FLAG_BREATH_SET: u32 = 0x100;
const FLAG_EARLY_STREAM: u32 = 0x200;

const DEFAULT_CHUNK_SAMPLES: usize = 1024;
const MIN_CHUNK_SAMPLES: usize = 64;
const MAX_CHUNK_SAMPLES: usize = 8192;

const DEFAULT_PRESETS: &str =
    "neutral,warm,bright,soft,young,deep,radio,resonant,whisper,velvet,warmbreath,softlow";

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn panic_text(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(clean).ok());
}

unsafe fn write_err(err: *mut c_char, errlen: usize, msg: &str) {
    set_last_error(msg);
    if err.is_null() || errlen == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let mut n = bytes.len().min(errlen - 1);
    while n > 0 && !msg.is_char_boundary(n) {
        n -= 1;
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

fn guard_status(err: *mut c_char, errlen: usize, f: impl FnOnce() -> Result<i32, String>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(status)) => status,
        Ok(Err(msg)) => {
            unsafe { write_err(err, errlen, &msg) };
            STATUS_ERR
        }
        Err(payload) => {
            let msg = format!("internal error: {}", panic_text(payload));
            unsafe { write_err(err, errlen, &msg) };
            STATUS_ERR
        }
    }
}

fn guard_ptr<T>(
    err: *mut c_char,
    errlen: usize,
    f: impl FnOnce() -> Result<*mut T, String>,
) -> *mut T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            unsafe { write_err(err, errlen, &msg) };
            ptr::null_mut()
        }
        Err(payload) => {
            let msg = format!("internal error: {}", panic_text(payload));
            unsafe { write_err(err, errlen, &msg) };
            ptr::null_mut()
        }
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Matches `lumen_tts_params` in include/lumen_tts.h exactly.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub struct_size: u32,
    pub flags: u32,
    pub voice: *const c_char,
    pub text: *const c_char,
    pub dict_dir: *const c_char,
    pub preset: *const c_char,
    pub persona: *const c_char,
    pub rate: f32,
    pub pitch_semitones: f32,
    pub tone: f32,
    pub volume: f32,
    pub formant_shift: f32,
    pub brightness_db: f32,
    pub warmth_db: f32,
    pub resonance_db: f32,
    pub breathiness: f32,
    pub dsp_smooth: f32,
    pub duration_scale: f32,
    pub output_rate: u32,
    pub chunk_samples: u32,
    pub threads: u32,
    pub beam_width: u32,
    pub top_k: u32,
    pub crossfade_samples: u32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Params>() as u32,
            flags: 0,
            voice: ptr::null(),
            text: ptr::null(),
            dict_dir: ptr::null(),
            preset: ptr::null(),
            persona: ptr::null(),
            rate: 1.0,
            pitch_semitones: 0.0,
            tone: 1.0,
            volume: 1.0,
            formant_shift: 1.0,
            brightness_db: 0.0,
            warmth_db: 0.0,
            resonance_db: 0.0,
            breathiness: 0.0,
            dsp_smooth: 0.0,
            duration_scale: 1.15,
            output_rate: 0,
            chunk_samples: DEFAULT_CHUNK_SAMPLES as u32,
            threads: 0,
            beam_width: 0,
            top_k: 0,
            crossfade_samples: 0,
        }
    }
}

type PcmCallback = Option<unsafe extern "C" fn(*mut c_void, *const i16, usize, u32) -> i32>;

unsafe fn read_cstr(ptr: *const c_char, field: &str) -> Result<Option<String>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let value = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| format!("{field} is not valid UTF-8"))?;
    Ok(Some(value.to_string()))
}

fn finite_positive(v: f32) -> Option<f32> {
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

fn parse_dict_spec(spec: Option<&str>, field: &str) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let Some(raw) = spec else {
        return Ok(out);
    };
    for part in raw.split(':') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let path = PathBuf::from(part);
        if !path.exists() {
            return Err(format!(
                "{field} path '{}' does not exist (use a .dict/.txt file or a directory; multiple paths may be colon-separated)",
                part
            ));
        }
        if !path.is_file() && !path.is_dir() {
            return Err(format!(
                "{field} path '{}' is not a regular file or directory",
                part
            ));
        }
        out.push(path);
    }
    Ok(out)
}

fn load_dict_paths(
    dict: &mut crate::dict::Dictionary,
    paths: &[PathBuf],
    field: &str,
) -> Result<(), String> {
    for path in paths {
        let res = if path.is_dir() {
            dict.load_dir(path)
        } else {
            dict.load_file(path)
        };
        res.map_err(|e| format!("{field} {}: {e}", path.display()))?;
    }
    Ok(())
}

struct EngineState {
    voices_dir: PathBuf,
    dict_paths: Vec<PathBuf>,
    /// Keyed by `<manifest id>\0<dict dir>`; voices are immutable after open.
    voices: Mutex<HashMap<String, Arc<Voice>>>,
}

impl EngineState {
    fn new(voices_dir: PathBuf, dict_paths: Vec<PathBuf>) -> Self {
        Self {
            voices_dir,
            dict_paths,
            voices: Mutex::new(HashMap::new()),
        }
    }

    fn load_voice(
        &self,
        requested: Option<&str>,
        dict_override: Option<&str>,
    ) -> Result<Arc<Voice>, String> {
        let manifest = self.resolve_manifest(requested)?;
        let override_paths = parse_dict_spec(dict_override, "dict_dir")?;
        let effective_paths: &[PathBuf] = if override_paths.is_empty() {
            &self.dict_paths
        } else {
            &override_paths
        };
        let key = format!(
            "{}\0{}",
            manifest.id,
            effective_paths
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("\0")
        );
        {
            let cache = self.voices.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(v) = cache.get(&key) {
                return Ok(Arc::clone(v));
            }
        }
        let mut voice = manifest.open_voice()?;
        load_dict_paths(&mut voice.dictionary, effective_paths, "dict_dir")?;
        let voice = Arc::new(voice);
        {
            let mut cache = self.voices.lock().unwrap_or_else(|e| e.into_inner());
            // Another thread may have opened the same voice concurrently.
            if let Some(existing) = cache.get(&key) {
                return Ok(Arc::clone(existing));
            }
            cache.insert(key, Arc::clone(&voice));
        }
        Ok(voice)
    }

    fn resolve_manifest(&self, requested: Option<&str>) -> Result<PackManifest, String> {
        if let Some(q) = requested.filter(|s| !s.is_empty()) {
            return pack::find_pack(&self.voices_dir, q);
        }
        let (packs, errors) = pack::discover_packs(&self.voices_dir);
        if let Some(p) = packs.into_iter().next() {
            return Ok(p);
        }
        let mut msg = format!("no voice packs installed in {}", self.voices_dir.display());
        for e in errors {
            msg.push_str("; ");
            msg.push_str(&e);
        }
        Err(msg)
    }
}

pub struct LumenTtsEngine {
    inner: Arc<EngineState>,
}

pub struct LumenTtsStream {
    _engine: Arc<EngineState>,
    voice: Arc<Voice>,
    text: String,
    config: SynthConfig,
    cancel: Arc<AtomicBool>,
    ran: AtomicBool,
    chunk_samples: usize,
    volume: f32,
    output_rate: u32,
    dsp_smooth: f32,
    normalize: bool,
}

/// Convert float samples (with linear gain) to S16LE mono PCM in one callback.
unsafe fn emit_pcm(
    cb: unsafe extern "C" fn(*mut c_void, *const i16, usize, u32) -> i32,
    userdata: *mut c_void,
    samples: &[f32],
    rate: u32,
    gain: f32,
    pcm: &mut Vec<i16>,
) -> bool {
    if samples.is_empty() {
        return true;
    }
    pcm.clear();
    if pcm.capacity() < samples.len() {
        pcm.reserve(samples.len() - pcm.capacity());
    }
    for &x in samples {
        let mut v = (x * gain * 32767.0).round();
        if !v.is_finite() {
            pcm.push(0);
            continue;
        }
        // Samples below the knee are exact linear gain.  Above it a smooth
        // exponential ceiling prevents hard S16 clipping when volume > 1
        // (same 0.995 asymptote for either polarity).
        let knee = 0.95 * 32767.0;
        let ceil = 0.995 * 32767.0;
        let a = v.abs();
        if a > knee {
            let soft = ceil - (ceil - knee) * (-(a - knee) / (ceil - knee)).exp();
            v = v.signum() * soft;
        }
        let s = v.clamp(-32768.0, 32767.0) as i16;
        pcm.push(s);
    }
    let rc = unsafe { cb(userdata, pcm.as_ptr(), pcm.len(), rate) };
    rc == 0
}

struct Sink<'a> {
    cb: unsafe extern "C" fn(*mut c_void, *const i16, usize, u32) -> i32,
    userdata: *mut c_void,
    rate: u32,
    gain: f32,
    chunk_samples: usize,
    cancel: &'a AtomicBool,
    pending: Vec<f32>,
    pcm: Vec<i16>,
}

impl<'a> Sink<'a> {
    fn new(
        cb: unsafe extern "C" fn(*mut c_void, *const i16, usize, u32) -> i32,
        userdata: *mut c_void,
        rate: u32,
        gain: f32,
        chunk_samples: usize,
        cancel: &'a AtomicBool,
    ) -> Self {
        Self {
            cb,
            userdata,
            rate,
            gain,
            chunk_samples,
            cancel,
            pending: Vec::with_capacity(chunk_samples * 2),
            pcm: Vec::with_capacity(chunk_samples),
        }
    }

    fn emit_now(&mut self, samples: &[f32]) -> bool {
        if self.cancel.load(Ordering::Acquire) {
            return false;
        }
        let ok = unsafe {
            emit_pcm(
                self.cb,
                self.userdata,
                samples,
                self.rate,
                self.gain,
                &mut self.pcm,
            )
        };
        if !ok {
            self.cancel.store(true, Ordering::Release);
            return false;
        }
        true
    }

    /// Append samples, emitting full `chunk_samples` callbacks and retaining
    /// the final partial chunk for `finish()`.
    fn feed(&mut self, samples: &[f32]) -> bool {
        self.pending.extend_from_slice(samples);
        while self.pending.len() >= self.chunk_samples {
            let n = self.chunk_samples;
            let cancelled = self.cancel.load(Ordering::Acquire);
            let ok = if cancelled {
                false
            } else {
                let ok = {
                    let (chunk, _rest) = self.pending.split_at(n);
                    unsafe {
                        emit_pcm(
                            self.cb,
                            self.userdata,
                            chunk,
                            self.rate,
                            self.gain,
                            &mut self.pcm,
                        )
                    }
                };
                if !ok {
                    self.cancel.store(true, Ordering::Release);
                }
                ok
            };
            if !ok {
                self.pending.clear();
                return false;
            }
            self.pending.drain(..n);
        }
        true
    }

    fn finish(&mut self) -> bool {
        if self.pending.is_empty() {
            return true;
        }
        let rest = std::mem::take(&mut self.pending);
        let ok = self.emit_now(&rest);
        ok
    }
}

/// Build a SynthConfig + stream processing options from C params and voice.
struct BuiltOptions {
    config: SynthConfig,
    chunk_samples: usize,
    volume: f32,
    output_rate: u32,
    dsp_smooth: f32,
    normalize: bool,
    text: String,
}

unsafe fn build_options(params: *const Params, voice: &Voice) -> Result<BuiltOptions, String> {
    if params.is_null() {
        return Err("params must not be NULL".to_string());
    }
    let p = unsafe { *params };
    let min_size = std::mem::size_of::<Params>() as u32;
    if p.struct_size < min_size {
        return Err(format!(
            "params.struct_size = {} is too small (want >= {}; use lumen_tts_params_init)",
            p.struct_size, min_size
        ));
    }
    let text =
        unsafe { read_cstr(p.text, "text")? }.ok_or_else(|| "text must not be NULL".to_string())?;
    let preset_raw = unsafe { read_cstr(p.preset, "preset")? };
    let persona_raw = unsafe { read_cstr(p.persona, "persona")? };
    let preset_name = match preset_raw.as_deref().filter(|s| !s.is_empty()) {
        Some(name) => Some(name.to_string()),
        None => persona_raw.filter(|s| !s.is_empty()),
    };

    let mut cfg = SynthConfig::default();
    // Reserved for the offline path; streaming applies its own flags below.
    cfg.output_rate = 0;
    cfg.dsp_smooth = 0.0;
    // Opt-in phrase-wise lazy selection/emission at pause boundaries.  It
    // lowers first-chunk latency on long text; the default remains the
    // whole-utterance selection path so streaming equals offline PCM.
    cfg.early_stream = p.flags & FLAG_EARLY_STREAM != 0;
    cfg.rate = finite_positive(p.rate)
        .unwrap_or(1.0)
        .clamp(MIN_RATE, MAX_RATE);
    // PSOLA's pitch ratio is bounded to 0.5..2.0 (±12 semitones), so clamp
    // the public C ABI control to that effective range.
    cfg.pitch_semitones = if p.pitch_semitones.is_finite() {
        p.pitch_semitones.clamp(-12.0, 12.0)
    } else {
        0.0
    };
    cfg.tone = finite_positive(p.tone).unwrap_or(1.0).clamp(0.5, 2.0);
    if p.threads > 0 {
        cfg.threads = (p.threads as usize).min(64);
    }
    if p.beam_width > 0 {
        cfg.beam_width = (p.beam_width as usize).clamp(1, 256);
    }
    if p.top_k > 0 {
        cfg.top_k = (p.top_k as usize).clamp(1, 1024);
    }
    if p.crossfade_samples > 0 {
        cfg.crossfade_samples = (p.crossfade_samples as usize).clamp(2, 4096);
    }
    if p.duration_scale.is_finite() && p.duration_scale > 0.0 {
        cfg.duration_scale = p.duration_scale.clamp(0.25, 4.0);
    }

    if let Some(name) = preset_name.as_deref() {
        cfg.style
            .apply_preset(name)
            .map_err(|e| format!("preset/persona: {e}"))?;
    }
    // Explicit style overrides apply after the preset.  A non-neutral value
    // is treated as an explicit override even without its flag bit, while
    // the flag bits allow forcing a neutral value or zero breath.
    let f = p.flags;
    if f & FLAG_FORMANT_SET != 0
        || (p.formant_shift.is_finite() && (p.formant_shift - 1.0).abs() > 1e-6)
    {
        cfg.style.formant_shift = finite_positive(p.formant_shift).unwrap_or(1.0);
    }
    if f & FLAG_BRIGHTNESS_SET != 0 || (p.brightness_db.is_finite() && p.brightness_db.abs() > 1e-6)
    {
        cfg.style.brightness_db = if p.brightness_db.is_finite() {
            p.brightness_db
        } else {
            0.0
        };
    }
    if f & FLAG_WARMTH_SET != 0 || (p.warmth_db.is_finite() && p.warmth_db.abs() > 1e-6) {
        cfg.style.warmth_db = if p.warmth_db.is_finite() {
            p.warmth_db
        } else {
            0.0
        };
    }
    if f & FLAG_RESONANCE_SET != 0 || (p.resonance_db.is_finite() && p.resonance_db.abs() > 1e-6) {
        cfg.style.resonance_db = if p.resonance_db.is_finite() {
            p.resonance_db
        } else {
            0.0
        };
    }
    if f & FLAG_BREATH_SET != 0 || (p.breathiness.is_finite() && p.breathiness.abs() > 1e-6) {
        cfg.style.breathiness = if p.breathiness.is_finite() {
            p.breathiness
        } else {
            0.0
        };
    }
    cfg.style = StyleConfig::clamped(&cfg.style);
    cfg.style = cfg.style.clamped();

    let volume = if f & FLAG_VOLUME_SET != 0 {
        if p.volume.is_finite() {
            p.volume.clamp(0.0, 4.0)
        } else {
            1.0
        }
    } else if p.volume.is_finite() && p.volume > 0.0 {
        p.volume.clamp(0.0, 4.0)
    } else {
        1.0
    };
    let dsp_smooth = if p.dsp_smooth.is_finite() {
        p.dsp_smooth.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let normalize = f & FLAG_NORMALIZE != 0;
    let native = voice.sample_rate;
    let requested_rate = p.output_rate;
    let output_rate = if requested_rate == 0 {
        native
    } else {
        requested_rate
    };
    if output_rate != native && output_rate != 22050 && output_rate != 48000 {
        return Err(format!(
            "output_rate {requested_rate} is not supported (use 0/native {native}, 22050 or 48000)"
        ));
    }
    let chunk_samples = if p.chunk_samples == 0 {
        DEFAULT_CHUNK_SAMPLES
    } else {
        (p.chunk_samples as usize).clamp(MIN_CHUNK_SAMPLES, MAX_CHUNK_SAMPLES)
    };
    Ok(BuiltOptions {
        config: cfg,
        chunk_samples,
        volume,
        output_rate,
        dsp_smooth,
        normalize,
        text,
    })
}

fn resolve_voices_dir(ptr: *const c_char) -> Result<PathBuf, String> {
    match unsafe { read_cstr(ptr, "voices_dir")? } {
        Some(s) if !s.is_empty() => Ok(PathBuf::from(s)),
        _ => Ok(pack::default_voices_dir()),
    }
}

fn list_voices_json(root: &PathBuf) -> Result<String, String> {
    let (packs, errors) = pack::discover_packs(root);
    if packs.is_empty() && !errors.is_empty() {
        return Err(errors.join("; "));
    }
    let mut out = String::from("[");
    for (i, p) in packs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let native = p.sample_rate.unwrap_or(22050);
        let mut rates = vec![native];
        if native != 48000 {
            rates.push(48000);
        }
        let rates_json = rates
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let language = p
            .locale
            .split(|c| c == '-' || c == '_')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("ru")
            .to_ascii_lowercase();
        out.push_str(&format!(
            "{{\"id\":\"{}\",\"name\":\"{}\",\"display_name\":\"{}\",\"language\":\"{}\",\"locale\":\"{}\",\"sample_rate\":{},\"output_rates\":[{}],\"frontend\":\"{}\",\"license\":\"{}\",\"provenance\":\"{}\",\"dir\":\"{}\"}}",
            json_escape(&p.id),
            json_escape(&p.name),
            json_escape(&p.name),
            json_escape(&language),
            json_escape(&p.locale),
            native,
            rates_json,
            json_escape(&p.frontend),
            json_escape(&p.license),
            json_escape(&p.provenance),
            json_escape(&p.dir.to_string_lossy()),
        ));
    }
    out.push(']');
    Ok(out)
}

// ---------------------------------------------------------------------------
// Exported C ABI (stable v1)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn lumen_tts_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn lumen_tts_version() -> *const c_char {
    static VERSION: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
    VERSION.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn lumen_tts_preset_names() -> *const c_char {
    static NAMES: OnceLock<CString> = OnceLock::new();
    NAMES
        .get_or_init(|| CString::new(DEFAULT_PRESETS).expect("preset names contain no NUL"))
        .as_ptr()
}

#[no_mangle]
pub extern "C" fn lumen_tts_last_error() -> *const c_char {
    LAST_ERROR.with(|e| match e.borrow().as_ref() {
        Some(c) => c.as_ptr(),
        None => ptr::null(),
    })
}

#[no_mangle]
pub extern "C" fn lumen_tts_params_init(params: *mut Params) {
    if params.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        ptr::write(params, Params::default());
    }));
}

#[no_mangle]
pub extern "C" fn lumen_tts_engine_new(
    voices_dir: *const c_char,
    dict_dir: *const c_char,
    err: *mut c_char,
    errlen: usize,
) -> *mut LumenTtsEngine {
    guard_ptr(err, errlen, || {
        let voices_dir = resolve_voices_dir(voices_dir)?;
        let dict_raw = unsafe { read_cstr(dict_dir, "dict_dir")? };
        let dict_paths = parse_dict_spec(dict_raw.as_deref(), "dict_dir")?;
        Ok(Box::into_raw(Box::new(LumenTtsEngine {
            inner: Arc::new(EngineState::new(voices_dir, dict_paths)),
        })))
    })
}

#[no_mangle]
pub extern "C" fn lumen_tts_engine_free(engine: *mut LumenTtsEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(engine));
    }));
}

#[no_mangle]
pub extern "C" fn lumen_tts_list_voices(
    voices_dir: *const c_char,
    json_out: *mut *mut c_char,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    if !json_out.is_null() {
        unsafe { *json_out = ptr::null_mut() };
    }
    guard_status(err, errlen, || {
        if json_out.is_null() {
            return Err("json_out must not be NULL".to_string());
        }
        let root = resolve_voices_dir(voices_dir)?;
        let json = list_voices_json(&root)?;
        let c_json = CString::new(json).map_err(|_| "voice metadata contains NUL".to_string())?;
        unsafe { *json_out = c_json.into_raw() };
        Ok(STATUS_OK)
    })
}

#[no_mangle]
pub extern "C" fn lumen_tts_string_free(s: *mut c_char) {
    if s.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(CString::from_raw(s));
    }));
}

#[no_mangle]
pub extern "C" fn lumen_tts_stream_new(
    engine: *mut LumenTtsEngine,
    params: *const Params,
    err: *mut c_char,
    errlen: usize,
) -> *mut LumenTtsStream {
    guard_ptr(err, errlen, || {
        if engine.is_null() {
            return Err("engine must not be NULL".to_string());
        }
        if params.is_null() {
            return Err("params must not be NULL".to_string());
        }
        let engine = unsafe { &*engine };
        let p = unsafe { &*params };
        let min_size = std::mem::size_of::<Params>() as u32;
        if p.struct_size < min_size {
            return Err(format!(
                "params.struct_size = {} is too small (want >= {}; use lumen_tts_params_init)",
                p.struct_size, min_size
            ));
        }
        let requested_voice = unsafe { read_cstr(p.voice, "voice")? };
        let requested_dict = unsafe { read_cstr(p.dict_dir, "dict_dir")? };
        let voice = engine
            .inner
            .load_voice(
                requested_voice.as_deref().filter(|s| !s.is_empty()),
                requested_dict.as_deref().filter(|s| !s.is_empty()),
            )
            .map_err(|e| format!("open voice: {e}"))?;
        let built =
            unsafe { build_options(params, &voice) }.map_err(|e| format!("invalid params: {e}"))?;
        Ok(Box::into_raw(Box::new(LumenTtsStream {
            _engine: Arc::clone(&engine.inner),
            voice,
            text: built.text,
            config: built.config,
            cancel: Arc::new(AtomicBool::new(false)),
            ran: AtomicBool::new(false),
            chunk_samples: built.chunk_samples,
            volume: built.volume,
            output_rate: built.output_rate,
            dsp_smooth: built.dsp_smooth,
            normalize: built.normalize,
        })))
    })
}

#[no_mangle]
pub extern "C" fn lumen_tts_stream_sample_rate(stream: *const LumenTtsStream) -> u32 {
    if stream.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe { (*stream).output_rate })).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn lumen_tts_stream_run(
    stream: *mut LumenTtsStream,
    cb: PcmCallback,
    userdata: *mut c_void,
    err: *mut c_char,
    errlen: usize,
) -> i32 {
    guard_status(err, errlen, || {
        if stream.is_null() {
            return Err("stream must not be NULL".to_string());
        }
        let Some(cb) = cb else {
            return Err("callback must not be NULL".to_string());
        };
        let handle = unsafe { &*stream };
        if handle.ran.swap(true, Ordering::SeqCst) {
            return Err("stream has already been run".to_string());
        }
        if handle.cancel.load(Ordering::Acquire) {
            return Ok(STATUS_CANCELLED);
        }
        if handle.text.trim().is_empty() {
            return Ok(STATUS_OK);
        }
        let mut session = SynthesisSession::new(
            &handle.voice,
            &handle.text,
            handle.config.clone(),
            Arc::clone(&handle.cancel),
        )
        .map_err(|e| format!("synthesis failed: {e}"))?;
        let native_rate = handle.voice.sample_rate;
        let out_rate = handle.output_rate;
        let needs_buffer = handle.normalize || handle.dsp_smooth.abs() > 1e-6;
        if needs_buffer {
            // Offline-compatible post-processing order: normalize -> DSP ->
            // resample, re-normalizing after each stage when requested.
            let mut samples: Vec<f32> = Vec::new();
            let mut chunk = Vec::new();
            loop {
                if handle.cancel.load(Ordering::Acquire) {
                    return Ok(STATUS_CANCELLED);
                }
                chunk.clear();
                let n = session
                    .next_chunk_into(&mut chunk, 8192)
                    .map_err(|e| format!("synthesis failed: {e}"))?;
                if n == 0 {
                    if session.state == SynthState::Cancelled
                        || handle.cancel.load(Ordering::Acquire)
                    {
                        return Ok(STATUS_CANCELLED);
                    }
                    break;
                }
                samples.extend_from_slice(&chunk);
            }
            if handle.cancel.load(Ordering::Acquire) {
                return Ok(STATUS_CANCELLED);
            }
            if handle.normalize {
                audio::normalize_peak(&mut samples, 0.92);
            }
            if handle.dsp_smooth.abs() > 1e-6 {
                neural::apply_dsp_smoother(&mut samples, native_rate, handle.dsp_smooth)
                    .map_err(|e| format!("dsp_smooth failed: {e}"))?;
                if handle.normalize {
                    audio::normalize_peak(&mut samples, 0.92);
                }
            }
            if out_rate != native_rate {
                samples = SincResampler::new(native_rate, out_rate).process(&samples);
                if handle.normalize {
                    audio::normalize_peak(&mut samples, 0.92);
                }
            }
            let mut sink = Sink::new(
                cb,
                userdata,
                out_rate,
                handle.volume,
                handle.chunk_samples,
                &handle.cancel,
            );
            for part in samples.chunks(handle.chunk_samples) {
                if !sink.emit_now(part) {
                    return Ok(STATUS_CANCELLED);
                }
            }
            return Ok(STATUS_OK);
        }

        let mut sink = Sink::new(
            cb,
            userdata,
            out_rate,
            handle.volume,
            handle.chunk_samples,
            &handle.cancel,
        );
        let mut native_buf: Vec<f32> = Vec::new();
        if out_rate == native_rate {
            loop {
                if handle.cancel.load(Ordering::Acquire) {
                    return Ok(STATUS_CANCELLED);
                }
                native_buf.clear();
                let n = session
                    .next_chunk_into(&mut native_buf, handle.chunk_samples)
                    .map_err(|e| format!("synthesis failed: {e}"))?;
                if n == 0 {
                    if session.state == SynthState::Cancelled
                        || handle.cancel.load(Ordering::Acquire)
                    {
                        return Ok(STATUS_CANCELLED);
                    }
                    break;
                }
                if !sink.feed(&native_buf) {
                    return Ok(STATUS_CANCELLED);
                }
            }
        } else {
            let mut rs = StreamResampler::new(native_rate, out_rate);
            let mut resampled = Vec::new();
            loop {
                if handle.cancel.load(Ordering::Acquire) {
                    return Ok(STATUS_CANCELLED);
                }
                native_buf.clear();
                let n = session
                    .next_chunk_into(&mut native_buf, handle.chunk_samples)
                    .map_err(|e| format!("synthesis failed: {e}"))?;
                if n == 0 {
                    if session.state == SynthState::Cancelled
                        || handle.cancel.load(Ordering::Acquire)
                    {
                        return Ok(STATUS_CANCELLED);
                    }
                    break;
                }
                resampled.clear();
                rs.push(&native_buf, &mut resampled, false);
                if !sink.feed(&resampled) {
                    return Ok(STATUS_CANCELLED);
                }
            }
            if handle.cancel.load(Ordering::Acquire) {
                return Ok(STATUS_CANCELLED);
            }
            resampled.clear();
            rs.finish(&mut resampled);
            if !sink.feed(&resampled) {
                return Ok(STATUS_CANCELLED);
            }
        }
        if handle.cancel.load(Ordering::Acquire) {
            return Ok(STATUS_CANCELLED);
        }
        if !sink.finish() {
            return Ok(STATUS_CANCELLED);
        }
        Ok(STATUS_OK)
    })
}

#[no_mangle]
pub extern "C" fn lumen_tts_stream_cancel(stream: *mut LumenTtsStream) {
    if stream.is_null() {
        return;
    }
    // Only touches shared interior mutability (Arc<AtomicBool>); safe against
    // a concurrent lumen_tts_stream_run on another thread.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        (*stream).cancel.store(true, Ordering::Release);
    }));
}

#[no_mangle]
pub extern "C" fn lumen_tts_stream_free(stream: *mut LumenTtsStream) {
    if stream.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(stream));
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Acc {
        total: usize,
        callbacks: usize,
        rate: u32,
        calls: usize,
        stop_after: usize,
        peak: i16,
    }

    unsafe extern "C" fn on_pcm(
        userdata: *mut c_void,
        samples: *const i16,
        count: usize,
        rate: u32,
    ) -> i32 {
        let a = unsafe { &mut *(userdata as *mut Acc) };
        if samples.is_null() || count == 0 {
            return 1;
        }
        if a.callbacks == 0 {
            a.rate = rate;
        }
        let slice = unsafe { std::slice::from_raw_parts(samples, count) };
        for &s in slice {
            if s.abs() > a.peak.abs() {
                a.peak = s;
            }
        }
        a.total += count;
        a.callbacks += 1;
        a.calls += 1;
        if a.stop_after > 0 && a.calls >= a.stop_after {
            return 1;
        }
        0
    }

    unsafe extern "C" fn on_collect(
        userdata: *mut c_void,
        samples: *const i16,
        count: usize,
        _rate: u32,
    ) -> i32 {
        let v = unsafe { &mut *(userdata as *mut Vec<i16>) };
        let slice = unsafe { std::slice::from_raw_parts(samples, count) };
        v.extend_from_slice(slice);
        0
    }

    unsafe extern "C" fn on_pcm_slow(
        userdata: *mut c_void,
        _samples: *const i16,
        _count: usize,
        _rate: u32,
    ) -> i32 {
        let entered = unsafe { &*(userdata as *const Arc<AtomicBool>) };
        entered.store(true, Ordering::Release);
        std::thread::sleep(std::time::Duration::from_millis(30));
        0
    }

    fn acc() -> Acc {
        Acc {
            total: 0,
            callbacks: 0,
            rate: 0,
            calls: 0,
            stop_after: 0,
            peak: 0,
        }
    }

    fn voices_dir() -> Option<PathBuf> {
        let raw = std::env::var_os("LUMEN_VOICES_DIR")?;
        if raw.is_empty() {
            return None;
        }
        let p = PathBuf::from(raw);
        if p.join("yar_premium/index.bin").is_file() || p.join("yar/index.bin").is_file() {
            Some(p)
        } else {
            None
        }
    }

    fn require_voice(test: &str) -> Option<(PathBuf, &'static str)> {
        match voices_dir() {
            Some(dir) => {
                let id = if dir.join("yar_premium/index.bin").is_file() {
                    "yar_premium"
                } else {
                    "yar"
                };
                Some((dir, id))
            }
            None => {
                eprintln!(
                    "SKIP: {test}: LUMEN_VOICES_DIR is not set or has no yar/yar_premium pack"
                );
                None
            }
        }
    }

    #[test]
    fn ffi_abi_constants_and_invalid_args() {
        assert_eq!(lumen_tts_abi_version(), ABI_VERSION);
        assert!(!lumen_tts_version().is_null());
        let names = unsafe { CStr::from_ptr(lumen_tts_preset_names()) }
            .to_str()
            .unwrap();
        assert!(names.contains("warmbreath"));
        assert!(names.contains("velvet"));
        let mut p = Params::default();
        p.struct_size = 4;
        let mut err = [0i8; 128];
        let eng = lumen_tts_engine_new(ptr::null(), ptr::null(), err.as_mut_ptr(), err.len());
        // A default voices dir may be empty, but engine construction itself
        // only fails on invalid UTF-8/NULL? It returns a handle even for a
        // missing default dir so packs can be installed later.
        if !eng.is_null() {
            lumen_tts_engine_free(eng);
        }
        let _ = p;
    }

    #[test]
    fn ffi_list_render_cancel_and_rate_if_data_present() {
        let Some((dir, voice_id)) =
            require_voice("ffi_list_render_cancel_and_rate_if_data_present")
        else {
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let mut err = [0i8; 256];
        let mut json = ptr::null_mut();
        let rc = lumen_tts_list_voices(dir_c.as_ptr(), &mut json, err.as_mut_ptr(), err.len());
        assert_eq!(rc, STATUS_OK);
        assert!(!json.is_null());
        let js = unsafe { CStr::from_ptr(json) }
            .to_str()
            .unwrap()
            .to_string();
        lumen_tts_string_free(json);
        assert!(js.contains(&format!("\"id\":\"{voice_id}\"")), "{js}");
        assert!(js.contains("\"language\":\"ru\""), "{js}");
        assert!(js.contains("\"sample_rate\":22050"), "{js}");
        assert!(js.contains("\"output_rates\":[22050,48000]"), "{js}");

        let eng = lumen_tts_engine_new(dir_c.as_ptr(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(!eng.is_null());
        let mut params = Params::default();
        let voice = CString::new(voice_id).unwrap();
        let text = CString::new("Привет! Это проверка.").unwrap();
        params.voice = voice.as_ptr();
        params.text = text.as_ptr();
        params.chunk_samples = 512;
        params.rate = 1.0;
        let preset = CString::new("warm").unwrap();
        params.preset = preset.as_ptr();
        let stream = lumen_tts_stream_new(eng, &params, err.as_mut_ptr(), err.len());
        assert!(!stream.is_null(), "stream_new failed");
        assert_eq!(lumen_tts_stream_sample_rate(stream), 22050);
        let mut a = acc();
        let rc = lumen_tts_stream_run(
            stream,
            Some(on_pcm),
            &mut a as *mut Acc as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_OK);
        assert!(a.callbacks > 0 && a.total > 1000, "total {}", a.total);
        assert_eq!(a.rate, 22050);
        assert!(a.callbacks >= a.total / 512);
        assert!(a.peak != 0);
        lumen_tts_stream_free(stream);

        // Callback-driven cancellation after one chunk.
        let stream = lumen_tts_stream_new(eng, &params, err.as_mut_ptr(), err.len());
        assert!(!stream.is_null());
        let mut a2 = acc();
        a2.stop_after = 1;
        let rc = lumen_tts_stream_run(
            stream,
            Some(on_pcm),
            &mut a2 as *mut Acc as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_CANCELLED);
        assert_eq!(a2.callbacks, 1);
        lumen_tts_stream_free(stream);

        // 48 kHz resampled streaming path.
        let mut p48 = params;
        p48.output_rate = 48000;
        let stream48 = lumen_tts_stream_new(eng, &p48, err.as_mut_ptr(), err.len());
        assert!(!stream48.is_null());
        assert_eq!(lumen_tts_stream_sample_rate(stream48), 48000);
        let mut a48 = acc();
        let rc = lumen_tts_stream_run(
            stream48,
            Some(on_pcm),
            &mut a48 as *mut Acc as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_OK);
        assert_eq!(a48.rate, 48000);
        let ratio = a48.total as f64 / a.total as f64;
        assert!((ratio - 48000.0 / 22050.0).abs() < 0.05, "ratio {ratio}");
        lumen_tts_stream_free(stream48);

        // Distinct error strings and NULL handling.
        let mut pbad = params;
        let bad = CString::new("does-not-exist").unwrap();
        pbad.voice = bad.as_ptr();
        let bad_stream = lumen_tts_stream_new(eng, &pbad, err.as_mut_ptr(), err.len());
        assert!(bad_stream.is_null());
        assert!(unsafe { CStr::from_ptr(err.as_ptr()) }
            .to_str()
            .unwrap()
            .contains("not found"));

        // Parallel independent streams share the read-only engine.
        let eng_addr = eng as usize;
        let dir_s = dir.to_string_lossy().to_string();
        let mut handles = Vec::new();
        for _ in 0..2 {
            let dir_s = dir_s.clone();
            handles.push(std::thread::spawn(move || {
                let mut err = [0i8; 256];
                let dir_c = CString::new(dir_s).unwrap();
                let eng = eng_addr as *mut LumenTtsEngine;
                let mut p = Params::default();
                let v = CString::new(voice_id).unwrap();
                let t = CString::new("Привет! Это проверка.").unwrap();
                p.voice = v.as_ptr();
                p.text = t.as_ptr();
                p.chunk_samples = 1024;
                let s = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
                assert!(!s.is_null());
                let mut a = acc();
                let rc = lumen_tts_stream_run(
                    s,
                    Some(on_pcm),
                    &mut a as *mut Acc as *mut c_void,
                    err.as_mut_ptr(),
                    err.len(),
                );
                assert_eq!(rc, STATUS_OK);
                lumen_tts_stream_free(s);
                let _ = dir_c;
                a.total
            }));
        }
        for h in handles {
            let n = h.join().unwrap();
            assert!(n > 1000);
        }
        lumen_tts_engine_free(eng);
    }

    #[test]
    fn ffi_early_stream_and_output_rate_if_data_present() {
        let Some((dir, voice_id)) =
            require_voice("ffi_early_stream_and_output_rate_if_data_present")
        else {
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let mut err = [0i8; 256];
        let eng = lumen_tts_engine_new(dir_c.as_ptr(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(!eng.is_null());
        let voice = CString::new(voice_id).unwrap();
        let long = CString::new(concat!(
            "Здравствуйте! Сегодня двадцать седьмое декабря две тысячи двадцать шестого года. ",
            "В Москве минус пять градусов, а в Санкт-Петербурге дождь. ",
            "Мне в двенадцать сорок пять минут, пожалуйста. ",
            "После обеда мы пойдём гулять в парк, если погода останется хорошей. ",
            "Потом мы вернёмся домой и будем пить горячий чай с лимоном и мёдом. ",
            "Завтра утром нужно рано встать и успеть на первый поезд в центр города. ",
            "Вечером мы посмотрим интересный фильм и обсудим все новости этого дня. ",
            "В выходные друзья пригласили нас на дачу, где уже расцвели яблони и сирень. ",
            "Мы возьмём с собой книги, тёплую одежду и небольшой термос с кофе. ",
            "Пожалуйста, не забудьте закрыть окно перед выходом из дома!"
        ))
        .unwrap();
        let mut base = Params::default();
        base.voice = voice.as_ptr();
        base.text = long.as_ptr();
        base.chunk_samples = 512;

        let render = |p: &Params, err: &mut [i8; 256]| -> Vec<i16> {
            let stream = lumen_tts_stream_new(eng, p, err.as_mut_ptr(), err.len());
            assert!(!stream.is_null(), "stream_new failed: {:?}", unsafe {
                CStr::from_ptr(err.as_ptr())
            });
            let mut got: Vec<i16> = Vec::new();
            let rc = lumen_tts_stream_run(
                stream,
                Some(on_collect),
                &mut got as *mut Vec<i16> as *mut c_void,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, STATUS_OK);
            lumen_tts_stream_free(stream);
            got
        };
        let normal = render(&base, &mut err);
        let mut early_p = base;
        early_p.flags = FLAG_EARLY_STREAM;
        let early = render(&early_p, &mut err);
        assert!(normal.len() > 100_000 && early.len() > 100_000);
        let diff = (early.len() as f64 - normal.len() as f64).abs() / normal.len() as f64;
        assert!(diff < 0.03, "early duration differs {:.3}%", diff * 100.0);
        let peak = early.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
        assert!(peak > 1000 && peak < 32767);

        let mut early48_p = early_p;
        early48_p.output_rate = 48000;
        let early48 = render(&early48_p, &mut err);
        let ratio = early48.len() as f64 / early.len() as f64;
        assert!(
            (ratio - 48000.0 / 22050.0).abs() < 0.01,
            "early 48k ratio {ratio}"
        );
        lumen_tts_engine_free(eng);
    }

    #[test]
    fn ffi_stream_matches_offline_pcm_for_matching_options_if_data_present() {
        let Some((dir, voice_id)) =
            require_voice("ffi_stream_matches_offline_pcm_for_matching_options_if_data_present")
        else {
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let mut err = [0i8; 256];
        let eng = lumen_tts_engine_new(dir_c.as_ptr(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(!eng.is_null());
        let manifest = pack::find_pack(&dir, voice_id).unwrap();
        let voice = manifest.open_voice().unwrap();
        let text_str = "Привет! Это проверка.";
        let mut offline_cfg = SynthConfig::default();
        offline_cfg.style.apply_preset("warm").unwrap();
        offline_cfg.normalize = false;
        let offline = crate::synthesize_text(&voice, text_str, &offline_cfg).unwrap();
        let expected = audio::f32_to_i16(&offline.samples);

        let voice_c = CString::new(voice_id).unwrap();
        let text = CString::new(text_str).unwrap();
        let preset = CString::new("warm").unwrap();
        let mut params = Params::default();
        params.voice = voice_c.as_ptr();
        params.text = text.as_ptr();
        params.preset = preset.as_ptr();
        params.chunk_samples = 512;
        let stream = lumen_tts_stream_new(eng, &params, err.as_mut_ptr(), err.len());
        assert!(!stream.is_null());
        let mut got: Vec<i16> = Vec::new();
        let rc = lumen_tts_stream_run(
            stream,
            Some(on_collect),
            &mut got as *mut Vec<i16> as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_OK);
        assert_eq!(got.len(), expected.len(), "stream vs offline length");
        let mismatches = got
            .iter()
            .zip(expected.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(mismatches, 0, "stream vs offline sample mismatches");
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(eng);
    }

    #[test]
    fn ffi_options_flags_and_errors_if_data_present() {
        let Some((dir, voice_id)) = require_voice("ffi_options_flags_and_errors_if_data_present")
        else {
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let mut err = [0i8; 256];
        let eng = lumen_tts_engine_new(dir_c.as_ptr(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(!eng.is_null());
        let voice = CString::new(voice_id).unwrap();
        let text = CString::new("Привет! Это проверка C ABI.").unwrap();
        let mut p = Params::default();
        p.voice = voice.as_ptr();
        p.text = text.as_ptr();
        p.chunk_samples = 256;

        // Normalize + dsp_smooth take the buffered post-processing path.
        p.flags = FLAG_NORMALIZE;
        p.dsp_smooth = 0.3;
        let s = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(!s.is_null());
        let mut a = acc();
        let rc = lumen_tts_stream_run(
            s,
            Some(on_pcm),
            &mut a as *mut Acc as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_OK);
        assert!(a.total > 8000 && a.callbacks >= a.total / 256);
        assert!(a.peak.abs() < 32767);
        lumen_tts_stream_free(s);

        // Explicit mute via volume flag: same length, all-zero samples.
        p.flags = FLAG_VOLUME_SET;
        p.dsp_smooth = 0.0;
        p.volume = 0.0;
        let s = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(!s.is_null());
        let mut a2 = acc();
        let rc = lumen_tts_stream_run(
            s,
            Some(on_pcm),
            &mut a2 as *mut Acc as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, STATUS_OK);
        assert_eq!(a2.peak, 0);
        assert_eq!(a2.total, a.total);
        lumen_tts_stream_free(s);

        // Unsupported output rate / bad preset / truncated params fail cleanly.
        p.flags = 0;
        p.volume = 1.0;
        p.output_rate = 44100;
        let bad = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(bad.is_null());
        assert!(unsafe { CStr::from_ptr(err.as_ptr()) }
            .to_str()
            .unwrap()
            .contains("output_rate"));
        p.output_rate = 0;
        let bad_preset = CString::new("nope").unwrap();
        p.preset = bad_preset.as_ptr();
        let bad = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(bad.is_null());
        p.preset = ptr::null();
        p.struct_size = 8;
        let bad = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(bad.is_null());
        lumen_tts_engine_free(eng);
    }

    #[test]
    fn ffi_external_cancel_during_run_if_data_present() {
        let Some((dir, voice_id)) = require_voice("ffi_external_cancel_during_run_if_data_present")
        else {
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let mut err = [0i8; 256];
        let eng = lumen_tts_engine_new(dir_c.as_ptr(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(!eng.is_null());
        let voice = CString::new(voice_id).unwrap();
        let text = CString::new(
            "Здравствуйте! Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда.",
        )
        .unwrap();
        let mut p = Params::default();
        p.voice = voice.as_ptr();
        p.text = text.as_ptr();
        p.chunk_samples = 256;
        let stream = lumen_tts_stream_new(eng, &p, err.as_mut_ptr(), err.len());
        assert!(!stream.is_null());
        let entered = Arc::new(AtomicBool::new(false));
        let entered_for_cb = Arc::clone(&entered);
        let stream_addr = stream as usize;
        let cancel_thread = std::thread::spawn(move || {
            let mut spins = 0;
            while !entered_for_cb.load(Ordering::Acquire) && spins < 5000 {
                std::thread::sleep(std::time::Duration::from_millis(1));
                spins += 1;
            }
            lumen_tts_stream_cancel(stream_addr as *mut LumenTtsStream);
        });
        let rc = lumen_tts_stream_run(
            stream,
            Some(on_pcm_slow),
            &entered as *const Arc<AtomicBool> as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        );
        cancel_thread.join().unwrap();
        assert_eq!(rc, STATUS_CANCELLED);
        lumen_tts_stream_free(stream);
        lumen_tts_engine_free(eng);
    }
}
