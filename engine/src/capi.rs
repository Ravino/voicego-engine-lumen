//! Pull-based f32 C ABI for embedding the engine in native hosts.
//!
//! All returned strings are heap allocated and must be released with
//! `lumen_string_free`; error messages are available through
//! `lumen_last_error` (thread-local, valid until the next error on the
//! calling thread).  No voice data is embedded in the library: sessions open
//! external voice packs from `voices_dir` (`NULL` = default XDG location).

use crate::pack;
use crate::pipeline::{SynthConfig, SynthesisSession, MAX_RATE, MIN_RATE};
use crate::style::StyleConfig;
use crate::voice::Voice;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_uint, CStr, CString};
use std::ptr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(msg: impl AsRef<str>) {
    let clean = msg.as_ref().replace('\0', " ");
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(clean).ok());
}

fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p).to_str().ok() }
}

fn to_c_string(s: String) -> *mut c_char {
    match CString::new(s.replace('\0', " ")) {
        Ok(c) => c.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Options for `lumen_session_new`.  Zero-initialise and call
/// `lumen_options_default` to get the defaults.  `style_mask` bits select
/// explicit style overrides applied after `preset`: 1 formant, 2 brightness,
/// 4 warmth, 8 resonance, 16 breathiness.
#[repr(C)]
pub struct LumenOptions {
    pub rate: f32,
    pub pitch_semitones: f32,
    pub tone: f32,
    pub preset: *const c_char,
    pub formant_shift: f32,
    pub brightness_db: f32,
    pub warmth_db: f32,
    pub resonance_db: f32,
    pub breathiness: f32,
    pub style_mask: u32,
    pub normalize: c_int,
    pub threads: u32,
    pub beam_width: u32,
    pub top_k: u32,
    pub crossfade_samples: u32,
    pub duration_scale: f32,
}

impl Default for LumenOptions {
    fn default() -> Self {
        let c = SynthConfig::default();
        Self {
            rate: c.rate,
            pitch_semitones: c.pitch_semitones,
            tone: c.tone,
            preset: ptr::null(),
            formant_shift: 1.0,
            brightness_db: 0.0,
            warmth_db: 0.0,
            resonance_db: 0.0,
            breathiness: 0.0,
            style_mask: 0,
            normalize: c.normalize as c_int,
            threads: c.threads as u32,
            beam_width: c.beam_width as u32,
            top_k: c.top_k as u32,
            crossfade_samples: c.crossfade_samples as u32,
            duration_scale: c.duration_scale,
        }
    }
}

/// Fill `opts` with defaults (safe to call from Go via cgo).
#[no_mangle]
pub unsafe extern "C" fn lumen_options_default(opts: *mut LumenOptions) {
    if !opts.is_null() {
        unsafe { *opts = LumenOptions::default() };
    }
}

/// Build a SynthConfig from C options; returns an error string on invalid input.
fn config_from_opts(opts: *const LumenOptions) -> Result<SynthConfig, String> {
    if opts.is_null() {
        return Ok(SynthConfig::default());
    }
    let o = unsafe { &*opts };
    let mut cfg = SynthConfig::default();
    cfg.rate = o.rate.clamp(MIN_RATE, MAX_RATE);
    cfg.pitch_semitones = o.pitch_semitones.clamp(-24.0, 24.0);
    cfg.tone = o.tone.clamp(0.5, 2.0);
    cfg.normalize = o.normalize != 0;
    if o.threads > 0 {
        cfg.threads = (o.threads as usize).min(64);
    }
    if o.beam_width > 0 {
        cfg.beam_width = o.beam_width as usize;
    }
    if o.top_k > 0 {
        cfg.top_k = o.top_k as usize;
    }
    if o.crossfade_samples > 0 {
        cfg.crossfade_samples = o.crossfade_samples as usize;
    }
    if o.duration_scale > 0.0 {
        cfg.duration_scale = o.duration_scale;
    }
    if let Some(name) = cstr(o.preset) {
        if !name.is_empty() {
            cfg.style.apply_preset(name)?;
        }
    }
    let mask = o.style_mask;
    if mask & 1 != 0 {
        cfg.style.formant_shift = o.formant_shift;
    }
    if mask & 2 != 0 {
        cfg.style.brightness_db = o.brightness_db;
    }
    if mask & 4 != 0 {
        cfg.style.warmth_db = o.warmth_db;
    }
    if mask & 8 != 0 {
        cfg.style.resonance_db = o.resonance_db;
    }
    if mask & 16 != 0 {
        cfg.style.breathiness = o.breathiness;
    }
    let _ = StyleConfig::clamped(&cfg.style);
    cfg.style = cfg.style.clamped();
    Ok(cfg)
}

/// Last error message on this thread (do not free; overwritten by next error).
#[no_mangle]
pub extern "C" fn lumen_last_error() -> *const c_char {
    LAST_ERROR.with(|e| match e.borrow().as_ref() {
        Some(c) => c.as_ptr(),
        None => ptr::null(),
    })
}

/// Free a string returned by the library.
#[no_mangle]
pub unsafe extern "C" fn lumen_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            let _ = CString::from_raw(s);
        }
    }
}

/// List installed voice packs as JSON:
/// `{"packs":[{"id":...,"name":...,"locale":...,"frontend":...,"license":...,
/// "provenance":...,"dir":...}],"errors":[...]}`.  `voices_dir` may be NULL
/// to use `LUMEN_VOICES_DIR` / XDG default.  Returns NULL on allocation
/// failure.  Free with `lumen_string_free`.
#[no_mangle]
pub extern "C" fn lumen_list_packs(voices_dir: *const c_char) -> *mut c_char {
    let root = match cstr(voices_dir) {
        Some(s) if !s.is_empty() => std::path::PathBuf::from(s),
        Some(_) | None => pack::default_voices_dir(),
    };
    let (packs, errors) = pack::discover_packs(&root);
    let mut out = String::from("{\"packs\":[");
    for (i, p) in packs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":\"{}\",\"name\":\"{}\",\"locale\":\"{}\",\"frontend\":\"{}\",\"license\":\"{}\",\"provenance\":\"{}\",\"dir\":\"{}\"}}",
            json_escape(&p.id),
            json_escape(&p.name),
            json_escape(&p.locale),
            json_escape(&p.frontend),
            json_escape(&p.license),
            json_escape(&p.provenance),
            json_escape(&p.dir.to_string_lossy())
        ));
    }
    out.push_str("],\"errors\":[");
    for (i, e) in errors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(e));
        out.push('"');
    }
    out.push_str("]}");
    to_c_string(out)
}

/// Opaque streaming synthesis session.
pub struct LumenSession {
    // `session` holds a raw reference to `voice`'s heap allocation; it must be
    // dropped before the Box, which Drop below guarantees.
    session: Option<SynthesisSession<'static>>,
    _voice: Box<Voice>,
    pending: Vec<f32>,
    sample_rate: u32,
}

fn open_voice(voices_dir: *const c_char, voice_id: *const c_char) -> Result<Voice, String> {
    let root = match cstr(voices_dir) {
        Some(s) if !s.is_empty() => std::path::PathBuf::from(s),
        Some(_) | None => pack::default_voices_dir(),
    };
    let id = cstr(voice_id).ok_or_else(|| "voice id must be valid UTF-8".to_string())?;
    if id.is_empty() {
        return Err("voice id is required".into());
    }
    let manifest = pack::find_pack(&root, id)?;
    manifest.open_voice()
}

/// Create a streaming synthesis session.  `text` must be UTF-8; `voice_id`
/// is a pack id/name/frontend (`yar`, `kira`, `mila`, or a future pack).
/// Returns NULL on error and sets `lumen_last_error`.
#[no_mangle]
pub extern "C" fn lumen_session_new(
    voices_dir: *const c_char,
    voice_id: *const c_char,
    text: *const c_char,
    opts: *const LumenOptions,
) -> *mut LumenSession {
    let voice = match open_voice(voices_dir, voice_id) {
        Ok(v) => v,
        Err(e) => {
            set_error(e);
            return ptr::null_mut();
        }
    };
    let text = match cstr(text) {
        Some(t) => t,
        None => {
            set_error("text must be a NUL-terminated UTF-8 string");
            return ptr::null_mut();
        }
    };
    let cfg = match config_from_opts(opts) {
        Ok(c) => c,
        Err(e) => {
            set_error(e);
            return ptr::null_mut();
        }
    };
    let voice = Box::new(voice);
    let sample_rate = voice.sample_rate;
    // Safety: the Box allocation is stable and outlives the session; Drop
    // takes the session before the Box is released.
    let voice_ref: &'static Voice = unsafe { &*(voice.as_ref() as *const Voice) };
    let cancel = Arc::new(AtomicBool::new(false));
    match SynthesisSession::new(voice_ref, text, cfg, cancel) {
        Ok(session) => Box::into_raw(Box::new(LumenSession {
            session: Some(session),
            _voice: voice,
            pending: Vec::new(),
            sample_rate,
        })),
        Err(e) => {
            set_error(e);
            ptr::null_mut()
        }
    }
}

/// Sample rate of the session output (mono f32 at this rate).
#[no_mangle]
pub unsafe extern "C" fn lumen_session_sample_rate(s: *const LumenSession) -> u32 {
    if s.is_null() {
        0
    } else {
        unsafe { (*s).sample_rate }
    }
}

/// Pull up to `max_samples` mono f32 samples into `out`.  Returns the number
/// of samples written (0 = finished or cancelled) or -1 on error (see
/// `lumen_last_error`).  `out` must have room for `max_samples` floats.
#[no_mangle]
pub unsafe extern "C" fn lumen_session_next(
    s: *mut LumenSession,
    out: *mut f32,
    max_samples: c_uint,
) -> c_int {
    if s.is_null() || out.is_null() || max_samples == 0 {
        set_error("invalid argument to lumen_session_next");
        return -1;
    }
    let sess = unsafe { &mut *s };
    let max = max_samples as usize;
    if sess.pending.is_empty() {
        let Some(syn) = sess.session.as_mut() else {
            return 0;
        };
        if let Err(e) = syn.next_chunk_into(&mut sess.pending, max) {
            set_error(e);
            return -1;
        }
    }
    if sess.pending.is_empty() {
        return 0;
    }
    let take = max.min(sess.pending.len());
    unsafe {
        ptr::copy_nonoverlapping(sess.pending.as_ptr(), out, take);
    }
    sess.pending.drain(..take);
    take as c_int
}

/// Request cancellation; the next call returns 0 and pending audio is dropped.
#[no_mangle]
pub unsafe extern "C" fn lumen_session_cancel(s: *mut LumenSession) {
    if !s.is_null() {
        let sess = unsafe { &mut *s };
        if let Some(syn) = sess.session.as_mut() {
            syn.cancel();
        }
        sess.pending.clear();
    }
}

impl Drop for LumenSession {
    fn drop(&mut self) {
        self.session.take();
    }
}

/// Release a session.
#[no_mangle]
pub unsafe extern "C" fn lumen_session_free(s: *mut LumenSession) {
    if !s.is_null() {
        unsafe {
            drop(Box::from_raw(s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capi_pack_list_and_invalid_args() {
        let ptr = lumen_list_packs(ptr::null());
        assert!(!ptr.is_null());
        let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        unsafe { lumen_string_free(ptr) };
        assert!(s.contains("\"packs\""));
        let sess = lumen_session_new(ptr::null(), ptr::null(), ptr::null(), ptr::null());
        assert!(sess.is_null());
        let err = lumen_last_error();
        assert!(!err.is_null());
    }

    #[test]
    fn capi_streaming_roundtrip_if_data_present() {
        let dir = match std::env::var_os("LUMEN_VOICES_DIR") {
            Some(v) if !v.is_empty() => std::path::PathBuf::from(v),
            _ => {
                eprintln!(
                    "SKIP: capi_streaming_roundtrip_if_data_present: LUMEN_VOICES_DIR is not set"
                );
                return;
            }
        };
        let voice_id = if dir.join("yar_premium/index.bin").is_file() {
            "yar_premium"
        } else if dir.join("yar/index.bin").is_file() {
            "yar"
        } else {
            eprintln!(
                "SKIP: capi_streaming_roundtrip_if_data_present: no yar/yar_premium pack under {}",
                dir.display()
            );
            return;
        };
        let dir_c = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let voice = CString::new(voice_id).unwrap();
        let text = CString::new("Привет! Это проверка.").unwrap();
        let mut opts = LumenOptions::default();
        unsafe { lumen_options_default(&mut opts) };
        let sess = lumen_session_new(dir_c.as_ptr(), voice.as_ptr(), text.as_ptr(), &opts);
        assert!(!sess.is_null());
        let mut out = vec![0.0f32; 1024];
        let mut total = 0usize;
        loop {
            let n = unsafe { lumen_session_next(sess, out.as_mut_ptr(), out.len() as c_uint) };
            if n < 0 {
                let e = lumen_last_error();
                panic!("capi synth error: {:?}", unsafe { CStr::from_ptr(e) });
            }
            if n == 0 {
                break;
            }
            total += n as usize;
            assert!(out[..n as usize].iter().all(|v| v.is_finite()));
        }
        assert!(total > 5000);
        let sr = unsafe { lumen_session_sample_rate(sess) };
        assert_eq!(sr, 22050);
        unsafe { lumen_session_free(sess) };
        // Freeing NULL is a no-op.
        unsafe { lumen_session_free(ptr::null_mut()) };
    }
}
