//! Finite-state, cancel-friendly streaming synthesis session.

use crate::frontend::{self, Utterance};
use crate::polish::{PolishConfig, PolishProcessor};
use crate::psola::{self, crossfade_append, fade_in_prefix, fade_out_tail};
use crate::select;
use crate::style::{StyleConfig, StyleProcessor};
use crate::voice::Voice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct SynthConfig {
    pub rate: f32,
    pub pitch_semitones: f32,
    pub tone: f32,
    pub crossfade_samples: usize,
    pub beam_width: usize,
    pub top_k: usize,
    pub threads: usize,
    pub normalize: bool,
    pub target_peak: f32,
    pub scale_pauses: bool,
    pub duration_scale: f32,
    pub chain_bonus: f32,
    pub lookahead_bonus: f32,
    pub b0_weight: f32,
    pub b0_per_semitone: f32,
    pub b0_offset: f32,
    pub pitch_join_weight: f32,
    pub feature_join_weight: f32,
    pub join_align: bool,
    pub prosody_amount: f32,
    pub micro_jitter: f32,
    /// Optional output sample rate (0 = voice pack native 22050 Hz).  Any
    /// other rate is produced by high-quality windowed-sinc resampling.
    pub output_rate: u32,
    /// Optional external spectral-envelope enhancer prototype weights path.
    pub enhancer_path: Option<String>,
    pub enhancer_strength: f32,
    /// Classical DSP spectral smoother baseline strength (comparison only).
    pub dsp_smooth: f32,
    /// Select/render long text phrase by phrase so the first chunk can be
    /// emitted before later phrases are selected (safe at pause boundaries).
    pub early_stream: bool,
    pub style: StyleConfig,
    /// Final gentle polish stage (anti-harsh high-band control, evenness AGC,
    /// soft limiter).  `amount = 0` bypasses the stage.
    pub polish: PolishConfig,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            rate: 1.0,
            pitch_semitones: 0.0,
            tone: 1.0,
            crossfade_samples: 64,
            beam_width: 32,
            top_k: 160,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8),
            normalize: true,
            target_peak: 0.92,
            scale_pauses: true,
            duration_scale: 1.15,
            chain_bonus: 10.0,
            lookahead_bonus: 0.5,
            b0_weight: 0.5,
            b0_per_semitone: 3.0,
            b0_offset: 1.0,
            pitch_join_weight: 0.2,
            feature_join_weight: 1.5,
            join_align: true,
            prosody_amount: 1.0,
            micro_jitter: 1.0,
            output_rate: 0,
            enhancer_path: None,
            enhancer_strength: 1.0,
            dsp_smooth: 0.0,
            early_stream: false,
            style: StyleConfig::default(),
            polish: PolishConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SynthState {
    Idle,
    Analyzing,
    Selecting,
    Rendering,
    Done,
    Cancelled,
    Failed,
}

/// Recommended maximum requested speech rate.  Higher multipliers still work
/// (floor-limited high-speed mode) but effective speedup saturates near 3.2x.
pub const RECOMMENDED_MAX_RATE: f32 = 4.0;
/// Hard request clamp for `SynthConfig::rate`.
pub const MAX_RATE: f32 = 8.0;
pub const MIN_RATE: f32 = 0.25;

/// Perceptual minimum rendered phone duration (milliseconds) used by the
/// high-speed rate policy.  Vowels can compress strongly; consonants keep
/// enough time for bursts and formant transitions.
fn min_phone_ms_for(sym: u8, stressed: bool) -> f32 {
    match sym as char {
        'A' | 'O' | 'U' | 'E' => 36.0,
        'a' | 'o' | 'u' | 'y' | 'i' | 'e' => {
            if stressed {
                34.0
            } else {
                30.0
            }
        }
        '@' | '^' | '$' | 'I' | 'J' | 'Y' => 22.0,
        'm' | 'M' | 'n' | 'N' | 'l' | 'L' | 'r' | 'R' | 'j' => 24.0,
        's' | 'S' | 'z' | 'Z' | 'f' | 'F' | 'v' | 'V' | 'C' | 'W' | 'x' | 'X' | 'h' | 'w' | '?' => {
            30.0
        }
        'p' | 'P' | 'b' | 'B' | 't' | 'T' | 'd' | 'D' | 'k' | 'K' | 'g' | 'G' | 'c' | 'Q' => 24.0,
        _ => 24.0,
    }
}

fn slice_phrase(utt: &Utterance, (a, b): (usize, usize), question: bool) -> Utterance {
    let n = utt.syms.len();
    let end = (b + 1).min(n);
    let start = a.min(end);
    Utterance {
        syms: utt.syms[start..end].to_vec(),
        stress: utt.stress[start..end].to_vec(),
        pause_after: utt.pause_after[start..end].to_vec(),
        f0_st: utt
            .f0_st
            .get(start..end)
            .map(|s| s.to_vec())
            .unwrap_or_default(),
        lengthen: utt
            .lengthen
            .get(start..end)
            .map(|s| s.to_vec())
            .unwrap_or_default(),
        word_start: utt
            .word_start
            .get(start..end)
            .map(|s| s.to_vec())
            .unwrap_or_default(),
        question,
    }
}

fn is_list_like_utt(utt: &crate::frontend::Utterance) -> bool {
    if utt.question {
        return false;
    }
    let n = utt.syms.len();
    if n == 0 {
        return false;
    }
    let mut start = 0usize;
    let mut count = 0usize;
    for i in 0..n {
        if utt.pause_after.get(i).copied().unwrap_or(0) >= 90 || i + 1 == n {
            let len = i + 1 - start;
            if len > 7 {
                return false;
            }
            count += 1;
            start = i + 1;
        }
    }
    count >= 2
}

fn is_long_utt(utt: &crate::frontend::Utterance) -> bool {
    utt.syms.len() > 80
}

// Per-voice selection prosody scaling.  Yar has the narrowest native b0
// range and relies more on the selection-time declination contour, including
// long texts; Kira and Mila get their wider range from the vowel contour
// gain below so their selection scaling stays neutral.
fn effective_prosody_amount(
    base: f32,
    kind: crate::voice::VoiceKind,
    utt: &crate::frontend::Utterance,
) -> f32 {
    let mut m = match kind {
        crate::voice::VoiceKind::Yar => 1.25,
        crate::voice::VoiceKind::Kira => 1.0,
        crate::voice::VoiceKind::Mila => 1.0,
    };
    if is_long_utt(utt) && matches!(kind, crate::voice::VoiceKind::Yar) {
        m *= 1.8;
    }
    base * m
}

// Long text and long number-list pacing adjustments per voice.  Long
// statements otherwise run 6-10% slow (Yar) or slightly off the target pace on
// the other two voices; number lists select shorter units per item.
fn effective_duration_scale(
    base: f32,
    kind: crate::voice::VoiceKind,
    utt: &crate::frontend::Utterance,
) -> f32 {
    let mut d = base;
    if is_long_utt(utt) {
        d *= match kind {
            crate::voice::VoiceKind::Yar => 0.68,
            crate::voice::VoiceKind::Kira => 0.90,
            crate::voice::VoiceKind::Mila => 0.88,
        };
    } else if is_list_like_utt(utt) && utt.syms.len() > 16 {
        d *= match kind {
            crate::voice::VoiceKind::Yar => 1.2,
            crate::voice::VoiceKind::Kira => 1.0,
            crate::voice::VoiceKind::Mila => 1.08,
        };
    } else if matches!(kind, crate::voice::VoiceKind::Yar) && !is_list_like_utt(utt) {
        // Short multi-sentence greetings/exclamations ("Привет! ... Один,
        // два, три.") run slightly long with the wider Yar declination and
        // accent model; keep their overall pacing close to the calibrated target.
        let n = utt.syms.len();
        let mut phrases = 1usize;
        for i in 0..n.saturating_sub(1) {
            if utt.pause_after.get(i).copied().unwrap_or(0) >= 90 {
                phrases += 1;
            }
        }
        if phrases >= 4 {
            d *= 0.93;
        }
    }
    d
}

// Extra statement vowel contour gain (in semitones per semitone of the
// selection contour) applied by PSOLA.  Yar stays on selection-only pitch to
// keep spectral flux low; Kira/Mila need a wider statement range, and long
// texts get a further boost.  Short list items get a smaller gain on Mila
// only; long number lists stay on selection-only pitch to preserve shimmer.
fn statement_contour_gain(
    kind: crate::voice::VoiceKind,
    utt: &crate::frontend::Utterance,
    list_like: bool,
    list_short: bool,
) -> f32 {
    if list_like {
        if list_short {
            match kind {
                crate::voice::VoiceKind::Yar => 0.7,
                crate::voice::VoiceKind::Kira => 0.9,
                crate::voice::VoiceKind::Mila => 0.5,
            }
        } else {
            0.0
        }
    } else {
        let g = match kind {
            crate::voice::VoiceKind::Yar => 0.0,
            crate::voice::VoiceKind::Kira => 1.2,
            crate::voice::VoiceKind::Mila => 2.0,
        };
        if is_long_utt(utt) {
            g * 1.667
        } else {
            g
        }
    }
}

fn select_opts_from_cfg(cfg: &SynthConfig) -> select::SelectOptions {
    select::SelectOptions {
        beam_width: cfg.beam_width,
        top_k: cfg.top_k,
        threads: cfg.threads,
        duration_scale: cfg.duration_scale,
        chain_bonus: cfg.chain_bonus,
        lookahead_bonus: cfg.lookahead_bonus,
        b0_weight: cfg.b0_weight,
        b0_per_semitone: cfg.b0_per_semitone,
        b0_offset: cfg.b0_offset,
        pitch_join_weight: cfg.pitch_join_weight,
        feature_join_weight: cfg.feature_join_weight,
        prosody_amount: cfg.prosody_amount,
        micro_jitter: cfg.micro_jitter,
        ..Default::default()
    }
}

pub struct SynthesisSession<'a> {
    voice: &'a Voice,
    pub utt: Utterance,
    pub selected: Vec<usize>,
    cfg: SynthConfig,
    pub state: SynthState,
    cancel: Arc<AtomicBool>,
    next_phone: usize,
    pending: Vec<f32>,
    emitted_total: usize,
    prev_contiguous_eligible: bool,
    prev_processed: bool,
    fade_in_next: bool,
    holdback: usize,
    style: StyleProcessor,
    polish: PolishProcessor,
    style_done: bool,
    scratch: Vec<f32>,
    stage: Vec<f32>,
    src_buf: Vec<f32>,
    pcm_scratch: Vec<u8>,
    base_samples: u64,
    floors_applied: usize,
    min_phone_ms: f32,
    pub render_started: Option<Instant>,
    pub render_done: Option<Instant>,
    phrases: Vec<(usize, usize)>,
    phrase_idx: usize,
}

impl<'a> SynthesisSession<'a> {
    pub fn new(
        voice: &'a Voice,
        text: &str,
        cfg: SynthConfig,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        let utt = frontend::text_to_utterance_with_dict(text, voice.kind, &voice.dictionary);
        Self::new_with_utterance(voice, utt, cfg, cancel)
    }

    /// Build a session from an already analyzed utterance, letting offline
    /// callers reuse the frontend result instead of analyzing the text twice.
    pub fn new_with_utterance(
        voice: &'a Voice,
        utt: Utterance,
        cfg: SynthConfig,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, String> {
        // Voice-calibrated persona controls: apply the style calibration and
        // its preset rate/pitch offsets before creating the stage processors.
        let mut cfg = cfg;
        cfg.style.calibrate_for_voice(voice.kind);
        if (cfg.style.rate_scale - 1.0).abs() > 1e-4 {
            cfg.rate = (cfg.rate * cfg.style.rate_scale).clamp(MIN_RATE, MAX_RATE);
        }
        if cfg.style.pitch_semitones.abs() > 1e-4 {
            cfg.pitch_semitones =
                (cfg.pitch_semitones + cfg.style.pitch_semitones).clamp(-24.0, 24.0);
        }
        let style_proc = StyleProcessor::new(&cfg.style, voice.sample_rate);
        let polish_proc =
            PolishProcessor::new_for_voice(voice.sample_rate, &cfg.polish, Some(voice.kind));
        if utt.syms.is_empty() {
            return Ok(Self {
                voice,
                utt,
                selected: Vec::new(),
                cfg,
                state: SynthState::Done,
                cancel,
                next_phone: 0,
                pending: Vec::with_capacity(8192),
                emitted_total: 0,
                prev_contiguous_eligible: false,
                prev_processed: false,
                fade_in_next: false,
                holdback: 0,
                style: style_proc,
                polish: polish_proc,
                style_done: false,
                scratch: Vec::new(),
                stage: Vec::new(),
                src_buf: Vec::new(),
                pcm_scratch: Vec::new(),
                base_samples: 0,
                floors_applied: 0,
                min_phone_ms: f32::INFINITY,
                render_started: None,
                render_done: None,
                phrases: Vec::new(),
                phrase_idx: 0,
            });
        }
        let mut opts = select::SelectOptions {
            beam_width: cfg.beam_width,
            top_k: cfg.top_k,
            threads: cfg.threads,
            duration_scale: cfg.duration_scale,
            chain_bonus: cfg.chain_bonus,
            lookahead_bonus: cfg.lookahead_bonus,
            b0_weight: cfg.b0_weight,
            b0_per_semitone: cfg.b0_per_semitone,
            b0_offset: cfg.b0_offset,
            pitch_join_weight: cfg.pitch_join_weight,
            feature_join_weight: cfg.feature_join_weight,
            prosody_amount: cfg.prosody_amount,
            micro_jitter: cfg.micro_jitter,
            ..Default::default()
        };
        opts.prosody_amount = effective_prosody_amount(cfg.prosody_amount, voice.kind, &utt);
        opts.duration_scale = effective_duration_scale(cfg.duration_scale, voice.kind, &utt);
        let mut phrases: Vec<(usize, usize)> = Vec::new();
        let selected;
        if cfg.early_stream && !utt.syms.is_empty() {
            let mut start = 0usize;
            for i in 0..utt.syms.len() {
                if utt.pause_after.get(i).copied().unwrap_or(0) >= 90 || i + 1 == utt.syms.len() {
                    phrases.push((start, i));
                    start = i + 1;
                }
            }
            let first = slice_phrase(&utt, phrases[0], utt.question && phrases.len() == 1);
            let sel = select::select(voice, &first, &opts);
            if sel.len() != first.syms.len() {
                return Err(format!(
                    "unit selection failed: got {} units for {} phones",
                    sel.len(),
                    first.syms.len()
                ));
            }
            selected = sel;
        } else {
            let sel = select::select(voice, &utt, &opts);
            if sel.len() != utt.syms.len() {
                return Err(format!(
                    "unit selection failed: got {} units for {} phones",
                    sel.len(),
                    utt.syms.len()
                ));
            }
            selected = sel;
        }
        let holdback = (cfg.crossfade_samples + 64).max(128);
        Ok(Self {
            voice,
            utt,
            selected,
            phrases,
            phrase_idx: 0,
            cfg,
            state: SynthState::Rendering,
            cancel,
            next_phone: 0,
            pending: Vec::with_capacity(8192),
            emitted_total: 0,
            prev_contiguous_eligible: false,
            prev_processed: false,
            fade_in_next: false,
            holdback,
            style: style_proc,
            polish: polish_proc,
            style_done: false,
            scratch: Vec::new(),
            stage: Vec::new(),
            src_buf: Vec::new(),
            pcm_scratch: Vec::new(),
            base_samples: 0,
            floors_applied: 0,
            min_phone_ms: f32::INFINITY,
            render_started: None,
            render_done: None,
        })
    }

    fn has_more_phrases(&self) -> bool {
        self.cfg.early_stream && self.phrase_idx + 1 < self.phrases.len()
    }

    fn extend_next_phrase(&mut self) -> Result<(), String> {
        if !self.has_more_phrases() {
            return Ok(());
        }
        let next_idx = self.phrase_idx + 1;
        let range = self.phrases[next_idx];
        let last = next_idx + 1 == self.phrases.len();
        let sub = slice_phrase(&self.utt, range, self.utt.question && last);
        let mut opts = select_opts_from_cfg(&self.cfg);
        opts.prosody_amount =
            effective_prosody_amount(self.cfg.prosody_amount, self.voice.kind, &self.utt);
        opts.duration_scale =
            effective_duration_scale(self.cfg.duration_scale, self.voice.kind, &self.utt);
        let sel = select::select(self.voice, &sub, &opts);
        if sel.len() != sub.syms.len() {
            return Err(format!(
                "unit selection failed: got {} units for {} phones",
                sel.len(),
                sub.syms.len()
            ));
        }
        self.selected.extend_from_slice(&sel);
        self.phrase_idx = next_idx;
        Ok(())
    }

    /// Effective speaking-rate request after voice-calibrated persona
    /// offsets have been applied.
    pub fn configured_rate(&self) -> f32 {
        self.cfg.rate
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn process_next_phone(&mut self) -> Result<(), String> {
        if self.next_phone >= self.selected.len() {
            return Ok(());
        }
        let i = self.next_phone;
        let rec_idx = self.selected[i];
        let rec = self.voice.records[rec_idx];
        let mut src = std::mem::take(&mut self.src_buf);
        self.voice
            .read_samples_into_f32(
                rec.pcm_start,
                rec.n_samples,
                &mut src,
                &mut self.pcm_scratch,
            )
            .map_err(|e| format!("read corpus: {e}"))?;
        let rate_req = self.cfg.rate.clamp(MIN_RATE, MAX_RATE);
        let stress = self.utt.stress.get(i).copied().unwrap_or(false);
        // Per-phone minimum duration strategy for high speech rates: vowels
        // absorb most of the compression while consonants and reduced vowels
        // keep a perceptual floor so transitions/bursts are not crushed.
        let sr = self.voice.sample_rate;
        let min_len = (min_phone_ms_for(rec.sym, stress) * sr as f32 / 1000.0)
            .round()
            .max(1.0) as usize;
        let n_src = src.len();
        let mut rate = rate_req;
        if rate_req > 1.0 && n_src > 0 {
            if n_src <= min_len {
                rate = 1.0;
                self.floors_applied += 1;
            } else {
                let limit = n_src as f32 / min_len as f32;
                if rate_req > limit {
                    rate = limit;
                    self.floors_applied += 1;
                }
            }
        }
        // Render the final question rise on the tail of the last phrase only.
        // Statements keep their raw corpus slices (whose natural phrase-final
        // fall and the selection-time declination contour are already present)
        // so normal speech stays bit-identical and fast.
        let prosody_st = self.utt.f0_st.get(i).copied().unwrap_or(0.0);
        let is_stressed = self.utt.stress.get(i).copied().unwrap_or(false);
        let base_contour_st = if self.utt.question && prosody_st >= 1.0 {
            prosody_st
        } else if !self.utt.question && is_stressed && prosody_st >= 1.0 {
            // Lift statement phrasal accent peaks a little with PSOLA so
            // sentence-initial stress stays within the calibrated contour range.
            (prosody_st - 0.95) * 3.0
        } else {
            0.0
        };
        let is_any_vowel = matches!(
            rec.sym as char,
            'a' | 'A'
                | 'o'
                | 'O'
                | 'u'
                | 'U'
                | 'y'
                | 'i'
                | 'e'
                | 'E'
                | '@'
                | '^'
                | '$'
                | 'I'
                | 'J'
                | 'Y'
                | 'q'
                | '4'
                | '9'
        );
        let contour_st = if !self.utt.question && rec.voiced() && rec.b0 > 0 && is_any_vowel {
            let list_like = is_list_like_utt(&self.utt);
            let list_short = list_like && self.utt.syms.len() <= 16;
            let gain = statement_contour_gain(self.voice.kind, &self.utt, list_like, list_short);
            base_contour_st + prosody_st * gain
        } else if self.utt.question && rec.voiced() && rec.b0 > 0 {
            // Terminal question rise and its voiced consonants.
            base_contour_st
        } else {
            0.0
        };
        let semis = self.cfg.pitch_semitones + (self.cfg.tone - 1.0) * 2.0 + contour_st;
        let pf = 2.0f32.powf(semis / 12.0);
        let pitch_active = (pf - 1.0).abs() > 1e-4;
        let processed_join = (rate - 1.0).abs() > 1e-4 || pitch_active;
        if processed_join {
            if rec.voiced() && rec.b0 > 0 {
                let fallback_period = ((24000.0 / rec.b0 as f32).round() as usize).max(24);
                src = psola::tdpola(&src, self.voice.sample_rate, rate, pf, fallback_period);
            } else if (rate - 1.0).abs() > 1e-4 {
                src = psola::wsola(&src, rate);
            }
        }
        if src.is_empty() {
            self.src_buf = src;
            self.next_phone += 1;
            return Ok(());
        }
        // Very short singleton consonant words (clitic prepositions "в"/"с")
        // depend heavily on the selected slice level.  Calibrate the two
        // voice-specific level outliers: Yar's ~50 ms "в" slice is ~9 dB too
        // loud, Kira's ~50-55 ms clitic slices are ~1 dB too soft.  Duration
        // and selection stay unchanged.
        let single_phone_word = self.utt.word_start.get(i).copied().unwrap_or(false)
            && (i + 1 >= self.utt.syms.len()
                || self.utt.word_start.get(i + 1).copied().unwrap_or(false));
        let dur_ms = src.len() as f32 * 1000.0 / sr as f32;
        if single_phone_word && !is_any_vowel && !self.utt.stress.get(i).copied().unwrap_or(false) {
            let gain = match self.voice.kind {
                crate::voice::VoiceKind::Yar if dur_ms < 55.0 => Some(0.45),
                crate::voice::VoiceKind::Kira if dur_ms < 56.0 => Some(1.15),
                _ => None,
            };
            if let Some(g) = gain {
                for s in &mut src {
                    *s *= g;
                }
            }
        }
        // Small per-phone prosodic amplitude contrast: stressed vowels lift
        // and unstressed vowels settle, restoring natural word/syllable
        // dynamics that the corpus concatenation and gentle AGC flatten.  The
        // male voice has the largest reference dynamics gap and takes the
        // widest, still conservative, swing.
        if is_any_vowel {
            let db = match self.voice.kind {
                crate::voice::VoiceKind::Yar => {
                    if stress {
                        2.0
                    } else {
                        -1.0
                    }
                }
                crate::voice::VoiceKind::Kira => {
                    if stress {
                        1.3
                    } else {
                        -0.7
                    }
                }
                crate::voice::VoiceKind::Mila => {
                    if stress {
                        0.8
                    } else {
                        -0.5
                    }
                }
            };
            let g = 10.0f32.powf(db / 20.0);
            for s in &mut src {
                *s *= g;
            }
        }
        let is_processed = processed_join;
        if std::env::var_os("LUMEN_TRACE_RATE").is_some() {
            eprintln!(
                "RATE i={} sym={} voiced={} n_src={} n_out={} rate={:.3} pf={:.3} processed={}",
                i,
                rec.sym as char,
                rec.voiced(),
                n_src,
                src.len(),
                rate,
                pf,
                is_processed
            );
        }
        let contiguous = i > 0
            && self.prev_contiguous_eligible
            && self.voice.records[self.selected[i - 1]].next_group == rec_idx as u32;
        let trace_joins = std::env::var_os("LUMEN_TRACE_JOINS").is_some();
        let trace_phones = std::env::var_os("LUMEN_TRACE_PHONES").is_some();
        let trace_abs_before = self.emitted_total + self.pending.len();
        let pause_ms_trace = self.utt.pause_after.get(i).copied().unwrap_or(0);
        let word_end_trace = i + 1 >= self.selected.len()
            || self.utt.word_start.get(i + 1).copied().unwrap_or(false)
            || pause_ms_trace > 0;
        if trace_joins && i > 0 {
            let join_pos = self.emitted_total
                + self
                    .pending
                    .len()
                    .saturating_sub(self.cfg.crossfade_samples);
            eprintln!(
                "JOIN i={} sym={} rec={} n={} unitc={} contig={} fadein={} pos={}",
                i,
                rec.sym as char,
                rec_idx,
                rec.n_samples,
                rec.unit_count,
                contiguous,
                self.fade_in_next,
                join_pos
            );
        }
        if self.fade_in_next {
            // Vowels/sonorants after a pause need a longer natural attack than
            // obstruents (natural vowel onsets ramp over ~30-40 ms; stops and
            // fricatives keep their burst and only need a click-free edge).
            let fade_ms = match rec.sym as char {
                'a' | 'A' | 'o' | 'O' | 'u' | 'U' | 'y' | 'i' | 'e' | 'E' | '@' | '^' | '$'
                | 'I' | 'J' | 'Y' | 'q' | '4' | '9' => 36usize,
                'l' | 'L' | 'm' | 'M' | 'n' | 'N' | 'j' | 'r' | 'R' => 20,
                _ => 10,
            };
            fade_in_prefix(&mut src, (sr as usize * fade_ms / 1000).max(64));
            self.pending.extend_from_slice(&src);
            self.fade_in_next = false;
        } else if is_processed {
            // De-click the boundary into the processed phone and append all
            // samples (no zero-fade edge, no head trim) so timing is exact and
            // independently PSOLA/WOLA-rendered phones meet smoothly.
            psola::declick_join(&self.pending, &mut src, 24);
            self.pending.extend_from_slice(&src);
        } else if self.prev_processed {
            // The previous phone was processed with natural edges; de-click
            // the transition into this raw phone without trimming its onset.
            psola::declick_join(&self.pending, &mut src, 24);
            self.pending.extend_from_slice(&src);
        } else if contiguous {
            // Source slices are adjacent in the decoded corpus; append directly
            // to keep the original coarticulation and exact duration.
            self.pending.extend_from_slice(&src);
        } else if self.cfg.join_align {
            let prev_voiced = i > 0 && self.voice.records[self.selected[i - 1]].voiced();
            let fallback_period = if rec.voiced() && rec.b0 > 0 {
                ((24000.0 / rec.b0 as f32).round() as usize).clamp(24, 320)
            } else {
                0
            };
            psola::crossfade_append_matched(
                &mut self.pending,
                &src,
                self.cfg.crossfade_samples,
                prev_voiced && rec.voiced(),
                sr,
                fallback_period,
            );
        } else {
            crossfade_append(&mut self.pending, &src, self.cfg.crossfade_samples);
        }
        if trace_phones {
            let trace_abs_after = self.emitted_total + self.pending.len();
            let added = trace_abs_after.saturating_sub(trace_abs_before);
            let overlap = if contiguous || is_processed || self.fade_in_next {
                0
            } else {
                self.cfg.crossfade_samples.min(trace_abs_before)
            };
            eprintln!(
                "PHONE i={} sym={} rec={} pcm_start={} raw_n={} added={} overlap={} pause_ms={} word_end={} contig={} processed={} start={} end={} rec_b0={} base_b0={} prosody_st={:.2} contour_st={:.2} semis={:.2}",
                i,
                rec.sym as char,
                rec_idx,
                rec.pcm_start,
                rec.n_samples,
                added,
                overlap,
                pause_ms_trace,
                word_end_trace,
                contiguous,
                is_processed,
                trace_abs_before.saturating_sub(overlap),
                trace_abs_after,
                rec.b0,
                self.voice.base_b0,
                prosody_st,
                contour_st,
                semis
            );
        }
        // Pause after this phone.
        let pause_ms = self.utt.pause_after.get(i).copied().unwrap_or(0);
        if pause_ms > 0 {
            self.base_samples += (pause_ms as u64 * sr as u64) / 1000;
        }
        self.base_samples += rec.n_samples as u64;
        if !src.is_empty() {
            let ms = src.len() as f32 * 1000.0 / sr as f32;
            if ms < self.min_phone_ms {
                self.min_phone_ms = ms;
            }
        }
        if pause_ms > 0 {
            let mut scaled = if self.cfg.scale_pauses {
                (pause_ms as f32 / rate_req).round() as usize
            } else {
                pause_ms as usize
            };
            if self.cfg.scale_pauses && rate_req > 1.0 {
                // Keep a short boundary cue even at extreme rates.
                scaled = scaled.max(12);
            }
            let samples = scaled * sr as usize / 1000;
            if samples > 0 {
                fade_out_tail(&mut self.pending, 64);
                self.pending.resize(self.pending.len() + samples, 0.0);
                self.fade_in_next = true;
                self.prev_contiguous_eligible = false;
            } else {
                self.prev_contiguous_eligible = true;
            }
        } else {
            self.prev_contiguous_eligible = true;
        }
        self.prev_processed = pause_ms == 0 && is_processed;
        // If the next phone is not the chain successor, its crossfade will
        // overwrite the tail; keeping a holdback buffer makes that safe.
        self.src_buf = src;
        self.next_phone += 1;
        Ok(())
    }

    /// Pull up to `max_samples` output samples.  Returns an empty vector when
    /// the session is done, cancelled or failed.  Bounded pending buffers and
    /// cancellation checks between phones keep the path streaming-friendly.
    /// Total duration in samples of the selected source units plus original
    /// pauses (the rate=1 reference used to record effective compression).
    pub fn base_sample_total(&self) -> u64 {
        self.base_samples
    }

    pub fn floor_clamped_phones(&self) -> usize {
        self.floors_applied
    }

    pub fn min_rendered_phone_ms(&self) -> f32 {
        if self.min_phone_ms.is_finite() {
            self.min_phone_ms
        } else {
            0.0
        }
    }

    fn raw_next_chunk_into(
        &mut self,
        out: &mut Vec<f32>,
        max_samples: usize,
    ) -> Result<usize, String> {
        let before = out.len();
        if self.state == SynthState::Cancelled {
            return Ok(0);
        }
        if self.state == SynthState::Done {
            if !self.pending.is_empty() {
                let take = max_samples.max(1).min(self.pending.len());
                out.extend_from_slice(&self.pending[..take]);
                self.pending.drain(..take);
                self.emitted_total += take;
                return Ok(out.len() - before);
            }
            return Ok(0);
        }
        if self.state != SynthState::Rendering {
            return Err(format!("session not ready: {:?}", self.state));
        }
        if self.cancel.load(Ordering::Relaxed) {
            self.state = SynthState::Cancelled;
            self.pending.clear();
            return Ok(0);
        }
        if self.render_started.is_none() {
            self.render_started = Some(Instant::now());
        }
        let max_samples = max_samples.max(1);
        loop {
            if self.cancel.load(Ordering::Relaxed) {
                self.state = SynthState::Cancelled;
                self.pending.clear();
                return Ok(0);
            }
            if self.pending.len() > self.holdback {
                let avail = self.pending.len() - self.holdback;
                let take = max_samples.min(avail);
                out.extend_from_slice(&self.pending[..take]);
                self.pending.drain(..take);
                self.emitted_total += take;
                return Ok(out.len() - before);
            }
            if self.next_phone < self.selected.len() {
                self.process_next_phone()?;
                continue;
            }
            if self.has_more_phrases() {
                self.extend_next_phrase()?;
                continue;
            }
            self.state = SynthState::Done;
            self.render_done = Some(Instant::now());
            if self.pending.is_empty() {
                return Ok(0);
            }
            let take = max_samples.min(self.pending.len());
            out.extend_from_slice(&self.pending[..take]);
            self.pending.drain(..take);
            self.emitted_total += take;
            return Ok(out.len() - before);
        }
    }

    /// Streaming synthesis variant that appends up to `max_samples` styled
    /// samples to a caller-owned buffer and uses only bounded internal scratch
    /// memory (no per-chunk output allocation).  Returns the number of samples
    /// appended; 0 means finished or cancelled.
    pub fn next_chunk_into(
        &mut self,
        out: &mut Vec<f32>,
        max_samples: usize,
    ) -> Result<usize, String> {
        let before = out.len();
        let style_active = self.style.is_active();
        let polish_active = self.polish.is_active();
        if !style_active && !polish_active {
            return self.raw_next_chunk_into(out, max_samples);
        }
        if self.state == SynthState::Cancelled || self.cancel.load(Ordering::Relaxed) {
            self.state = SynthState::Cancelled;
            self.pending.clear();
            return Ok(0);
        }
        let mut guard = 0usize;
        loop {
            guard += 1;
            if guard > 1_000_000 {
                return Err("post-processed next_chunk no-progress guard".into());
            }
            if self.style_done {
                return Ok(out.len() - before);
            }
            let mut raw = std::mem::take(&mut self.scratch);
            raw.clear();
            let n = self.raw_next_chunk_into(&mut raw, max_samples)?;
            if n > 0 {
                if style_active {
                    let mut staged = std::mem::take(&mut self.stage);
                    staged.clear();
                    self.style.process(&raw, &mut staged);
                    if polish_active {
                        self.polish.process(&staged, out);
                    } else {
                        out.extend_from_slice(&staged);
                    }
                    self.stage = staged;
                } else {
                    self.polish.process(&raw, out);
                }
            }
            self.scratch = raw;
            if out.len() > before {
                return Ok(out.len() - before);
            }
            if self.state == SynthState::Cancelled {
                return Ok(out.len() - before);
            }
            let raw_finished = self.state == SynthState::Done
                && self.pending.is_empty()
                && self.next_phone >= self.selected.len()
                && !self.has_more_phrases();
            if raw_finished {
                if style_active {
                    let mut staged = std::mem::take(&mut self.stage);
                    staged.clear();
                    self.style.finish(&mut staged);
                    if polish_active {
                        self.polish.process(&staged, out);
                    } else {
                        out.extend_from_slice(&staged);
                    }
                    self.stage = staged;
                }
                self.style_done = true;
                return Ok(out.len() - before);
            }
        }
    }

    /// Pull up to `max_samples` styled output samples.  When no timbre style
    /// is active this is a direct alias of the raw streaming path.
    pub fn next_chunk(&mut self, max_samples: usize) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        self.next_chunk_into(&mut out, max_samples)?;
        Ok(out)
    }

    pub fn drain_all(&mut self) -> Result<Vec<f32>, String> {
        // Size the output once from the selected source units plus pauses so
        // the offline path does not repeatedly grow and copy its buffer.
        let sr = self.voice.sample_rate as usize;
        let mut est = 0usize;
        for (i, &ri) in self.selected.iter().enumerate() {
            if let Some(r) = self.voice.records.get(ri) {
                est += r.n_samples as usize;
            }
            if let Some(&p) = self.utt.pause_after.get(i) {
                est += (p as usize * sr) / 1000;
            }
        }
        let mut out = Vec::with_capacity(est + 4096);
        loop {
            let n = self.next_chunk_into(&mut out, 8192)?;
            if n == 0 {
                if self.state == SynthState::Done || self.state == SynthState::Cancelled {
                    break;
                }
                if self.next_phone >= self.selected.len() && self.pending.is_empty() {
                    self.state = SynthState::Done;
                    break;
                }
            }
        }
        if self.render_done.is_none() {
            self.render_done = Some(Instant::now());
        }
        Ok(out)
    }
}
