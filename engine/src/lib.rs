//! lumen: independent Russian speech synthesis engine.
//!
//! Text frontend, unit selection, TD-PSOLA/WSOLA synthesis, streaming API,
//! optional timbre controls and a stable C ABI.
//!
//! Modules:
//!  - `frontend`: Russian G2P, stress, reductions and voice symbol mapping.
//!  - `voice`: open index/PCM corpus reader.
//!  - `select`: Viterbi beam unit selection with chain-continuation scoring.
//!  - `psola`: TD-PSOLA pitch/time scaling and WSOLA time scaling.
//!  - `simd`: runtime-dispatched SIMD kernels.
//!  - `pipeline`: finite-state cancel-friendly streaming session + hooks.
//!  - `audio`: WAV output and normalization.

pub mod audio;
pub mod capi;
pub mod dict;
pub mod ffi;
pub mod frontend;
pub mod neural;
pub mod pack;
pub mod pipeline;
pub mod polish;
pub mod psola;
pub mod resample;
pub mod select;
pub mod simd;
pub mod style;
pub mod voice;

use pipeline::{SynthConfig, SynthState, SynthesisSession};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;
use voice::{Voice, VoiceKind};

/// Hook targets passed to a neural vocoder backend.
#[derive(Clone, Debug)]
pub struct VocoderPhone {
    pub sym: char,
    pub stress: bool,
    pub nominal_duration_ms: f32,
}

/// Neural vocoder hook point: an external backend can replace the TD-PSOLA
/// waveform renderer while keeping frontend/selection/prosody.
pub trait NeuralVocoder {
    fn name(&self) -> &'static str;
    fn synthesize(&mut self, phones: &[VocoderPhone], sample_rate: u32) -> Vec<f32>;
}

#[derive(Clone, Debug)]
pub struct SynthOutput {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub voice_kind: VoiceKind,
    pub selected: Vec<usize>,
    pub phones: String,
    pub analyze_ms: f64,
    pub select_ms: f64,
    pub render_ms: f64,
    pub total_ms: f64,
    pub simd_backend: &'static str,
    pub vocoder: &'static str,
    pub selected_speech_s: f64,
    pub contiguous_links: usize,
    pub selected_edges: usize,
    pub rate_requested: f32,
    pub rate_effective: f32,
    pub floor_clamped_phones: usize,
    pub min_phone_ms: f32,
}

pub fn synth_config_summary(cfg: &SynthConfig) -> String {
    format!(
        "rate={:.3} pitch_st={:+.2} tone={:.2} formant={:.3} bright={:+.1}dB warm={:+.1}dB res={:+.1}dB breath={:.2} polish={:.2} xf={} beam={} topk={} threads={} out_rate={} early={} norm={}",
        cfg.rate,
        cfg.pitch_semitones,
        cfg.tone,
        cfg.style.formant_shift,
        cfg.style.brightness_db,
        cfg.style.warmth_db,
        cfg.style.resonance_db,
        cfg.style.breathiness,
        cfg.polish.amount,
        cfg.crossfade_samples,
        cfg.beam_width,
        cfg.top_k,
        cfg.threads,
        cfg.output_rate,
        cfg.early_stream,
        cfg.normalize
    )
}

pub fn synthesize_text(
    voice: &Voice,
    text: &str,
    cfg: &SynthConfig,
) -> Result<SynthOutput, String> {
    synthesize_with_vocoder(voice, text, cfg, None)
}

pub fn synthesize_with_vocoder(
    voice: &Voice,
    text: &str,
    cfg: &SynthConfig,
    vocoder: Option<&mut dyn NeuralVocoder>,
) -> Result<SynthOutput, String> {
    let t0 = Instant::now();
    let utt = frontend::text_to_utterance_with_dict(text, voice.kind, &voice.dictionary);
    let analyze_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let phones: String = utt.syms.iter().map(|&b| b as char).collect();
    if utt.syms.is_empty() {
        return Ok(SynthOutput {
            samples: Vec::new(),
            sample_rate: voice.sample_rate,
            voice_kind: voice.kind,
            selected: Vec::new(),
            phones,
            analyze_ms,
            select_ms: 0.0,
            render_ms: 0.0,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            simd_backend: simd::backend_name(),
            vocoder: "psola",
            selected_speech_s: 0.0,
            contiguous_links: 0,
            selected_edges: 0,
            rate_requested: cfg.rate.clamp(pipeline::MIN_RATE, pipeline::MAX_RATE),
            rate_effective: 1.0,
            floor_clamped_phones: 0,
            min_phone_ms: 0.0,
        });
    }
    if let Some(v) = vocoder {
        let targets: Vec<VocoderPhone> = utt
            .syms
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let st = voice.stats[s as usize];
                VocoderPhone {
                    sym: s as char,
                    stress: utt.stress[i],
                    nominal_duration_ms: st.mean_dur_ticks / 10.0,
                }
            })
            .collect();
        let mut samples = v.synthesize(&targets, voice.sample_rate);
        if !samples.is_empty() {
            if cfg.normalize {
                audio::normalize_peak(&mut samples, cfg.target_peak);
            }
            return Ok(SynthOutput {
                samples,
                sample_rate: voice.sample_rate,
                voice_kind: voice.kind,
                selected: Vec::new(),
                phones,
                analyze_ms,
                select_ms: 0.0,
                render_ms: 0.0,
                total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                simd_backend: simd::backend_name(),
                vocoder: v.name(),
                selected_speech_s: 0.0,
                contiguous_links: 0,
                selected_edges: 0,
                rate_requested: cfg.rate.clamp(pipeline::MIN_RATE, pipeline::MAX_RATE),
                rate_effective: 1.0,
                floor_clamped_phones: 0,
                min_phone_ms: 0.0,
            });
        }
    }
    let t_sel = Instant::now();
    let mut session = SynthesisSession::new_with_utterance(
        voice,
        utt,
        cfg.clone(),
        Arc::new(AtomicBool::new(false)),
    )?;
    let select_ms = t_sel.elapsed().as_secs_f64() * 1000.0;
    let t_rend = Instant::now();
    // Disable holdback for offline collection.
    let mut samples = Vec::new();
    {
        // drain_all resets holdback internally.
        let mut chunk = session.drain_all()?;
        samples.append(&mut chunk);
    }
    let render_ms = t_rend.elapsed().as_secs_f64() * 1000.0;
    let selected = session.selected.clone();
    let effective_rate_requested = session.configured_rate();
    let mut selected_speech_samples: u64 = 0;
    let mut contiguous_links = 0usize;
    for (i, &ri) in selected.iter().enumerate() {
        if let Some(r) = voice.records.get(ri) {
            selected_speech_samples += r.n_samples as u64;
        }
        if i > 0 && voice.records[selected[i - 1]].next_group == ri as u32 {
            contiguous_links += 1;
        }
    }
    let selected_speech_s = selected_speech_samples as f64 / voice.sample_rate as f64;
    let selected_edges = selected.len().saturating_sub(1);
    if cfg.normalize {
        audio::normalize_peak(&mut samples, cfg.target_peak);
    }
    if let Some(path) = &cfg.enhancer_path {
        if cfg.enhancer_strength.abs() > 1e-6 {
            let w = neural::EnhancerWeights::load(std::path::Path::new(path))?;
            neural::apply_envelope_enhancer(
                &mut samples,
                voice.sample_rate,
                &w,
                cfg.enhancer_strength,
            )?;
            if cfg.normalize {
                audio::normalize_peak(&mut samples, cfg.target_peak);
            }
        }
    }
    if cfg.dsp_smooth.abs() > 1e-6 {
        neural::apply_dsp_smoother(&mut samples, voice.sample_rate, cfg.dsp_smooth)?;
        if cfg.normalize {
            audio::normalize_peak(&mut samples, cfg.target_peak);
        }
    }
    let out_rate = if cfg.output_rate != 0 && cfg.output_rate != voice.sample_rate {
        samples =
            resample::SincResampler::new(voice.sample_rate, cfg.output_rate).process(&samples);
        if cfg.normalize {
            audio::normalize_peak(&mut samples, cfg.target_peak);
        }
        cfg.output_rate
    } else {
        voice.sample_rate
    };
    let _ = SynthState::Done;
    let rate_effective = {
        let out_s = samples.len() as f64 / out_rate as f64;
        let base_s = session.base_sample_total() as f64 / voice.sample_rate as f64;
        (base_s / out_s.max(1e-9)) as f32
    };
    Ok(SynthOutput {
        samples,
        sample_rate: out_rate,
        voice_kind: voice.kind,
        selected,
        phones,
        analyze_ms,
        select_ms,
        render_ms,
        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        simd_backend: simd::backend_name(),
        vocoder: "psola",
        selected_speech_s,
        contiguous_links,
        selected_edges,
        rate_requested: effective_rate_requested.clamp(pipeline::MIN_RATE, pipeline::MAX_RATE),
        rate_effective,
        floor_clamped_phones: session.floor_clamped_phones(),
        min_phone_ms: session.min_rendered_phone_ms(),
    })
}

/// Offline bench helper: synthesize and return the realtime factor.
pub fn benchmark(
    voice: &Voice,
    text: &str,
    cfg: &SynthConfig,
    reps: usize,
) -> Result<(Vec<SynthOutput>, f64), String> {
    let mut results_out = Vec::with_capacity(reps);
    let t = Instant::now();
    for _ in 0..reps.max(1) {
        results_out.push(synthesize_text(voice, text, cfg)?);
    }
    let total_s = t.elapsed().as_secs_f64();
    let dur: f64 = results_out
        .iter()
        .map(|r| r.samples.len() as f64 / r.sample_rate as f64)
        .sum();
    let rtf = dur / total_s.max(1e-9);
    Ok((results_out, rtf))
}

/// Streaming latency probe: returns (first non-empty chunk ms, total ms,
/// rendered seconds, selected phones) for one fresh session.
pub fn stream_once(
    voice: &Voice,
    text: &str,
    cfg: &SynthConfig,
    chunk_samples: usize,
) -> Result<(f64, f64, f64, usize), String> {
    let t0 = Instant::now();
    let mut session =
        SynthesisSession::new(voice, text, cfg.clone(), Arc::new(AtomicBool::new(false)))?;
    let mut first_ms: Option<f64> = None;
    let mut out = Vec::new();
    let mut tmp = Vec::new();
    loop {
        tmp.clear();
        let n = session.next_chunk_into(&mut tmp, chunk_samples.max(1))?;
        if n == 0 {
            if session.state == SynthState::Done || session.state == SynthState::Cancelled {
                break;
            }
            continue;
        }
        if first_ms.is_none() {
            first_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        out.extend_from_slice(&tmp);
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let dur = out.len() as f64 / voice.sample_rate as f64;
    Ok((
        first_ms.unwrap_or(total_ms),
        total_ms,
        dur,
        session.selected.len(),
    ))
}
