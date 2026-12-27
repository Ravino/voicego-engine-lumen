//! Voice-modification / timbre controls: formant shifting, EQ shelves and
//! resonance peak, breathiness, and presets.
//!
//! Processing is deliberately streaming-friendly: the EQ and breath stages are
//! sample-by-sample stateful filters and formant shifting is a streaming
//! STFT overlap-add stage with bounded internal buffers.  When no style is
//! requested the pipeline bypasses this module entirely.

use crate::voice::VoiceKind;
use std::f32::consts::PI;
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq)]
pub struct StyleConfig {
    /// Formant envelope frequency warp factor (1.0 = neutral; >1 raises
    /// formants, <1 lowers them).  Clamped to 0.75..1.35.
    pub formant_shift: f32,
    /// High-shelf gain in dB (brightness).
    pub brightness_db: f32,
    /// Low-shelf gain in dB (warmth).
    pub warmth_db: f32,
    /// Peaking EQ gain around 2.8 kHz in dB (resonance / presence).
    pub resonance_db: f32,
    /// Aspiration noise amount, 0..1.
    pub breathiness: f32,
    /// Speaking-rate multiplier applied on top of the requested rate
    /// (1.0 = none; presets stay within 0.94..1.03, clamped 0.85..1.25).
    pub rate_scale: f32,
    /// Pitch offset in semitones applied on top of the requested pitch
    /// (0.0 = none; presets stay within -0.8..+0.2, clamped -4..+4).
    pub pitch_semitones: f32,
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            formant_shift: 1.0,
            brightness_db: 0.0,
            warmth_db: 0.0,
            resonance_db: 0.0,
            breathiness: 0.0,
            rate_scale: 1.0,
            pitch_semitones: 0.0,
        }
    }
}

impl StyleConfig {
    pub fn clamped(&self) -> Self {
        Self {
            formant_shift: self.formant_shift.clamp(0.75, 1.35),
            brightness_db: self.brightness_db.clamp(-12.0, 12.0),
            warmth_db: self.warmth_db.clamp(-12.0, 12.0),
            resonance_db: self.resonance_db.clamp(-12.0, 12.0),
            breathiness: self.breathiness.clamp(0.0, 1.0),
            rate_scale: self.rate_scale.clamp(0.85, 1.25),
            pitch_semitones: self.pitch_semitones.clamp(-4.0, 4.0),
        }
    }
    pub fn active(&self) -> bool {
        (self.formant_shift - 1.0).abs() > 0.003
            || self.brightness_db.abs() > 0.05
            || self.warmth_db.abs() > 0.05
            || self.resonance_db.abs() > 0.05
            || self.breathiness > 0.005
    }

    /// Apply a named preset.  Later explicit CLI flags override the preset.
    ///
    /// Safe preset ranges are intentionally conservative to avoid warbling,
    /// metallic artifacts or intelligibility loss: formant 0.94..1.05,
    /// EQ shelves +/-3 dB, resonance -0.8..+2.2 dB, breathiness 0.005..0.20,
    /// rate 0.94..1.03 and pitch -0.8..+0.2 semitones.  The pipeline applies
    /// an additional voice calibration curve (see `calibrate_for_voice`).
    pub fn apply_preset(&mut self, name: &str) -> Result<(), String> {
        let n = name.trim().to_ascii_lowercase();
        let c = match n.as_str() {
            "neutral" | "none" | "default" => StyleConfig::default(),
            "warm" => StyleConfig {
                formant_shift: 0.975,
                brightness_db: -1.3,
                warmth_db: 2.6,
                resonance_db: 0.5,
                breathiness: 0.03,
                rate_scale: 0.98,
                pitch_semitones: -0.2,
            },
            "bright" => StyleConfig {
                formant_shift: 1.025,
                brightness_db: 2.2,
                warmth_db: 0.0,
                resonance_db: 0.7,
                breathiness: 0.01,
                rate_scale: 1.02,
                pitch_semitones: 0.1,
            },
            "soft" => StyleConfig {
                formant_shift: 1.005,
                brightness_db: -1.8,
                warmth_db: 1.2,
                resonance_db: -0.8,
                breathiness: 0.05,
                rate_scale: 0.97,
                pitch_semitones: -0.1,
            },
            "young" | "youthful" => StyleConfig {
                formant_shift: 1.045,
                brightness_db: 1.4,
                warmth_db: 0.2,
                resonance_db: 0.8,
                breathiness: 0.02,
                rate_scale: 1.025,
                pitch_semitones: 0.2,
            },
            "deep" => StyleConfig {
                formant_shift: 0.945,
                brightness_db: -1.6,
                warmth_db: 2.8,
                resonance_db: 0.2,
                breathiness: 0.025,
                rate_scale: 0.96,
                pitch_semitones: -0.6,
            },
            "radio" => StyleConfig {
                formant_shift: 0.99,
                brightness_db: 0.9,
                warmth_db: 1.6,
                resonance_db: 2.2,
                breathiness: 0.005,
                rate_scale: 1.03,
                pitch_semitones: 0.05,
            },
            "resonant" => StyleConfig {
                formant_shift: 1.015,
                brightness_db: 0.3,
                warmth_db: 0.6,
                resonance_db: 2.0,
                breathiness: 0.015,
                rate_scale: 0.99,
                pitch_semitones: 0.0,
            },
            "whisper" => StyleConfig {
                formant_shift: 1.015,
                brightness_db: -0.6,
                warmth_db: 0.2,
                resonance_db: 0.2,
                breathiness: 0.20,
                rate_scale: 0.95,
                pitch_semitones: 0.05,
            },
            // Refined attractive/intimate presets.
            "velvet" | "smooth" => StyleConfig {
                formant_shift: 0.975,
                brightness_db: -2.0,
                warmth_db: 2.8,
                resonance_db: 0.6,
                breathiness: 0.008,
                rate_scale: 0.97,
                pitch_semitones: -0.3,
            },
            "warmbreath" | "warm-breath" | "warm_breath" | "warm+breath" => StyleConfig {
                formant_shift: 0.97,
                brightness_db: -1.6,
                warmth_db: 2.8,
                resonance_db: 0.4,
                breathiness: 0.025,
                rate_scale: 0.96,
                pitch_semitones: -0.35,
            },
            "softlow" | "soft-low" | "soft_low" | "soft+low" => StyleConfig {
                formant_shift: 0.95,
                brightness_db: -2.2,
                warmth_db: 2.2,
                resonance_db: -0.4,
                breathiness: 0.008,
                rate_scale: 0.94,
                pitch_semitones: -0.8,
            },
            other => {
                return Err(format!(
                    "unknown preset '{other}' (available: neutral, warm, bright, soft, young, deep, radio, resonant, whisper, velvet, warmbreath, softlow)"
                ))
            }
        };
        *self = c.clamped();
        Ok(())
    }

    /// Per-voice calibration of a timbre/persona configuration.  Deltas from
    /// neutral are scaled differently for the male voice (Yar) and the two
    /// female voices (Kira/Mila), keeping every preset inside safe ranges
    /// and preventing warbling/over-brightness from excessive formant or
    /// pitch movement.  Neutral stays exactly neutral.
    pub fn calibrate_for_voice(&mut self, kind: VoiceKind) {
        if !self.active()
            && (self.rate_scale - 1.0).abs() < 1e-4
            && self.pitch_semitones.abs() < 1e-4
        {
            return;
        }
        let (fscale, bscale, wscale, wadd, rscale, brscale, pscale, prscale) = match kind {
            VoiceKind::Yar => (0.75, 0.88, 0.95, 0.15, 0.85, 0.85, 0.70, 0.70),
            VoiceKind::Kira => (0.95, 0.95, 1.00, 0.00, 0.95, 1.00, 0.90, 0.90),
            VoiceKind::Mila => (0.90, 0.90, 1.04, 0.08, 0.90, 1.00, 0.85, 0.90),
        };
        self.formant_shift = 1.0 + (self.formant_shift - 1.0) * fscale;
        self.brightness_db *= bscale;
        if self.warmth_db > 0.0 {
            self.warmth_db = self.warmth_db * wscale + wadd;
        } else {
            self.warmth_db *= wscale;
        }
        self.resonance_db *= rscale;
        self.breathiness *= brscale;
        self.pitch_semitones *= pscale;
        self.rate_scale = 1.0 + (self.rate_scale - 1.0) * prscale;
        *self = self.clamped();
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Cx {
    re: f32,
    im: f32,
}

struct FftPlan {
    n: usize,
    bitrev: Vec<u16>,
    fwd: Vec<Vec<Cx>>,
    inv: Vec<Vec<Cx>>,
}

fn build_fft_plan(n: usize) -> FftPlan {
    let mut bitrev = vec![0u16; n];
    let bits = n.trailing_zeros();
    for i in 0..n {
        let mut x = i;
        let mut r = 0usize;
        for _ in 0..bits {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        bitrev[i] = r as u16;
    }
    let mut fwd = Vec::new();
    let mut inv = Vec::new();
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let mut wf = Vec::with_capacity(half);
        let mut wi = Vec::with_capacity(half);
        let step = 2.0 * PI / len as f32;
        for k in 0..half {
            let a = step * k as f32;
            wf.push(Cx {
                re: a.cos(),
                im: -a.sin(),
            });
            wi.push(Cx {
                re: a.cos(),
                im: a.sin(),
            });
        }
        fwd.push(wf);
        inv.push(wi);
        len <<= 1;
    }
    FftPlan {
        n,
        bitrev,
        fwd,
        inv,
    }
}

fn fft_plan(n: usize) -> &'static FftPlan {
    static PLAN: OnceLock<FftPlan> = OnceLock::new();
    let p = PLAN.get_or_init(|| build_fft_plan(512));
    debug_assert_eq!(p.n, n);
    p
}

fn fft(buf: &mut [Cx], inverse: bool) {
    let n = buf.len();
    let plan = fft_plan(n);
    for i in 0..n {
        let r = plan.bitrev[i] as usize;
        if i < r && r < n {
            buf.swap(i, r);
        }
    }
    let stages = if inverse { &plan.inv } else { &plan.fwd };
    let mut len = 2usize;
    let mut stage = 0usize;
    while len <= n {
        let half = len / 2;
        let tw = &stages[stage];
        let mut i = 0;
        while i < n {
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half];
                let w = tw[k];
                let vw = Cx {
                    re: v.re * w.re - v.im * w.im,
                    im: v.re * w.im + v.im * w.re,
                };
                buf[i + k] = Cx {
                    re: u.re + vw.re,
                    im: u.im + vw.im,
                };
                buf[i + k + half] = Cx {
                    re: u.re - vw.re,
                    im: u.im - vw.im,
                };
            }
            i += len;
        }
        len <<= 1;
        stage += 1;
    }
    if inverse {
        let inv = 1.0 / n as f32;
        for b in buf.iter_mut() {
            b.re *= inv;
            b.im *= inv;
        }
    }
}

/// Streaming STFT formant envelope warper (Hann analysis/synthesis, 75%
/// overlap).  Latency is `n - hop` samples; `finish` flushes exactly to the
/// input length.
struct FormantShifter {
    n: usize,
    hop: usize,
    skip: usize,
    factor: f32,
    window: Vec<f32>,
    inbuf: Vec<f32>,
    ola: Vec<f32>,
    frames_emitted_padded: usize,
    input_len: usize,
    emitted_original: usize,
    finished: bool,
    spec: Vec<Cx>,
    cep: Vec<Cx>,
    env_log: Vec<f32>,
    frame_out: Vec<f32>,
    prev_gain: Vec<f32>,
}

impl FormantShifter {
    fn new(sample_rate: u32, factor: f32) -> Self {
        let n = 512usize;
        let hop = n / 4;
        let skip = n - hop;
        let mut window = Vec::with_capacity(n);
        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos();
            window.push(w);
        }
        let _ = sample_rate;
        Self {
            n,
            hop,
            skip,
            factor,
            window,
            inbuf: vec![0.0; skip],
            ola: vec![0.0; n],
            frames_emitted_padded: 0,
            input_len: 0,
            emitted_original: 0,
            finished: false,
            spec: vec![Cx::default(); n],
            cep: vec![Cx::default(); n],
            env_log: vec![0.0; n / 2 + 1],
            frame_out: vec![0.0; n],
            prev_gain: vec![1.0; n / 2 + 1],
        }
    }

    fn process_frame(&mut self) {
        let n = self.n;
        for i in 0..n {
            self.spec[i] = Cx {
                re: self.inbuf[i] * self.window[i],
                im: 0.0,
            };
        }
        fft(&mut self.spec, false);
        // Log magnitude spectrum, symmetric for a real cepstrum.
        self.cep[0] = Cx {
            re: (self.spec[0].re.hypot(self.spec[0].im) + 1e-9).ln(),
            im: 0.0,
        };
        for k in 1..n / 2 {
            let m = self.spec[k].re.hypot(self.spec[k].im) + 1e-9;
            let l = m.ln();
            self.cep[k] = Cx { re: l, im: 0.0 };
            self.cep[n - k] = Cx { re: l, im: 0.0 };
        }
        self.cep[n / 2] = Cx {
            re: (self.spec[n / 2].re.hypot(self.spec[n / 2].im) + 1e-9).ln(),
            im: 0.0,
        };
        fft(&mut self.cep, true);
        // Lifter: keep low quefrencies (the smooth spectral envelope).
        let cutoff = 40usize.min(n / 4);
        for k in cutoff + 1..n - cutoff {
            self.cep[k] = Cx { re: 0.0, im: 0.0 };
        }
        for k in 1..cutoff.min(n / 2) + 1 {
            // Symmetric real cepstrum needs mirrored lifter coefficients.
            if k < n - k {
                self.cep[n - k] = self.cep[k];
            }
        }
        fft(&mut self.cep, false);
        // log envelope at bins 0..=n/2
        for k in 0..=n / 2 {
            self.env_log[k] = self.cep[k].re;
        }
        let factor = self.factor;
        let inv = 1.0 / factor;
        let max_bin = (n / 2) as f32;
        // Apply warped envelope ratio to spectrum.
        for k in 0..=n / 2 {
            let src = ((k as f32) * inv).clamp(0.0, max_bin);
            let lo = src.floor() as usize;
            let hi = (lo + 1).min(n / 2);
            let frac = src - lo as f32;
            let le_new = self.env_log[lo] * (1.0 - frac) + self.env_log[hi] * frac;
            let g_new = (le_new - self.env_log[k]).clamp(-4.0, 4.0).exp();
            // Temporal smoothing of the per-bin gain (about one hop, 5.8 ms)
            // removes frame-rate amplitude flutter / vocoder buzz while still
            // tracking formant transitions.
            let gain = 0.5 * self.prev_gain[k] + 0.5 * g_new;
            self.prev_gain[k] = gain;
            if k == 0 {
                self.spec[0].re *= gain;
                self.spec[0].im = 0.0;
            } else if k == n / 2 {
                self.spec[k].re *= gain;
                self.spec[k].im = 0.0;
            } else {
                let r = self.spec[k].re * gain;
                let im = self.spec[k].im * gain;
                self.spec[k] = Cx { re: r, im };
                self.spec[n - k] = Cx { re: r, im: -im };
            }
        }
        fft(&mut self.spec, true);
        for i in 0..n {
            self.frame_out[i] = self.spec[i].re * self.window[i];
        }
    }

    fn pump(&mut self, out: &mut Vec<f32>, limit_to_input: bool) {
        let n = self.n;
        let hop = self.hop;
        let target = self.skip + self.input_len;
        while self.inbuf.len() >= n {
            if limit_to_input && self.frames_emitted_padded >= target {
                break;
            }
            self.process_frame();
            for i in 0..n {
                self.ola[i] += self.frame_out[i];
            }
            for i in 0..hop {
                let sample = self.ola[i] / 1.5;
                let padded_idx = self.frames_emitted_padded + i;
                if padded_idx >= self.skip
                    && (!limit_to_input || self.emitted_original < self.input_len)
                {
                    out.push(sample);
                    self.emitted_original += 1;
                }
            }
            self.frames_emitted_padded += hop;
            self.inbuf.drain(..hop);
            self.ola.drain(..hop);
            for _ in 0..hop {
                self.ola.push(0.0);
            }
        }
    }

    fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.finished {
            return;
        }
        self.input_len += input.len();
        self.inbuf.extend_from_slice(input);
        self.pump(out, false);
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let n = self.n;
        let target = self.skip + self.input_len;
        while self.frames_emitted_padded < target {
            while self.inbuf.len() < n {
                self.inbuf.push(0.0);
            }
            self.pump(out, true);
            // Safety against zero-progress (should be unreachable).
            if self.frames_emitted_padded >= target {
                break;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }
}

impl Biquad {
    pub(crate) fn set_low_shelf(&mut self, sr: f32, fc: f32, gain_db: f32) {
        if gain_db.abs() < 0.01 {
            *self = Biquad::default();
            return;
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos = w0.cos();
        let sin = w0.sin();
        let alpha = sin / 2.0 * 2.0f32.sqrt();
        let beta = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos + beta;
        self.b0 = a * ((a + 1.0) - (a - 1.0) * cos + beta) / a0;
        self.b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos) / a0;
        self.b2 = a * ((a + 1.0) - (a - 1.0) * cos - beta) / a0;
        self.a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos - beta) / a0;
    }
    pub(crate) fn set_high_shelf(&mut self, sr: f32, fc: f32, gain_db: f32) {
        if gain_db.abs() < 0.01 {
            *self = Biquad::default();
            return;
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos = w0.cos();
        let sin = w0.sin();
        let alpha = sin / 2.0 * 2.0f32.sqrt();
        let beta = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos + beta;
        self.b0 = a * ((a + 1.0) + (a - 1.0) * cos + beta) / a0;
        self.b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos) / a0;
        self.b2 = a * ((a + 1.0) + (a - 1.0) * cos - beta) / a0;
        self.a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos - beta) / a0;
    }
    pub(crate) fn set_peaking(&mut self, sr: f32, fc: f32, q: f32, gain_db: f32) {
        if gain_db.abs() < 0.01 {
            *self = Biquad::default();
            return;
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos = w0.cos();
        let sin = w0.sin();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }
    pub(crate) fn set_highpass(&mut self, sr: f32, fc: f32, q: f32) {
        let w0 = 2.0 * PI * (fc / sr).min(0.45);
        let cos = w0.cos();
        let sin = w0.sin();
        let alpha = sin / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        self.b0 = (1.0 + cos) * 0.5 / a0;
        self.b1 = -(1.0 + cos) / a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cos / a0;
        self.a2 = (1.0 - alpha) / a0;
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
    #[inline]
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

struct Breath {
    rng: u32,
    hp_lp: f32,
    lp1: f32,
    lp2: f32,
    env: f32,
    amount: f32,
}
impl Breath {
    fn new(amount: f32) -> Self {
        Self {
            rng: 0x9e3779b9,
            hp_lp: 0.0,
            lp1: 0.0,
            lp2: 0.0,
            env: 0.0,
            amount,
        }
    }
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        // xorshift32 white noise -> soft 300-2500 Hz aspiration band.
        let mut r = self.rng;
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        self.rng = r;
        let white = (r as f32 / u32::MAX as f32) * 2.0 - 1.0;
        // Soft aspiration noise band-limited to ~300-2500 Hz (two cascaded
        // one-pole low-passes + one-pole high-pass).  Full-band or >4 kHz
        // white noise reads as hiss/rustle ("shaking a bag"); this low,
        // rounded band with a slow speech-shaped envelope (~40 ms attack /
        // 230 ms release) blends into voiced speech instead of crackling.
        let hp_lp_coeff = 0.082;
        let lp_coeff = 0.509;
        self.hp_lp += hp_lp_coeff * (white - self.hp_lp);
        let hp = white - self.hp_lp;
        self.lp1 += lp_coeff * (hp - self.lp1);
        self.lp2 += lp_coeff * (self.lp1 - self.lp2);
        let band = self.lp2;
        let env_target = x.abs();
        let coeff = if env_target > self.env {
            0.0012
        } else {
            0.0002
        };
        self.env += coeff * (env_target - self.env);
        x + band * self.amount * self.env * 0.9
    }
}

pub struct StyleProcessor {
    cfg: StyleConfig,
    formant: Option<FormantShifter>,
    low: Biquad,
    mid: Biquad,
    high: Biquad,
    breath: Option<Breath>,
    tmp_out: Vec<f32>,
    finished: bool,
}

impl StyleProcessor {
    pub fn new(cfg: &StyleConfig, sample_rate: u32) -> Self {
        let cfg = cfg.clamped();
        let formant = if (cfg.formant_shift - 1.0).abs() > 0.003 {
            Some(FormantShifter::new(sample_rate, cfg.formant_shift))
        } else {
            None
        };
        let sr = sample_rate as f32;
        let mut low = Biquad::default();
        low.set_low_shelf(sr, 250.0, cfg.warmth_db);
        let mut mid = Biquad::default();
        mid.set_peaking(sr, 2800.0, 1.2, cfg.resonance_db);
        let mut high = Biquad::default();
        high.set_high_shelf(sr, 4500.0, cfg.brightness_db);
        let breath = if cfg.breathiness > 0.005 {
            Some(Breath::new(cfg.breathiness))
        } else {
            None
        };
        Self {
            cfg,
            formant,
            low,
            mid,
            high,
            breath,
            tmp_out: Vec::new(),
            finished: false,
        }
    }

    pub fn is_active(&self) -> bool {
        self.cfg.active()
    }

    fn apply_filters(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.reserve(input.len());
        for &x in input {
            let mut y = x;
            if let Some(b) = self.breath.as_mut() {
                y = b.process(y);
            }
            y = self.low.process(y);
            y = self.mid.process(y);
            y = self.high.process(y);
            out.push(y);
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.finished || input.is_empty() {
            return;
        }
        if self.formant.is_some() {
            let mut tmp = std::mem::take(&mut self.tmp_out);
            tmp.clear();
            if let Some(f) = self.formant.as_mut() {
                f.process(input, &mut tmp);
            }
            self.apply_filters(&tmp, out);
            self.tmp_out = tmp;
        } else {
            self.apply_filters(input, out);
        }
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.formant.is_some() {
            let mut tmp = std::mem::take(&mut self.tmp_out);
            tmp.clear();
            if let Some(f) = self.formant.as_mut() {
                f.finish(&mut tmp);
            }
            self.apply_filters(&tmp, out);
            self.tmp_out = tmp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formant_preserves_length_and_is_finite() {
        let mut sig = Vec::new();
        for i in 0..8000 {
            let t = i as f32 / 22050.0;
            sig.push(
                0.3 * (2.0 * PI * 180.0 * t).sin()
                    + 0.2 * (2.0 * PI * 720.0 * t).sin()
                    + 0.1 * (2.0 * PI * 1900.0 * t).sin(),
            );
        }
        let mut cfg = StyleConfig::default();
        cfg.formant_shift = 1.12;
        cfg.breathiness = 0.1;
        cfg.brightness_db = 2.0;
        let mut sp = StyleProcessor::new(&cfg, 22050);
        let mut out = Vec::new();
        for chunk in sig.chunks(333) {
            sp.process(chunk, &mut out);
            // Test streaming chunk boundaries.
            let mut extra = Vec::new();
            sp.process(&[], &mut extra);
            out.extend(extra);
        }
        sp.finish(&mut out);
        assert_eq!(out.len(), sig.len());
        assert!(out.iter().all(|x| x.is_finite()));
        let diff: f32 = out.iter().zip(&sig).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1.0, "formant style should change the signal");
    }

    #[test]
    fn fft_roundtrip_and_known_tone() {
        let mut buf: Vec<Cx> = (0..512)
            .map(|i| Cx {
                re: (0.3 * (i as f32 * 0.17).sin()),
                im: (0.2 * (i as f32 * 0.11).cos()),
            })
            .collect();
        let orig = buf.clone();
        fft(&mut buf, false);
        fft(&mut buf, true);
        for (a, b) in buf.iter().zip(&orig) {
            assert!((a.re - b.re).abs() < 1e-4 && (a.im - b.im).abs() < 1e-4);
        }
        // Pure cosine at bin 32 should peak at |X[32]|.
        let mut tone: Vec<Cx> = (0..512)
            .map(|i| Cx {
                re: (2.0 * PI * 32.0 * i as f32 / 512.0).cos(),
                im: 0.0,
            })
            .collect();
        fft(&mut tone, false);
        assert!((tone[32].re.abs() - 256.0).abs() < 1.0);
        assert!(tone[10].re.hypot(tone[10].im) < 1e-2);
    }

    #[test]
    fn streaming_chunk_sizes_match_exactly() {
        let mut sig = Vec::new();
        for i in 0..12000 {
            let t = i as f32 / 22050.0;
            let env = 0.5 - 0.5 * (PI * i as f32 / 12000.0).cos();
            sig.push(
                env * (0.3 * (2.0 * PI * 160.0 * t).sin() + 0.15 * (2.0 * PI * 900.0 * t).sin()),
            );
        }
        let mut cfg = StyleConfig::default();
        cfg.apply_preset("warm").unwrap();
        let run = |chunk: usize| -> Vec<f32> {
            let mut sp = StyleProcessor::new(&cfg, 22050);
            let mut out = Vec::new();
            for c in sig.chunks(chunk) {
                sp.process(c, &mut out);
            }
            sp.finish(&mut out);
            sp.finish(&mut out); // idempotent
            out
        };
        let a = run(1);
        let b = run(17);
        let c = run(4096);
        assert_eq!(a.len(), sig.len());
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert!(a.iter().all(|x| x.is_finite()));
        // Neutral config is a true bypass (no formant/EQ/breath allocation).
        let neutral = StyleProcessor::new(&StyleConfig::default(), 22050);
        assert!(!neutral.is_active());
    }

    #[test]
    fn presets_parse_and_neutral_inactive() {
        let mut c = StyleConfig::default();
        assert!(!c.active());
        c.apply_preset("warm").unwrap();
        assert!(c.active());
        c.apply_preset("neutral").unwrap();
        assert!(!c.active());
        assert!(c.apply_preset("nope").is_err());
    }

    #[test]
    fn attractive_presets_parse_bounded_and_calibrated() {
        for name in [
            "velvet",
            "smooth",
            "warmbreath",
            "warm+breath",
            "softlow",
            "soft+low",
            "warm",
            "bright",
            "soft",
            "young",
            "deep",
            "radio",
            "resonant",
            "whisper",
        ] {
            let mut c = StyleConfig::default();
            c.apply_preset(name)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                (0.94..=1.05).contains(&c.formant_shift),
                "{name} formant {}",
                c.formant_shift
            );
            assert!(
                (-2.2..=2.2).contains(&c.brightness_db),
                "{name} bright {}",
                c.brightness_db
            );
            assert!(
                (0.0..=2.8).contains(&c.warmth_db),
                "{name} warm {}",
                c.warmth_db
            );
            assert!(
                (-0.8..=2.2).contains(&c.resonance_db),
                "{name} res {}",
                c.resonance_db
            );
            assert!(
                (0.0..=0.30).contains(&c.breathiness),
                "{name} breath {}",
                c.breathiness
            );
            assert!(
                (0.94..=1.03).contains(&c.rate_scale),
                "{name} rate {}",
                c.rate_scale
            );
            assert!(
                (-0.8..=0.2).contains(&c.pitch_semitones),
                "{name} pitch {}",
                c.pitch_semitones
            );
        }
        // Neutral stays exactly neutral after per-voice calibration.
        let mut n = StyleConfig::default();
        n.calibrate_for_voice(VoiceKind::Yar);
        assert_eq!(n, StyleConfig::default());
        // Calibration is voice-specific and stays bounded.
        let mut yar = StyleConfig::default();
        let mut kira = StyleConfig::default();
        let mut mila = StyleConfig::default();
        yar.apply_preset("velvet").unwrap();
        kira.apply_preset("velvet").unwrap();
        mila.apply_preset("velvet").unwrap();
        yar.calibrate_for_voice(VoiceKind::Yar);
        kira.calibrate_for_voice(VoiceKind::Kira);
        mila.calibrate_for_voice(VoiceKind::Mila);
        assert_ne!(yar, kira);
        assert_ne!(kira, mila);
        for c in [&yar, &kira, &mila] {
            assert!((0.90..=1.05).contains(&c.formant_shift));
            assert!(c.warmth_db > 2.0);
            assert!(c.breathiness >= 0.0 && c.breathiness < 0.05);
            assert!(c.pitch_semitones < 0.0);
        }
        assert!(kira.formant_shift < 0.98);
        let mut wb = StyleConfig::default();
        wb.apply_preset("warmbreath").unwrap();
        wb.calibrate_for_voice(VoiceKind::Mila);
        assert!(wb.breathiness > 0.015 && wb.breathiness < 0.06);
    }

    #[test]
    fn eq_shelf_changes_band_energy() {
        let sr = 22050.0;
        let n = 4096;
        let tone = |f: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (2.0 * PI * f * i as f32 / sr).sin() * 0.2)
                .collect()
        };
        let low_tone = tone(120.0);
        let high_tone = tone(8000.0);
        let mut cfg = StyleConfig::default();
        cfg.warmth_db = 6.0;
        let mut sp = StyleProcessor::new(&cfg, 22050);
        let mut low_out = Vec::new();
        sp.process(&low_tone, &mut low_out);
        sp.finish(&mut low_out);
        sp = StyleProcessor::new(&cfg, 22050);
        let mut high_out = Vec::new();
        sp.process(&high_tone, &mut high_out);
        sp.finish(&mut high_out);
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        assert!(rms(&low_out[1000..]) > rms(&low_tone[1000..]) * 1.15);
        assert!((rms(&high_out[1000..]) - rms(&high_tone[1000..])).abs() < 0.03);
    }
}
