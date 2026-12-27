//! Gentle final-stage polish: anti-harsh high-band control (static shelf
//! plus a dynamic de-esser), slow gated loudness evenness (AGC), and a soft
//! peak limiter.
//!
//! The processor is strictly sample-by-sample with bounded state, so it is
//! streaming-safe, allocation-free per sample, and chunk-size independent.
//! `amount == 0` (or an inactive amount) bypasses the stage completely.
//!
//! The controls are deliberately mild: the goal is to shave residual shimmer
//! and harshness and even out phrase loudness without altering intelligibility,
//! wording, durations or the broad timbre established by the style stage.

use crate::style::Biquad;
use crate::voice::VoiceKind;

#[derive(Clone, Copy, Debug)]
pub struct PolishConfig {
    /// Master polish amount, 0.0 = bypass, 1.0 = designed default. Values
    /// above 1.0 are clamped to 2.0 (stronger de-essing / AGC / soft limiting).
    pub amount: f32,
    /// Static anti-harsh high-shelf gain in dB at amount=1 (negative values
    /// attenuate the band above 5.2 kHz).  Safe documented range -3..0 dB.
    pub shelf_db: f32,
    /// Dynamic de-esser strength multiplier, 0..2 (1 = designed default).
    pub deess: f32,
    /// Loudness evenness (gated AGC) strength multiplier, 0..2.
    pub agc: f32,
    /// Soft peak limiter strength multiplier, 0..2.
    pub limiter: f32,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            amount: 1.0,
            shelf_db: -1.2,
            deess: 0.8,
            agc: 1.0,
            limiter: 1.0,
        }
    }
}

impl PolishConfig {
    pub fn clamped(&self) -> Self {
        Self {
            amount: self.amount.clamp(0.0, 2.0),
            shelf_db: self.shelf_db.clamp(-6.0, 3.0),
            deess: self.deess.clamp(0.0, 2.0),
            agc: self.agc.clamp(0.0, 2.0),
            limiter: self.limiter.clamp(0.0, 2.0),
        }
    }
    pub fn active(&self) -> bool {
        self.amount > 0.001
    }
}

pub struct PolishProcessor {
    cfg: PolishConfig,
    // Static high shelf: gentle anti-harsh tilt.
    shelf: Biquad,
    // De-esser band filter and envelope followers.
    hp: Biquad,
    env_hi: f32,
    env_full: f32,
    deess_gain: f32,
    att_hi: f32,
    rel_hi: f32,
    att_full: f32,
    rel_full: f32,
    att_deess: f32,
    rel_deess: f32,
    // Loudness evenness (downward AGC): fast local envelope relative to a
    // slow phrase-average envelope.
    env_fast: f32,
    env_slow: f32,
    agc_gain: f32,
    att_fast: f32,
    rel_fast: f32,
    att_slow: f32,
    rel_slow: f32,
    att_gain: f32,
    rel_gain: f32,
    samples_run: usize,
    warmup_samples: usize,
}

#[inline]
fn coeff(tau_s: f32, sr: f32) -> f32 {
    if tau_s <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (tau_s * sr)).exp()
    }
}

#[inline]
fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl PolishProcessor {
    pub fn new(sample_rate: u32, cfg: &PolishConfig) -> Self {
        Self::new_for_voice(sample_rate, cfg, None)
    }

    /// Per-voice polish calibration: the male voice (Yar) naturally sits
    /// closer to the reference high-band baseline and needs a gentler static
    /// de-harsh shelf; the female voices (Kira/Mila) carry more relative
    /// sibilance/harshness and use the full shelf.
    pub fn new_for_voice(sample_rate: u32, cfg: &PolishConfig, voice: Option<VoiceKind>) -> Self {
        let cfg = cfg.clamped();
        let sr = sample_rate.max(8000) as f32;
        let voice_shelf = match voice {
            Some(VoiceKind::Yar) => 1.0,
            Some(VoiceKind::Mila) => 1.05,
            _ => 1.0,
        };
        let mut shelf = Biquad::default();
        // Static anti-harsh shelf above 5.2 kHz (at amount=1).
        shelf.set_high_shelf(sr, 5200.0, cfg.shelf_db * cfg.amount * voice_shelf);
        let mut hp = Biquad::default();
        hp.set_highpass(sr, 5200.0, 0.707);
        Self {
            cfg,
            shelf,
            hp,
            env_hi: 0.0,
            env_full: 0.0,
            deess_gain: 1.0,
            att_hi: coeff(0.002, sr),
            rel_hi: coeff(0.045, sr),
            att_full: coeff(0.008, sr),
            rel_full: coeff(0.10, sr),
            att_deess: coeff(0.015, sr),
            rel_deess: coeff(0.180, sr),
            env_fast: 0.0,
            env_slow: 0.0,
            agc_gain: 1.0,
            att_fast: coeff(0.012, sr),
            rel_fast: coeff(0.080, sr),
            att_slow: coeff(0.180, sr),
            rel_slow: coeff(0.600, sr),
            att_gain: coeff(0.008, sr),
            rel_gain: coeff(0.060, sr),
            samples_run: 0,
            warmup_samples: (0.25 * sr) as usize,
        }
    }

    pub fn is_active(&self) -> bool {
        self.cfg.active()
    }

    #[inline]
    fn process_sample(&mut self, x: f32) -> f32 {
        let amount = self.cfg.amount;
        if amount <= 0.001 {
            return x;
        }
        // 1. Static gentle high-shelf to soften residual spectral harshness.
        let xs = self.shelf.process(x);
        // 2. Dynamic de-esser: the high-band filter is analysis-only; the
        //    reduction gain is applied smoothly to the full-band signal.  This
        //    avoids the phase/comb artifacts and wideband pumping of a
        //    subtractive high-band gain while still taming sibilant peaks.
        let h = self.hp.process(xs);
        let ah = h.abs();
        let af = xs.abs();
        self.env_hi += if ah > self.env_hi {
            self.att_hi
        } else {
            self.rel_hi
        } * (ah - self.env_hi);
        self.env_full += if af > self.env_full {
            self.att_full
        } else {
            self.rel_full
        } * (af - self.env_full);
        let ratio = self.env_hi / (self.env_full + 1e-5);
        // Vowels sit well below 0.40; sibilants/affricates exceed it.  The
        // reduction is kept very small (~1 dB at default) so full-band ducking
        // never audibly pumps vowels or speech onsets; the static shelf does
        // most of the anti-harsh work.
        let k = smoothstep((ratio - 0.40) / 0.45);
        let eff_deess = (amount * self.cfg.deess).clamp(0.0, 2.0);
        let max_red = (0.15 * eff_deess).min(0.30);
        let target_g = 1.0 - max_red * k;
        self.deess_gain += if target_g < self.deess_gain {
            self.att_deess
        } else {
            self.rel_deess
        } * (target_g - self.deess_gain);
        let y = xs * self.deess_gain;

        // 3. Slow downward phrase/syllable loudness leveler: attenuate peaks
        //    that rise above the slow local average, never boost quiet sounds
        //    or silence.  A short warm-up at the start of the utterance keeps
        //    the first syllable untouched while the slow envelope catches up.
        let ay = y.abs();
        if self.env_slow < 1e-5 {
            self.env_slow = ay;
            self.env_fast = ay;
        } else {
            self.env_fast += if ay > self.env_fast {
                self.att_fast
            } else {
                self.rel_fast
            } * (ay - self.env_fast);
            self.env_slow += if ay > self.env_slow {
                self.att_slow
            } else {
                self.rel_slow
            } * (ay - self.env_slow);
        }
        let gate = 0.008;
        let eff_agc = (amount * self.cfg.agc).clamp(0.0, 2.0);
        if self.samples_run >= self.warmup_samples && self.env_slow >= gate && self.env_fast >= gate
        {
            if eff_agc > 0.001 {
                let ratio = self.env_fast / (self.env_slow + 1e-5);
                let target = if ratio > 1.0 {
                    ratio.powf(-0.25 * eff_agc).clamp(0.80, 1.0)
                } else {
                    1.0
                };
                self.agc_gain += if target < self.agc_gain {
                    self.att_gain
                } else {
                    self.rel_gain
                } * (target - self.agc_gain);
            } else {
                self.agc_gain = 1.0;
            }
        } else if eff_agc <= 0.001 || self.samples_run < self.warmup_samples {
            if self.samples_run < self.warmup_samples {
                self.agc_gain = 1.0;
            }
        }
        self.samples_run = self.samples_run.saturating_add(1);
        let mut z = y * self.agc_gain;

        // 4. Soft ceiling above 0.82 with a 0.99 asymptote; only rare peaks
        //    are gently shaped, with continuous value and slope at the knee.
        let eff_lim = (amount * self.cfg.limiter).clamp(0.0, 2.0);
        let knee = 0.82;
        let ceil = 0.99;
        let az = z.abs();
        if eff_lim > 0.001 && az > knee {
            let excess = (az - knee) / (ceil - knee);
            let shaped = knee + (ceil - knee) * excess.tanh();
            let new_az = az + (shaped - az) * eff_lim.min(1.0);
            z = z.signum() * new_az;
        }
        z
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() {
            return;
        }
        if !self.is_active() {
            out.extend_from_slice(input);
            return;
        }
        out.reserve(input.len());
        for &x in input {
            out.push(self.process_sample(x));
        }
    }

    pub fn finish(&mut self, _out: &mut Vec<f32>) {
        // No algorithmic latency and no buffered tail.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_amount_is_bit_exact_bypass() {
        let cfg = PolishConfig {
            amount: 0.0,
            ..Default::default()
        };
        let mut p = PolishProcessor::new(22050, &cfg);
        assert!(!p.is_active());
        let sig: Vec<f32> = (0..2000)
            .map(|i| 0.4 * (i as f32 * 0.07).sin() + 0.2 * (i as f32 * 0.31).cos())
            .collect();
        let mut out = Vec::new();
        p.process(&sig, &mut out);
        assert_eq!(out, sig);
    }

    #[test]
    fn preserves_length_finite_and_limits_peaks() {
        let mut p = PolishProcessor::new(22050, &PolishConfig::default());
        let mut sig = Vec::new();
        for i in 0..22050 {
            let t = i as f32 / 22050.0;
            let s = 0.8 * (2.0 * std::f32::consts::PI * 120.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 6500.0 * t).sin();
            sig.push(s);
        }
        let mut out = Vec::new();
        p.process(&sig, &mut out);
        assert_eq!(out.len(), sig.len());
        assert!(out.iter().all(|v| v.is_finite()));
        let peak = out.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(peak <= 0.971, "peak {peak}");
    }

    #[test]
    fn deess_reduces_high_band_more_than_low_band() {
        let sr = 22050.0f32;
        let make = |freq: f32| -> Vec<f32> {
            (0..4410)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * freq * i as f32 / sr).sin())
                .collect()
        };
        let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
        let mut low = PolishProcessor::new(22050, &PolishConfig::default());
        let mut high = PolishProcessor::new(22050, &PolishConfig::default());
        let mut lo_in = make(180.0);
        let mut hi_in = make(8200.0);
        // Skip filter warm-up.
        lo_in.drain(..441);
        hi_in.drain(..441);
        let mut lo_out = Vec::new();
        let mut hi_out = Vec::new();
        low.process(&lo_in, &mut lo_out);
        high.process(&hi_in, &mut hi_out);
        let low_db = 20.0 * (rms(&lo_out) / rms(&lo_in)).log10();
        let high_db = 20.0 * (rms(&hi_out) / rms(&hi_in)).log10();
        assert!(
            low_db > -1.5,
            "low band unexpectedly attenuated {low_db} dB"
        );
        assert!(high_db < low_db - 1.0, "high {high_db} dB low {low_db} dB");
    }

    #[test]
    fn agc_evens_quiet_and_loud_segments() {
        let sr = 22050.0f32;
        let seg = |amp: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| amp * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr).sin())
                .collect()
        };
        let mut sig = seg(0.06, 8820);
        sig.extend(seg(0.35, 8820));
        let mut p = PolishProcessor::new(22050, &PolishConfig::default());
        let mut out = Vec::new();
        p.process(&sig, &mut out);
        let tail_rms = |v: &[f32], a: usize, b: usize| -> f32 {
            let s: f32 = v[a..b].iter().map(|x| x * x).sum();
            (s / (b - a) as f32).sqrt()
        };
        let in_r = tail_rms(&sig, 6000, 8000) / tail_rms(&sig, 14000, 17000);
        let out_r = tail_rms(&out, 6000, 8000) / tail_rms(&out, 14000, 17000);
        assert!(
            out_r > in_r,
            "AGC did not reduce loudness spread: in {in_r} out {out_r}"
        );
    }

    #[test]
    fn chunk_sizes_are_sample_identical() {
        let sig: Vec<f32> = (0..5000)
            .map(|i| {
                let t = i as f32 / 22050.0;
                0.3 * (2.0 * std::f32::consts::PI * 150.0 * t).sin() + 0.15 * (3.7 * i as f32).sin()
            })
            .collect();
        let mut full = PolishProcessor::new(22050, &PolishConfig::default());
        let mut reference = Vec::new();
        full.process(&sig, &mut reference);
        for chunk in [1usize, 7, 64, 333, 4096] {
            let mut p = PolishProcessor::new(22050, &PolishConfig::default());
            let mut out = Vec::new();
            for c in sig.chunks(chunk) {
                p.process(c, &mut out);
            }
            assert_eq!(out, reference, "chunk {chunk}");
        }
    }
}
