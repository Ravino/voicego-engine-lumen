//! High-quality band-limited sinc resampling for optional output rates
//! (22.05 kHz compatibility default; 24 / 44.1 / 48 kHz outputs).
//!
//! Uses a 32-tap Blackman-Harris windowed sinc with 512 fractional-phase
//! coefficient sets.  Coefficient dot products go through `simd::dot_f32`
//! (AVX2 / SSE2 / NEON runtime dispatch), so resampling is both artifact-free
//! and cheap relative to synthesis.

use crate::simd;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

pub const TAPS: usize = 32;
const PHASES: usize = 512;

fn blackman_harris(x: f64) -> f64 {
    // x in [0,1]
    let a0 = 0.35875;
    let a1 = 0.48829;
    let a2 = 0.14128;
    let a3 = 0.01168;
    a0 - a1 * (2.0 * PI * x).cos() + a2 * (4.0 * PI * x).cos() - a3 * (6.0 * PI * x).cos()
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

type SincTableCache = Mutex<HashMap<(u32, u32), Arc<Vec<f32>>>>;

fn table_cache() -> &'static SincTableCache {
    static CACHE: OnceLock<SincTableCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Build or reuse the fractional-phase sinc coefficient table for a rate
/// pair.  The table is immutable and shared across streams/engines, avoiding
/// repeated trig/table work on every C ABI stream create (notably 48 kHz).
fn sinc_table(in_rate: u32, out_rate: u32) -> Arc<Vec<f32>> {
    let key = (in_rate, out_rate);
    if let Ok(cache) = table_cache().lock() {
        if let Some(t) = cache.get(&key) {
            return Arc::clone(t);
        }
    }
    let ratio = out_rate as f64 / in_rate as f64;
    let cut = ratio.min(1.0) * 0.94;
    let half = (TAPS / 2) as f64;
    let mut table = vec![0.0f32; PHASES * TAPS];
    for ph in 0..PHASES {
        let frac = ph as f64 / PHASES as f64;
        let mut sum = 0.0f64;
        let row = &mut table[ph * TAPS..(ph + 1) * TAPS];
        for (m, slot) in row.iter_mut().enumerate() {
            // Distance from fractional output position to tap m:
            // taps cover floor(t)-half+1 ..= floor(t)+half.
            let d = frac + half - 1.0 - m as f64;
            let w = blackman_harris((d / half + 1.0) * 0.5) * sinc(cut * d) * cut;
            *slot = w as f32;
            sum += w;
        }
        if sum.abs() > 1e-12 {
            let inv = (1.0 / sum) as f32;
            for w in row.iter_mut() {
                *w *= inv;
            }
        }
    }
    let arc = Arc::new(table);
    if let Ok(mut cache) = table_cache().lock() {
        cache.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Precomputed fractional-phase sinc coefficient table for a source/target
/// rate pair.  `process` is pure.
pub struct SincResampler {
    in_rate: u32,
    out_rate: u32,
    step: f64,
    /// PHASES rows of TAPS weights (each normalized to unity DC gain).
    table: Arc<Vec<f32>>,
}

impl SincResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be > 0");
        Self {
            in_rate,
            out_rate,
            step: in_rate as f64 / out_rate as f64,
            table: sinc_table(in_rate, out_rate),
        }
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    fn dot_window(&self, x: &[f32], start: usize, row: &[f32]) -> f32 {
        // x is padded by TAPS/2 zeros on each side; start is in padded units.
        let end = start + TAPS;
        if start >= x.len() {
            return 0.0;
        }
        if end <= x.len() {
            simd::dot_f32(&x[start..end], row)
        } else {
            let avail = x.len() - start;
            let mut tmp = [0.0f32; TAPS];
            tmp[..avail].copy_from_slice(&x[start..]);
            simd::dot_f32(&tmp, row)
        }
    }

    /// Resample a complete mono block.  Output length is rounded to nearest.
    pub fn process(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.in_rate == self.out_rate {
            return input.to_vec();
        }
        let half = TAPS / 2;
        let mut padded = Vec::with_capacity(input.len() + TAPS);
        padded.resize(half, 0.0);
        padded.extend_from_slice(input);
        padded.resize(input.len() + TAPS, 0.0);
        let n_out = ((input.len() as f64 * self.out_rate as f64 / self.in_rate as f64) + 0.5)
            .floor()
            .max(1.0) as usize;
        let mut out = Vec::with_capacity(n_out);
        let step = self.step;
        let phases = PHASES as f64;
        let len_f = input.len() as f64;
        for n in 0..n_out {
            let mut t = n as f64 * step;
            if t >= len_f {
                t = len_f - 1e-9;
            }
            let base = t.floor();
            let frac = t - base;
            let ph = ((frac * phases).round() as usize).min(PHASES - 1);
            let row = &self.table[ph * TAPS..(ph + 1) * TAPS];
            // original start = base - half + 1; padded start = base + 1.
            let start = base as usize + 1;
            out.push(self.dot_window(&padded, start, row));
        }
        out
    }
}

pub fn resample(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if in_rate == out_rate {
        return input.to_vec();
    }
    SincResampler::new(in_rate, out_rate).process(input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_preserves_passband_and_duration() {
        let in_rate = 22050u32;
        let out_rate = 48000u32;
        let n = 4096;
        let x: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / in_rate as f64).sin() as f32)
            .collect();
        let rs = SincResampler::new(in_rate, out_rate);
        let y = rs.process(&x);
        let expected = (n as f64 * out_rate as f64 / in_rate as f64).round() as usize;
        assert!((y.len() as isize - expected as isize).abs() <= 1);
        // Interior error against an ideal 1 kHz sine at the output rate.
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        let skip = 64usize;
        for i in skip..y.len() - skip {
            let ideal = (2.0 * PI * 1000.0 * i as f64 / out_rate as f64).sin();
            let d = y[i] as f64 - ideal;
            err += d * d;
            sig += ideal * ideal;
        }
        let snr_db = 10.0 * (sig / (err + 1e-12)).log10();
        eprintln!("resample 22050->48000 1kHz SNR {:.1} dB", snr_db);
        assert!(snr_db > 55.0, "upsample SNR too low: {snr_db:.1} dB");
    }

    #[test]
    fn downsample_removes_above_nyquist_band() {
        let in_rate = 48000u32;
        let out_rate = 22050u32;
        let n = 8192;
        // 9 kHz tone is below 22050/2 and must survive; 18 kHz must be
        // attenuated by the low-pass.
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / in_rate as f64;
                ((2.0 * PI * 9000.0 * t).sin() * 0.5 + (2.0 * PI * 18000.0 * t).sin() * 0.5) as f32
            })
            .collect();
        let y = resample(&x, in_rate, out_rate);
        let skip = 128usize;
        let mut e9 = 0.0f64;
        let mut e18 = 0.0f64;
        for i in skip..y.len() - skip {
            let t = i as f64 / out_rate as f64;
            let s9 = (2.0 * PI * 9000.0 * t).sin();
            let s18 = (2.0 * PI * 18000.0 * t).sin();
            e9 += (y[i] as f64) * s9;
            e18 += (y[i] as f64) * s18;
        }
        let nf = (y.len() - 2 * skip) as f64;
        e9 = (e9 / nf).abs();
        e18 = (e18 / nf).abs();
        eprintln!(
            "resample 48000->22050 9kHz={:.3} 18kHz={:.4} ratio={:.3}",
            e9,
            e18,
            e18 / e9.max(1e-9)
        );
        assert!(e9 > 0.15, "9 kHz passband lost: {e9}");
        assert!(e18 < e9 * 0.2, "18 kHz alias not suppressed: {e18} vs {e9}");
    }

    #[test]
    fn roundtrip_and_identity() {
        let x: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.013).sin() * 0.5).collect();
        let same = resample(&x, 22050, 22050);
        assert_eq!(same.len(), x.len());
        let up = resample(&x, 22050, 48000);
        let down = resample(&up, 48000, 22050);
        assert!((down.len() as isize - x.len() as isize).abs() <= 2);
        let skip = 48usize;
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        for i in skip..x.len() - skip {
            let d = down[i] as f64 - x[i] as f64;
            err += d * d;
            sig += (x[i] as f64) * (x[i] as f64);
        }
        let snr = 10.0 * (sig / (err + 1e-12)).log10();
        eprintln!("resample roundtrip 22050->48000->22050 SNR {:.1} dB", snr);
        assert!(snr > 50.0, "roundtrip SNR {snr:.1} dB");
    }
}

/// Stateful streaming variant of [`SincResampler`] for the C ABI.  Feed
/// native-rate mono chunks with [`push`](Self::push) and a final `eof = true`
/// call; emitted samples are appended to `out` as soon as the 32-tap kernel
/// lookahead is available.  The output length and samples match the one-shot
/// [`SincResampler`] (useful for both real-time callbacks and offline paths).
pub struct StreamResampler {
    in_rate: u32,
    out_rate: u32,
    step: f64,
    table: Arc<Vec<f32>>,
    buf: Vec<f32>,
    /// Global input index corresponding to `buf[0]`.
    buf_start: usize,
    total_in: usize,
    next_n: usize,
    total_out: usize,
    finished: bool,
}

impl StreamResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be > 0");
        Self {
            in_rate,
            out_rate,
            step: in_rate as f64 / out_rate as f64,
            table: sinc_table(in_rate, out_rate),
            buf: Vec::new(),
            buf_start: 0,
            total_in: 0,
            next_n: 0,
            total_out: 0,
            finished: false,
        }
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Feed `input` (may be empty at EOF) and append ready output samples.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>, eof: bool) {
        if self.in_rate == self.out_rate {
            if !input.is_empty() {
                out.extend_from_slice(input);
            }
            self.finished = eof;
            return;
        }
        if !input.is_empty() {
            self.total_in += input.len();
            self.buf.extend_from_slice(input);
        }
        if eof && !self.finished {
            self.finished = true;
            self.total_out = (((self.total_in as f64 * self.out_rate as f64) / self.in_rate as f64
                + 0.5)
                .floor()
                .max(1.0)) as usize;
            if self.total_in == 0 {
                self.total_out = 0;
            }
        }
        let half = (TAPS / 2) as usize;
        loop {
            if self.finished && self.next_n >= self.total_out {
                break;
            }
            let len_f = self.total_in as f64;
            let mut t = self.next_n as f64 * self.step;
            if self.finished && len_f > 0.0 && t >= len_f {
                t = len_f - 1e-9;
            }
            let base = t.floor() as usize;
            // Highest input index required: base + half - 1?  Mapping for
            // kernel tap m is input index base + m - (half - 1); with
            // TAPS=32, m=31 gives base + 16 = base + half.
            let need = base + half;
            if !self.finished && need >= self.total_in {
                break;
            }
            let frac = t - base as f64;
            let ph = ((frac * PHASES as f64).round() as usize).min(PHASES - 1);
            let row = &self.table[ph * TAPS..(ph + 1) * TAPS];
            let first = base as i64 - (half as i64 - 1);
            // Fast interior path: all TAPS input samples are contiguous in the
            // retained streaming buffer and inside the input.  Use the same
            // SIMD dot kernel as the offline SincResampler (AVX2/SSE2/NEON).
            let rel = first - self.buf_start as i64;
            let acc = if rel >= 0
                && rel + TAPS as i64 <= self.buf.len() as i64
                && first >= 0
                && first + TAPS as i64 <= self.total_in as i64
            {
                let start = rel as usize;
                simd::dot_f32(&self.buf[start..start + TAPS], row)
            } else {
                let mut acc = 0.0f32;
                for (m, &w) in row.iter().enumerate() {
                    let idx = first + m as i64;
                    if idx < 0 || idx >= self.total_in as i64 {
                        continue;
                    }
                    let i = idx as usize;
                    let v = if i < self.buf_start {
                        0.0
                    } else {
                        self.buf.get(i - self.buf_start).copied().unwrap_or(0.0)
                    };
                    acc += v * w;
                }
                acc
            };
            out.push(acc);
            self.next_n += 1;
        }
        // Drop input that no future output can reference.  The first needed
        // index for the next output is next_base - (half - 1).
        if !self.finished {
            let next_t = self.next_n as f64 * self.step;
            let next_base = next_t.floor() as usize;
            let keep = next_base.saturating_sub(half - 1).min(self.total_in);
            if keep > self.buf_start {
                let drop = (keep - self.buf_start).min(self.buf.len());
                if drop > 0 {
                    self.buf.drain(..drop);
                    self.buf_start += drop;
                }
            }
        }
    }

    /// Finalize and append any remaining output (convenience alias for
    /// `push(&[], out, true)`).
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        self.push(&[], out, true);
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn stream_resampler_matches_block_output() {
        let x: Vec<f32> = (0..5000)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 22050.0).sin() * 0.4)
            .collect();
        for (out_rate, chunks) in [(48000u32, vec![1usize, 17, 250, 999, 3000, 733])] {
            let block = SincResampler::new(22050, out_rate).process(&x);
            let mut stream = Vec::new();
            let mut rs = StreamResampler::new(22050, out_rate);
            let mut pos = 0usize;
            for &n in &chunks {
                let end = (pos + n).min(x.len());
                rs.push(&x[pos..end], &mut stream, false);
                pos = end;
            }
            if pos < x.len() {
                rs.push(&x[pos..], &mut stream, false);
            }
            rs.finish(&mut stream);
            assert_eq!(stream.len(), block.len(), "length");
            let max_diff = stream
                .iter()
                .zip(block.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "stream vs block max diff {max_diff}");
        }
    }
}
