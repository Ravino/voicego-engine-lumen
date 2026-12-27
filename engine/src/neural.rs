//! Small CPU-friendly neural spectral-envelope enhancer prototype.
//!
//! Architecture: 32 log-spaced spectral bands, 5-frame temporal context
//! (160 inputs), one hidden ReLU layer (24 units), and 32 residual outputs
//! added to the centre frame's log-band envelope.  STFT analysis/synthesis
//! uses a 512-point Hann window at 75% overlap; phase is preserved.
//!
//! Weights are loaded from an external binary file trained locally from the
//! user's voice pack (self-supervised contiguous vs re-spliced pairs).  The
//! engine ships no model data.  When the path is unset or strength is 0 the
//! enhancer is bypassed completely.

use crate::simd;
use std::f32::consts::PI;
use std::sync::OnceLock;

pub const BANDS: usize = 32;
pub const CONTEXT: usize = 5;
pub const IN_DIM: usize = BANDS * CONTEXT;
pub const HIDDEN: usize = 24;
pub const FFT_N: usize = 512;
pub const HOP: usize = 128;
const BINS: usize = FFT_N / 2 + 1;
pub const WEIGHT_MAGIC: &[u8; 8] = b"VGTNNW01";

#[derive(Clone, Debug)]
pub struct EnhancerWeights {
    pub mean: [f32; BANDS],
    pub std: [f32; BANDS],
    pub w1: Vec<f32>, // HIDDEN x IN_DIM (row-major)
    pub b1: Vec<f32>, // HIDDEN
    pub w2: Vec<f32>, // BANDS x HIDDEN (row-major)
    pub b2: Vec<f32>, // BANDS
}

impl EnhancerWeights {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            8 + 24 + (BANDS * 2 + HIDDEN * IN_DIM + HIDDEN + BANDS * HIDDEN + BANDS) * 4,
        );
        out.extend_from_slice(WEIGHT_MAGIC);
        out.extend_from_slice(&(BANDS as u32).to_le_bytes());
        out.extend_from_slice(&(CONTEXT as u32).to_le_bytes());
        out.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
        out.extend_from_slice(&(FFT_N as u32).to_le_bytes());
        for &v in &self.mean {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.std {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let expect = 24 + (BANDS * 2 + HIDDEN * IN_DIM + HIDDEN + BANDS * HIDDEN + BANDS) * 4;
        if b.len() < expect || &b[0..8] != WEIGHT_MAGIC {
            return Err("bad enhancer weight magic/size".into());
        }
        let rd = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let d0 = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let d1 = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        let d2 = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
        let d3 = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if (d0, d1, d2, d3) != (BANDS, CONTEXT, HIDDEN, FFT_N) {
            return Err("enhancer weight dimensions mismatch".into());
        }
        let mut off = 24usize;
        let mut take_vec = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(rd(off));
                off += 4;
            }
            v
        };
        let mean_v = take_vec(BANDS);
        let std_v = take_vec(BANDS);
        let w1 = take_vec(HIDDEN * IN_DIM);
        let b1 = take_vec(HIDDEN);
        let w2 = take_vec(BANDS * HIDDEN);
        let b2 = take_vec(BANDS);
        let mut mean = [0.0f32; BANDS];
        let mut std = [1.0f32; BANDS];
        mean.copy_from_slice(&mean_v);
        std.copy_from_slice(&std_v);
        Ok(Self {
            mean,
            std,
            w1,
            b1,
            w2,
            b2,
        })
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let b = std::fs::read(path)
            .map_err(|e| format!("read enhancer weights {}: {e}", path.display()))?;
        Self::from_bytes(&b)
    }

    pub fn save(&self, path: &std::path::Path) -> Result<(), String> {
        std::fs::write(path, self.to_bytes())
            .map_err(|e| format!("write enhancer weights {}: {e}", path.display()))
    }

    /// Forward pass on normalized context frames (CONTEXT x BANDS).
    pub fn predict_norm(&self, norm_ctx: &[f32; IN_DIM]) -> [f32; BANDS] {
        let mut hidden = [0.0f32; HIDDEN];
        for j in 0..HIDDEN {
            let row = &self.w1[j * IN_DIM..(j + 1) * IN_DIM];
            let mut s = self.b1[j] + simd::dot_f32(norm_ctx, row);
            if s < 0.0 {
                s = 0.0;
            }
            hidden[j] = s;
        }
        let mut out = [0.0f32; BANDS];
        for k in 0..BANDS {
            let row = &self.w2[k * HIDDEN..(k + 1) * HIDDEN];
            out[k] = self.b2[k] + simd::dot_f32(&hidden, row);
        }
        out
    }

    pub fn params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
}

/// Band layout for a given sample rate, cached per rate.
#[derive(Clone)]
struct BandLayout {
    bins: Vec<(usize, usize)>, // [lo_bin, hi_bin) per band
    hann: Vec<f32>,
}

fn band_layout(sr: u32) -> &'static BandLayout {
    static LAYOUTS: OnceLock<std::sync::Mutex<Vec<(u32, &'static BandLayout)>>> = OnceLock::new();
    let m = LAYOUTS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    {
        let g = m.lock().unwrap();
        for &(r, l) in g.iter() {
            if r == sr {
                return l;
            }
        }
    }
    let f0 = 70.0f64;
    let f1 = (sr as f64 * 0.45).min(10000.0);
    let mut edges = Vec::with_capacity(BANDS + 1);
    for k in 0..=BANDS {
        let f = f0 * (f1 / f0).powf(k as f64 / BANDS as f64);
        let bin = ((f * FFT_N as f64 / sr as f64).round() as usize).clamp(0, BINS - 1);
        edges.push(bin);
    }
    for k in 0..BANDS {
        if edges[k + 1] <= edges[k] {
            edges[k + 1] = (edges[k] + 1).min(BINS);
        }
    }
    edges[0] = 0;
    edges[BANDS] = BINS;
    let mut bins = Vec::with_capacity(BANDS);
    for k in 0..BANDS {
        bins.push((edges[k], edges[k + 1]));
    }
    let hann: Vec<f32> = (0..FFT_N)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / FFT_N as f32).cos())
        .collect();
    let l = Box::leak(Box::new(BandLayout { bins, hann }));
    m.lock().unwrap().push((sr, &*l));
    // Clear mutex guard is dropped; leaked static entry lives for process.
    l
}

struct Fft {
    bitrev: [u16; FFT_N],
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Fft {
    fn new() -> Self {
        let mut bitrev = [0u16; FFT_N];
        let bits = FFT_N.trailing_zeros();
        for i in 0..FFT_N {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..bits {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r as u16;
        }
        let mut tw_re = Vec::with_capacity(FFT_N / 2);
        let mut tw_im = Vec::with_capacity(FFT_N / 2);
        for k in 0..FFT_N / 2 {
            let a = -2.0 * PI * k as f32 / FFT_N as f32;
            tw_re.push(a.cos());
            tw_im.push(a.sin());
        }
        Self {
            bitrev,
            tw_re,
            tw_im,
        }
    }

    fn run(&self, re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
        for i in 0..FFT_N {
            let j = self.bitrev[i] as usize;
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut len = 2usize;
        while len <= FFT_N {
            let half = len / 2;
            let step = FFT_N / len;
            for start in (0..FFT_N).step_by(len) {
                for k in 0..half {
                    let wr = self.tw_re[k * step];
                    let wi = self.tw_im[k * step] * sign;
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
        if inverse {
            let inv = 1.0 / FFT_N as f32;
            for i in 0..FFT_N {
                re[i] *= inv;
                im[i] *= inv;
            }
        }
    }
}

fn frame_bands(re: &[f32; FFT_N], im: &[f32; FFT_N], layout: &BandLayout) -> [f32; BANDS] {
    let mut pw = [0.0f32; BINS];
    for k in 0..BINS {
        pw[k] = re[k] * re[k] + im[k] * im[k];
    }
    let mut out = [0.0f32; BANDS];
    for (b, &(lo, hi)) in layout.bins.iter().enumerate() {
        let mut s = 0.0f32;
        for k in lo..hi {
            s += pw[k];
        }
        out[b] = (s + 1e-12).ln();
    }
    out
}

/// STFT log-band frames for a complete mono block (hop 128, 512 Hann).  Used
/// by the local trainer and tests.
pub fn band_frames_from_samples(samples: &[f32], sr: u32) -> Vec<[f32; BANDS]> {
    let layout = band_layout(sr);
    let fft = Fft::new();
    if samples.is_empty() {
        return Vec::new();
    }
    let pad = FFT_N;
    let mut padded = Vec::with_capacity(samples.len() + 2 * pad + FFT_N);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(samples);
    padded.resize(samples.len() + 2 * pad + FFT_N, 0.0);
    let n_frames = (padded.len() - FFT_N) / HOP + 1;
    let mut frames = Vec::with_capacity(n_frames);
    let mut re = [0.0f32; FFT_N];
    let mut im = [0.0f32; FFT_N];
    for f in 0..n_frames {
        let off = f * HOP;
        for i in 0..FFT_N {
            re[i] = padded[off + i] * layout.hann[i];
            im[i] = 0.0;
        }
        fft.run(&mut re, &mut im, false);
        frames.push(frame_bands(&re, &im, layout));
    }
    frames
}

/// Apply the neural residual spectral-envelope enhancer in place.
/// `weights` is loaded once; `strength` scales the predicted log-band delta.
pub fn apply_envelope_enhancer(
    samples: &mut [f32],
    sr: u32,
    weights: &EnhancerWeights,
    strength: f32,
) -> Result<(), String> {
    if samples.is_empty() || strength.abs() < 1e-6 {
        return Ok(());
    }
    let layout = band_layout(sr);
    let fft = Fft::new();
    let pad = FFT_N;
    let mut padded = Vec::with_capacity(samples.len() + 2 * pad + FFT_N);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(samples);
    padded.resize(samples.len() + 2 * pad + FFT_N, 0.0);
    let n_frames = (padded.len() - FFT_N) / HOP + 1;
    let mut spectra_re: Vec<[f32; FFT_N]> = Vec::with_capacity(n_frames);
    let mut spectra_im: Vec<[f32; FFT_N]> = Vec::with_capacity(n_frames);
    let mut bands: Vec<[f32; BANDS]> = Vec::with_capacity(n_frames);
    let mut re = [0.0f32; FFT_N];
    let mut im = [0.0f32; FFT_N];
    for f in 0..n_frames {
        let off = f * HOP;
        for i in 0..FFT_N {
            re[i] = padded[off + i] * layout.hann[i];
            im[i] = 0.0;
        }
        fft.run(&mut re, &mut im, false);
        spectra_re.push(re);
        spectra_im.push(im);
        bands.push(frame_bands(&re, &im, layout));
    }
    let mut norm_ctx = [0.0f32; IN_DIM];
    let mut out = vec![0.0f32; samples.len() + 2 * pad + FFT_N];
    // Precompute per-band linear power gain for each frame before synthesis.
    for f in 0..n_frames {
        for c in 0..CONTEXT {
            let idx = (f as isize + c as isize - 2).clamp(0, n_frames as isize - 1) as usize;
            for b in 0..BANDS {
                norm_ctx[c * BANDS + b] =
                    (bands[idx][b] - weights.mean[b]) / weights.std[b].max(1e-3);
            }
        }
        let pred = weights.predict_norm(&norm_ctx);
        let mut band_gain = [1.0f32; BANDS];
        for b in 0..BANDS {
            let delta = (pred[b] * weights.std[b] * strength).clamp(-1.5, 1.5);
            band_gain[b] = (0.5 * delta).exp().clamp(0.35, 2.8);
        }
        let mut re = spectra_re[f];
        let mut im = spectra_im[f];
        // Apply band gain in the frequency domain (phase preserved).
        for (b, &(lo, hi)) in layout.bins.iter().enumerate() {
            let g = band_gain[b];
            for k in lo..hi {
                re[k] *= g;
                im[k] *= g;
            }
        }
        fft.run(&mut re, &mut im, true);
        let off = f * HOP;
        for i in 0..FFT_N {
            out[off + i] += re[i] * layout.hann[i];
        }
    }
    // Normalize Hann^2 overlap-add gain (3/2 for 75% overlap periodic Hann).
    let inv = 1.0 / 1.5f32;
    let n = samples.len();
    for (dst, &v) in samples.iter_mut().zip(out[pad..pad + n].iter()) {
        *dst = v * inv;
    }
    Ok(())
}

/// Classical DSP baseline for comparison: pull the central frame's log-band
/// envelope toward the average of its temporal neighbors.
pub fn apply_dsp_smoother(samples: &mut [f32], sr: u32, strength: f32) -> Result<(), String> {
    if samples.is_empty() || strength.abs() < 1e-6 {
        return Ok(());
    }
    let layout = band_layout(sr);
    let fft = Fft::new();
    let pad = FFT_N;
    let mut padded = Vec::with_capacity(samples.len() + 2 * pad + FFT_N);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(samples);
    padded.resize(samples.len() + 2 * pad + FFT_N, 0.0);
    let n_frames = (padded.len() - FFT_N) / HOP + 1;
    let mut spectra_re: Vec<[f32; FFT_N]> = Vec::with_capacity(n_frames);
    let mut spectra_im: Vec<[f32; FFT_N]> = Vec::with_capacity(n_frames);
    let mut bands: Vec<[f32; BANDS]> = Vec::with_capacity(n_frames);
    let mut re = [0.0f32; FFT_N];
    let mut im = [0.0f32; FFT_N];
    for f in 0..n_frames {
        let off = f * HOP;
        for i in 0..FFT_N {
            re[i] = padded[off + i] * layout.hann[i];
            im[i] = 0.0;
        }
        fft.run(&mut re, &mut im, false);
        spectra_re.push(re);
        spectra_im.push(im);
        bands.push(frame_bands(&re, &im, layout));
    }
    let mut out = vec![0.0f32; samples.len() + 2 * pad + FFT_N];
    for f in 0..n_frames {
        let prev = f.saturating_sub(1);
        let next = (f + 1).min(n_frames - 1);
        let mut band_gain = [1.0f32; BANDS];
        for b in 0..BANDS {
            let avg = 0.5 * (bands[prev][b] + bands[next][b]);
            let delta = (avg - bands[f][b]) * strength;
            band_gain[b] = (0.5 * delta.clamp(-1.5, 1.5)).exp().clamp(0.35, 2.8);
        }
        let mut re = spectra_re[f];
        let mut im = spectra_im[f];
        for (b, &(lo, hi)) in layout.bins.iter().enumerate() {
            let g = band_gain[b];
            for k in lo..hi {
                re[k] *= g;
                im[k] *= g;
            }
        }
        fft.run(&mut re, &mut im, true);
        let off = f * HOP;
        for i in 0..FFT_N {
            out[off + i] += re[i] * layout.hann[i];
        }
    }
    let inv = 1.0 / 1.5f32;
    let n = samples.len();
    for (dst, &v) in samples.iter_mut().zip(out[pad..pad + n].iter()) {
        *dst = v * inv;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_roundtrip() {
        let mut w = EnhancerWeights {
            mean: [0.0; BANDS],
            std: [1.0; BANDS],
            w1: vec![0.0; HIDDEN * IN_DIM],
            b1: vec![0.0; HIDDEN],
            w2: vec![0.0; BANDS * HIDDEN],
            b2: vec![0.0; BANDS],
        };
        w.mean[3] = 1.5;
        w.w1[7] = 0.25;
        let b = w.to_bytes();
        let r = EnhancerWeights::from_bytes(&b).unwrap();
        assert_eq!(r.mean[3], 1.5);
        assert_eq!(r.w1[7], 0.25);
        assert_eq!(
            r.params(),
            HIDDEN * IN_DIM + HIDDEN + BANDS * HIDDEN + BANDS
        );
    }

    #[test]
    fn enhancer_zero_weights_is_identity_ish() {
        let sr = 22050;
        let mut x: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let orig = x.clone();
        let w = EnhancerWeights {
            mean: [0.0; BANDS],
            std: [1.0; BANDS],
            w1: vec![0.0; HIDDEN * IN_DIM],
            b1: vec![0.0; HIDDEN],
            w2: vec![0.0; BANDS * HIDDEN],
            b2: vec![0.0; BANDS],
        };
        apply_envelope_enhancer(&mut x, sr, &w, 1.0).unwrap();
        let err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-3, "zero enhancer reconstruction error {err}");
    }
}
