//! Pitch-synchronous overlap-add (TD-PSOLA) for formant-preserving pitch and
//! time scaling of voiced speech, WSOLA for unvoiced/time-scaled audio, and
//! boundary crossfades.

use crate::simd;
use std::f32::consts::PI;

pub fn estimate_period(samples: &[f32], sr: u32, fallback_period: usize) -> usize {
    let min_lag = (sr as f32 / 480.0).max(24.0) as usize; // up to 480 Hz
    let max_lag = (sr as f32 / 55.0).min(samples.len() as f32 / 2.0) as usize; // down to 55 Hz
    if samples.len() < 2 * min_lag + 8 || max_lag <= min_lag {
        return fallback_period.clamp(min_lag, max_lag.max(min_lag + 1));
    }
    let frame_len = (2 * max_lag).min(samples.len());
    let mut lags: Vec<usize> = Vec::new();
    let starts = [
        0usize,
        samples.len().saturating_sub(frame_len) / 3,
        samples.len().saturating_sub(frame_len) / 2,
        samples.len().saturating_sub(frame_len),
    ];
    let mut seen = [false; 4];
    for (si, &st) in starts.iter().enumerate() {
        if seen[si] {
            continue;
        }
        seen[si] = true;
        let end = st + frame_len;
        if end > samples.len() {
            continue;
        }
        let f = &samples[st..end];
        let e_all = simd::energy_f32(f);
        if e_all < 1e-6 {
            continue;
        }
        let mut best_lag = 0usize;
        let mut best_corr = 0.0f32;
        let lim = max_lag.min(frame_len.saturating_sub(16));
        for lag in min_lag..=lim {
            let n = frame_len - lag;
            if n < 16 {
                break;
            }
            let a = &f[..n];
            let b = &f[lag..lag + n];
            let num = simd::dot_f32(a, b);
            let den = (simd::energy_f32(a) * simd::energy_f32(b)).sqrt() + 1e-9;
            let c = num / den;
            // Mild bias toward the expected period region to avoid octave errors.
            let rel = (lag as f32 - fallback_period as f32).abs() / fallback_period.max(1) as f32;
            let score = c - 0.03 * rel;
            if score > best_corr {
                best_corr = score;
                best_lag = lag;
            }
        }
        if best_corr > 0.25 && best_lag > 0 {
            lags.push(best_lag);
        }
    }
    if lags.is_empty() {
        return fallback_period.clamp(min_lag, max_lag);
    }
    lags.sort_unstable();
    lags[lags.len() / 2].clamp(min_lag, max_lag)
}

pub fn hann_window(n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    (0..n)
        .map(|j| {
            let x = j as f32 / (n as f32 - 1.0);
            0.5 - 0.5 * (2.0 * PI * x).cos()
        })
        .collect()
}

/// TD-PSOLA: target length `len / rate`, target pitch ratio `pf = 2^(st/12)`.
pub fn tdpola(samples: &[f32], sr: u32, rate: f32, pf: f32, fallback_period: usize) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let rate = rate.clamp(0.25, 8.0);
    let pf = pf.clamp(0.5, 2.0);
    let target_len = ((samples.len() as f32) / rate).round().max(1.0) as usize;
    if (samples.len() as f32 / target_len as f32 - 1.0).abs() < 0.002 && (pf - 1.0).abs() < 0.002 {
        return samples.to_vec();
    }
    // Near the lower clamp pf = 0.5 the synthesis hop equals two source pitch
    // periods, so analysis marks and output grains coincide and overlap-add
    // collapses to the unshifted source (no pitch lowering).  For deep
    // down-shifts use resample-to-stretch followed by WSOLA time compression,
    // which lowers pitch without gaps or period doubling.
    if pf < 0.55 {
        let src_period = estimate_period(samples, sr, fallback_period).max(8);
        let target_period = (src_period as f32 / pf).round().max(8.0) as usize;
        let stretched_len = ((samples.len() as f32) / pf).round().max(2.0) as usize;
        let mut stretched = vec![0.0f32; stretched_len];
        if samples.len() == 1 {
            stretched.fill(samples[0]);
        } else {
            for (i, out) in stretched.iter_mut().enumerate() {
                let t = i as f32 * (samples.len() - 1) as f32 / (stretched_len - 1) as f32;
                let j = t.floor() as usize;
                let frac = t - j as f32;
                let a = samples[j.min(samples.len() - 1)];
                let b = samples[(j + 1).min(samples.len() - 1)];
                *out = a + (b - a) * frac;
            }
        }
        let ws_rate = stretched_len as f32 / target_len as f32;
        return wsola_impl(&stretched, ws_rate, (2 * target_period).max(512));
    }
    let p = estimate_period(samples, sr, fallback_period).max(8);
    if samples.len() < 2 * p + 8 {
        return if (rate - 1.0).abs() < 0.002 {
            samples.to_vec()
        } else {
            wsola(samples, rate)
        };
    }
    // Analysis grid anchored to the strongest peak in the first two periods.
    let search_end = (2 * p).min(samples.len());
    let mut mark0 = 0usize;
    let mut best_v = -1.0f32;
    for i in 0..search_end {
        let v = samples[i].abs();
        if v > best_v {
            best_v = v;
            mark0 = i;
        }
    }
    let win_len = 2 * p + 1;
    let window = hann_window(win_len);
    let mut acc = vec![0.0f32; target_len];
    let mut wsum = vec![0.0f32; target_len];
    let hop = (p as f32 / pf).max(1.0);
    let src_scale = samples.len() as f32 / target_len as f32;
    let mut center = 0.0f32;
    let limit = target_len as f32 + hop + p as f32;
    while center <= limit {
        let out_c = center.round() as isize;
        let t_src = center * src_scale;
        let k = ((t_src - mark0 as f32) / p as f32).round();
        let sc = (mark0 as f32 + k * p as f32).round() as isize;
        let p_i = p as isize;
        for j in 0..win_len {
            let oi = out_c + j as isize - p_i;
            if oi < 0 || oi >= target_len as isize {
                continue;
            }
            let si = sc + j as isize - p_i;
            let w = window[j];
            // Reflect source indices past either edge so the final/first
            // grains keep full OLA coverage.  Wrapping by a nominal period
            // would splice a mismatched phase (and raw glitches) into the
            // edges; reflection is sample-continuous at both boundaries.
            let n_i = samples.len() as isize;
            let wrapped = if si >= 0 && si < n_i {
                Some(si as usize)
            } else if si < 0 {
                let r = -1 - si;
                (r >= 0 && r < n_i).then_some(r as usize)
            } else {
                let r = 2 * n_i - 2 - si;
                (r >= 0 && r < n_i).then_some(r as usize)
            };
            if let Some(wi) = wrapped {
                acc[oi as usize] += samples[wi] * w;
                wsum[oi as usize] += w;
            }
        }
        center += hop;
        if center > target_len as f32 + p as f32 + hop {
            break;
        }
    }
    // Normalize overlap-add weights; fall back to mapped raw sample where the
    // weight is negligible (only possible at extreme edges).
    for i in 0..target_len {
        if wsum[i] > 1e-4 {
            acc[i] /= wsum[i];
        } else {
            let si = ((i as f32 * src_scale) as usize).min(samples.len() - 1);
            acc[i] = samples[si];
        }
    }
    acc
}

/// WSOLA for general time scaling (used for unvoiced slices and fallbacks).
pub fn wsola(samples: &[f32], rate: f32) -> Vec<f32> {
    wsola_impl(samples, rate, 512)
}

fn wsola_impl(samples: &[f32], rate: f32, min_win: usize) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let rate = rate.clamp(0.25, 8.0);
    let target_len = ((samples.len() as f32) / rate).round().max(1.0) as usize;
    if (samples.len() as f32 / target_len as f32 - 1.0).abs() < 0.005 {
        return samples.to_vec();
    }
    let win = min_win.max(64).min(samples.len().max(64));
    let win = if win % 2 == 1 { win + 1 } else { win };
    if samples.len() < 64 || target_len < 64 {
        // Very short slice: linear resample.
        let mut out = vec![0.0f32; target_len];
        if samples.len() == 1 {
            out.fill(samples[0]);
            return out;
        }
        for i in 0..target_len {
            let t = i as f32 * (samples.len() - 1) as f32
                / (target_len.saturating_sub(1).max(1)) as f32;
            let j = t.floor() as usize;
            let f = t - j as f32;
            let a = samples[j.min(samples.len() - 1)];
            let b = samples[(j + 1).min(samples.len() - 1)];
            out[i] = a + (b - a) * f;
        }
        return out;
    }
    let hop = win / 2;
    let search = (hop / 2).max(16);
    let window = hann_window(win);
    let mut out = vec![0.0f32; target_len];
    let mut prev_tail = vec![0.0f32; hop];
    let mut pos_prev: i64 = 0;
    let mut out_pos = 0usize;
    let mut first = true;
    while out_pos < target_len {
        let nominal = if first {
            0i64
        } else {
            pos_prev + (hop as f32 * rate).round() as i64
        };
        let best_pos = if first {
            0i64
        } else {
            let max_pos = (samples.len().saturating_sub(1)) as i64;
            let s0 = (nominal - search as i64).max(0);
            let s1 = (nominal + search as i64).min(max_pos);
            let mut bestp = nominal.clamp(0, max_pos);
            let mut best_score = f32::NEG_INFINITY;
            let e_prev = simd::energy_f32(&prev_tail) + 1e-9;
            for pos in s0..=s1 {
                let p0 = pos as usize;
                let avail = samples.len().saturating_sub(p0).min(hop);
                if avail < 8 {
                    continue;
                }
                let cand = &samples[p0..p0 + avail];
                let pt = &prev_tail[..avail];
                let den = (simd::energy_f32(cand) * e_prev).sqrt() + 1e-9;
                let corr = simd::dot_f32(cand, pt) / den;
                let score = corr - 0.0003 * ((pos - nominal).abs() as f32);
                if score > best_score {
                    best_score = score;
                    bestp = pos;
                }
            }
            bestp
        };
        // Overlap-add this frame into the output.
        let p0 = best_pos as usize;
        for j in 0..win {
            let oi = out_pos + j;
            if oi >= target_len {
                break;
            }
            let si = p0 + j;
            if si < samples.len() {
                out[oi] += samples[si] * window[j];
            }
        }
        // Tail of this frame (input indices p0+hop .. p0+win) is used to align
        // the next frame's overlap region.
        for j in 0..hop {
            let si = p0 + hop + j;
            prev_tail[j] = if si < samples.len() { samples[si] } else { 0.0 };
        }
        pos_prev = best_pos;
        out_pos += hop;
        first = false;
    }
    out
}

/// Smooth a splice boundary without changing duration: match the first sample
/// of `next` to the last sample of `out` and decay the correction over a
/// short raised-cosine bridge.  Used for processed (PSOLA/WSOLA) phone joins
/// where a crossfade would trim consonant onsets or shift duration.
pub fn declick_join(out: &[f32], next: &mut [f32], bridge: usize) {
    if out.is_empty() || next.is_empty() {
        return;
    }
    let n = bridge.min(next.len()).max(1);
    let x0 = out[out.len() - 1];
    let err = x0 - next[0];
    if err.abs() < 1e-7 {
        return;
    }
    for k in 0..n {
        let t = k as f32 / n as f32;
        let w = 0.5 + 0.5 * (PI * t).cos();
        next[k] += err * w;
    }
}

/// Equal-power crossfade `next` onto the tail of `out`, trimming `next[xf..]`.
pub fn crossfade_append(out: &mut Vec<f32>, next: &[f32], xf: usize) {
    if next.is_empty() {
        return;
    }
    if out.is_empty() || xf == 0 || out.len() < xf || next.len() < xf {
        out.extend_from_slice(next);
        return;
    }
    let start = out.len() - xf;
    for k in 0..xf {
        let t = (k as f32 + 0.5) / xf as f32;
        let a = (t * PI * 0.5).cos();
        let b = (t * PI * 0.5).sin();
        out[start + k] = out[start + k] * a + next[k] * b;
    }
    out.extend_from_slice(&next[xf..]);
}

/// Phase-aligned, RMS-matched crossfade join for non-contiguous source units.
/// For voiced joins it searches a small positive start offset in `next` that
/// maximizes normalized correlation with the outgoing tail (aligning glottal
/// phase) and matches the two local RMS levels with a smooth gain ramp.
pub fn crossfade_append_matched(
    out: &mut Vec<f32>,
    next: &[f32],
    xf: usize,
    voiced: bool,
    sr: u32,
    fallback_period: usize,
) {
    if next.is_empty() {
        return;
    }
    if out.is_empty() || xf < 8 || out.len() < xf * 2 || next.len() < xf + 2 {
        out.extend_from_slice(next);
        return;
    }
    let tail_start = out.len() - xf;
    // Match incoming head RMS to the outgoing tail RMS.
    let gwin = (xf * 3).min(out.len()).min(next.len());
    let et = simd::energy_f32(&out[out.len() - gwin..]) + 1e-9;
    let eh = simd::energy_f32(&next[..gwin]) + 1e-9;
    let gain = (et / eh).sqrt().clamp(0.75, 1.35);
    // Estimate pitch period on the outgoing tail if voiced.
    let mut shift = 0usize;
    if voiced {
        let fallback = if fallback_period >= 16 {
            fallback_period
        } else {
            64
        };
        let probe_len = (out.len() - tail_start).min(512).max(128).min(out.len());
        let probe_start = out.len().saturating_sub(probe_len);
        let p = estimate_period(&out[probe_start..], sr, fallback).max(16);
        let max_shift = (p / 2).min(64).min(next.len().saturating_sub(xf + 1));
        if max_shift > 0 {
            let a = &out[tail_start..];
            let ea = simd::energy_f32(a) + 1e-9;
            let mut best_score = -2.0f32;
            for d in 0..=max_shift {
                let b = &next[d..d + xf];
                let eb = simd::energy_f32(b) + 1e-9;
                let corr = simd::dot_f32(a, b) / (ea * eb).sqrt();
                // Prefer the smallest phase shift when correlations are close.
                let score = corr - 0.0004 * d as f32;
                if score > best_score {
                    best_score = score;
                    shift = d;
                }
            }
            // Only shift when it gives a meaningful correlation gain.
            let c0 = simd::dot_f32(a, &next[..xf])
                / (ea * (simd::energy_f32(&next[..xf]) + 1e-9)).sqrt();
            if best_score <= c0 + 0.01 {
                shift = 0;
            }
        }
    }
    let n = &next[shift..];
    if n.len() < xf {
        out.extend_from_slice(&next[shift..]);
        return;
    }
    for k in 0..xf {
        let t = (k as f32 + 0.5) / xf as f32;
        let a = 0.5 + 0.5 * (t * PI).cos(); // 1 -> 0
        let b = 1.0 - a; // 0 -> 1
        out[tail_start + k] = out[tail_start + k] * a + n[k] * gain * b;
    }
    // Ease the matched gain back to unity after the crossfade.
    let xfade_rest = &n[xf..];
    let ramp = 120usize.min(xfade_rest.len());
    for k in 0..ramp {
        let t = k as f32 / ramp.max(1) as f32;
        out.push(xfade_rest[k] * (gain + (1.0 - gain) * t));
    }
    out.extend_from_slice(&xfade_rest[ramp..]);
}

/// Join two slices without shortening the total duration: fade the tail of
/// `out` to zero and fade the head of `next` from zero, then append all of
/// `next`.  Used for processed (pitch/rate) phone splices.
pub fn smooth_join_preserve(out: &mut Vec<f32>, next: &[f32], smooth: usize) {
    if next.is_empty() {
        return;
    }
    if out.is_empty() {
        out.extend_from_slice(next);
        return;
    }
    fade_out_tail(out, smooth);
    let n = smooth.min(next.len());
    if n > 0 {
        for i in 0..n {
            let t = (i as f32 / n as f32) * PI * 0.5;
            out.push(next[i] * t.sin());
        }
        out.extend_from_slice(&next[n..]);
    } else {
        out.extend_from_slice(next);
    }
}

pub fn fade_out_tail(buf: &mut [f32], n: usize) {
    let n = n.min(buf.len());
    let start = buf.len() - n;
    for i in 0..n {
        let t = (i + 1) as f32 / n as f32;
        buf[start + i] *= 1.0 - t;
    }
}

pub fn fade_in_prefix(buf: &mut [f32], n: usize) {
    let n = n.min(buf.len());
    for i in 0..n {
        // Raised-cosine attack: soft vowel/consonant onsets after a pause
        // instead of a 0->1 ramp that reads as a click/fragment.
        let t = i as f32 / n.max(1) as f32;
        buf[i] *= 0.5 - 0.5 * (PI * t).cos();
    }
}
