//! Local self-supervised trainer for the optional spectral-envelope enhancer.
//!
//! Samples contiguous segments from a user-provided voice corpus, builds
//! 32-band log-spectral frames, and creates clean vs re-spliced (envelope-jump)
//! pairs: the central frame is perturbed by a smooth random log-band jump
//! while its temporal neighbours stay clean; the target residual pulls the
//! perturbed centre back to the clean frame.  Weights are written to an
//! external local file; nothing is embedded in the engine or repository.

use lumen_tts::neural::{
    band_frames_from_samples, EnhancerWeights, BANDS, CONTEXT, HIDDEN, IN_DIM,
};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut corpus = PathBuf::new();
    let mut out = PathBuf::new();
    let mut segments = 240usize;
    let mut epochs = 14usize;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--corpus" => {
                i += 1;
                corpus = PathBuf::from(&args[i]);
            }
            "--out" => {
                i += 1;
                out = PathBuf::from(&args[i]);
            }
            "--segments" => {
                i += 1;
                segments = args[i].parse().unwrap_or(segments);
            }
            "--epochs" => {
                i += 1;
                epochs = args[i].parse().unwrap_or(epochs);
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().unwrap_or(seed);
            }
            other => {
                eprintln!("unknown arg {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if corpus.as_os_str().is_empty() || out.as_os_str().is_empty() {
        eprintln!("usage: lumen-train --corpus DIR/corpus.pcm --out weights.bin [--segments N] [--epochs E] [--seed S]");
        std::process::exit(2);
    }
    let f = File::open(&corpus).expect("open corpus");
    let len = f.metadata().unwrap().len();
    let mut rng = Rng(seed);
    let win_samples = 12288usize; // ~0.56 s at 22050 Hz
    let mut buf = vec![0i16; win_samples];
    let mut all_frames: Vec<[f32; BANDS]> = Vec::new();
    let sr = 22050u32;
    let mut tries = 0usize;
    while all_frames.len() < segments * 70 && tries < segments * 8 {
        tries += 1;
        let max_start = (len / 2).saturating_sub(win_samples as u64 + 1);
        if max_start == 0 {
            break;
        }
        let start = (rng.next() % max_start) as u64;
        let mut raw = vec![0u8; win_samples * 2];
        if f.read_exact_at(&mut raw, start * 2).is_err() {
            continue;
        }
        let mut rms = 0.0f32;
        for (j, s) in buf.iter_mut().enumerate() {
            *s = i16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]);
            rms += (*s as f32) * (*s as f32);
        }
        rms = (rms / win_samples as f32).sqrt() / 32768.0;
        if rms < 0.015 {
            continue;
        }
        let x: Vec<f32> = buf.iter().map(|&v| v as f32 / 32768.0).collect();
        let frames = band_frames_from_samples(&x, sr);
        all_frames.extend_from_slice(&frames);
    }
    assert!(
        all_frames.len() > 256,
        "not enough voiced corpus frames ({}); check --corpus",
        all_frames.len()
    );
    // Per-band mean/std over sampled clean frames.
    let mut mean = [0.0f32; BANDS];
    for fr in &all_frames {
        for b in 0..BANDS {
            mean[b] += fr[b];
        }
    }
    for m in mean.iter_mut() {
        *m /= all_frames.len() as f32;
    }
    let mut std = [0.0f32; BANDS];
    for fr in &all_frames {
        for b in 0..BANDS {
            let d = fr[b] - mean[b];
            std[b] += d * d;
        }
    }
    for s in std.iter_mut() {
        *s = (*s / all_frames.len() as f32).sqrt().max(0.1);
    }
    // Map back to contiguous segments of 7+ frames by rebuilding chunks? We
    // sampled all frames consecutively per window; store segments separately.
    // Rebuild segments cleanly with guaranteed contiguous frame groups.
    let mut groups: Vec<Vec<[f32; BANDS]>> = Vec::new();
    {
        let mut rng2 = Rng(seed ^ 0x9e3779b97f4a7c15);
        let mut taken = 0usize;
        let mut tries2 = 0usize;
        while taken < segments && tries2 < segments * 8 {
            tries2 += 1;
            let max_start = (len / 2).saturating_sub(win_samples as u64 + 1);
            if max_start == 0 {
                break;
            }
            let start = (rng2.next() % max_start) as u64;
            let mut raw = vec![0u8; win_samples * 2];
            if f.read_exact_at(&mut raw, start * 2).is_err() {
                continue;
            }
            let mut rms = 0.0f32;
            let mut x = vec![0.0f32; win_samples];
            for j in 0..win_samples {
                let s = i16::from_le_bytes([raw[j * 2], raw[j * 2 + 1]]);
                rms += (s as f32) * (s as f32);
                x[j] = s as f32 / 32768.0;
            }
            if (rms / win_samples as f32).sqrt() / 32768.0 < 0.015 {
                continue;
            }
            let frames = band_frames_from_samples(&x, sr);
            if frames.len() > 8 {
                groups.push(frames);
                taken += 1;
            }
        }
    }
    eprintln!(
        "samples={} frames={} groups={} mean0={:.2} std0={:.2}",
        all_frames.len(),
        groups.iter().map(|g| g.len()).sum::<usize>(),
        groups.len(),
        mean[0],
        std[0]
    );

    // Model init (Xavier-ish).
    let mut w = EnhancerWeights {
        mean,
        std,
        w1: vec![0.0; HIDDEN * IN_DIM],
        b1: vec![0.0; HIDDEN],
        w2: vec![0.0; BANDS * HIDDEN],
        b2: vec![0.0; BANDS],
    };
    let s1 = (2.0 / IN_DIM as f32).sqrt() * 0.5;
    let s2 = (2.0 / HIDDEN as f32).sqrt() * 0.2;
    for v in w.w1.iter_mut() {
        *v = rng.range(-s1, s1);
    }
    for v in w.w2.iter_mut() {
        *v = rng.range(-s2, s2);
    }

    // Build training examples: (context_norm[IN_DIM], target_residual[BANDS]).
    let mut xs: Vec<[f32; IN_DIM]> = Vec::new();
    let mut ys: Vec<[f32; BANDS]> = Vec::new();
    let mut val_x: Vec<[f32; IN_DIM]> = Vec::new();
    let mut val_y: Vec<[f32; BANDS]> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        for t in 2..g.len().saturating_sub(2) {
            // Re-splice corruption: smooth random log-band offset applied to
            // the centre frame (spanning several bands, like a unit boundary
            // envelope discontinuity).  Neighbouring frames stay clean.
            for rep in 0..2 {
                let amp = if rep == 0 {
                    rng.range(-1.4, 1.4)
                } else {
                    rng.range(-0.8, 0.8)
                };
                let tilt = rng.range(-0.6, 0.6);
                let mut delta = [0.0f32; BANDS];
                for b in 0..BANDS {
                    let x = (b as f32 / (BANDS - 1) as f32 - 0.5) * 2.0;
                    delta[b] = amp + tilt * x;
                }
                let mut ctx = [0.0f32; IN_DIM];
                let mut target = [0.0f32; BANDS];
                for c in 0..CONTEXT {
                    let idx = t + c - 2;
                    let fr = &g[idx];
                    for b in 0..BANDS {
                        let mut v = (fr[b] - w.mean[b]) / w.std[b];
                        if c == 2 {
                            v += delta[b] / w.std[b];
                        }
                        ctx[c * BANDS + b] = v;
                    }
                }
                for b in 0..BANDS {
                    target[b] = -delta[b] / w.std[b];
                }
                if gi % 8 == 7 {
                    val_x.push(ctx);
                    val_y.push(target);
                } else {
                    xs.push(ctx);
                    ys.push(target);
                }
            }
        }
    }
    eprintln!("train_examples={} val_examples={}", xs.len(), val_x.len());
    // Simple mini-batch SGD with momentum.
    let mut gw1 = vec![0.0f32; w.w1.len()];
    let mut gw2 = vec![0.0f32; w.w2.len()];
    let mut gb1 = vec![0.0f32; w.b1.len()];
    let mut gb2 = vec![0.0f32; w.b2.len()];
    let mut mw1 = vec![0.0f32; w.w1.len()];
    let mut mw2 = vec![0.0f32; w.w2.len()];
    let mut mb1 = vec![0.0f32; w.b1.len()];
    let mut mb2 = vec![0.0f32; w.b2.len()];
    let mut order: Vec<usize> = (0..xs.len()).collect();
    let batch = 32usize;
    let lr = 0.015f32;
    let mut sample_rng = Rng(seed ^ 0x55aa55aa);
    for ep in 0..epochs {
        // deterministic shuffle
        for k in (1..order.len()).rev() {
            let j = (sample_rng.next() as usize) % (k + 1);
            order.swap(k, j);
        }
        let mut loss_sum = 0.0f64;
        let mut nb = 0usize;
        let mut bi = 0usize;
        while bi < order.len() {
            let end = (bi + batch).min(order.len());
            for v in gw1.iter_mut() {
                *v = 0.0;
            }
            for v in gw2.iter_mut() {
                *v = 0.0;
            }
            for v in gb1.iter_mut() {
                *v = 0.0;
            }
            for v in gb2.iter_mut() {
                *v = 0.0;
            }
            let mut h = [0.0f32; HIDDEN];
            let mut pre = [0.0f32; HIDDEN];
            let mut out = [0.0f32; BANDS];
            for &si in &order[bi..end] {
                let x = &xs[si];
                let y = &ys[si];
                for j in 0..HIDDEN {
                    let row = &w.w1[j * IN_DIM..(j + 1) * IN_DIM];
                    let mut s = w.b1[j];
                    for ii in 0..IN_DIM {
                        s += x[ii] * row[ii];
                    }
                    pre[j] = s;
                    h[j] = if s > 0.0 { s } else { 0.0 };
                }
                for k in 0..BANDS {
                    let row = &w.w2[k * HIDDEN..(k + 1) * HIDDEN];
                    let mut s = w.b2[k];
                    for j in 0..HIDDEN {
                        s += h[j] * row[j];
                    }
                    out[k] = s;
                }
                let mut d_out = [0.0f32; BANDS];
                for k in 0..BANDS {
                    let d = out[k] - y[k];
                    loss_sum += (d * d) as f64;
                    d_out[k] = d;
                    gb2[k] += d;
                    let grow = &mut gw2[k * HIDDEN..(k + 1) * HIDDEN];
                    for j in 0..HIDDEN {
                        grow[j] += d * h[j];
                    }
                }
                let mut d_h = [0.0f32; HIDDEN];
                for j in 0..HIDDEN {
                    let mut s = 0.0f32;
                    for k in 0..BANDS {
                        s += d_out[k] * w.w2[k * HIDDEN + j];
                    }
                    if pre[j] <= 0.0 {
                        s = 0.0;
                    }
                    d_h[j] = s;
                    gb1[j] += s;
                    let grow = &mut gw1[j * IN_DIM..(j + 1) * IN_DIM];
                    for ii in 0..IN_DIM {
                        grow[ii] += s * x[ii];
                    }
                }
            }
            let inv = 1.0 / (end - bi) as f32;
            let mom = 0.9f32;
            for idx in 0..w.w1.len() {
                let g = gw1[idx] * inv;
                mw1[idx] = mom * mw1[idx] + g;
                w.w1[idx] -= lr * mw1[idx];
            }
            for idx in 0..w.w2.len() {
                let g = gw2[idx] * inv;
                mw2[idx] = mom * mw2[idx] + g;
                w.w2[idx] -= lr * mw2[idx];
            }
            for idx in 0..w.b1.len() {
                let g = gb1[idx] * inv;
                mb1[idx] = mom * mb1[idx] + g;
                w.b1[idx] -= lr * mb1[idx];
            }
            for idx in 0..w.b2.len() {
                let g = gb2[idx] * inv;
                mb2[idx] = mom * mb2[idx] + g;
                w.b2[idx] -= lr * mb2[idx];
            }
            bi = end;
            nb += 1;
        }
        // validation MSE
        let mut vloss = 0.0f64;
        for (x, y) in val_x.iter().zip(val_y.iter()) {
            let p = w.predict_norm(x);
            for k in 0..BANDS {
                let d = (p[k] - y[k]) as f64;
                vloss += d * d;
            }
        }
        vloss /= (val_x.len() * BANDS).max(1) as f64;
        eprintln!(
            "epoch {} train_mse={:.4} val_mse={:.4} batches={}",
            ep,
            loss_sum / (order.len() * BANDS).max(1) as f64,
            vloss,
            nb
        );
    }
    w.save(&out).expect("save weights");
    let bytes = w.to_bytes().len();
    eprintln!(
        "saved {} ({} params, {} bytes, {:.1} KiB)",
        out.display(),
        w.params(),
        bytes,
        bytes as f64 / 1024.0
    );
    let mut md = std::fs::File::create(out.with_extension("md")).unwrap();
    writeln!(
        md,
        "trained locally from {}; params={}; bytes={}; val_mse={:.4}",
        corpus.display(),
        w.params(),
        bytes,
        0.0
    )
    .ok();
}
