use lumen_tts::{benchmark, pipeline::SynthConfig, synthesize_text, voice::Voice};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size(), Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size(), Ordering::Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n, Ordering::Relaxed);
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static A: Counting = Counting;
fn snap() -> (usize, usize) {
    (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}
#[test]
fn alloc_probe() {
    let root = match std::env::var_os("LUMEN_VOICES_DIR") {
        Some(v) if !v.is_empty() => std::path::PathBuf::from(v),
        _ => {
            eprintln!("SKIP: alloc_probe: LUMEN_VOICES_DIR is not set");
            return;
        }
    };
    let dir = ["mila_premium", "mila"]
        .iter()
        .map(|id| root.join(id))
        .find(|p| p.join("index.bin").is_file() && p.join("corpus.pcm").is_file());
    let Some(dir) = dir else {
        eprintln!(
            "SKIP: alloc_probe: no mila/mila_premium pack under {}",
            root.display()
        );
        return;
    };
    let voice = Voice::open(&dir).unwrap();
    let text = "Привет! Это проверка русского голоса Мила. Один, два, три.";
    let cfg = SynthConfig::default();
    for _ in 0..3 {
        let a0 = snap();
        let rep = synthesize_text(&voice, text, &cfg).unwrap();
        let a1 = snap();
        eprintln!(
            "synth allocs={} bytes={} sel={} samples={}",
            a1.0 - a0.0,
            a1.1 - a0.1,
            rep.selected.len(),
            rep.samples.len()
        );
    }
    let t = std::time::Instant::now();
    let (reps, rtf) = benchmark(&voice, text, &cfg, 20).unwrap();
    eprintln!(
        "bench avg_ms={:.2} rtf={:.0} first_select={:.2} first_total={:.2}",
        t.elapsed().as_secs_f64() * 1000.0 / 20.0,
        rtf,
        reps[0].select_ms,
        reps[0].total_ms
    );
}

#[test]
fn enhancer_resampler_timing_probe() {
    let wpath = match std::env::var_os("LUMEN_ENHANCER_WEIGHTS") {
        Some(v) if !v.is_empty() => std::path::PathBuf::from(v),
        _ => {
            eprintln!("SKIP: enhancer_resampler_timing_probe: LUMEN_ENHANCER_WEIGHTS is not set");
            return;
        }
    };
    if !wpath.is_file() {
        eprintln!(
            "SKIP: enhancer_resampler_timing_probe: {} not found",
            wpath.display()
        );
        return;
    }
    let n = 102752usize; // 4.66 s at 22050 Hz
    let mut x: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.031).sin() * 0.25 + ((i as f32) * 0.17).sin() * 0.05)
        .collect();
    let w = lumen_tts::neural::EnhancerWeights::load(&wpath).unwrap();
    let t = std::time::Instant::now();
    let reps = 5;
    for _ in 0..reps {
        let mut y = x.clone();
        lumen_tts::neural::apply_envelope_enhancer(&mut y, 22050, &w, 1.0).unwrap();
    }
    let nn_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        let mut y = x.clone();
        lumen_tts::neural::apply_dsp_smoother(&mut y, 22050, 1.0).unwrap();
    }
    let dsp_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let t = std::time::Instant::now();
    let mut out_len = 0usize;
    for _ in 0..reps {
        let y = lumen_tts::resample::resample(&x, 22050, 48000);
        out_len = y.len();
    }
    let rs_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        lumen_tts::audio::normalize_peak(&mut x, 0.92);
    }
    let norm_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    eprintln!("timing over {} samples (4.66s): neural={:.2}ms dsp={:.2}ms resample48k={:.2}ms out={} norm={:.2}ms weights={} bytes", n, nn_ms, dsp_ms, rs_ms, out_len, norm_ms, w.to_bytes().len());
}
