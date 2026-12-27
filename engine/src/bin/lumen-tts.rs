//! lumen-tts command-line renderer.

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct CountingAlloc;
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;
use lumen_tts::audio;
use lumen_tts::frontend;
use lumen_tts::pack;
use lumen_tts::pipeline::SynthConfig;
use lumen_tts::voice::Voice;
use lumen_tts::{benchmark, synthesize_text};
use std::time::Instant;

fn usage() {
    eprintln!(
        "usage: lumen-tts (--voice-dir DIR | [--voices-dir DIR] --voice ID) --text TEXT [--out out.wav]\n\
         \x20      [--list-voices] [--dict FILE]... [--dict-dir DIR]...\n\
         \x20      [--rate F] [--pitch ST] [--tone F] [--formant F]\n\
         \x20      [--brightness DB] [--warmth DB] [--resonance DB] [--breath 0..1] [--preset NAME] [--polish F]\n\
         \x20      [--polish-shelf DB] [--polish-deess F] [--polish-agc F] [--polish-limiter F]\n\
         \x20      [--threads N] [--beam N] [--topk N] [--xf N] [--dur-scale F]\n\
         \x20      [--chain-bonus F] [--lookahead-bonus F] [--b0-weight F] [--b0-scale F] [--b0-offset F]\n\
         \x20      [--feature-join-weight F] [--join-align 0|1] [--prosody-scale F] [--micro-jitter F] [--pitch-join-weight F]\n\
         \x20      [--out-rate 22050|24000|44100|48000] [--enhancer WEIGHTS --enhancer-strength S] [--dsp-smooth F] [--early-stream 0|1] [--stream-bench REPS] [--no-normalize] [--debug-phones] [--debug-units] [--bench REPS]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut voice_dir: Option<PathBuf> = None;
    let mut voices_dir: Option<PathBuf> = None;
    let mut voice_id: Option<String> = None;
    let mut list_voices = false;
    // (is_dir, path) in command-line order; later entries win.
    let mut dict_overlays: Vec<(bool, PathBuf)> = Vec::new();
    let mut text = String::new();
    let mut out: Option<PathBuf> = None;
    let mut cfg = SynthConfig::default();
    let mut debug_phones = false;
    let mut bench_reps = 0usize;
    let mut stream_reps = 0usize;
    let mut debug_units = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice-dir" => {
                i += 1;
                voice_dir = args.get(i).map(PathBuf::from);
            }
            "--voices-dir" => {
                i += 1;
                voices_dir = args.get(i).map(PathBuf::from);
            }
            "--voice" => {
                i += 1;
                voice_id = args.get(i).cloned();
            }
            "--list-voices" => list_voices = true,
            "--dict" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    dict_overlays.push((false, PathBuf::from(p)));
                }
            }
            "--dict-dir" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    dict_overlays.push((true, PathBuf::from(p)));
                }
            }
            "--text" => {
                i += 1;
                text = args.get(i).cloned().unwrap_or_default();
            }
            "--out" => {
                i += 1;
                out = args.get(i).map(PathBuf::from);
            }
            "--rate" => {
                i += 1;
                cfg.rate = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--pitch" => {
                i += 1;
                cfg.pitch_semitones = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--tone" => {
                i += 1;
                cfg.tone = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--threads" => {
                i += 1;
                cfg.threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4).max(1);
            }
            "--beam" => {
                i += 1;
                cfg.beam_width = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(32)
                    .max(1);
            }
            "--topk" => {
                i += 1;
                cfg.top_k = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(160)
                    .max(1);
            }
            "--dur-scale" => {
                i += 1;
                cfg.duration_scale = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--xf" => {
                i += 1;
                cfg.crossfade_samples = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(64);
            }
            "--polish" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.polish.amount = v;
                }
            }
            "--polish-shelf" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.polish.shelf_db = v;
                }
            }
            "--polish-deess" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.polish.deess = v;
                }
            }
            "--polish-agc" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.polish.agc = v;
                }
            }
            "--polish-limiter" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    cfg.polish.limiter = v;
                }
            }
            "--preset" => {
                i += 1;
                let name = args.get(i).cloned().unwrap_or_default();
                if let Err(e) = cfg.style.apply_preset(&name) {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
            "--formant" => {
                i += 1;
                cfg.style.formant_shift = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--brightness" => {
                i += 1;
                cfg.style.brightness_db = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--warmth" => {
                i += 1;
                cfg.style.warmth_db = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--resonance" => {
                i += 1;
                cfg.style.resonance_db = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--breath" => {
                i += 1;
                cfg.style.breathiness = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--chain-bonus" => {
                i += 1;
                cfg.chain_bonus = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4.0);
            }
            "--lookahead-bonus" => {
                i += 1;
                cfg.lookahead_bonus = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.5);
            }
            "--b0-weight" => {
                i += 1;
                cfg.b0_weight = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4.0);
            }
            "--b0-scale" => {
                i += 1;
                cfg.b0_per_semitone = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.5);
            }
            "--b0-offset" => {
                i += 1;
                cfg.b0_offset = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--feature-join-weight" => {
                i += 1;
                cfg.feature_join_weight = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(cfg.feature_join_weight);
            }
            "--join-align" => {
                i += 1;
                cfg.join_align = args
                    .get(i)
                    .map(|s| s != "0" && s != "off" && s != "false")
                    .unwrap_or(true);
            }
            "--prosody-scale" => {
                i += 1;
                cfg.prosody_amount = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(cfg.prosody_amount);
            }
            "--micro-jitter" => {
                i += 1;
                cfg.micro_jitter = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(cfg.micro_jitter);
            }
            "--pitch-join-weight" => {
                i += 1;
                cfg.pitch_join_weight = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            }
            "--out-rate" => {
                i += 1;
                let r = args.get(i).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                if r != 0 && !matches!(r, 22050 | 24000 | 44100 | 48000) {
                    eprintln!(
                        "--out-rate must be one of 22050, 24000, 44100, 48000 (or 0 = native)"
                    );
                    std::process::exit(2);
                }
                cfg.output_rate = r;
            }
            "--enhancer" => {
                i += 1;
                cfg.enhancer_path = args.get(i).cloned();
            }
            "--enhancer-strength" => {
                i += 1;
                cfg.enhancer_strength = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(cfg.enhancer_strength);
            }
            "--dsp-smooth" => {
                i += 1;
                cfg.dsp_smooth = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            }
            "--no-normalize" => cfg.normalize = false,
            "--debug-phones" => debug_phones = true,
            "--debug-units" => debug_units = true,
            "--bench" => {
                i += 1;
                bench_reps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            "--early-stream" => {
                i += 1;
                cfg.early_stream = args
                    .get(i)
                    .map(|s| s != "0" && s != "off" && s != "false")
                    .unwrap_or(true);
            }
            "--stream-bench" => {
                i += 1;
                stream_reps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            "-h" | "--help" => {
                usage();
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }
    if cfg.rate < lumen_tts::pipeline::MIN_RATE || cfg.rate > lumen_tts::pipeline::MAX_RATE {
        eprintln!(
            "warning: --rate {:.2} clamped to [{:.2}, {:.2}]",
            cfg.rate,
            lumen_tts::pipeline::MIN_RATE,
            lumen_tts::pipeline::MAX_RATE
        );
    }
    if cfg.rate > lumen_tts::pipeline::RECOMMENDED_MAX_RATE {
        eprintln!(
            "note: --rate {:.2} exceeds the recommended safe ceiling {:.1}; floor-limited high-speed mode keeps consonants intelligible and saturates near 3.2x effective rate",
            cfg.rate,
            lumen_tts::pipeline::RECOMMENDED_MAX_RATE
        );
    }
    if list_voices {
        let root = voices_dir.unwrap_or_else(pack::default_voices_dir);
        print!("{}", pack::list_voices(&root));
        return;
    }
    if text.is_empty() {
        eprintln!("--text is required");
        usage();
        std::process::exit(2);
    }
    let mut voice = if let Some(dir) = voice_dir {
        match Voice::open(&dir) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("open voice {}: {e}", dir.display());
                std::process::exit(1);
            }
        }
    } else {
        let root = voices_dir.unwrap_or_else(pack::default_voices_dir);
        let id = match voice_id {
            Some(id) => id,
            None => {
                eprintln!("--voice ID (or --voice-dir DIR) is required; use --list-voices to see packs in {}", root.display());
                std::process::exit(2);
            }
        };
        let manifest = match pack::find_pack(&root, &id) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        match manifest.open_voice() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    };
    for (is_dir, path) in &dict_overlays {
        let res = if *is_dir {
            if !path.is_dir() {
                eprintln!(
                    "dictionary dir {}: not found or not a directory",
                    path.display()
                );
                std::process::exit(1);
            }
            voice.dictionary.load_dir(path)
        } else {
            if !path.is_file() {
                eprintln!(
                    "dictionary file {}: not found or not a file",
                    path.display()
                );
                std::process::exit(1);
            }
            voice.dictionary.load_file(path)
        };
        if let Err(e) = res {
            eprintln!(
                "dictionary {} {}: {e}",
                if *is_dir { "dir" } else { "file" },
                path.display()
            );
            std::process::exit(1);
        }
    }
    if debug_phones {
        let utt = frontend::text_to_utterance_with_dict(&text, voice.kind, &voice.dictionary);
        let dbg = frontend::debug_phones(&utt);
        let s: String = dbg.iter().map(|p| p.sym).collect();
        eprintln!("phones: {s}");
        for p in &dbg {
            eprintln!("  {} stress={} pause_ms={}", p.sym, p.stress, p.pause_ms);
        }
    }
    eprintln!(
        "voice={:?} sr={} groups={} corpus_s={:.1} cfg={}",
        voice.kind,
        voice.sample_rate,
        voice.records.len(),
        voice.nsamples as f64 / voice.sample_rate as f64,
        lumen_tts::synth_config_summary(&cfg)
    );
    if stream_reps > 0 {
        let mut firsts = Vec::with_capacity(stream_reps);
        let mut totals = Vec::with_capacity(stream_reps);
        let mut dur = 0.0f64;
        let mut phones = 0usize;
        for _ in 0..stream_reps {
            match lumen_tts::stream_once(&voice, &text, &cfg, 1024) {
                Ok((f, t, d, n)) => {
                    firsts.push(f);
                    totals.push(t);
                    dur = d;
                    phones = n;
                }
                Err(e) => {
                    eprintln!("stream bench failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        firsts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pick = |v: &[f64], q: f64| v[((v.len().saturating_sub(1)) as f64 * q).round() as usize];
        let f50 = pick(&firsts, 0.50);
        let f95 = pick(&firsts, 0.95);
        let fmax = *firsts.last().unwrap();
        let t50 = pick(&totals, 0.50);
        let t95 = pick(&totals, 0.95);
        let rtf = (dur * stream_reps as f64) / (totals.iter().sum::<f64>() / 1000.0).max(1e-9);
        eprintln!(
            "stream-bench reps={} phones={} dur={:.3}s first_chunk_ms p50={:.2} p95={:.2} max={:.2} total_ms p50={:.2} p95={:.2} rtf={:.1}x early={}",
            stream_reps, phones, dur, f50, f95, fmax, t50, t95, rtf, cfg.early_stream
        );
        // One instrumented session to show where streaming allocations occur:
        // session setup vs per-chunk rendering (chunk buffers are caller-owned
        // and reused, so the post-first-chunk count is render/selection scratch).
        ALLOC_COUNT.store(0, Ordering::Relaxed);
        ALLOC_BYTES.store(0, Ordering::Relaxed);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut sess =
            lumen_tts::pipeline::SynthesisSession::new(&voice, &text, cfg.clone(), cancel)
                .expect("stream alloc probe session");
        let setup_allocs = ALLOC_COUNT.load(Ordering::Relaxed);
        let setup_bytes = ALLOC_BYTES.load(Ordering::Relaxed);
        let mut tmp: Vec<f32> = Vec::new();
        let mut chunks = 0usize;
        let mut after_first_allocs = 0u64;
        let mut after_first_bytes = 0u64;
        let mut first_chunk_allocs = 0u64;
        let mut max_chunk_allocs = 0u64;
        loop {
            tmp.clear();
            let before_a = ALLOC_COUNT.load(Ordering::Relaxed);
            let before_b = ALLOC_BYTES.load(Ordering::Relaxed);
            let n = sess
                .next_chunk_into(&mut tmp, 1024)
                .expect("stream alloc chunk");
            let da = ALLOC_COUNT.load(Ordering::Relaxed) - before_a;
            let db = ALLOC_BYTES.load(Ordering::Relaxed) - before_b;
            if n == 0 {
                break;
            }
            if chunks == 0 {
                first_chunk_allocs = da;
            } else {
                after_first_allocs += da;
                after_first_bytes += db;
            }
            max_chunk_allocs = max_chunk_allocs.max(da);
            chunks += 1;
        }
        eprintln!(
            "stream-alloc setup={} allocs/{}KB first_chunk={} allocs after_first={} allocs/{}KB max_chunk={} chunks={}",
            setup_allocs,
            setup_bytes / 1024,
            first_chunk_allocs,
            after_first_allocs,
            after_first_bytes / 1024,
            max_chunk_allocs,
            chunks
        );
        return;
    }
    if bench_reps > 0 {
        ALLOC_COUNT.store(0, Ordering::Relaxed);
        ALLOC_BYTES.store(0, Ordering::Relaxed);
        let t = Instant::now();
        match benchmark(&voice, &text, &cfg, bench_reps) {
            Ok((results, rtf)) => {
                let allocs = ALLOC_COUNT.load(Ordering::Relaxed);
                let bytes = ALLOC_BYTES.load(Ordering::Relaxed);
                let r0 = &results[0];
                let dur = r0.samples.len() as f64 / r0.sample_rate as f64;
                eprintln!(
                    "bench reps={} wall={:.2}ms rtf={:.1}x avg_ms={:.2} phones={} selected={} allocs/rep={:.0} alloc_kb/rep={:.1}",
                    bench_reps,
                    t.elapsed().as_secs_f64() * 1000.0,
                    rtf,
                    t.elapsed().as_secs_f64() * 1000.0 / (bench_reps.max(1) as f64),
                    r0.phones,
                    r0.selected.len(),
                    allocs as f64 / bench_reps.max(1) as f64,
                    bytes as f64 / 1024.0 / bench_reps.max(1) as f64
                );
                eprintln!(
                    "  first: dur={:.3}s analyze={:.2}ms select={:.2}ms render={:.2}ms total={:.2}ms simd={} vocoder={} rate_eff={:.2} floors={} min_phone_ms={:.1}",
                    dur, r0.analyze_ms, r0.select_ms, r0.render_ms, r0.total_ms, r0.simd_backend, r0.vocoder,
                    r0.rate_effective, r0.floor_clamped_phones, r0.min_phone_ms
                );
                if let Some(out) = out {
                    let pcm = audio::f32_to_i16(&r0.samples);
                    audio::write_wav_i16(&out, &pcm, r0.sample_rate).expect("write wav");
                    eprintln!(
                        "wrote {} ({} samples, {:.3}s, peak={:.3}, rms={:.3})",
                        out.display(),
                        pcm.len(),
                        dur,
                        audio::peak(&r0.samples),
                        audio::rms(&r0.samples)
                    );
                }
            }
            Err(e) => {
                eprintln!("bench failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    let t = Instant::now();
    let result = match synthesize_text(&voice, &text, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("synthesis failed: {e}");
            std::process::exit(1);
        }
    };
    let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
    let dur = result.samples.len() as f64 / result.sample_rate as f64;
    let pk = audio::peak(&result.samples);
    let rms = audio::rms(&result.samples);
    eprintln!(
        "phones={} selected={} dur={:.3}s samples={} speech_sum={:.3}s contig={}/{} analyze={:.2}ms select={:.2}ms render={:.2}ms total={:.2}ms wall={:.2}ms rtf={:.1}x simd={} vocoder={} peak={:.3} rms={:.3} rate_req={:.2} rate_eff={:.2} floors={} min_phone_ms={:.1}",
        result.phones,
        result.selected.len(),
        dur,
        result.samples.len(),
        result.selected_speech_s,
        result.contiguous_links,
        result.selected_edges,
        result.analyze_ms,
        result.select_ms,
        result.render_ms,
        result.total_ms,
        wall_ms,
        dur / (wall_ms / 1000.0).max(1e-9),
        result.simd_backend,
        result.vocoder,
        pk,
        rms,
        result.rate_requested,
        result.rate_effective,
        result.floor_clamped_phones,
        result.min_phone_ms
    );
    if debug_units {
        for (i, &ri) in result.selected.iter().enumerate() {
            let r = &voice.records[ri];
            let contig = i > 0 && voice.records[result.selected[i - 1]].next_group == ri as u32;
            eprintln!(
                "  [{:02}] {} rec={} dur_ticks={} n={} b0={} flags={} next={} contig={} unit={}+{}",
                i,
                r.sym as char,
                ri,
                r.dur_ticks,
                r.n_samples,
                r.b0,
                r.flags,
                r.next_group,
                contig,
                r.unit_id0,
                r.unit_count
            );
        }
    }
    if let Some(out) = out {
        let pcm = audio::f32_to_i16(&result.samples);
        if let Err(e) = audio::write_wav_i16(&out, &pcm, result.sample_rate) {
            eprintln!("write {}: {e}", out.display());
            std::process::exit(1);
        }
        eprintln!(
            "wrote {} ({} samples, {:.3}s)",
            out.display(),
            pcm.len(),
            dur
        );
    }
}
