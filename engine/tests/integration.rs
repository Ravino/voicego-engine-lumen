use lumen_tts::audio;
use lumen_tts::frontend;
use lumen_tts::pack;
use lumen_tts::pipeline::{SynthConfig, SynthesisSession};
use lumen_tts::psola;
use lumen_tts::synthesize_text;
use lumen_tts::voice::VoiceKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn voices_root(test: &str) -> Option<PathBuf> {
    match std::env::var_os("LUMEN_VOICES_DIR") {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!(
                "SKIP: {test}: LUMEN_VOICES_DIR is not set (local voice packs not installed)"
            );
            None
        }
    }
}

fn require_pack(test: &str, ids: &[&str]) -> Option<(PathBuf, pack::PackManifest)> {
    let root = voices_root(test)?;
    for id in ids {
        if let Ok(m) = pack::find_pack(&root, id) {
            let dir = m.dir.clone();
            if dir.join(&m.index).is_file() && dir.join(&m.corpus).is_file() {
                return Some((root, m));
            }
        }
    }
    eprintln!(
        "SKIP: {test}: none of {ids:?} installed under LUMEN_VOICES_DIR={}",
        root.display()
    );
    None
}

#[test]
fn psola_and_wsola_preserve_expected_lengths_and_finite_samples() {
    let sr = 22050u32;
    let n = 2426usize;
    let f0 = 104.0f32;
    let mut x = vec![0.0f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let env = (std::f32::consts::PI * i as f32 / n as f32).sin().powi(2);
        x[i] = env * (2.0 * std::f32::consts::PI * f0 * t).sin() * 0.5
            + env * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin() * 0.2;
    }
    let fallback = (sr as f32 / f0) as usize;
    let y = psola::tdpola(&x, sr, 1.0, 1.5, fallback);
    assert_eq!(y.len(), x.len());
    assert!(y.iter().all(|v| v.is_finite()));
    assert!(audio::rms(&y) > 0.05);
    let y2 = psola::tdpola(&x, sr, 1.5, 1.0, fallback);
    let expect = (n as f32 / 1.5).round() as usize;
    assert!((y2.len() as i64 - expect as i64).abs() <= 1);
    let w = psola::wsola(&x, 1.5);
    assert!((w.len() as i64 - expect as i64).abs() <= 1);
    assert!(w.iter().all(|v| v.is_finite()));
}

#[test]
fn crossfade_and_smooth_join_keep_length() {
    let a = vec![0.5f32; 400];
    let b = vec![-0.25f32; 300];
    let mut o = a.clone();
    psola::crossfade_append(&mut o, &b, 64);
    assert_eq!(o.len(), 400 + 300 - 64);
    let mut o2 = a.clone();
    psola::smooth_join_preserve(&mut o2, &b, 64);
    assert_eq!(o2.len(), 400 + 300);
}

#[test]
fn frontend_phrase_symbols_for_all_voices() {
    let y = frontend::text_to_utterance("Привет! Это проверка русского голоса Яр.", VoiceKind::Yar);
    let s: String = y.syms.iter().map(|&b| b as char).collect();
    assert_eq!(s, "pR$VetEt@pr^Verk@rusk@v@gol@s@jAr");
    let k = frontend::text_to_utterance(
        "Привет! Это проверка русского голоса Кира.",
        VoiceKind::Kira,
    );
    let s: String = k.syms.iter().map(|&b| b as char).collect();
    assert_eq!(s, "pR$Vetet@pr^Verk@rusk@v@gol@s@Kir@");
    let m = frontend::text_to_utterance(
        "Привет! Это проверка русского голоса Мила.",
        VoiceKind::Mila,
    );
    let s: String = m.syms.iter().map(|&b| b as char).collect();
    assert_eq!(s, "pR$VetEt@pr^Verk@rusk@v@gol@s@Mil@");
}

#[test]
fn streaming_session_can_cancel_and_matches_offline_if_data_present() {
    let Some((_root, manifest)) = require_pack(
        "streaming_session_can_cancel_and_matches_offline_if_data_present",
        &["yar_premium", "yar"],
    ) else {
        return;
    };
    let voice = manifest.open_voice().expect("open yar pack");
    assert_eq!(voice.kind, VoiceKind::Yar);
    assert!(voice.records.len() > 100);
    let cfg = SynthConfig::default();
    let text = "Привет! Это проверка русского голоса Яр.";
    let result = synthesize_text(&voice, text, &cfg).expect("synth");
    assert!(!result.samples.is_empty());
    assert_eq!(result.selected.len(), result.phones.chars().count());
    assert!(audio::peak(&result.samples) <= 0.93);
    let dur = result.samples.len() as f64 / voice.sample_rate as f64;
    assert!(dur > 1.0 && dur < 4.5, "unexpected duration {dur}");
    let mut sess =
        SynthesisSession::new(&voice, text, cfg.clone(), Arc::new(AtomicBool::new(false))).unwrap();
    let streamed = sess.drain_all().unwrap();
    assert_eq!(streamed.len(), result.samples.len());
    let cancel = Arc::new(AtomicBool::new(true));
    let mut sess2 = SynthesisSession::new(&voice, text, cfg, cancel).unwrap();
    let out = sess2.next_chunk(4096).unwrap();
    assert!(out.is_empty());
}

fn repo_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(rel)
}

#[test]
fn styled_streaming_is_chunk_independent_cancel_safe_and_offline_identical() {
    let Some((_root, manifest)) = require_pack(
        "styled_streaming_is_chunk_independent_cancel_safe_and_offline_identical",
        &["yar_premium", "yar"],
    ) else {
        return;
    };
    let voice = manifest.open_voice().expect("open yar pack");
    let mut cfg = SynthConfig::default();
    cfg.style.apply_preset("warm").unwrap();
    let text = "Привет! Это проверка русского голоса Яр.";
    let mut offline_sess =
        SynthesisSession::new(&voice, text, cfg.clone(), Arc::new(AtomicBool::new(false))).unwrap();
    let offline = offline_sess.drain_all().unwrap();
    assert!(!offline.is_empty());
    for chunk in [64usize, 333, 4096] {
        let mut sess =
            SynthesisSession::new(&voice, text, cfg.clone(), Arc::new(AtomicBool::new(false)))
                .unwrap();
        let mut out = Vec::new();
        loop {
            let n = sess.next_chunk_into(&mut out, chunk).unwrap();
            if n == 0 {
                break;
            }
        }
        assert_eq!(out.len(), offline.len(), "chunk {chunk} length");
        assert_eq!(out, offline, "chunk {chunk} samples");
    }
    // Mid-stream cancellation with an active style drops pending audio and
    // returns empty chunks from then on.
    let cancel = Arc::new(AtomicBool::new(false));
    let mut sess = SynthesisSession::new(&voice, text, cfg, cancel.clone()).unwrap();
    let first = sess.next_chunk(1000).unwrap();
    assert!(!first.is_empty());
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(sess.next_chunk(1000).unwrap().is_empty());
    assert_eq!(sess.state, lumen_tts::pipeline::SynthState::Cancelled);
    assert!(sess.next_chunk(1000).unwrap().is_empty());
}

#[test]
fn pack_discovery_manifest_and_no_unlabeled_units() {
    let Some(open_root) = voices_root("pack_discovery_manifest_and_no_unlabeled_units") else {
        return;
    };
    let (packs, errors) = pack::discover_packs(&open_root);
    assert!(errors.is_empty(), "manifest errors: {errors:?}");
    let ids: Vec<String> = packs.iter().map(|p| p.id.clone()).collect();
    if !["kira", "mila", "yar"]
        .iter()
        .all(|base| ids.iter().any(|id| id == base))
    {
        eprintln!(
            "SKIP: pack_discovery_manifest_and_no_unlabeled_units: base packs yar/kira/mila not all installed under {}",
            open_root.display()
        );
        return;
    }
    assert!(
        ids.iter().zip(ids.iter().skip(1)).all(|(a, b)| a < b),
        "ids not sorted: {ids:?}"
    );
    let mut listed = String::new();
    for id in &ids {
        let m = pack::find_pack(&open_root, id).unwrap();
        assert_eq!(&m.id, id);
        assert_eq!(m.locale, "ru-RU");
        let v = m.open_voice().unwrap();
        assert_eq!(v.sample_rate, 22050);
        assert!(!v.records.is_empty());
        // Every selectable record is a complete labelled phone unit (no
        // dangling half-unit runs left by chain boundaries).
        assert!(v.records.iter().all(|r| r.unit_count >= 2));
        assert!(v
            .records
            .iter()
            .all(|r| r.pcm_start as u64 + r.n_samples as u64 <= v.nsamples));
        listed.push_str(&m.id);
    }
    assert!(pack::list_voices(&open_root).contains("yar"));
    assert!(listed.contains("kira"));
    assert!(pack::find_pack(&open_root, "absent").is_err());

    // Lightweight temp discovery: a dummy pack validates, a malformed
    // manifest is returned as an error instead of being silently dropped.
    let tmp = repo_path(&format!("build/pack-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let pdir = tmp.join("sample");
    std::fs::create_dir_all(&pdir).unwrap();
    std::fs::write(pdir.join("index.bin"), b"").unwrap();
    std::fs::write(pdir.join("corpus.pcm"), b"").unwrap();
    std::fs::write(
        pdir.join("manifest.json"),
        r#"{"format":"voicego-voice-pack","format_version":1,"id":"sample","name":"Sample","locale":"ru-RU","frontend":"yar","index":"index.bin","corpus":"corpus.pcm"}"#,
    )
    .unwrap();
    let bad = tmp.join("broken");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("manifest.json"), "{\"format\":\"wrong\"}").unwrap();
    let (found, errs) = pack::discover_packs(&tmp);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id, "sample");
    assert_eq!(errs.len(), 1);
    assert!(errs[0].contains("format"));
    assert!(pack::find_pack(&tmp, "sample").is_ok());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn speech_rate_policy_protects_phone_floors_and_saturates() {
    let Some((_root, manifest)) = require_pack(
        "speech_rate_policy_protects_phone_floors_and_saturates",
        &["yar_premium", "yar"],
    ) else {
        return;
    };
    let voice = manifest.open_voice().expect("open yar pack");
    let text = "Привет! Это проверка русского голоса Яр. Сегодня хорошая погода.";
    let mut durs = Vec::new();
    let mut effs = Vec::new();
    for rate in [0.5f32, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0] {
        let mut cfg = SynthConfig::default();
        cfg.rate = rate;
        let r = synthesize_text(&voice, text, &cfg).expect("synth");
        assert!(r.samples.iter().all(|v| v.is_finite()));
        assert!(audio::peak(&r.samples) <= 0.921);
        let dur = r.samples.len() as f64 / voice.sample_rate as f64;
        // Natural source units can be slightly below the 22 ms target floor;
        // such units are left unmodified (rate clamped to 1 for that phone),
        // so the invariant lower bound is ~20 ms while processed phones stay
        // at or above the perceptual floor.
        assert!(
            r.min_phone_ms >= 20.0,
            "rate {rate}: min phone {}ms",
            r.min_phone_ms
        );
        if rate >= 4.0 {
            assert!(
                r.floor_clamped_phones > 0,
                "rate {rate}: floors should bind"
            );
        }
        if rate > 4.0 {
            assert!(
                r.rate_effective <= 3.8,
                "rate {rate}: effective {} should be floor-limited",
                r.rate_effective
            );
        }
        durs.push(dur);
        effs.push(r.rate_effective);
    }
    assert!(
        (durs[0] / durs[1] - 2.0).abs() < 0.15,
        "0.5x should double duration"
    );
    for pair in durs.iter().zip(durs.iter().skip(1)) {
        assert!(
            *(pair.1) <= *pair.0 + 0.02,
            "duration should not grow with rate: {durs:?}"
        );
    }
    // Saturation: 8x is within ~12% of 6x and well short of naive 8x.
    assert!(durs[6] >= durs[5] * 0.9, "8x should not collapse: {durs:?}");
    assert!(
        durs[6] > durs[1] / 5.0,
        "8x must be floor-limited: {durs:?}"
    );
    assert!(
        effs[6] > 2.5 && effs[6] < 3.8,
        "effective saturation {effs:?}"
    );
}

#[test]
fn mila_selection_pitch_target_stays_modal_if_data_present() {
    let Some((_root, manifest)) = require_pack(
        "mila_selection_pitch_target_stays_modal_if_data_present",
        &["mila_premium", "mila"],
    ) else {
        return;
    };
    let voice = manifest.open_voice().expect("open mila pack");
    assert_eq!(voice.kind, VoiceKind::Mila);
    let cfg = SynthConfig::default();
    let base = voice.base_b0;
    assert!(base > 0.0);
    for text in ["М Мила", "Один, два, три."] {
        let result = synthesize_text(&voice, text, &cfg).expect("synth");
        assert!(!result.samples.is_empty());
        assert!(result.selected.len() >= 6);
        let b0s: Vec<i32> = result
            .selected
            .iter()
            .map(|&ri| voice.records[ri].b0 as i32)
            .filter(|&b| b > 0)
            .collect();
        assert!(!b0s.is_empty());
        // The tuned prosody model intentionally allows phrase accents around
        // the modal pitch class, but must stay near the modal anchor (the old
        // Mila rattle picked b0 ~145, +15 from base) and avoid huge steps.
        for &b in &b0s {
            assert!(
                (b as f32 - base).abs() <= 8.0,
                "{text}: selected b0 {b} far from modal base {base}"
            );
        }
        for pair in b0s.iter().zip(b0s.iter().skip(1)) {
            assert!(
                (pair.0 - pair.1).abs() <= 9,
                "{text}: abrupt selected b0 step {pair:?}"
            );
        }
    }
}

#[test]
fn question_rise_is_voice_calibrated() {
    let text = "Ты уже прочитал эту интересную книгу?";
    let max_tail = |kind: VoiceKind| -> f32 {
        let u = frontend::text_to_utterance(text, kind);
        let start = u.f0_st.len().saturating_sub(6);
        u.f0_st[start..].iter().copied().fold(0.0f32, f32::max)
    };
    let y = max_tail(VoiceKind::Yar);
    let k = max_tail(VoiceKind::Kira);
    let m = max_tail(VoiceKind::Mila);
    assert!((3.5..=4.8).contains(&y), "Yar question tail {y}");
    assert!((6.5..=9.0).contains(&k), "Kira question tail {k}");
    assert!((9.5..=12.0).contains(&m), "Mila question tail {m}");
    assert!(k > y + 2.0 && m > k + 1.5);
}

#[test]
fn persona_presets_render_clean_and_polish_preserves_length_if_data_present() {
    let Some((_root, manifest)) = require_pack(
        "persona_presets_render_clean_and_polish_preserves_length_if_data_present",
        &["mila_premium", "mila"],
    ) else {
        return;
    };
    let voice = manifest.open_voice().expect("open mila pack");
    let text = "Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда.";
    let base_cfg = SynthConfig::default();
    let plain = synthesize_text(&voice, text, &base_cfg).expect("plain synth");
    let mut nopolish_cfg = base_cfg.clone();
    nopolish_cfg.polish.amount = 0.0;
    let raw = synthesize_text(&voice, text, &nopolish_cfg).expect("raw synth");
    assert_eq!(
        plain.samples.len(),
        raw.samples.len(),
        "polish must preserve length"
    );
    assert!(plain.samples.iter().all(|v| v.is_finite()));
    assert!(raw.samples.iter().all(|v| v.is_finite()));
    let delta: f32 = plain
        .samples
        .iter()
        .zip(&raw.samples)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(delta > 1.0, "default polish stage should alter the signal");

    let base_dur = plain.samples.len() as f32 / plain.sample_rate as f32;
    for name in [
        "velvet",
        "warmbreath",
        "softlow",
        "whisper",
        "bright",
        "deep",
        "radio",
    ] {
        let mut cfg = SynthConfig::default();
        cfg.style
            .apply_preset(name)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let rep = synthesize_text(&voice, text, &cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(rep.samples.len() > 4000, "{name}: too short");
        assert!(
            rep.samples.iter().all(|v| v.is_finite()),
            "{name}: non-finite"
        );
        let peak = audio::peak(&rep.samples);
        assert!(peak <= 0.925 && peak > 0.5, "{name}: peak {peak}");
        let dur = rep.samples.len() as f32 / rep.sample_rate as f32;
        assert!(
            dur > base_dur * 0.85 && dur < base_dur * 1.25,
            "{name}: duration {dur} vs {base_dur}"
        );
        if name == "velvet" || name == "softlow" {
            assert!(
                rep.rate_requested < 0.995,
                "{name}: calibrated rate {}",
                rep.rate_requested
            );
        }
        if name == "bright" {
            assert!(
                rep.rate_requested > 1.0,
                "bright rate {}",
                rep.rate_requested
            );
        }
    }
}
