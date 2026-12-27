# Changelog

All notable changes to lumen-tts are recorded in this file.  The project uses
semantic versions and annotated `vX.Y.Z` tags.

## 0.1.2 — 2026-12-27

Clarity and prosody pass synced from local development, with C ABI and
release packaging unchanged.

- TD-PSOLA reflects source indices past either edge instead of zero-weight
  fallback, and TD-PSOLA/WSOLA no longer fade processed edges.
- Processed phone joins use a duration-preserving raised-cosine `declick_join`
  bridge (including the transition from a processed phone back to a raw one).
- Prosody tuning: multi-phrase statement downstep and per-voice declination,
  exclamatory first-phrase accent, stronger phrase accents, per-voice list
  contour/pacing, small vowel amplitude contrast, voiced-only question contour
  extension, and selection lengthening floor 0.85.
- Add `tools/crackle_detect.py` plus integration tests for TD-PSOLA edge
  continuity, `declick_join` and clean story/early-stream renders.
- Docs updated with reference-comparison metrics and detector results.

## 0.1.1 — 2026-12-27

- Opt-in phrase-wise early streaming (`LUMEN_TTS_PARAM_EARLY_STREAM`, flag
  `0x200`, CLI `--early-stream 1`) with Rust/C ABI tests and C latency
  benchmark.
- Cached sinc tables and runtime-dispatched SIMD interior resampling for
  48 kHz streaming; reused callback PCM scratch buffer.
- Conservative inference of complete unlabeled allophone groups in the local
  converter, with fallback flag/penalty and legacy feature-vector
  compatibility.
- CLI allocation probe, docs and release 0.1.1 packaging updates.
