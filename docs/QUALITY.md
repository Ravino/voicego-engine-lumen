# Quality, signal path and performance notes

All measurements below are on Linux x86-64 with 22.05 kHz mono output and
release builds.  Voice packs are user-local and are not part of the
repository; numbers labelled with a pack id were measured with typical
Russian packs installed.  No live audio device or daemon is involved.

## Signal path

1. **Frontend** (`frontend.rs`): token normalization, number/date/time/
   percentage expansion, stress lookup (built-in core dictionary, pack/local
   dictionaries, lexicon and suffix rules), Russian G2P, voicing sandhi and
   per-voice symbol mapping.
2. **Unit selection** (`select.rs`): per-phone candidate scoring with context
   (L1/R1/L2/R2), duration, pitch-class `b0` and optional acoustic-feature
   costs, followed by a beam Viterbi pass with source-chain continuation
   bonuses.  Candidate scoring runs in parallel across phones and is
   deterministic for any thread count.
3. **Rendering** (`pipeline.rs`, `psola.rs`): TD-PSOLA for pitch and voiced
   rate changes with reflected source edges (no zero-weight fallback or edge
   fades), WSOLA for time scaling, de-click bridges at processed phone joins,
   crossfade joins for raw slices, voice-calibrated prosody contours and
   phrase-final lengthening.  Short phones are protected by per-class
   perceptual duration floors at high rate.
4. **Timbre and polish** (`style.rs`, `polish.rs`): optional formant shift,
   EQ/breath controls or calibrated presets; final streaming high-shelf,
   de-esser, leveler and soft limiter.  Polish preserves sample length and is
   chunk-size invariant.
5. **Output** (`audio.rs`, `resample.rs`): mono signed 16-bit PCM at the pack
   native rate (22050 Hz) or 48000 Hz via a stateful windowed-sinc resampler;
   optional peak normalization to 0.92 and a soft S16 ceiling at volume > 1.

## Selection and join tuning

- Chain-boundary single half-units (`unit_count < 2`) are skipped by the
  importer and never offered to selection, avoiding clipped consonants and
  stutter.
- Pauses >= 60 ms separate `#` contexts so phrase-final units are chosen at
  phrase ends rather than medial units; pauses >= 90 ms split phrases for
  declination and question rise.
- Duration targets use per-voice, per-symbol medians with asymmetric cost
  (overshoot penalized faster than undershoot), stress lengthening and
  phrase-final lengthening.  Pitch selection anchors on the per-voice modal
  `b0` baseline with realistic b0-per-semitone scaling.
- Short clitic words (`в`, `с`, `к`) get voice-specific level calibration;
  per-class duration floors keep short consonants intelligible under speed-up.
- Non-contiguous raw joins crossfade (with matched-phase alignment); joins
  into or out of a processed (PSOLA/WSOLA) phone use a 24-sample raised-cosine
  de-click bridge that matches the boundary sample without trimming either
  phone, preserving exact duration.  Streaming and offline synthesis produce
  the same samples for matching options, independent of chunk size.

## Speech-rate policy

`rate` is clamped to `[0.25, 8.0]`.  Rates above 4.0 run in floor-limited
high-speed mode: each phone class has a minimum rendered duration (stressed
vowels 34 ms, unstressed 30 ms, reduced 22 ms, consonants 24-30 ms), so the
effective speed saturates.  Measured with the `yar` pack and the sentence
«Сегодня прекрасная погода, и мы пойдём гулять в парк после обеда.»:

| rate | duration | effective |
|---|---|---|
| 0.25 | 19.746 s | 0.25x |
| 0.5 | 9.873 s | 0.49x |
| 1.0 | 4.888 s | 1.00x |
| 2.0 | 2.496 s | 1.96x |
| 3.0 | 1.767 s | 2.77x |
| 4.0 | 1.532 s | 3.19x |
| 6.0 | 1.446 s | 3.38x |
| 8.0 | 1.427 s | 3.43x |

Peaks stay below full scale and no hard clipping occurs at any tested rate.

## Timbre controls and presets

Presets (`neutral`, `warm`, `bright`, `soft`, `young`, `deep`, `radio`,
`resonant`, `whisper`, `velvet`, `warmbreath`, `softlow`) are conservative
around neutral and calibrated per voice profile (`yar`, `kira`, `mila`):
formant shift changes stay inside `0.94..1.05`, shelves within a few dB,
pitch offsets within -0.8..+0.2 semitones and rate offsets within 0.94..1.03.
Aliases (`smooth`, `warm+breath`, `soft+low`, `youthful`, `none`, `default`)
produce byte-identical output to their canonical preset.  Explicit style
fields or their flag bits override preset values.

Measured on `yar` with the sentence above (`ffi_params` matrix, 22050 Hz):

- formant shift 0.85 vs 1.15: spectral centroid 368.0 Hz vs 453.7 Hz;
- brightness -6/+6 dB: high-band energy 0.001 vs 0.008;
- warmth -6/+6 dB: low-band energy 0.783 vs 0.935;
- resonance -6/+6 dB: resonance-band energy 0.004 vs 0.027;
- breathiness 0 vs 0.5: spectral flatness 0.094 vs 0.226;
- dsp_smooth 0.25/0.5/1.0: RMS difference 0.0026/0.0047/0.0075, same length;
- volume 0.25/0.5/0.75 scales peak and RMS within 2 %; volume 1.5 and 2.0
  stay below full scale via the soft ceiling (peak 0.994/0.995).

## Streaming and determinism

- Offline and streaming synthesis match sample-for-sample for matching
  options; chunk sizes 64/128/256/1024/4096/8192 produce identical PCM.
- Opt-in `LUMEN_TTS_PARAM_EARLY_STREAM` (`0x200`, CLI `--early-stream 1`)
  selects/renders phrase by phrase for low first-chunk latency on long text.
  It can change total duration slightly (see below); normal streaming stays
  byte-identical to offline.
- `threads` 1/2/4/8 produce identical PCM (deterministic selection).
- Plain cancellation and cancellation before run return `CANCELLED`; chunks
  are full `chunk_samples` except the final partial chunk.  Early mode also
  bounds concurrent cancellation latency to one phrase.
- 48 kHz output preserves duration (ratio 2.1769 = 48000/22050), caches/shared
  sinc tables per rate pair and uses the runtime-dispatched SIMD dot product
  for interior resampler taps.
- The C ABI's shared library links only `libc`, `libm` and `libgcc_s` and
  exports only `lumen_*` symbols.

## Performance

Release build, 20 repetitions of the same sentence, 8 threads, AVX2 host
(`--bench 20`):

| pack | variant | avg ms | RTF | dur | selection ms | render ms | first total ms |
|---|---|---|---|---|---|---|---|
| yar | base | 4.47 | 1094x | 4.888 s | 2.97 | 2.78 | 5.83 |
| kira | base | 6.86 | 686x | 4.704 s | 3.35 | 10.44 | 13.88 |
| mila | base | 8.05 | 534x | 4.297 s | 5.38 | 7.59 | 13.04 |
| yar_premium | premium | 4.93 | 988x | 4.867 s | 2.87 | 8.04 | 10.99 |
| kira_premium | premium | 7.56 | 615x | 4.651 s | 4.55 | 10.19 | 14.83 |
| mila_premium | premium | 8.22 | 526x | 4.319 s | 4.94 | 3.59 | 8.61 |

These figures depend on the installed pack size and host cache state.  The
selection hot path uses a bounded top-K heap and reusable scratch buffers;
render and selection allocations per short phrase are small (about 1.4-1.8 MB
per phrase in this benchmark).

## Streaming latency, 48 kHz resampling and allocation probe (0.1.1)

`tests/c/ffi_stream_bench.c` (via `scripts/stream_bench.sh`) measures
first-chunk/total latency p50/p95 and cancellation on short and long Russian
texts.  Measurements below were taken on Linux x86-64 with AVX2 release
builds while the shared host had load average 4-13, so absolute times are
higher than an idle host; the relative early-stream behavior is stable.

| case (voice/rate) | normal first p50/p95 | early first p50/p95 | normal total p50 | early total p50 | early dur diff |
|---|---:|---:|---:|---:|---:|
| yar_premium short 22050 | 6.85/9.58 ms | 3.61/6.68 ms | 11.08 ms | 10.86 ms | +2.49% |
| yar_premium short 48000 | 8.56/11.19 ms | 4.68/5.82 ms | 17.23 ms | 18.11 ms | +2.49% |
| yar_premium long 22050 | 45.08/61.52 ms | 1.02/1.19 ms | 75.00 ms | 50.05 ms | -0.75% |
| yar_premium long 48000 | 40.19/68.02 ms | 3.63/4.60 ms | 111.89 ms | 185.37 ms | -0.75% |
| kira_premium long 22050 | 77.94/104.60 ms | 4.28/10.09 ms | 131.32 ms | 205.29 ms | -0.14% |
| kira_premium long 48000 | 97.37/159.55 ms | 3.22/6.05 ms | 237.68 ms | 261.89 ms | -0.14% |
| mila_premium long 22050 | 114.13/134.98 ms | 2.88/5.45 ms | 169.57 ms | 196.23 ms | +0.15% |
| mila_premium long 48000 | 49.54/70.44 ms | 2.23/2.51 ms | 127.05 ms | 148.74 ms | +0.15% |

Early streaming cut long-text first-chunk latency from 40-114 ms to 1-4 ms
p50 at both 22050 and 48000 Hz, with duration differences from -0.75% to
+2.49% across the benchmarked cases (the C/Rust parameter tests assert <3%
on their long text and measured 0.75%).  Total synthesis time stays well
above real time (RTF ~200-980x on this host).  Concurrent
`lumen_tts_stream_cancel` 1 ms after start on long text improved from
38.59/72.26 ms (normal) to 0.08/0.18 ms (early) p50/p95 at 22050 for
yar_premium, 42.15/60.43 -> 0.01/0.08 ms at 48000; kira_premium
88.66/104.92 -> 0.44/0.77 ms and mila_premium 59.62/130.73 -> 1.75/3.72 ms
at 22050.  Callback-return and callback-issued cancel latency stayed
0.001-0.004 ms p50/p95 in all cases.

48 kHz streaming uses the cached `StreamResampler` table and SIMD interior
dot product; `tests/c/ffi_params.c` checks the 2.1769 sample ratio, valid
output at 22050/48000, and early+48000 formats.  The FFI stream reuses its
callback S16 scratch vector, so normal streaming does not allocate per
callback after warm-up.  The CLI `--stream-bench` allocation probe on a long
early-stream phrase reported session setup 466 allocations/131 KB, first
chunk 4 allocations, and post-first 320 allocations/1212 KB over 464 chunks
(max 57 allocations in one chunk); this is bounded render/selection scratch,
not a strict zero-allocation guarantee.

## Allophone inference coverage

`lumen-convert` now recovers complete unlabeled phone groups by assigning the
nearest labeled symbol unit-id range and marks them with `flags` bit 3.
Inferred counts in the six test packs were yar/kira/mila 166/46/65 and
yar_premium/kira_premium/mila_premium 166/79/65, with `unresolved=0`; all
records still have `unit_count >= 2`.  Dangling single half-unit fragments
remain skipped because they produce clipped or stuttering consonants.
Inferred records are excluded from per-symbol duration/pitch statistics and
voiced counts, carry a +5 fallback selection cost, inherit the previous
labeled record's stored feature slot to preserve old effective feature
vectors byte-for-byte, and preserve historical labeled-to-labeled successor
links.  Converter output for yar was verified byte-identical to its installed
pack (`index.bin`, `features.bin`, `corpus.pcm`).

## Clarity and roboticity residuals (0.1.1)

Fresh 27-phrase objective reference harness runs on yar_premium,
kira_premium and mila_premium passed 27/27 phrase checks (alignment, word
clarity/gaps, DTW log-mel/envelope similarity, dips/flux/clicks, shimmer/d2,
F0 and high-band limits).  `tools/end_clip_detect.py` flagged 0/27 renders;
`tools/glitch_detect.py`, `tools/metallic_detect.py`, `tools/robotic_detect.py`
and `tools/rate_quality.py` (rates 0.5-8 on yar_premium) were run as
diagnostics, with no hard clipping or rate collapse.

Residual clarity gaps are concentrated in the female profiles: kira/mila
MFCC/env p95 were about 9-12% above the reference captures in 0.1.1, with
higher short/full high-frequency energy and shimmer.  A stronger -2 dB high
shelf was tested during prior development and produced no meaningful
shimmer/d2/flux gain, so it was reverted.

## Clarity and prosody pass (0.1.2)

- TD-PSOLA reflects source indices past either edge instead of dropping
  out-of-range grain samples (zero-weight fallback), and the tiny tail/edge
  fades in TD-PSOLA and WSOLA are removed so processed slices keep full OLA
  coverage and exact edges.  Processed-phone joins and the transition back to
  a raw phone use `psola::declick_join`, a duration-preserving raised-cosine
  bridge, instead of per-splice sine fades.
- Prosody tuning: multi-phrase statement downstep and per-voice declination,
  exclamatory first-phrase onset/accent, stronger first and secondary phrase
  accents, per-voice short-list contour gains and pacing, a small per-phone
  vowel amplitude contrast (stressed lift / unstressed settle), question
  contour restrained to voiced phones, and selection duration shortening floor
  `0.85`.
- New `tools/crackle_detect.py` scans `LUMEN_TRACE_PHONES` boundaries and the
  last ~7 ms of processed phones for single-sample steps; integration tests
  cover TD-PSOLA edge continuity, `declick_join`, and clean story/early-stream
  renders.  On a fresh 199-phone story, 0.1.1 produced 1/15/29 detector events
  for yar/kira/mila premium, while 0.1.2 produces 0/0/0; fresh long questions
  (77-79 phones) and early-stream long story also report 0 events, and all 12
  reference story/question/long renders report 0.
- Objective reference check with the same 9-phrase harness and local
  reference captures: 27/27 phrase checks and 33 persona checks pass (DTW max
  2.54/3.11/3.45, frame cosine min 0.647/0.631/0.649, envelope correlation min
  0.992/0.996/0.980 for yar/kira/mila).  Mean F0 range matches references
  (10.01 vs 9.86, 10.90 vs 10.58, 10.29 vs 10.24 semitones; mean median-F0
  offset 0.52/0.93/1.11 st, max 1.90/3.60/2.30 st), and pause counts/mean
  durations stay close across story, question and long-number phrases.  Voice
  pack data is never committed or bundled.

## Verification coverage

- `cargo test --release` runs unit tests (frontend, dictionaries, style,
  polish, resampling, SIMD, neural hooks, C ABI invalid-argument checks) and
  integration tests.  Pack-dependent tests skip with `SKIP:` when
  `LUMEN_VOICES_DIR` or the selected pack is absent.
- With packs installed, integration tests verify streaming/offline equality,
  chunk invariance, cancellation, rate floors and saturation, pack discovery
  invariants (`unit_count >= 2`, valid slices), modal pitch selection on
  `mila`, persona presets, polish length preservation, question contours and
  crackle-detector cleanliness on story and early-stream renders.
- `scripts/make_synthetic_pack.py` generates valid fixture packs from code
  (one short record per printable ASCII symbol) for C ABI smoke tests without
  private data.  `scripts/ffi_c_test.sh` runs `ffi_smoke` on synthetic or real
  packs, and runs the full `ffi_params` matrix when real packs are available.
- `tools/` contains stdlib-only diagnostics for boundary/processed-tail
  crackle, clicks/dips, metallic modulation, roboticity, end-clip detection
  and rate quality.

## Known limitations

- The engine is a unit-selection synthesizer: quality and voice identity come
  from the installed pack.  No voice data is bundled.
- The frontend is not a full morphological analyser; add `stress`/`phones`
  dictionary rules for unusual names and domain words.
- The built-in dictionary carries stress, pronunciation and abbreviation
  rules but no explicit `number` overrides; number spelling is generated by
  the grammar with user `number` directives available as overrides.
- The optional importer supports the archive layouts implemented in
  `converter/`; other legacy layouts require additional import logic.  It
  requires the system `libopus.so.0` runtime for the Opus-coded variant.
- Complete unlabeled groups recovered by inference are fallbacks, not a
  substitute for labelled coverage; dangling single half-unit fragments are
  still skipped.
- Female profile high-frequency brightness residuals relative to the
  reference captures remain (kira/mila MFCC/env p95 were roughly +9-12% in
  0.1.1); 0.1.2 adds edge reflection, de-click joins and prosody tuning but
  does not change the EQ/high-band path.
- Early streaming is opt-in because phrase splitting can shift total duration
  by ~0.3-2.5% versus offline synthesis.
