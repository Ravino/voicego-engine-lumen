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
   rate changes, WSOLA for time scaling, configurable crossfade/smooth joins,
   voice-calibrated question contours and phrase-final lengthening.  Short
   phones are protected by per-class perceptual duration floors at high rate.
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
- Non-contiguous joins crossfade; pitch-active joins use longer fades to
  prevent audible steps.  Streaming and offline synthesis produce the same
  samples for matching options, independent of chunk size.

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
- `threads` 1/2/4/8 produce identical PCM (deterministic selection).
- Plain cancellation and cancellation before run return `CANCELLED`; chunks
  are full `chunk_samples` except the final partial chunk.
- 48 kHz output preserves duration (ratio 2.1769 = 48000/22050) and uses a
  windowed-sinc resampler.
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

## Verification coverage

- `cargo test --release` runs unit tests (frontend, dictionaries, style,
  polish, resampling, SIMD, neural hooks, C ABI invalid-argument checks) and
  integration tests.  Pack-dependent tests skip with `SKIP:` when
  `LUMEN_VOICES_DIR` or the selected pack is absent.
- With packs installed, integration tests verify streaming/offline equality,
  chunk invariance, cancellation, rate floors and saturation, pack discovery
  invariants (`unit_count >= 2`, valid slices), modal pitch selection on
  `mila`, persona presets, polish length preservation and question contours.
- `scripts/make_synthetic_pack.py` generates valid fixture packs from code
  (one short record per printable ASCII symbol) for C ABI smoke tests without
  private data.  `scripts/ffi_c_test.sh` runs `ffi_smoke` on synthetic or real
  packs, and runs the full `ffi_params` matrix when real packs are available.
- `tools/` contains stdlib-only diagnostics for clicks/dips, metallic
  modulation, roboticity, end-clip detection and rate quality.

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
