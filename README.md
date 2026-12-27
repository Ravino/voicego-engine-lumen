# lumen-tts

**lumen** is an independent Russian speech synthesis engine written in Rust.
It combines a Russian text frontend (G2P, stress, number/date/time grammar),
unit selection over external voice packs, TD-PSOLA/WSOLA synthesis, timbre
controls, a bounded-latency streaming path and a stable v1 C ABI.  The crate
has no external dependencies and ships no voice data: voices are loaded from
user-supplied packs in the open `voicego-voice-pack` manifest format.

The Rust crate is `lumen-tts`; the C ABI library is `liblumen_tts` with the
header `include/lumen_tts.h` (ABI version 1).  The project is dual-licensed
under MIT OR Apache-2.0.

## Features

- Russian frontend: stress dictionary, homographs, pronunciation exceptions,
  abbreviations, number/date/time/percentage grammar and punctuation pauses;
  no external G2P library is used.
- Voice packs: `yar` (male), `kira` (female) and `mila` (female), each with an
  optional `_premium` variant (`yar_premium`, `kira_premium`, `mila_premium`).
  Packs are discovered from a user voices directory; no pack data is stored in
  this repository.
- Unit selection: parallel unary scoring with context/duration/pitch costs and
  a beam Viterbi search with source-chain continuation bonuses.
- Synthesis: TD-PSOLA pitch/time scaling with reflected OLA edges, WSOLA time
  scaling, de-click and crossfade joins, runtime-dispatched SIMD kernels
  (`AVX2`/`SSE2`/`NEON` with scalar fallback).
- Timbre controls: 12 calibrated presets (`neutral`, `warm`, `bright`, `soft`,
  `young`, `deep`, `radio`, `resonant`, `whisper`, `velvet`, `warmbreath`,
  `softlow`), formant shift, 3-band EQ, breathiness, rate, pitch and tone.
- Streaming session API with cancellation and chunk-size-invariant output;
  optional 22.05 kHz / 48 kHz output via cached windowed-sinc resampling with
  runtime-dispatched SIMD kernels; opt-in phrase-wise early streaming
  (`LUMEN_TTS_PARAM_EARLY_STREAM`, flag `0x200`) for low first-chunk latency
  on long text.
- Stable C ABI v1 (`lumen_tts.h`): S16LE callbacks, engine/stream handles,
  JSON voice listing, parameter validation, thread-safe cancellation and a
  reusable callback scratch buffer.
- Built-in Russian core dictionary (`dicts/ru_core.dict`) plus pack-local and
  user dictionary layers.

## Build and test

Use a Rust 1.80+ toolchain (there are no crates.io dependencies):

```sh
cargo build --release
cargo test --release
cargo fmt --all -- --check
cargo clippy --all-targets
```

All unit, synthetic and C ABI compile/validation tests run without voice
packs.  Pack-dependent tests read `$LUMEN_VOICES_DIR` and skip with a clear
`SKIP:` message when it is unset or a required pack is absent.  To run the
full suite locally, point `LUMEN_VOICES_DIR` at a directory containing
installed packs:

```sh
LUMEN_VOICES_DIR=$HOME/.local/share/voicego/voices cargo test --release -- --nocapture
```

## C ABI and embedding

The build script stages the C ABI library, header, CLI and optional importer:

```sh
./scripts/build_ffi.sh          # cargo build --release; stages dist/{lib,include,bin}
python3 scripts/make_synthetic_pack.py build/ci-voices
./scripts/ffi_c_test.sh build/ci-voices yar_premium
```

`tests/c/ffi_smoke.c` verifies voice listing, 22.05 kHz rendering, callback
and pre-run cancellation, 48 kHz resampling and error strings using either
synthetic fixture packs or real packs.  `tests/c/ffi_params.c` is compiled and
linked in every run and run against real packs when present (the
synthetic fixture prints `SKIP` for the full parameter matrix); it covers the
early-stream flag and early+48 kHz long-text checks.  `scripts/stream_bench.sh`
builds and runs `tests/c/ffi_stream_bench.c`, measuring first-chunk/total
latency p50/p95 for normal vs early streaming at 22050/48000 Hz and
cancellation latency.

The stable ABI exports an opaque engine handle, one stream handle per
synthesis, JSON voice metadata, a callback-based mono S16LE PCM path, preset /
rate / pitch / volume / style parameters, error strings and cancellation.
The same library also keeps the pull-based f32 API (`lumen_session_*`) for
existing consumers.  All entry points are panic-guarded.  The shared library
links only `libc`, `libm` and `libgcc_s`.

## Voice packs and quick start

A voice pack is a directory with `manifest.json`, `index.bin`, `corpus.pcm`
and optional `features.bin` and `dictionary/`.  Install packs under a voices
root and render:

```sh
export LUMEN_VOICES_DIR=$HOME/.local/share/voicego/voices
lumen-tts --list-voices
lumen-tts --voice yar --text "Привет! Это проверка." --out out.wav
lumen-tts --voice kira --text "Сегодня хорошая погода?" --preset warm --out kira.wav
lumen-tts --voice mila_premium --text "Один, два, три." --out-rate 48000 --out mila.wav
```

The voices root is chosen in this order: `--voices-dir`, `LUMEN_VOICES_DIR`,
`$XDG_DATA_HOME/voicego/voices`, then `~/.local/share/voicego/voices`.
`--voice` accepts a pack id; `--voice-dir DIR` opens a directory containing
`index.bin`/`corpus.pcm` directly.  See [docs/PACK_FORMAT.md](docs/PACK_FORMAT.md)
for the manifest and binary layout.

Voice data is never included in this repository or in release bundles.  End
users are responsible for the rights to the packs and archives they use.  The
optional local importer `lumen-convert` ([docs/CONVERTER.md](docs/CONVERTER.md))
is not called by the engine at runtime; it infers complete unlabeled allophone
groups conservatively and flags them as selection fallbacks.

## CLI

```text
lumen-tts (--voice-dir DIR | [--voices-dir DIR] --voice ID) --text TEXT
          [--out FILE.wav] [--list-voices] [--dict FILE]... [--dict-dir DIR]...
          [--rate F] [--pitch ST] [--tone F] [--formant F]
          [--brightness DB] [--warmth DB] [--resonance DB] [--breath 0..1]
          [--preset NAME] [--polish F] [--polish-shelf DB]
          [--polish-deess F] [--polish-agc F] [--polish-limiter F]
          [--threads N] [--beam N] [--topk N] [--xf N] [--dur-scale F]
          [--out-rate 22050|24000|44100|48000] [--dsp-smooth F]
          [--early-stream 0|1] [--stream-bench REPS] [--bench REPS]
          [--no-normalize] [--debug-phones] [--debug-units]
```

Default output is a mono signed 16-bit WAV at 22.05 kHz, peak-normalized to
0.92 unless `--no-normalize`.  `--early-stream 1` lowers first-chunk latency
on long text by selecting/rendering phrase by phrase; it is opt-in because
phrase splitting can change duration by ~0.3-2.5% (common < 1% long text).
`--rate` is clamped to `[0.25, 8.0]`; values above 4.0 run in floor-limited
high-speed mode (effective speed saturates around 3.2-3.5x).  See
[docs/API.md](docs/API.md) for the complete option, C ABI and parameter
reference.

## Dictionaries

The engine embeds `dicts/ru_core.dict` (4,277 stressed words, 202 contextual
homograph rules for 27 words, 33 pronunciation exceptions, 61 abbreviation
expansions) and layers pack and user dictionaries on top.  User layers are
loaded from `LUMEN_DICTIONARY_FILE`, `LUMEN_DICTIONARY_DIR`,
`$XDG_CONFIG_HOME/voicego/voices` (or `~/.config/voicego/voices`) and CLI
`--dict`/`--dict-dir`.  See [docs/DICTIONARY.md](docs/DICTIONARY.md) for the
file format and override order.

## Layout

- `engine/` — `lumen-tts` Rust crate (frontend, selection, synthesis, C ABI).
- `converter/` — optional local importer `lumen-convert` for user-supplied
  legacy voice archives.
- `include/lumen_tts.h` — stable C ABI v1 header.
- `dicts/` — built-in core dictionary and example dictionary overlays.
- `docs/` — API, dictionary, pack format, importer and quality notes.
- `scripts/`, `tests/c/`, `tools/` — build/stage/package scripts, C ABI
  tests, synthetic fixture generator and audio diagnostics (including
  `tools/crackle_detect.py` for boundary/processed-tail click detection).
- `configs/` — example environment and plugin configuration.

## Release notes

See [CHANGELOG.md](CHANGELOG.md) and [docs/QUALITY.md](docs/QUALITY.md).

## License

MIT OR Apache-2.0.  See `LICENSE`, `LICENSE-MIT` and `LICENSE-APACHE`.
