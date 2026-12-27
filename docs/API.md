# Engine CLI, C ABI and integration notes

## CLI (`lumen-tts`)

```text
lumen-tts (--voice-dir DIR | [--voices-dir DIR] --voice ID) --text TEXT
          [--out file.wav] [--list-voices] [--dict FILE]... [--dict-dir DIR]...
          [--rate F] [--pitch ST] [--tone F] [--formant F]
          [--brightness DB] [--warmth DB] [--resonance DB] [--breath 0..1]
          [--preset NAME] [--polish F] [--polish-shelf DB]
          [--polish-deess F] [--polish-agc F] [--polish-limiter F]
          [--threads N] [--beam N] [--topk N] [--xf N] [--dur-scale F]
          [--chain-bonus F] [--lookahead-bonus F]
          [--b0-weight F] [--b0-scale F] [--b0-offset F]
          [--feature-join-weight F] [--join-align 0|1]
          [--prosody-scale F] [--micro-jitter F] [--pitch-join-weight F]
          [--out-rate 22050|24000|44100|48000]
          [--enhancer WEIGHTS --enhancer-strength S] [--dsp-smooth F]
          [--early-stream 0|1] [--stream-bench REPS]
          [--no-normalize] [--debug-phones] [--debug-units] [--bench REPS]
```

- Output WAV: 22.05 kHz mono signed 16-bit by default, peak-normalized to
  0.92 unless `--no-normalize`.  `--out-rate 24000|44100|48000` applies a
  windowed-sinc resampler (runtime-dispatched SIMD kernels); duration is
  preserved.
- `--early-stream 1` selects/renders phrase by phrase at pause boundaries
  (>= 90 ms), lowering first-chunk latency on long text; the default selects
  the whole utterance before rendering and matches offline output.  Early
  mode is opt-in because the pause split can change total duration by about
  0.3-2.5% versus offline (commonly < 1% on long text); it does not change
  the output format or rate.  `--stream-bench REPS` prints first-chunk
  p50/p95/max and total latency plus an allocation probe (session setup,
  first chunk, post-first chunks, maximum per chunk).
- `--enhancer WEIGHTS --enhancer-strength S` enables the optional local
  spectral-envelope MLP prototype (`neural.rs`); `--dsp-smooth S` runs the
  classical adjacent-frame comparison smoother.  Both are off by default.
- `--voice ID` resolves a pack in the voices directory by id, name or
  frontend; `--voice-dir` opens a directory containing `index.bin` and
  `corpus.pcm` directly.
- `--list-voices` prints id, name, locale, frontend, version, dir and license
  for the selected voices directory.
- `--preset` values: `neutral` (aliases `none`, `default`), `warm`, `bright`,
  `soft`, `young` (alias `youthful`), `deep`, `radio`, `resonant`, `whisper`,
  `velvet` (alias `smooth`), `warmbreath` (aliases `warm+breath`,
  `warm-breath`, `warm_breath`), `softlow` (aliases `soft+low`, `soft-low`,
  `soft_low`).  Explicit style flags override EQ/formant/breath values, while
  preset rate/pitch offsets (rate 0.94-1.03x, pitch -0.8..+0.2 st) are
  applied on top of `--rate`/`--pitch`.  Presets are voice-calibrated for the
  `yar`, `kira` and `mila` frontend profiles; see `QUALITY.md`.
- `--polish F` (default 1.0; 0 bypasses) controls the final polish stage:
  anti-harsh high shelf, mild de-esser, warm-up-protected downward leveler and
  soft ceiling.  Per-component tuning: `--polish-shelf DB` (default -1.2),
  `--polish-deess F` (0.8), `--polish-agc F` (1.0), `--polish-limiter F`
  (1.0).  Polish is duration-preserving and streaming chunk-independent; use
  `--polish 0` for sample-transparent A/B baselines.
- `--rate` is clamped to `[0.25, 8.0]`.  Requested rates above `4.0` print a
  note and run in floor-limited high-speed mode (effective speedup saturates
  around 3.2-3.4x; see `QUALITY.md`).
- `--bench REPS` runs offline synthesis REPS times and prints average wall
  time, RTF, allocations per repetition and first-run breakdown.
- `--debug-phones` prints frontend symbols/stress/pauses; `--debug-units`
  prints selected records (source duration, flags, chain successor,
  `unit_id0` and `unit_count`).
- `--list-voices` and every synthesis command honor `--voices-dir`, then
  `LUMEN_VOICES_DIR`, then `$XDG_DATA_HOME/voicego/voices` and
  `~/.local/share/voicego/voices`.

## Stable streaming C ABI v1 (`liblumen_tts.so|.a`, `include/lumen_tts.h`)

The stable streaming C ABI v1 is declared in `include/lumen_tts.h` and built
by `scripts/build_ffi.sh` into `dist/lib/liblumen_tts.{a,so}` and
`dist/include/lumen_tts.h` (release bundles place them under `lib/` and
`include/`).  It embeds no voice data, links no third-party TTS library and
the shared library depends only on `libc`, `libm` and `libgcc_s`.  Output is
**mono S16LE PCM** (one channel; `sample_count` counts int16 samples, so bytes
= `2 * sample_count`) delivered through a callback at the negotiated sample
rate (22050 native, or 48000 when requested).

```c
#include "lumen_tts.h"

static int on_pcm(void *ud, const int16_t *samples, size_t count, uint32_t rate) {
    /* samples: count mono S16LE samples at rate; valid only during this call.
       Copy/queue them; return non-zero to stop (run returns CANCELLED). */
    (void)ud; (void)samples; (void)count; (void)rate;
    return 0;
}

char err[512];
lumen_tts_engine *eng = lumen_tts_engine_new(NULL, NULL, err, sizeof err);
char *json = NULL;
if (lumen_tts_list_voices(NULL, &json, err, sizeof err) == LUMEN_TTS_OK) {
    /* JSON array: id/name/language/locale/sample_rate/output_rates/... */
    lumen_tts_string_free(json);
}
lumen_tts_params p;
lumen_tts_params_init(&p);          /* REQUIRED before changing fields */
p.voice = "mila_premium";           /* pack id; NULL/"" = first pack */
p.text = "Сегодня прекрасная погода.";
p.preset = "warm";                  /* or persona; NULL/"" = neutral */
p.rate = 1.0f;
p.pitch_semitones = 0.0f;
p.tone = 1.0f;
p.output_rate = 48000;              /* 0/native 22050, 22050 or 48000 */
p.flags = 0;                        /* opt-in: LUMEN_TTS_PARAM_EARLY_STREAM (0x200) */
p.chunk_samples = 1024;             /* callback chunk, clamp [64,8192] */
lumen_tts_stream *s = lumen_tts_stream_new(eng, &p, err, sizeof err);
if (s) {
    int status = lumen_tts_stream_run(s, on_pcm, NULL, err, sizeof err);
    /* status: LUMEN_TTS_OK / LUMEN_TTS_CANCELLED / LUMEN_TTS_ERR */
    lumen_tts_stream_free(s);
}
lumen_tts_engine_free(eng);
```

Functions:

| function | notes |
|---|---|
| `lumen_tts_abi_version()` | returns `LUMEN_TTS_ABI_VERSION` (1) |
| `lumen_tts_version()`, `lumen_tts_preset_names()` | static NUL-terminated strings |
| `lumen_tts_params_init(params)` | fills v1 defaults: rate 1, tone 1, pitch 0, volume 1, formant 1, neutral style, duration_scale 1.15, chunk_samples 1024 |
| `lumen_tts_engine_new(voices_dir, dict_dir, err, errlen)` | shared read-only engine; `voices_dir=NULL` uses `LUMEN_VOICES_DIR`/XDG default; `dict_dir` optional explicit default overlay: file, directory, or `:`-separated list (relative to cwd; missing path fails here) |
| `lumen_tts_engine_free(engine)` | release; streams retain the engine internally |
| `lumen_tts_list_voices(voices_dir, &json, err, errlen)` | returns JSON array of packs found in `voices_dir` (for example `yar`/`kira`/`mila` and any `*_premium` packs); each object has `id`, `name`, `display_name`, `language` (`ru`), `locale`, `sample_rate` (22050), `output_rates` (`[22050,48000]`), `frontend`, `license`, `provenance`, `dir`; free with `lumen_tts_string_free` |
| `lumen_tts_string_free(s)` | frees JSON strings; NULL is a no-op |
| `lumen_tts_stream_new(engine, &params, err, errlen)` | resolves voice/preset/dict/rate and returns stream or NULL with `err` |
| `lumen_tts_stream_sample_rate(stream)` | negotiated output rate (22050/48000); 0 for NULL |
| `lumen_tts_stream_run(stream, cb, userdata, err, errlen)` | renders once synchronously with S16LE callbacks; returns OK, CANCELLED, or ERR |
| `lumen_tts_stream_cancel(stream)` | atomic, idempotent, callable from another thread while run is active |
| `lumen_tts_stream_free(stream)` | free after run returned (or if never run) |
| `lumen_tts_last_error()` | thread-local error string mirror; never free |

### Parameter reference (stable C ABI v1)

`lumen_tts_params_init(&p)` is **mandatory** before setting fields
(`stream_new` rejects a smaller `struct_size`).  Values are validated in
`stream_new`; finite out-of-range values clamp as listed, while non-finite
(`NaN`/`Inf`) and `<= 0` fall back to defaults for rate/tone/volume unless
noted.  Measurements below are from `tests/c/ffi_params.c` on the `yar` pack
with the sentence «Сегодня прекрасная погода, и мы пойдём гулять в парк после
обеда.» (baseline 4.888 s, 107774 samples at 22050 Hz, RMS 0.1303, peak
0.770, F0 ~103 Hz, 512-sample callbacks).

| field | default | accepted / clamp | recommended | effect and measured change |
|---|---|---|---|---|
| `rate` | 1.0 | finite `<=0`->1.0; clamp `[0.25, 8]` | `[0.25, 4.0]` | Speech rate; 1.0 is natural pace (`duration_scale=1.15`).  Durations: 0.25->19.746 s, 0.5->9.873 (2.02x), 1->4.888, 2->2.496 (1.96x), 3->1.767, 4->1.532 (3.19x), 6->1.446, 8->1.427 (3.43x).  Perceptual phone floors saturate above ~4; no collapse or clipping.  Presets add `rate_scale` 0.94-1.03. |
| `pitch_semitones` | 0 | finite clamp `[-12, 12]` (effective PSOLA range; values beyond clamp) | `[-6, +6]` | Pitch shift, 1 st = `2^(1/12)`, duration preserved (~4.94 s).  Measured F0: -6->73.3, 0->103.0, +6->145.1, +12->199.5 Hz; -12->51.9 Hz via deep-down-shift path.  Additive with tone and preset pitch offsets. |
| `tone` | 1.0 | `<=0`/non-finite->1.0; clamp `[0.5, 2]` | `[0.75, 1.25]` | Voice tone mapped to `(tone-1)*2` semitones around pitch; duration unchanged.  F0: 0.5->96.7, 1.0->103.0, 2.0->114.6 Hz. |
| `volume` | 1.0 | clamp `[0, 4]`; `0` only mutes with `LUMEN_TTS_PARAM_VOLUME_SET`, otherwise `<=0`->1.0 | `[0, 2]` | Linear gain applied at S16 emission, after normalize/DSP/resample.  Below the soft knee exact linear (peak/RMS ratios 0.25/0.5/0.75 match within 2%); above it a smooth exponential ceiling approaches 0.995 (never hard-clips): volume 1.5 peak 0.994/RMS 0.1955, 2.0 peak 0.995/RMS 0.2573.  With flag + 0.0 emits all-zero PCM of identical length. |
| `flags` `NORMALIZE` | off | `0x2` | - | Buffers the utterance and peak-normalizes to 0.92; measured peak 0.91998, same length.  Order: normalize -> `dsp_smooth` -> resample -> renormalize -> `volume` -> soft ceiling. |
| `formant_shift` | 1.0 | clamp `[0.75, 1.35]` | `[0.85, 1.15]` | Formant factor; spectral centroid 368.0 Hz at 0.85 vs 453.7 Hz at 1.15 (base 411.5), same length, voice-calibrated. |
| `brightness_db` | 0.0 | clamp `[-12, 12]` | `[-6, +6]` | High shelf ~4.5 kHz; high-band energy 0.001 at -6 vs 0.008 at +6 (base 0.003); same length. |
| `warmth_db` | 0.0 | clamp `[-12, 12]` | `[-6, +6]` | Low shelf ~250 Hz; low-band energy 0.783 at -6 vs 0.935 at +6 (base 0.868); same length. |
| `resonance_db` | 0.0 | clamp `[-12, 12]` | `[-6, +6]` | Peaking EQ ~2.8 kHz Q1.2; resonance-band energy 0.004 at -6 vs 0.027 at +6 (base 0.011); same length. |
| `breathiness` | 0.0 | clamp `[0, 1]` | `[0, 0.5]` | Band-limited aspiration 300-2500 Hz with slow envelope; spectral flatness 0.094 at 0 vs 0.226 at 0.5; same length. |
| `dsp_smooth` | 0.0 | clamp `[0, 1]` | `[0, 0.5]` | Classical adjacent-frame spectral smoother; `>0` buffers the utterance; RMS difference vs base 0.0026/0.0047/0.0075 at 0.25/0.5/1.0, same length, no artifacts. |
| `duration_scale` | 1.15 | `<=0`/non-finite->1.15; clamp `[0.25, 4]` | `[0.9, 1.5]` | Unit duration scaling, not tempo; subtle and saturates near 1.5: 0.75->4.703 s, 1.15->4.888, 1.3->4.920, 1.5->4.927.  Use `rate` for tempo changes. |
| `preset` / `persona` | neutral | canonical + aliases below; unknown name errors listing available | neutral or calibrated presets | `preset` wins; `persona` is used only when `preset` is NULL/empty.  Canonical (`lumen_tts_preset_names()`): `neutral,warm,bright,soft,young,deep,radio,resonant,whisper,velvet,warmbreath,softlow`.  Aliases: `none`/`default`->neutral, `youthful`->young, `smooth`->velvet, `warm+breath`/`warm-breath`/`warm_breath`->warmbreath, `soft+low`/`soft-low`/`soft_low`->softlow.  All 12 presets render clean (peaks < 1, no hard clips); aliases byte-identical to canonical; a non-neutral style field or its flag bit overrides the preset value. |
| `output_rate` | 0 | `0`/native (22050 for all shipped packs), `22050`, or `48000`; other values error | 22050 or 48000 | 0/native = 22050.  48000 path emits samples at ratio 2.1769 (= 48000/22050), duration preserved via stateful windowed-sinc `StreamResampler` (~16 input-sample lookahead) using the runtime-dispatched SIMD dot-product kernel for interior taps and shared cached sinc tables per rate pair. |
| `flags` `EARLY_STREAM` | off | `0x200` | off; on for long interactive text | Opt-in phrase-wise lazy selection/emission: the first callback is emitted after the first phrase is selected/rendered instead of the whole utterance.  First-chunk latency on long text drops from tens of milliseconds to ~1-4 ms (see `QUALITY.md`), and concurrent cancellation is bounded to one phrase.  Duration may differ ~0.3-2.5% from offline due to phrase/pause splitting; 22050/48000 formats are unchanged.  Off by default keeps normal streaming PCM byte-identical to offline. |
| `chunk_samples` | 0->1024 | clamp `[64, 8192]` | 512-4096 | Max callback samples (final chunk partial); 64/128/256/1024/4096/8192 produce byte-identical PCM; 0->1024, 1->64, 100000->8192; callback count = ceil(samples/chunk). |
| `threads` | 0 (engine default, CPUs capped 8) | `>0` clamped to <= 64 | default or 1-8 | Selection worker threads; 1/2/4/8 produce byte-identical PCM (deterministic). |
| `beam_width` | 0->32 | clamp `[1, 256]` | default 32 | Selection beam width; changes chosen units/lengths deterministically (8/64 tested clean); output differs from base without artifacts. |
| `top_k` | 0->160 | clamp `[1, 1024]` | default 160 | Selection candidate depth; 16/320 tested clean and change selected units. |
| `crossfade_samples` | 0->64 | clamp `[2, 4096]` | default 64 | Crossfade/join length for non-contiguous joins; 8/256 tested clean and alter joins/duration slightly. |

Style parameters (`formant_shift`, `brightness_db`, `warmth_db`,
`resonance_db`, `breathiness`) override the named preset when non-neutral or
when their `LUMEN_TTS_PARAM_{FORMANT,BRIGHTNESS,WARMTH,RESONANCE,BREATH}_SET`
bit is set (flag bits also allow forcing the neutral value back).  Their
neutral defaults mean "inherit preset"; the flag bits force an explicit
value.  Standard pack ids (`yar`, `kira`, `mila` and their `_premium`
variants when installed) render through the same controls; metadata is
discoverable with `lumen_tts_list_voices()`.

### Dictionaries through the C ABI

Resolution order (later layers override earlier; see `DICTIONARY.md` for the
file format and all commands):

1. Built-in `dicts/ru_core.dict` (stress, homographs, phones, abbreviations).
2. Pack-local `dictionary/*.dict` and `dictionary/*.txt` (sorted by name).
3. `LUMEN_DICTIONARY_FILE` (colon-separated files).
4. `LUMEN_DICTIONARY_DIR`, or when unset the default XDG directory
   `$XDG_CONFIG_HOME/voicego/voices` (or `~/.config/voicego/voices`).
5. Explicit C ABI overlay:
   - `lumen_tts_engine_new(..., dict_dir, ...)` provides the engine
     default overlay; or
   - `params.dict_dir` (non-empty) **replaces** the engine default for that
     stream.
   Each `dict_dir` value is one `.dict`/`.txt` file, one directory (sorted
   `*.dict`/`*.txt`), or a colon-separated list applied left-to-right (later
   wins).  Relative paths resolve against the process working directory at
   `engine_new`/`stream_new` time.  Existence is validated immediately;
   missing/non-file-or-dir/malformed explicit paths fail with an error naming
   the path (malformed content also includes file:line).  Built-in/pack/env
   layers are best-effort.

The C ABI matrix renders and compares audio for `stress` (`погода`),
homographs (`stress замок 0 next=стоит`), `phones` (`тест`), `abbrev`
(`АБВ`), `number` (`42`), overriding a built-in abbreviation (`РФ`), a
directory overlay, relative paths, colon-list order (later file wins),
engine-default vs `params.dict_dir` override, and missing/malformed errors.

Semantics and cancellation:

- Default output is raw (not peak-normalized) S16LE from the streaming
  pipeline including the gentle default polish stage (soft ceiling < 1).  Use
  `LUMEN_TTS_PARAM_NORMALIZE` for utterance peak normalization (0.92) or
  `volume` (linear gain, soft-limited above 0.95 full scale) to scale.
  Normalization and non-zero `dsp_smooth` buffer the full utterance before the
  first callback (order: normalize -> DSP -> resample -> renormalize -> volume
  -> S16 soft ceiling), while the default 22050/48000 path streams chunks with
  ~16 input samples of resampler lookahead.  `LUMEN_TTS_PARAM_EARLY_STREAM`
  (flag 0x200) is independent of normalization/DSP buffering: it lowers the
  first *synthesis* callback on long text by selecting/rendering phrase by
  phrase; when normalization, DSP smoothing or a non-default volume envelope
  buffers the whole utterance, those stages still wait for the full phrase
  stream.  The callback S16 scratch buffer inside each stream is reused, so
  normal streaming does not allocate per callback after warm-up.
- A zero `params` struct without `lumen_tts_params_init` is rejected
  (`struct_size` error); missing pack/voice/preset/output rate, bad/unreadable
  explicit dictionary, and callback errors return a descriptive message in
  `err` and `lumen_tts_last_error()`.
- Callbacks emit full `chunk_samples` chunks except the final partial chunk;
  callback return non-zero immediately stops and returns
  `LUMEN_TTS_CANCELLED`.  `lumen_tts_stream_cancel` sets an atomic flag
  checked between synthesis steps and callbacks; cancel before run yields
  CANCELLED with zero callbacks.  A stream may be run at most once.
- Threading: engine handles are shared read-only (mutex-protected cache);
  separate streams render concurrently on separate threads; a stream belongs
  to one run thread, while cancel may be called from any thread.  Free a
  stream only after run returned and no cancel is in flight.
- Build/stage and smoke test from the source tree:

```sh
scripts/build_ffi.sh        # cargo build --release; stages dist/lib/* + dist/include/lumen_tts.h
scripts/ffi_c_test.sh       # compiles/runs tests/c/ffi_smoke.c and tests/c/ffi_params.c against dist/lib/liblumen_tts.a
scripts/stream_bench.sh [voices_dir] [voice] [short_reps] [long_reps]
                            # C ABI streaming latency + cancellation benchmark
```

`tests/c/ffi_smoke.c` checks voice listing, 22050 Hz rendering, callback and
pre-run cancellation, 48000 Hz resampling and error strings.
`tests/c/ffi_params.c` is the end-to-end parameter/dictionary matrix: all
fields above, all six standard pack ids, `params_init` enforcement, chunk
equality and clamps, threads determinism, output-rate ratio, early-stream long
text duration/format and early+48000 Hz checks, presets/aliases/persona,
dictionary file/dir/colon/relative/override/error cases, finite output, and no
hard clipping.  `tests/c/ffi_stream_bench.c` (via `scripts/stream_bench.sh`)
measures first-chunk/total latency p50/p95 for normal vs early streaming at
22050/48000 Hz on short and long text plus callback-issued, callback-return
and concurrent `lumen_tts_stream_cancel` latency.  The Rust ABI tests live in
`engine/src/ffi.rs` (including early-stream duration/format/48k checks); a
separate test verifies normal streaming PCM equals offline PCM
sample-for-sample for matching options.

### Pull-based f32 C ABI

The older pull API remains exported from the same library and header for
existing consumers:

```c
LumenOptions o;
lumen_options_default(&o);
o.preset = "warm";
LumenSession *s = lumen_session_new(voices_dir, "yar", text, &o);
float buf[1024];
for (;;) {
    int n = lumen_session_next(s, buf, 1024);
    if (n < 0) { /* lumen_last_error() */ break; }
    if (n == 0) break;
    /* consume n mono f32 samples at lumen_session_sample_rate(s) */
}
lumen_session_free(s);
```

It returns raw mono f32 PCM at the native rate (not peak-normalized) and
includes pack listing (`lumen_list_packs` returning `{packs,errors}`),
`lumen_last_error`, `lumen_string_free` and `lumen_session_*`.  The pull API
shares the same voice-pack loading, dictionaries and preset/style pipeline as
the streaming ABI.

## Rust library (`liblumen_tts.rlib`, source in `engine/`)

Main modules: `frontend` (Russian G2P/prosody), `dict`, `pack`, `voice`
(index/corpus reader), `select` (parallel beam Viterbi), `psola`
(TD-PSOLA/WSOLA), `style` (formant/EQ/breath, voice-calibrated presets),
`polish` (streaming final shelf/de-esser/leveler/soft ceiling), `pipeline`
(streaming session, rate floors, voice-calibrated question contour,
cancellation), `audio`, `resample` (windowed-sinc output-rate conversion),
`simd` (AVX2/SSE2/NEON runtime dispatch), `neural` (optional spectral-envelope
enhancer and DSP baseline), `capi` (pull API) and `ffi` (stable streaming C
ABI v1).

`SynthesisSession::next_chunk_into(&mut out, max_samples)` appends into a
caller-owned buffer using bounded scratch; `drain_all()` produces offline
audio.  Offline `synthesize_text` honors `SynthConfig::output_rate`,
`enhancer_path` / `enhancer_strength`, `dsp_smooth` and `early_stream`.

The Rust crate has no crates.io dependencies.  The optional importer
(`converter/`) links the system `libopus.so.0` library for one archive
variant; the engine library never links it.
