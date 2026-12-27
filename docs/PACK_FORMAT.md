# Voice pack format and discovery

A voice pack is a directory containing a `manifest.json`, an open index, a PCM
corpus and optionally an acoustic feature cache and a `dictionary/` directory.
The engine ships with zero voice data; packs are loaded from the user voices
directory:

1. `--voices-dir DIR` (CLI) or explicit `voices_dir` (C API), otherwise
2. `LUMEN_VOICES_DIR`, otherwise
3. `$XDG_DATA_HOME/voicego/voices` (default
   `~/.local/share/voicego/voices`).

## Directory layout

```text
<pack>/
  manifest.json          required, UTF-8 flat JSON object
  index.bin              open unit index (VGTTSIX1)
  corpus.pcm             signed 16-bit little-endian mono PCM corpus
  features.bin           optional acoustic continuity cache (VGTTSF01)
  dictionary/            optional pack dictionary files (*.dict, *.txt)
```

Example `manifest.json`:

```json
{
  "format": "voicego-voice-pack",
  "format_version": 1,
  "id": "yar",
  "name": "Lumen Yar",
  "locale": "ru-RU",
  "frontend": "yar",
  "index": "index.bin",
  "corpus": "corpus.pcm",
  "dictionary": "dictionary",
  "sample_rate": 22050,
  "license": "User-supplied voice pack - not for redistribution",
  "provenance": "Locally imported from a user-supplied voice archive"
}
```

Fields:

| field | required | meaning |
|---|---|---|
| `format` | yes | must be `voicego-voice-pack` |
| `format_version` | yes | must be `1` |
| `id` | yes | unique pack id; selected by `--voice` and listed by `--list-voices` |
| `name` | yes | display name |
| `frontend` | no | Russian frontend profile: `yar`, `kira` or `mila`; defaults from `id` if recognised |
| `index` | no | index file name (default `index.bin`) |
| `corpus` | no | PCM file name (default `corpus.pcm`) |
| `dictionary` | no | pack dictionary subdirectory (default `dictionary`) |
| `locale` | no | informational, e.g. `ru-RU` |
| `sample_rate` | no | if present must match the index sample rate (currently 22050) |
| `license`, `provenance` | no | informational strings returned by list/tools |

Malformed manifests in directories that contain a `manifest.json` are
returned as errors while valid packs remain usable.  Unknown extra fields are
preserved and ignored.  `sample_rate` and corpus length are validated against
the index and file size when the pack is opened.

The standard pack ids are `yar` (male), `kira` (female) and `mila` (female),
with optional `yar_premium`, `kira_premium` and `mila_premium` variants.  The
frontend profile is selected from `frontend`; any pack id can use any of the
three profiles.

## Optional acoustic cache (`features.bin`, VGTTSF01)

The optional local importer writes this cache beside `index.bin` when decoding
a corpus.  It is optional: if absent, selection uses a zero acoustic feature
penalty.  All integers are little-endian:

```text
offset  size     field
0       8        magic "VGTTSF01"
8       4        version (1)
12      8        n (must equal index n_groups)
20      4        dim (must be 8)
24      8*4*n    f32 feature vectors, one per record in index order
```

Features per record: log RMS, zero-crossing rate, diff-energy ratio, <400 Hz
energy share, 400-2500 Hz share, crest factor, onset head/tail log ratio,
second-diff ratio.  The engine validates magic/version/n/dim and ignores a
malformed cache safely.

## Open index (`index.bin`, VGTTSIX1)

All integers are little-endian.

```text
offset  size     field
0       8        magic "VGTTSIX1"
8       4        version (1)
12      4        sample_rate (22050)
16      4        voice_kind (0 yar, 1 kira, 2 mila)
20      4        reserved
24      8        nsamples (PCM frames in corpus)
32      8        n_groups (records)
40      1024     256 x u32 record counts per symbol byte
1064    32*n     records, sorted by symbol byte (ranges given by counts)
```

Each 32-byte record:

```text
u8  sym          engine phone symbol byte
u8  b0           source pitch log/period byte (0 = unvoiced/unknown)
u8  b1           secondary pitch/voicing byte
u8  flags        bit0 voiced, bit1 has_next, bit2 unit_count >= 2, bit3 inferred symbol
u8  l1, r1       immediate left/right phone contexts (or '#' boundary)
u8  l2, r2       outer left/right phone contexts
u32 pcm_start    start frame in corpus.pcm
u32 n_samples    slice length in frames
u32 dur_ticks    source duration ticks (converted to frames at 441/200 samples/tick)
u32 next_group   chain successor record index, 0xFFFFFFFF = none
u32 unit_id0     first source half-unit id
u32 unit_count   complete half-units in this record (>= 2 for selectable records)
```

Records are complete phone units; the importer skips dangling one-half runs at
chain boundaries (`unit_count < 2`).  Complete groups whose symbol label was
missing are recovered by nearest labeled unit-id range and written with
`flags` bit 3; the engine excludes them from duration/pitch statistics and
voiced counts, penalizes them as fallbacks (+5 cost), and otherwise treats
them as normal selectable complete units.  Corpus audio is 22.05 kHz mono
signed 16-bit PCM; a slice must satisfy `pcm_start + n_samples <= nsamples`.
The engine maps records to runtime-selected units with chain-continuation
scoring, context/duration/pitch costs and a beam Viterbi search.

## Local importer

`lumen-convert` is a separate local binary; it is never called by the engine
at runtime.  It converts a user-supplied legacy single-file voice archive into
the open index, corpus and feature cache described above.  One archive variant
uses the system Opus decoder (`libopus`, open codec); the importer also
contains a self-contained clean-room decoder for another archive variant.  The
importer ships no voice data and contains no third-party engine code.  End
users are responsible for having the rights to the archives they convert.  See
[CONVERTER.md](CONVERTER.md).
