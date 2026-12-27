# Optional local importer (`lumen-convert`)

`lumen-convert` is an optional, locally built helper for users who have
legacy single-file voice archives and the rights to use them.  It is a
separate binary in the workspace (`converter/`); the engine (`lumen-tts` and
`liblumen_tts`) never calls it and works without it.

## Usage

```sh
lumen-convert <archive> <outdir> [--voice yar|kira|mila] [--threads N] [--index-only]
```

- `<archive>` — path to a user-supplied legacy voice archive.
- `<outdir>` — destination pack directory.  The importer writes `index.bin`,
  `corpus.pcm` and (unless `--index-only`) `features.bin`.
- `--voice yar|kira|mila` — frontend profile stored in the index header
  (default `yar`).
- `--threads N` — parallel decode worker count (default: available CPUs capped
  at 8).
- `--index-only` — write only `index.bin` (no corpus decode or feature cache).

After conversion, create a `manifest.json` in `<outdir>` matching the id and
frontend you want (see [PACK_FORMAT.md](PACK_FORMAT.md)), then place the pack
under `LUMEN_VOICES_DIR`.

## Dependencies and scope

The importer links the system Opus decoder library (`libopus.so.0`, the open
Opus codec) for one archive variant; install the `libopus0` package (or your
distribution's equivalent) before building or running the importer.  Another
archive variant is decoded by a clean-room fixed-frame adaptive DPCM decoder
built into the importer.  The importer does not embed or redistribute voice
data, and the resulting pack is user-local data that must not be committed to
this repository.

## Conversion steps

1. Validate and unpage 16 KiB pages with Adler-32 checksums.
2. Locate the unit and segment lists in the archive.
3. Recover per-unit phone symbols from context tuples and unit chains; group
   1-2 contiguous half-units per complete phone and skip dangling single
   half-units.  Complete unlabeled runs are kept as placeholders and their
   symbol is inferred from the sorted, disjoint unit-id ranges of the labeled
   symbols (the nearest range wins); unresolved placeholders are dropped.  The
   importer log reports `inferred=` / `unresolved=` counts.  Inferred records
   are written with `flags |= 8` (bit 3), are excluded from engine
   duration/pitch statistics and voiced counts, get a +5 fallback selection
   penalty, and inherit the previous labeled record's stored feature slot so
   legacy effective feature vectors of all previously labeled records stay
   byte-identical.  Contiguous synthesis links still prefer the historical
   labeled-to-labeled successor paths.  Single half-unit fragments remain
   unselectable because standalone use produces clipped or stuttering
   consonants.
4. Decode the speech section into 22.05 kHz mono signed 16-bit PCM
   (`corpus.pcm`).  Opus-coded archive variants are decoded at 24 kHz with the
   Opus decoder and resampled; the fixed-frame variant is decoded by the
   built-in DPCM decoder.
5. Write a symbol-sorted `index.bin` with context bytes, pitch/voicing bytes,
   durations, PCM offsets, successor links and flags (bit 2 complete group,
   bit 3 inferred symbol), plus the optional `features.bin` acoustic cache.
   The feature cache keeps the legacy effective layout: because the reader
   takes record `i`'s first component from the previously stored slot, each
   inferred record's stored `f7` is set to the last labeled `f7`, leaving all
   labeled effective vectors unchanged.

The engine validates pack manifests, index headers, corpus length and
timestamps when opening a pack; malformed output fails with an error rather
than silently misrendering.
