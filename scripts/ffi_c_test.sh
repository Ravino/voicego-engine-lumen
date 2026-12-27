#!/usr/bin/env bash
# Compile and run the C consumers against the staged staticlib + header.
# Requires dist/lib/liblumen_tts.a and dist/include/lumen_tts.h
# (run scripts/build_ffi.sh first).
#
# Usage: scripts/ffi_c_test.sh [voices_dir] [voice_id]
# Defaults: LUMEN_VOICES_DIR or dist/voice-packs; voice id yar_premium.
#
# tests/c/ffi_smoke.c runs whenever a voice pack (synthetic or real) is present.
# tests/c/ffi_params.c is always compiled/linked; it runs only when real
# voice packs are installed (a synthetic fixture has a tiny corpus), otherwise
# it prints SKIP.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CC="${CC:-cc}"
if ! command -v "$CC" >/dev/null 2>&1; then
    echo "ffi_c_test.sh: C compiler $CC not found; SKIP" >&2
    exit 0
fi
if [ ! -f dist/lib/liblumen_tts.a ] || [ ! -f dist/include/lumen_tts.h ]; then
    echo "ffi_c_test.sh: dist/lib/liblumen_tts.a or dist/include/lumen_tts.h missing; run scripts/build_ffi.sh" >&2
    exit 1
fi
VOICES="${1:-${LUMEN_VOICES_DIR:-dist/voice-packs}}"
VOICE_ID="${2:-yar_premium}"
if [ ! -f "$VOICES/$VOICE_ID/manifest.json" ] && [ ! -f "$VOICES/yar/manifest.json" ]; then
    echo "ffi_c_test.sh: no voice packs under $VOICES; SKIP" >&2
    exit 0
fi

mkdir -p build/ffi
"$CC" -O2 -Wall -Wextra -I dist/include tests/c/ffi_smoke.c \
    dist/lib/liblumen_tts.a -lpthread -ldl -lm -o build/ffi/ffi_smoke
./build/ffi/ffi_smoke "$VOICES" "$VOICE_ID"
"$CC" -O2 -Wall -Wextra -I dist/include tests/c/ffi_params.c \
    dist/lib/liblumen_tts.a -lpthread -ldl -lm -o build/ffi/ffi_params
REAL_PACKS=0
for id in yar kira mila; do
    if [ -f "$VOICES/$id/corpus.pcm" ]; then
        size=$(stat -c %s "$VOICES/$id/corpus.pcm" 2>/dev/null || echo 0)
        if [ "$size" -ge 1000000 ]; then
            REAL_PACKS=1
        fi
    fi
done
if [ "$REAL_PACKS" = 1 ]; then
    ./build/ffi/ffi_params "$VOICES" "${2:-yar}"
else
    echo "ffi_c_test.sh: synthetic/fixture packs only; ffi_params compiled and linked, runtime matrix SKIP (install real packs under LUMEN_VOICES_DIR to run it)" >&2
fi
