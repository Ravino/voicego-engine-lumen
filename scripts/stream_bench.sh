#!/usr/bin/env bash
# Compile and run the C ABI streaming latency benchmark against the staged
# staticlib/header.  Usage: scripts/stream_bench.sh [voices_dir] [voice] [short_reps] [long_reps]
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CC="${CC:-cc}"
VOICES="${1:-${LUMEN_VOICES_DIR:-dist/voice-packs}}"
VOICE="${2:-yar_premium}"
SHORT_REPS="${3:-25}"
LONG_REPS="${4:-15}"
if [ ! -f dist/lib/liblumen_tts.a ] || [ ! -f dist/include/lumen_tts.h ]; then
    echo "stream_bench.sh: dist staticlib/header missing; run scripts/build_ffi.sh" >&2
    exit 1
fi
mkdir -p build/ffi
"$CC" -O2 -Wall -Wextra -I dist/include tests/c/ffi_stream_bench.c \
    dist/lib/liblumen_tts.a -lpthread -ldl -lm -o build/ffi/ffi_stream_bench
./build/ffi/ffi_stream_bench "$VOICES" "$VOICE" "$SHORT_REPS" "$LONG_REPS"
