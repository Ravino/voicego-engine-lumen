#!/usr/bin/env bash
# Package a deterministic release bundle for one platform.
#
# Usage: scripts/package_release.sh VERSION PLATFORM TAG [OUTDIR]
#   VERSION  numeric version without leading v (e.g. 0.1.2)
#   PLATFORM linux-amd64 or linux-arm64
#   TAG      release tag (e.g. v0.1.2)
#   OUTDIR   output directory (default: release-assets)
#
# Expects ./scripts/build_ffi.sh to have staged dist/{lib,include,bin}.
set -Eeuo pipefail

VERSION="${1:?version}"
PLATFORM="${2:?platform}"
TAG="${3:-v$VERSION}"
OUTDIR="${4:-release-assets}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for f in dist/lib/liblumen_tts.a dist/lib/liblumen_tts.so \
         dist/include/lumen_tts.h dist/bin/lumen-tts dist/bin/lumen-convert; do
    if [ ! -f "$f" ]; then
        echo "package_release.sh: missing $f (run scripts/build_ffi.sh first)" >&2
        exit 1
    fi
done

STAGE="$ROOT/build/release-stage-$PLATFORM"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/include" "$STAGE/bin" "$STAGE/docs" \
         "$STAGE/dicts" "$STAGE/tools" "$STAGE/configs"

install -m 0644 dist/lib/liblumen_tts.a "$STAGE/lib/liblumen_tts.a"
install -m 0755 dist/lib/liblumen_tts.so "$STAGE/lib/liblumen_tts.so"
install -m 0644 dist/include/lumen_tts.h "$STAGE/include/lumen_tts.h"
install -m 0755 dist/bin/lumen-tts "$STAGE/bin/lumen-tts"
install -m 0755 dist/bin/lumen-convert "$STAGE/bin/lumen-convert"
install -m 0644 README.md CHANGELOG.md LICENSE LICENSE-MIT LICENSE-APACHE "$STAGE/"
install -m 0644 docs/*.md "$STAGE/docs/"
install -m 0644 dicts/*.dict "$STAGE/dicts/"
install -m 0644 tools/*.py tools/stress_suite.txt "$STAGE/tools/"
install -m 0644 configs/example.env configs/lumen-plugin.json "$STAGE/configs/"
printf '%s\n' "$VERSION" > "$STAGE/VERSION"
chmod 0644 "$STAGE/VERSION"

# Normalise timestamps and permissions inside the stage tree.
find "$STAGE" -type d -print0 | xargs -0 chmod 0755
find "$STAGE" -type f ! -perm -u+x -print0 | xargs -0 chmod 0644
find "$STAGE" -type f -perm -u+x -print0 | xargs -0 chmod 0755
find "$STAGE" -print0 | xargs -0 touch -h -d '@0'

(
    cd "$STAGE"
    find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort \
        | while IFS= read -r rel; do printf '%s  %s\n' "$(sha256sum "$rel" | cut -d' ' -f1)" "$rel"; done \
        > SHA256SUMS
    chmod 0644 SHA256SUMS
    touch -d '@0' SHA256SUMS
)

mkdir -p "$OUTDIR"
ARCHIVE="lumen-tts-${VERSION}-${PLATFORM}.tar.gz"
(
    cd "$STAGE"
    find . -mindepth 1 -printf '%P\n' | LC_ALL=C sort \
        | tar --format=gnu --no-recursion --mtime='UTC 1970-01-01' \
              --owner=0 --group=0 --numeric-owner -cf - -T - \
        | gzip -n -9 > "$ROOT/$OUTDIR/$ARCHIVE"
)
(
    cd "$OUTDIR"
    sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
)

RUSTC_VERSION="$(rustc --version 2>/dev/null || echo unknown)"
python3 - "$ROOT/$OUTDIR" "$ARCHIVE" "$VERSION" "$TAG" "$PLATFORM" "$RUSTC_VERSION" "$STAGE" <<'PY'
import hashlib, json, os, sys
outdir, archive, version, tag, platform, rustc, stage = sys.argv[1:]
files = {}
for root, _dirs, names in os.walk(stage):
    for name in sorted(names):
        if name == "SHA256SUMS" and root == stage:
            continue
        path = os.path.join(root, name)
        rel = os.path.relpath(path, stage)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files[rel] = h.hexdigest()
archive_hash = hashlib.sha256(open(os.path.join(outdir, archive), "rb").read()).hexdigest()
manifest = {
    "name": "lumen-tts",
    "version": version,
    "tag": tag,
    "platform": platform,
    "archive": archive,
    "archive_sha256": archive_hash,
    "rustc": rustc,
    "files": dict(sorted(files.items())),
}
path = os.path.join(outdir, f"lumen-tts-{version}-{platform}.manifest.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, sort_keys=True)
    f.write("\n")
PY
echo "packaged:"
ls -l "$OUTDIR"
