#!/usr/bin/env bash
# Stage dual executables: keep atomizer and copy Charge Linux Raybeam
# Run after: cargo build --release --bin atomizer
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${1:-release}"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/atomizer/target}/$PROFILE"
SRC="$TARGET_DIR/atomizer"
[[ -f "$SRC" ]] || { echo "Missing $SRC — build with: cargo build --$PROFILE --bin atomizer" >&2; exit 1; }
DIST="$ROOT/dist"
mkdir -p "$DIST"
cp -f "$SRC" "$DIST/atomizer"
cp -f "$SRC" "$DIST/Charge Linux Raybeam"
chmod +x "$DIST/atomizer" "$DIST/Charge Linux Raybeam"
echo "STAGED $DIST/atomizer"
echo "STAGED $DIST/Charge Linux Raybeam"
