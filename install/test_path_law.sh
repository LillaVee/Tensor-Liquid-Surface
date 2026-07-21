#!/usr/bin/env bash
# Path-law smoke for install_tensor_surface.sh (no network, no real install).
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)/install_tensor_surface.sh"
fail=0

out=$(bash "$S" --root ./rel-tree 2>&1 || true)
if echo "$out" | grep -q "Relative/local path refused"; then
  echo "PASS relative_refused"
else
  echo "FAIL relative_refused"; fail=1
fi

if bash "$S" --help | grep -q allow-relative-paths; then
  echo "PASS help_flag"
else
  echo "FAIL help_flag"; fail=1
fi

out2=$(bash "$S" 2>&1 || true)
if echo "$out2" | grep -q "Missing --root"; then
  echo "PASS missing_root"
else
  echo "FAIL missing_root"; fail=1
fi

exit "$fail"
