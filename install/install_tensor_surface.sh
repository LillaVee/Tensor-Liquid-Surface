#!/usr/bin/env bash
# Livewire Tensor Liquid Surface — Linux installer
# Absolute install/work roots by default. Relative paths require --allow-relative-paths.
set -euo pipefail

ATTRIB="© 2026 Jeremy Harford & Lilian Harford"
ROOT=""
ALLOW_RELATIVE=0
SKIP_SMOKE=0
WHEELS_DIR=""

usage() {
  cat <<'EOF'
Usage:
  install_tensor_surface.sh --root /absolute/path/to/TensorSurfaceRoot [options]

Required:
  --root PATH          Tensor Surface tree (must contain .tensor_surface_root)

Options:
  --allow-relative-paths   Opt-in: accept a relative --root (resolved from cwd).
                           Default: refuse non-absolute roots.
  --wheels-dir PATH        Directory with tu_gemm / ternary_alu manylinux wheels
  --skip-smoke             Skip import/matmul smoke at end
  -h, --help               Show this help

Path law: full (absolute) paths are required unless --allow-relative-paths is set.
EOF
}

is_absolute() {
  case "$1" in
    /*) return 0 ;;
    *) return 1 ;;
  esac
}

fail() {
  echo "" >&2
  echo "ERROR: $1" >&2
  if [[ -n "${2:-}" ]]; then
    echo "HOW TO FIX: $2" >&2
  fi
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)
      ROOT="${2:-}"
      shift 2
      ;;
    --allow-relative-paths)
      ALLOW_RELATIVE=1
      shift
      ;;
    --wheels-dir)
      WHEELS_DIR="${2:-}"
      shift 2
      ;;
    --skip-smoke)
      SKIP_SMOKE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "Unknown argument: $1" "Run with --help."
      ;;
  esac
done

echo "$ATTRIB"
echo "Livewire Tensor Liquid Surface — Linux installer"
echo ""

[[ -n "$ROOT" ]] || fail "Missing --root" "Pass an absolute path, e.g. --root /home/you/TensorSurface"

if ! is_absolute "$ROOT"; then
  if [[ "$ALLOW_RELATIVE" -ne 1 ]]; then
    fail "Relative/local path refused: $ROOT" \
      "Re-run with an absolute --root, or explicitly opt in with --allow-relative-paths"
  fi
  ROOT="$(cd -- "$ROOT" && pwd)"
else
  ROOT="$(cd -- "$ROOT" && pwd)"
fi

if [[ -n "$WHEELS_DIR" ]]; then
  if ! is_absolute "$WHEELS_DIR"; then
    if [[ "$ALLOW_RELATIVE" -ne 1 ]]; then
      fail "Relative/local --wheels-dir refused: $WHEELS_DIR" \
        "Pass an absolute --wheels-dir, or add --allow-relative-paths"
    fi
  fi
  WHEELS_DIR="$(cd -- "$WHEELS_DIR" && pwd)"
fi

MARKER="$ROOT/.tensor_surface_root"
[[ -f "$MARKER" ]] || fail "Not a Tensor Surface root (missing .tensor_surface_root): $ROOT" \
  "Point --root at the tree that contains API/ and livewire/."

echo "Root (absolute): $ROOT"
export WET_TENSOR_ROOT="$ROOT"
export PYTHONPATH="$ROOT"

cd "$ROOT"
if [[ ! -d .venv ]]; then
  python3.12 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip
python -m pip install numpy "maturin>=1.4,<2"
python -m pip install -e API

shopt -s nullglob
if [[ -n "$WHEELS_DIR" ]]; then
  TU=( "$WHEELS_DIR"/tu_gemm-*-manylinux*.whl )
  TA=( "$WHEELS_DIR"/ternary_alu-*-manylinux*.whl )
  [[ ${#TU[@]} -gt 0 && ${#TA[@]} -gt 0 ]] || fail "Missing manylinux wheels in $WHEELS_DIR" \
    "Provide tu_gemm and ternary_alu manylinux wheels, or omit --wheels-dir to use in-tree wheels / source build."
  echo "Installing manylinux wheels from --wheels-dir: ${TU[0]} ; ${TA[0]}"
  python -m pip install --force-reinstall "${TU[0]}" "${TA[0]}"
else
  # Prefer checked-in manylinux wheels next to the Windows artifacts.
  TU=( "$ROOT"/livewire/exclusive_tu/compiled_gemm/native/dist/tu_gemm-*-manylinux*.whl )
  TA=( "$ROOT"/wheels/ternary_alu-*-manylinux*.whl )
  if [[ ${#TU[@]} -gt 0 && ${#TA[@]} -gt 0 ]]; then
    echo "Installing checked-in manylinux wheels: ${TU[0]} ; ${TA[0]}"
    python -m pip install --force-reinstall "${TU[0]}" "${TA[0]}"
  else
    [[ -d "$ROOT/livewire/exclusive_tu/compiled_gemm/native" ]] || fail "Missing compiled_gemm/native" \
      "Use a full Tensor tree or pass --wheels-dir."
    [[ -f "$ROOT/owned/ternary_alu/Cargo.toml" ]] || fail "Missing owned/ternary_alu Rust sources" \
      "Linux needs Rust sources, checked-in manylinux wheels, or --wheels-dir."
    echo "No in-tree manylinux wheels found; building from source (maturin)."
    ( cd "$ROOT/livewire/exclusive_tu/compiled_gemm/native" && maturin develop --release )
    ( cd "$ROOT/owned/ternary_alu" && maturin develop --release )
  fi
fi
shopt -u nullglob

if [[ "$SKIP_SMOKE" -eq 0 ]]; then
  python -c "import tensor_surface as ts; tu=ts.boot(); print(ts.attribution()); tu.close()"
  python -c "import ternary_alu as ta; print('verdict', ta.verdict(8,1,2))"
  python -c "import tu_gemm; print('cuda_available', tu_gemm.cuda_available())"
fi

echo ""
echo "INSTALL_OK root=$WET_TENSOR_ROOT"
echo "Remember: export WET_TENSOR_ROOT and PYTHONPATH to this absolute root in new shells."
