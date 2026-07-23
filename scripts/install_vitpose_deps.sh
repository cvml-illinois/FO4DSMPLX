#!/bin/bash
# Install official ViTPose runtime/build dependencies for FreeOrbit4DTest.
#
# Follows the official ViTPose install flow as closely as possible:
#   1. install compatible MMCV
#   2. install timm==1.0.14 and einops
#   3. install the vendored ViTPose repo in editable mode
#
# Usage:
#   source scripts/use_freeorbit4d_env.sh
#   bash scripts/install_vitpose_deps.sh
#
# Optional env overrides:
#   MMCV_SPEC=mmcv==1.4.8
#   MMCV_ROOT=/abs/path/to/mmcv-v1.4.8
#   TORCH_CUDA_ARCH_LIST=8.6

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
VITPOSE_ROOT="${PROJECT_ROOT}/third_party/ViTPose"
MMCV_SPEC="${MMCV_SPEC:-mmcv==1.4.8}"
MMCV_ROOT="${MMCV_ROOT:-${PROJECT_ROOT}/third_party/mmcv-v1.4.8}"

ensure_torch() {
    if ! python -c "import torch" >/dev/null 2>&1; then
        echo "ERROR: PyTorch is not installed in the active environment."
        echo "  source scripts/use_freeorbit4d_env.sh"
        exit 1
    fi
}

ensure_setuptools_compat() {
    python - <<'PY'
try:
    import pkg_resources  # noqa: F401
    import setuptools
except Exception:
    raise SystemExit(1)

def version_tuple(text):
    out = []
    for chunk in text.split('.'):
        digits = ''.join(ch for ch in chunk if ch.isdigit())
        if digits:
            out.append(int(digits))
    return tuple(out)

ver = version_tuple(setuptools.__version__)
ok = ver < (81,)
print(f"  setuptools: {setuptools.__version__} ({'compatible' if ok else 'too new'})")
raise SystemExit(0 if ok else 1)
PY
}

ensure_cuda_arch_list() {
    if [[ -n "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local cap
        cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || true)"
        if [[ "${cap}" =~ ^[0-9]+\.[0-9]+$ ]]; then
            export TORCH_CUDA_ARCH_LIST="${cap}"
            echo "  TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} (from nvidia-smi)"
            return
        fi
    fi
    # Delta gpuA40x4 fallback.
    export TORCH_CUDA_ARCH_LIST="8.6"
    echo "  TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} (A40 fallback)"
}

compatible_mmcv_installed() {
    python - <<'PY'
try:
    import mmcv
except Exception:
    raise SystemExit(1)

def digit_version(version_str):
    out = []
    for chunk in version_str.split('.'):
        if chunk.isdigit():
            out.append(int(chunk))
        elif 'rc' in chunk:
            base, rc = chunk.split('rc')
            out.append(int(base) - 1)
            out.append(int(rc))
    return tuple(out)

ver = digit_version(mmcv.__version__)
ok = digit_version('1.3.8') <= ver <= digit_version('1.5.0')
print(f"  mmcv: {mmcv.__version__} ({'compatible' if ok else 'incompatible'})")
raise SystemExit(0 if ok else 1)
PY
}

echo "============================================================"
echo " ViTPose dependency install"
echo "============================================================"
echo " Python:   $(command -v python) ($(python -V 2>&1))"
echo " ViTPose:  ${VITPOSE_ROOT}"
echo " MMCV:     ${MMCV_SPEC}"
echo " MMCV src: ${MMCV_ROOT}"
echo "============================================================"

if [[ ! -d "${VITPOSE_ROOT}/.git" ]]; then
    echo "ERROR: vendored ViTPose repo not found at ${VITPOSE_ROOT}"
    echo "  Re-run after the repo is present under third_party/ViTPose."
    exit 1
fi

ensure_torch
ensure_cuda_arch_list

echo ""
echo "Installing base Python requirements ..."
python -m pip install --upgrade pip wheel
if ensure_setuptools_compat; then
    echo "Keeping existing setuptools."
else
    echo "Installing setuptools<81 for legacy MMCV compatibility ..."
    python -m pip install "setuptools<81"
fi
python -m pip install cython packaging addict pillow pyyaml "yapf<0.41"
# ViTPose still imports timm.models.layers, while SMPLest-X imports timm.layers.
# timm>=1.x keeps the former as a deprecated compatibility path while providing
# the newer timm.layers module required by SMPLest-X.
python -m pip install "timm==1.0.14" einops
# Required by vendored mmpose dataset/inference imports (often missing after partial installs).
python -m pip install xtcocotools munkres json_tricks

echo ""
if compatible_mmcv_installed; then
    echo "Skipping MMCV build; compatible version already installed."
else
    echo "Installing compatible plain MMCV from source checkout ..."
    echo "  Using MMCV_WITH_OPS=0 to avoid custom-op builds."
    if [[ ! -d "${MMCV_ROOT}/.git" ]]; then
        git clone --branch v1.4.8 --depth 1 https://github.com/open-mmlab/mmcv.git "${MMCV_ROOT}"
    fi
    (
        cd "${MMCV_ROOT}"
        MMCV_WITH_OPS=0 python setup.py install
    )
fi

echo ""
echo "Installing vendored ViTPose in editable mode ..."
PIP_USE_PEP517=0 python -m pip install --no-build-isolation -e "${VITPOSE_ROOT}"

echo ""
echo "Verifying imports ..."
python - <<'PY'
import importlib
mods = ('mmcv', 'mmpose', 'json_tricks', 'munkres', 'xtcocotools', 'timm', 'einops')
missing = [name for name in mods if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing packages after install: {', '.join(missing)}")

import mmcv
import mmpose
import timm
import timm.layers
import timm.models.layers
print(f"  mmcv:   {mmcv.__version__}")
print(f"  mmpose: {mmpose.__version__}")
print(f"  timm:   {timm.__version__}")
print("  json_tricks: OK")
print("  munkres:     OK")
print("  xtcocotools: OK")
print("  timm.layers: OK")
print("  timm.models.layers: OK")
print("  einops:      OK")
PY

echo ""
echo "Checkpoint setup:"
echo "  1. Download the official ViTPose++-H checkpoint."
echo "  2. Split it inside third_party/ViTPose:"
echo "       cd third_party/ViTPose"
echo "       python tools/model_split.py --source /path/to/original_checkpoint.pth --target ../../checkpoints/vitpose"
echo "  3. Put the split output at:"
echo "       checkpoints/vitpose/coco.pth"
echo ""
echo "Then run:"
echo "  bash scripts/run_vitpose_pass1_align.sh --config ${CONFIG}"
echo ""
echo "Done."
