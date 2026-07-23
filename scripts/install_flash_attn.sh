#!/usr/bin/env bash
# Install FlashAttention-2 for Wan DiT acceleration (preferred over xformers/SDPA).
#
# Run inside the freeorbit4dtest conda env. Prefers Dao-AILab prebuilt wheels to
# avoid long source builds and cross-device pip cache issues on shared filesystems.
set -euo pipefail

PYTHON="${PYTHON:-python}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.7.4.post1}"

echo "Python: $($PYTHON -c 'import sys; print(sys.executable)')"
TORCH_VER="$($PYTHON -c 'import torch; print(torch.__version__)')"
TORCH_CUDA="$($PYTHON -c 'import torch; print(torch.version.cuda or "")')"
echo "Torch:  ${TORCH_VER} (cuda ${TORCH_CUDA})"

if $PYTHON -c "import flash_attn" 2>/dev/null; then
  echo "flash-attn already installed: $($PYTHON -c 'import flash_attn; print(getattr(flash_attn, \"__version__\", \"?\"))')"
  $PYTHON -c "from diffsynth.models.wan_video_dit import get_wan_attention_backend_name as g; print('Wan backend:', g())"
  exit 0
fi

# Map torch minor -> wheel tag used by Dao-AILab releases.
TORCH_MAJOR_MINOR="$($PYTHON -c 'import torch; v=torch.__version__.split("+")[0].split("."); print(f"{v[0]}.{v[1]}")')"
PY_TAG="$($PYTHON -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
# FreeOrbit4DTest currently uses torch 2.4+cu121; cu12 wheels work for cu121/cu124.
ABI="cxx11abiFALSE"
WHL="flash_attn-${FLASH_ATTN_VERSION}+cu12torch${TORCH_MAJOR_MINOR}${ABI}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"
URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/${WHL}"

ENV_PREFIX="$($PYTHON -c 'import sys; print(sys.prefix)')"
OUTDIR="${FLASH_ATTN_WHEEL_DIR:-${ENV_PREFIX}/tmp_wheels}"
mkdir -p "${OUTDIR}"
WHL_PATH="${OUTDIR}/${WHL}"

echo "Downloading ${URL}"
if ! curl -L --fail -o "${WHL_PATH}" "${URL}"; then
  echo "Prebuilt wheel not found for torch ${TORCH_MAJOR_MINOR}. Falling back to pip source build..."
  MAX_JOBS="${MAX_JOBS:-4}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}" \
    $PYTHON -m pip install --no-build-isolation "flash-attn==${FLASH_ATTN_VERSION}"
else
  echo "Installing ${WHL_PATH}"
  $PYTHON -m pip install --no-deps "${WHL_PATH}"
fi

$PYTHON -c "
import flash_attn
from diffsynth.models.wan_video_dit import get_wan_attention_backend_name
backend = get_wan_attention_backend_name()
print(f'flash-attn {getattr(flash_attn, \"__version__\", \"?\")}')
print(f'Wan DiT attention backend: {backend}')
assert backend.startswith('flash_attn'), f'Expected flash_attn_*, got {backend}'
"
echo "FlashAttention install OK."
