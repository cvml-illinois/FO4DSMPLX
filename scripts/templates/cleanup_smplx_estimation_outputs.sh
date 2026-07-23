#!/usr/bin/env bash
# Remove SMPL-X estimation artifacts so a fresh SMPLest-X / WHAC run can overwrite them.
#
# Keeps: prepared frame images/masks, monocular lift, world alignment, global BG/camera,
#        rendering outputs, arc trajectory JSONs.
#
# Removes: per-frame smplx/* fits, clip-level smplx/ artifacts (shared beta, canonical preview),
#          WHAC cache. Preserves smplx/mode_compare/ archives from prior mode runs.
#
# Usage:
#   bash scripts/templates/cleanup_smplx_estimation_outputs.sh --scene breakdance
#   bash scripts/templates/cleanup_smplx_estimation_outputs.sh --config configs/scenes/waves.yaml

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; CONFIG="configs/scenes/${SCENE}.yaml"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        -h|--help)
            sed -n '1,14p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[[ -n "${CONFIG}" && -f "${CONFIG}" ]] || {
    echo "ERROR: pass --scene <name> or --config <yaml>"
    exit 1
}

read -r PREPARED <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
print(Config("${CONFIG}").get("project.output_prepared"))
PY
)"

echo "============================================================"
echo " Cleanup SMPL-X estimation outputs"
echo "============================================================"
echo " Config:   ${CONFIG}"
echo " Prepared: ${PREPARED}"
echo "============================================================"

if [[ ! -d "${PREPARED}" ]]; then
    echo "Prepared dir not found (nothing to clean): ${PREPARED}"
    exit 0
fi

echo "Removing per-frame SMPL-X fit artifacts under ${PREPARED}"
find "${PREPARED}" -type f \( \
    -name '*_smplx_raw.npz' -o \
    -name '*_smplx.npz' -o \
    -name '*_smplx.ply' \
\) ! -path '*/smplx/mode_compare/*' -print -delete

if [[ -d "${PREPARED}/outputs" ]]; then
    echo "Removing nested accidental outputs tree: ${PREPARED}/outputs"
    rm -rf "${PREPARED}/outputs"
fi

if [[ -d "${PREPARED}/smplx" ]]; then
    echo "Removing clip-level SMPL-X artifacts under ${PREPARED}/smplx (keeping mode_compare/)"
    find "${PREPARED}/smplx" -mindepth 1 -maxdepth 1 \
        ! -name 'mode_compare' \
        ! -name 'debug' \
        -exec rm -rf {} +
    rm -f "${PREPARED}/smplx/shared_beta.npz" \
          "${PREPARED}/smplx/shared_shape_rest.ply" \
          "${PREPARED}/smplx/smplx_cam_mesh_preview.mp4" 2>/dev/null || true
fi


echo "============================================================"
echo " Cleanup complete"
echo " Kept images, monocular lift, alignment, rendering, global camera"
echo "============================================================"
