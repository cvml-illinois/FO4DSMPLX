#!/usr/bin/env bash
# Remove regenerable SMPL-X pipeline outputs for a scene (safe to rerun full pipeline).
#
# Keeps: prepared frame images/masks, SMPL-X fits, world alignment, monocular BG/FG,
#        global_background.ply, global_camera.json
#
# Removes: dense/sparse FG proxy NPZ/PLY, SMPL-X fit NPZ/PLY, WHAC cache,
#          rendering outputs, arc trajectory JSONs
#
# Usage:
#   bash scripts/templates/cleanup_smplx_regenerable_outputs.sh --scene breakdance
#   bash scripts/templates/cleanup_smplx_regenerable_outputs.sh --config configs/scenes/waves.yaml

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

read -r PREPARED RENDER_BASE SCENE_NAME <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
c = Config("${CONFIG}")
print(
    c.get("project.output_prepared"),
    c.get("project.output_rendering_base"),
    c.get("project.name", ""),
)
PY
)"

echo "============================================================"
echo " Cleanup regenerable SMPL-X outputs"
echo "============================================================"
echo " Config:    ${CONFIG}"
echo " Prepared:  ${PREPARED}"
echo " Rendering: ${RENDER_BASE}"
echo "============================================================"

removed=0

if [[ -d "${RENDER_BASE}" ]]; then
    echo "Removing rendering tree: ${RENDER_BASE}"
    rm -rf "${RENDER_BASE}"
    removed=$((removed + 1))
fi

# Smoke-test render dir for breakdance (separate config output base).
if [[ "${SCENE_NAME}" == "breakdance" && -d "outputs/rendering/breakdance_dense_test" ]]; then
    echo "Removing breakdance_dense_test rendering tree"
    rm -rf "outputs/rendering/breakdance_dense_test"
    removed=$((removed + 1))
fi

if [[ -d "${PREPARED}" ]]; then
    echo "Removing SMPL-X fit artifacts under ${PREPARED}"
    find "${PREPARED}" -type f \( \
        -name '*_smplx_raw.npz' -o \
        -name '*_smplx.npz' -o \
        -name '*_smplx.ply' -o \
        -name '*_smplx_world.npz' -o \
        -name '*_smplx_world.ply' \
    \) -print -delete

    echo "Removing SMPL-X FG proxy artifacts under ${PREPARED}"
    find "${PREPARED}" -type f \( \
        -name '*_foreground_smplx_proxy.npz' -o \
        -name '*_foreground_smplx_proxy.ply' \
    \) -print -delete

    if [[ -d "${PREPARED}/smplx" ]]; then
        echo "Removing shared SMPL-X sequence artifacts"
        rm -rf "${PREPARED}/smplx"
    fi

    if [[ -d "${PREPARED}/whac" ]]; then
        echo "Removing WHAC cache: ${PREPARED}/whac"
        rm -rf "${PREPARED}/whac"
    fi

    echo "Removing generated arc trajectory JSONs under ${PREPARED}"
    find "${PREPARED}" -maxdepth 1 -type f -name 'arc_*.json' -print -delete 2>/dev/null || true
    removed=$((removed + 1))
else
    echo "Prepared dir not found (skip proxy cleanup): ${PREPARED}"
fi

echo "============================================================"
echo " Cleanup complete (${removed} top-level target(s) processed)"
echo " Kept SMPL-X fits, world meshes, monocular lift, global BG/camera"
echo "============================================================"
