#!/usr/bin/env bash
# Remove SMPL-X alignment, dense proxy, and rendering outputs so reruns always rewrite.
#
# Keeps: SMPLest-X fits (*_smplx.npz), DPG monocular lift (foreground_1_view,
#        global_camera.json, global_background.ply), WHAC cache, prepared images/masks.
#
# Usage:
#   bash scripts/templates/cleanup_smplx_align_proxy_render.sh --scene run2
#   bash scripts/templates/cleanup_smplx_align_proxy_render.sh --config configs/scenes/waves.yaml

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

read -r PREPARED RENDER_BASE TRAJECTORY_NAME <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
from utils.trajectory import format_arc_trajectory_name

c = Config("${CONFIG}")
print(
    c.get("project.output_prepared"),
    c.get("project.output_rendering_base"),
    format_arc_trajectory_name(
        c.get("stage_1.rendering.arc_type", c.get("stage_1.camera.arc_type", "yaw")),
        c.get("stage_1.rendering.arc_angle", c.get("stage_1.camera.arc_angle", 90)),
        c.get("stage_1.rendering.arc_radius_scale", 1.0),
    ),
)
PY
)"

TRAJECTORY_DIR="${RENDER_BASE}/${TRAJECTORY_NAME}"
TRAJECTORY_JSON="${PREPARED}/${TRAJECTORY_NAME}.json"

echo "============================================================"
echo " Cleanup SMPL-X align + proxy + render outputs"
echo "============================================================"
echo " Config:      ${CONFIG}"
echo " Prepared:    ${PREPARED}"
echo " Trajectory:  ${TRAJECTORY_NAME}"
echo " Render dir:  ${TRAJECTORY_DIR}"
echo "============================================================"

if [[ -d "${TRAJECTORY_DIR}" ]]; then
    echo "Removing rendering tree: ${TRAJECTORY_DIR}"
    rm -rf "${TRAJECTORY_DIR}"
fi

if [[ -f "${TRAJECTORY_JSON}" ]]; then
    echo "Removing arc trajectory JSON: ${TRAJECTORY_JSON}"
    rm -f "${TRAJECTORY_JSON}"
fi

if [[ -d "${PREPARED}" ]]; then
    echo "Removing aligned world meshes and debug overlays"
    find "${PREPARED}" -type f \( \
        -name '*_smplx_world.npz' -o \
        -name '*_smplx_world.ply' \
    \) -print -delete

    while IFS= read -r -d '' dbg_dir; do
        echo "Removing ${dbg_dir}"
        rm -rf "${dbg_dir}"
    done < <(find "${PREPARED}" -type d -path '*/smplx/debug' -print0 2>/dev/null || true)

    if [[ -d "${PREPARED}/smplx/debug" ]]; then
        echo "Removing shared temporal debug: ${PREPARED}/smplx/debug"
        rm -rf "${PREPARED}/smplx/debug"
    fi

    echo "Removing dense SMPL-X FG proxies"
    find "${PREPARED}" -type f \( \
        -name '*_foreground_smplx_proxy.npz' -o \
        -name '*_foreground_smplx_proxy.ply' \
    \) -print -delete

    find "${PREPARED}" -maxdepth 1 -type f -name 'arc_*.json' -print -delete 2>/dev/null || true
else
    echo "Prepared dir not found (skip): ${PREPARED}"
fi

echo "============================================================"
echo " Cleanup complete (WHAC fits + DPG lifts preserved)"
echo "============================================================"
