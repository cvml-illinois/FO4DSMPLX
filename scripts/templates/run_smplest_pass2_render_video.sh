#!/usr/bin/env bash
# Pass-2 (optional) + dense proxy rebuild + depth render + Stage-2 video.
#
# Designed for SMPLest-X canon-aligned world meshes:
#   - Pass-2 uses --align_source canon (same WHAC-tuned temporal defaults)
#   - Forces fresh proxy + render outputs (deletes stale proxy / traj renders)
#
# Usage:
#   # Kick: Pass-2 already done → proxy + config-arc render + video
#   bash scripts/templates/run_smplest_pass2_render_video.sh --scene kick --skip-pass2
#
#   # Other scenes: Pass-2 then custom / config trajectory finish
#   bash scripts/templates/run_smplest_pass2_render_video.sh --scene breakdance
#   bash scripts/templates/run_smplest_pass2_render_video.sh --scene dance1 \
#       --trajectory_json omega-arc.json
#   bash scripts/templates/run_smplest_pass2_render_video.sh --scene run1 \
#       --trajectory_json omega-follow.json
#
# Slurm:
#   bash scripts/templates/sbatch_smplest_pass2_render_video.sh --scene kick --skip-pass2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
TRAJECTORY_JSON=""
TRAJECTORY_NAME=""
SKIP_PASS2=0
ALIGN_SOURCE="canon"
EXTRA_ARGS=()

usage() {
    sed -n '1,28p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --trajectory_json) TRAJECTORY_JSON="$2"; shift 2 ;;
        --trajectory_name) TRAJECTORY_NAME="$2"; shift 2 ;;
        --skip-pass2) SKIP_PASS2=1; shift ;;
        --align_source) ALIGN_SOURCE="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    [[ -n "${SCENE}" ]] || { usage; echo "ERROR: pass --scene or --config"; exit 1; }
    CONFIG="configs/scenes/${SCENE}.yaml"
fi
[[ -f "${CONFIG}" ]] || { echo "ERROR: config not found: ${CONFIG}"; exit 1; }
if [[ -z "${SCENE}" ]]; then
    SCENE="$(basename "${CONFIG}" .yaml)"
fi

# shellcheck disable=SC1091
if [[ -f "${PROJECT_ROOT}/scripts/select_project_python.sh" ]]; then
    source "${PROJECT_ROOT}/scripts/select_project_python.sh"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

if ! python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "ERROR: CUDA required"
    exit 1
fi

read -r PREPARED RENDER_BASE RESOLVED_TRAJ <<< "$(python - <<PY
import sys
from pathlib import Path
sys.path.insert(0, ".")
from utils.config import Config
from utils.trajectory import format_arc_trajectory_name

c = Config("${CONFIG}")
prepared = c.get("project.output_prepared")
render_base = c.get("project.output_rendering_base")
traj_json = "${TRAJECTORY_JSON}"
traj_name = "${TRAJECTORY_NAME}"
if traj_name:
    name = traj_name
elif traj_json:
    name = Path(traj_json).stem
else:
    name = format_arc_trajectory_name(
        c.get("stage_1.rendering.arc_type", c.get("stage_1.camera.arc_type", "yaw")),
        c.get("stage_1.rendering.arc_angle", c.get("stage_1.camera.arc_angle", 90)),
        c.get("stage_1.rendering.arc_radius_scale", 1.0),
    )
print(prepared, render_base, name)
PY
)"

TRAJ_DIR="${RENDER_BASE}/${RESOLVED_TRAJ}"
# Stage 1B resolves relative trajectory_json against prepared/<scene>/.
TRAJ_BASENAME=""
if [[ -n "${TRAJECTORY_JSON}" ]]; then
    TRAJ_BASENAME="$(basename "${TRAJECTORY_JSON}")"
    TRAJ_ON_DISK="${PREPARED}/${TRAJ_BASENAME}"
    [[ -f "${TRAJ_ON_DISK}" ]] || {
        echo "ERROR: trajectory missing: ${TRAJ_ON_DISK}"
        exit 1
    }
fi

echo "============================================================"
echo " SMPLest-X Pass-2 (optional) + proxy + render + video"
echo "============================================================"
echo " Config:       ${CONFIG}"
echo " Scene:        ${SCENE}"
echo " Prepared:     ${PREPARED}"
echo " Trajectory:   ${RESOLVED_TRAJ}"
echo " Render dir:   ${TRAJ_DIR}"
echo " Pass-2:       $([[ "${SKIP_PASS2}" -eq 1 ]] && echo skip || echo "yes (source=${ALIGN_SOURCE})")"
echo "============================================================"

COMMON=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && COMMON+=(--num_frames "${NUM_FRAMES}")

if [[ "${SKIP_PASS2}" -eq 0 ]]; then
    echo ""
    echo "[1/3] Pass-2 temporal refine (align_source=${ALIGN_SOURCE})"
    PASS2_ARGS=("${COMMON[@]}" --align_source "${ALIGN_SOURCE}")
    [[ ${#EXTRA_ARGS[@]} -gt 0 ]] && PASS2_ARGS+=("${EXTRA_ARGS[@]}")
    bash scripts/run_smplx_pass2_only.sh "${PASS2_ARGS[@]}"
else
    echo ""
    echo "[1/3] Skipping Pass-2 (--skip-pass2)"
fi

echo ""
echo "[2/3] Clearing stale proxy + render outputs (keep world meshes / lifts / fits)"
if [[ -d "${PREPARED}" ]]; then
    find "${PREPARED}" -type f \( \
        -name '*_foreground_smplx_proxy.npz' -o \
        -name '*_foreground_smplx_proxy.ply' \
    \) -print -delete || true
fi
if [[ -d "${TRAJ_DIR}" ]]; then
    echo "Removing render tree: ${TRAJ_DIR}"
    rm -rf "${TRAJ_DIR}"
fi
# Stale auto-generated arc JSON under prepared/ (config trajectory only).
if [[ -z "${TRAJ_BASENAME}" ]]; then
    ARC_JSON="${PREPARED}/${RESOLVED_TRAJ}.json"
    if [[ -f "${ARC_JSON}" ]]; then
        echo "Removing stale arc trajectory JSON: ${ARC_JSON}"
        rm -f "${ARC_JSON}"
    fi
fi

echo ""
echo "[3/3] Finish pipeline: build_proxy -> render -> video"
# Call run_pipeline directly (avoid finish_pipeline.sh PATH pinning to freeorbit4d).
FINISH_ARGS=("${COMMON[@]}")
[[ -n "${TRAJ_BASENAME}" ]] && FINISH_ARGS+=(--trajectory_json "${TRAJ_BASENAME}")
[[ -n "${TRAJECTORY_NAME}" ]] && FINISH_ARGS+=(--trajectory_name "${TRAJECTORY_NAME}")
echo "Running: python run_pipeline.py stage_1_smplx_finish ${FINISH_ARGS[*]}"
python run_pipeline.py stage_1_smplx_finish "${FINISH_ARGS[@]}"

echo ""
echo "============================================================"
echo " Done"
echo " Pass-2 graphs: outputs/prepared/${SCENE}/smplx/debug/temporal/pass2/"
echo " Depths:        ${TRAJ_DIR}/raw_images/rendered_depths/"
echo " Video:         ${TRAJ_DIR}/inference/output_video.mp4"
echo "============================================================"
