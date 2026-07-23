#!/usr/bin/env bash
# Rerender depths + Stage-2 video for human SMPL-X scenes.
#
# Supports two FG depth compositing modes:
#   mesh_mask          — world-mesh raster + static BG splat (default)
#   mesh_mask_partial  — world-mesh raster + per-frame DPG partial FG splat + BG splat
#
# Usage:
#   bash scripts/templates/run_smplx_trajectory_rerender.sh --scene kick
#   bash scripts/templates/run_smplx_trajectory_rerender.sh --scene dance1 \
#       --trajectory_json omega-arc.json --fg_compositing mesh_mask
#   bash scripts/templates/run_smplx_trajectory_rerender.sh --scene dance1 \
#       --trajectory_json omega-arc.json --fg_compositing mesh_mask_partial \
#       --trajectory_name omega-arc_mesh_partial

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
TRAJECTORY_JSON=""
TRAJECTORY_NAME=""
FG_COMPOSITING=""
OVERWRITE=1
RENDER_ONLY=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --trajectory_json) TRAJECTORY_JSON="$2"; shift 2 ;;
        --trajectory_name) TRAJECTORY_NAME="$2"; shift 2 ;;
        --fg_compositing) FG_COMPOSITING="$2"; shift 2 ;;
        --overwrite) OVERWRITE=1; shift ;;
        --no_overwrite) OVERWRITE=0; shift ;;
        --render_only) RENDER_ONLY=1; shift ;;
        -h|--help)
            sed -n '1,20p' "$0"
            exit 0
            ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    [[ -n "${SCENE}" ]] || { echo "ERROR: pass --scene <name> or --config <yaml>"; exit 1; }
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

read -r PREPARED RENDER_BASE RESOLVED_TRAJECTORY_NAME <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from pathlib import Path
from utils.config import Config
from utils.trajectory import format_arc_trajectory_name

c = Config("${CONFIG}")
prepared = c.get("project.output_prepared")
render_base = c.get("project.output_rendering_base")
traj_json = "${TRAJECTORY_JSON}"
traj_name = "${TRAJECTORY_NAME}"
fg_mode = "${FG_COMPOSITING}"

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

# Auto-suffix for mesh+partial variant so A/B outputs do not collide.
if not traj_name and fg_mode == "mesh_mask_partial" and not name.endswith("_mesh_partial"):
    name = f"{name}_mesh_partial"

print(prepared, render_base, name)
PY
)"

TRAJECTORY_DIR="${RENDER_BASE}/${RESOLVED_TRAJECTORY_NAME}"
TRAJECTORY_JSON_PREPARED="${PREPARED}/${RESOLVED_TRAJECTORY_NAME}.json"
TRAJECTORY_JSON_INPUT=""
if [[ -n "${TRAJECTORY_JSON}" ]]; then
    TRAJECTORY_JSON_INPUT="$(basename "${TRAJECTORY_JSON}")"
fi

echo "============================================================"
echo " SMPL-X trajectory rerender: render -> video"
echo "============================================================"
echo " Config:         ${CONFIG}"
echo " Prepared:       ${PREPARED}"
echo " Trajectory JSON:${TRAJECTORY_JSON_INPUT:-<config arc>}"
echo " Output name:    ${RESOLVED_TRAJECTORY_NAME}"
echo " Output dir:     ${TRAJECTORY_DIR}"
echo " FG compositing: ${FG_COMPOSITING:-config default}"
echo " Num frames:     ${NUM_FRAMES:-all}"
echo " Overwrite:      $([[ "${OVERWRITE}" -eq 1 ]] && echo yes || echo no)"
echo "============================================================"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA required. Use sbatch wrapper."
    exit 1
fi

[[ -d "${PREPARED}" ]] || {
    echo "ERROR: prepared data missing: ${PREPARED}"
    exit 1
}

if [[ -n "${TRAJECTORY_JSON_INPUT}" ]]; then
    [[ -f "${PREPARED}/${TRAJECTORY_JSON_INPUT}" ]] || {
        echo "ERROR: trajectory missing: ${PREPARED}/${TRAJECTORY_JSON_INPUT}"
        exit 1
    }
fi

if [[ "${OVERWRITE}" -eq 1 ]]; then
    if [[ -d "${TRAJECTORY_DIR}" ]]; then
        echo ">>> Overwrite: removing prior rendering outputs for ${RESOLVED_TRAJECTORY_NAME}"
        rm -rf "${TRAJECTORY_DIR}"
    fi
    # Only wipe auto-generated arc JSON when using config trajectory with matching name.
    if [[ -z "${TRAJECTORY_JSON_INPUT}" && -f "${TRAJECTORY_JSON_PREPARED}" ]]; then
        echo ">>> Overwrite: removing stale arc trajectory JSON ${TRAJECTORY_JSON_PREPARED}"
        rm -f "${TRAJECTORY_JSON_PREPARED}"
    fi
fi

PIPELINE_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && PIPELINE_ARGS+=(--num_frames "${NUM_FRAMES}")
[[ -n "${TRAJECTORY_JSON_INPUT}" ]] && PIPELINE_ARGS+=(--trajectory_json "${TRAJECTORY_JSON_INPUT}")
PIPELINE_ARGS+=(--trajectory_name "${RESOLVED_TRAJECTORY_NAME}")
[[ -n "${FG_COMPOSITING}" ]] && PIPELINE_ARGS+=(--fg_compositing "${FG_COMPOSITING}")
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && PIPELINE_ARGS+=("${EXTRA_ARGS[@]}")

if [[ "${RENDER_ONLY}" -eq 1 ]]; then
    echo ""
    echo ">>> Stage 1B: render only"
    python run_pipeline.py stage_1b "${PIPELINE_ARGS[@]}"
else
    echo ""
    echo ">>> Stage 1 finish (render + video only)"
    FINISH_ARGS=("${PIPELINE_ARGS[@]}" --resume_from render)
    python run_pipeline.py stage_1_smplx_finish "${FINISH_ARGS[@]}"
fi

echo ""
echo "============================================================"
echo " Trajectory rerender complete"
echo " Depths:  ${TRAJECTORY_DIR}/raw_images/rendered_depths/"
echo " Video:   ${TRAJECTORY_DIR}/inference/output_video.mp4"
echo "============================================================"
