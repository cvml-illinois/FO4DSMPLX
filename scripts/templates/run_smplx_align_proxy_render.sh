#!/usr/bin/env bash
# SMPL-X DPG-aligned finish: cleanup stale outputs -> align -> dense proxy -> render -> video.
#
# Prerequisites (kept on disk):
#   - outputs/prepared/<scene>/ with images/masks
#   - {frame}/smplx/{frame}_smplx.npz (SMPLest-X fits)
#   - {frame}/pointcloud/{frame}_foreground_1_view.npz, global_camera.json, global_background.ply
#
# Usage:
#   bash scripts/templates/run_smplx_align_proxy_render.sh --scene breakdance
#   bash scripts/templates/run_smplx_align_proxy_render.sh --scene run1 --num_frames 45
#   bash scripts/templates/run_smplx_align_proxy_render.sh --config configs/scenes/waves.yaml
#   bash scripts/templates/run_smplx_align_proxy_render.sh --scene run2 --no_overwrite
#
# Delta GPU:
#   bash scripts/templates/sbatch_smplx_align_proxy_render.sh --scene breakdance

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
OVERWRITE=1
NO_VIDEO=0
RESUME_FROM=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --overwrite) OVERWRITE=1; shift ;;
        --no_overwrite) OVERWRITE=0; shift ;;
        --no_video) NO_VIDEO=1; shift ;;
        --resume_from) RESUME_FROM="$2"; shift 2 ;;
        -h|--help)
            sed -n '1,22p' "$0"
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

if [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4d/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4d/bin:${PATH}"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

read -r PREPARED RENDER_BASE TRAJECTORY_NAME SMPLEX_NPZ FG1VIEW BG_PLY CAMERA_JSON <<< "$(python - <<PY
import sys
from pathlib import Path
sys.path.insert(0, ".")
from utils.config import Config
from utils.file_io import find_frame_dirs
from utils.trajectory import format_arc_trajectory_name

c = Config("${CONFIG}")
prepared = Path(c.get("project.output_prepared"))
num_frames = c.get("common.num_frames")
frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames) if prepared.is_dir() else []
smplx = sum(
    1 for fid in frame_ids
    if (prepared / fid / "smplx" / f"{fid}_smplx.npz").is_file()
)
fg1 = sum(
    1 for fid in frame_ids
    if (prepared / fid / "pointcloud" / f"{fid}_foreground_1_view.npz").is_file()
)
bg = (prepared / "global_background.ply").is_file()
cam = (prepared / "global_camera.json").is_file()
traj = format_arc_trajectory_name(
    c.get("stage_1.rendering.arc_type", c.get("stage_1.camera.arc_type", "yaw")),
    c.get("stage_1.rendering.arc_angle", c.get("stage_1.camera.arc_angle", 90)),
    c.get("stage_1.rendering.arc_radius_scale", 1.0),
)
print(
    prepared,
    c.get("project.output_rendering_base"),
    traj,
    smplx,
    fg1,
    int(bg),
    int(cam),
)
PY
)"

TRAJECTORY_DIR="${RENDER_BASE}/${TRAJECTORY_NAME}"

echo "============================================================"
echo " SMPL-X align + proxy + render (DPG-anchored)"
echo "============================================================"
echo " Config:       ${CONFIG}"
echo " Prepared:     ${PREPARED}"
echo " Trajectory:   ${TRAJECTORY_NAME}"
echo " Output dir:   ${TRAJECTORY_DIR}"
echo " Overwrite:    $([[ "${OVERWRITE}" -eq 1 ]] && echo yes || echo no)"
echo " Num frames:   ${NUM_FRAMES:-all}"
echo " Resume from:  ${RESUME_FROM:-align+proxy+render}"
echo " Video:        $([[ "${NO_VIDEO}" -eq 1 ]] && echo skip || echo yes)"
echo "============================================================"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA required. Use: bash scripts/templates/sbatch_smplx_align_proxy_render.sh --scene ${SCENE:-...}"
    exit 1
fi

[[ -d "${PREPARED}" ]] || {
    echo "ERROR: prepared data missing: ${PREPARED}"
    exit 1
}
[[ "${SMPLEX_NPZ}" -gt 0 ]] || {
    echo "ERROR: no SMPL-X fits under ${PREPARED} (run SMPLest-X estimation first)"
    exit 1
}
[[ "${FG1VIEW}" -gt 0 ]] || {
    echo "ERROR: no DPG foreground_1_view maps (run monocular DPG lift first)"
    exit 1
}
[[ "${BG_PLY}" -eq 1 && "${CAMERA_JSON}" -eq 1 ]] || {
    echo "ERROR: missing global_background.ply or global_camera.json under ${PREPARED}"
    exit 1
}

echo "  SMPL-X npz:  ${SMPLEX_NPZ} frame(s)"
echo "  FG 1-view:   ${FG1VIEW} frame(s)"

PIPELINE_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && PIPELINE_ARGS+=(--num_frames "${NUM_FRAMES}")
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && PIPELINE_ARGS+=("${EXTRA_ARGS[@]}")

if [[ "${OVERWRITE}" -eq 1 ]]; then
    echo ""
    if [[ "${RESUME_FROM}" == "render" ]]; then
        echo ">>> Overwrite: clearing prior render outputs only (--resume_from render)"
        read -r _PREPARED RENDER_BASE TRAJECTORY_NAME <<< "$(python - <<PY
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
        TRAJECTORY_JSON="${_PREPARED}/${TRAJECTORY_NAME}.json"
        [[ -d "${TRAJECTORY_DIR}" ]] && rm -rf "${TRAJECTORY_DIR}"
        [[ -f "${TRAJECTORY_JSON}" ]] && rm -f "${TRAJECTORY_JSON}"
    else
        echo ">>> Overwrite: clearing prior align / proxy / render artifacts"
        bash "${SCRIPT_DIR}/cleanup_smplx_align_proxy_render.sh" --config "${CONFIG}"
    fi
fi

if [[ "${RESUME_FROM}" == "render" ]]; then
    echo ""
    echo ">>> Skipping align + proxy (--resume_from render)"
else
    echo ""
    echo ">>> Stage 1A: smplx_align + build_proxy (skips estimation + monocular)"
    python run_pipeline.py stage_1a_smplx "${PIPELINE_ARGS[@]}" --resume_from smplx_align
fi

echo ""
echo ">>> Verifying alignment + proxy outputs"
export VERIFY_CONFIG="${CONFIG}"
export VERIFY_NUM_FRAMES="${NUM_FRAMES}"
python - <<'PY'
import os
import sys
from pathlib import Path

from utils.config import Config
from utils.file_io import find_frame_dirs
from core.stage_1a_artifacts import smplx_proxy_density_requirements, smplx_proxy_is_dense

config_path = os.environ["VERIFY_CONFIG"]
num_frames = os.environ.get("VERIFY_NUM_FRAMES") or None
num_frames = int(num_frames) if num_frames else None

c = Config(config_path)
prepared = Path(c.get("project.output_prepared"))
frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
fitted = [
    fid for fid in frame_ids
    if (prepared / fid / "smplx" / f"{fid}_smplx.npz").is_file()
]
require_dense, min_surface = smplx_proxy_density_requirements(c)

world_ok = proxy_ok = 0
for fid in fitted:
    if (prepared / fid / "smplx" / f"{fid}_smplx_world.npz").is_file():
        world_ok += 1
    proxy_path = prepared / fid / "pointcloud" / f"{fid}_foreground_smplx_proxy.npz"
    if proxy_path.is_file() and (
        not require_dense or smplx_proxy_is_dense(proxy_path, min_surface)
    ):
        proxy_ok += 1

print(f"  World meshes: {world_ok}/{len(fitted)} fitted frame(s)")
print(f"  Dense proxy:  {proxy_ok}/{len(fitted)} fitted frame(s)")
if world_ok == 0 or proxy_ok == 0:
    print("ERROR: alignment or proxy build did not produce outputs")
    sys.exit(1)
PY

echo ""
if [[ "${NO_VIDEO}" -eq 1 ]]; then
    echo ">>> Stage 1B: point-splat render"
    python run_pipeline.py stage_1b "${PIPELINE_ARGS[@]}"
else
    echo ">>> Stage 1 finish: render + Wan2.2 video"
    python run_pipeline.py stage_1_smplx_finish "${PIPELINE_ARGS[@]}" --resume_from render
fi

echo ""
echo "============================================================"
echo " SMPL-X align + proxy + render complete"
echo "============================================================"
echo " World mesh:  {frame}/smplx/{frame}_smplx_world.npz"
echo " Dense proxy: {frame}/pointcloud/{frame}_foreground_smplx_proxy.npz"
echo " Depths:      ${TRAJECTORY_DIR}/raw_images/rendered_depths/"
if [[ "${NO_VIDEO}" -eq 0 ]]; then
    echo " Video:       ${TRAJECTORY_DIR}/inference/output_video.mp4"
fi
echo " Validate:    python scripts/validate_smplx_temporal_align.py --scenes ${SCENE:-<scene>}"
echo " Visualize:   python scripts/1_2_visualization.py --config ${CONFIG}"
echo "============================================================"
