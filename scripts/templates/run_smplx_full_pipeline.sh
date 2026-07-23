#!/usr/bin/env bash
# Full SMPL-X human pipeline: prep -> estimation -> alignment -> dense proxy -> render -> video.
#
# Pipeline steps (in order):
#   0. optional Stage 0 direct prep (--prepare)
#   1. SMPLest-X shape/pose estimation (smplx)
#   2. DPG monocular lift: BG + partial FG for alignment (monocular)
#   3. RANSAC Umeyama joint Sim(3) world alignment (smplx_align)
#   4. Dense FG proxy: ~90k surface samples replace DPG partial FG (build_proxy)
#   5. Point-splat depth + RGB orbit render (render)
#   6. Wan2.2 depth-conditioned diffusion video (video)
#
# Usage:
#   bash scripts/templates/run_smplx_full_pipeline.sh --scene breakdance
#   bash scripts/templates/run_smplx_full_pipeline.sh --scene waves --num_frames 10
#   bash scripts/templates/run_smplx_full_pipeline.sh --scene zou --prepare
#   bash scripts/templates/run_smplx_full_pipeline.sh --scene breakdance --resume_from render
#   bash scripts/templates/run_smplx_full_pipeline.sh --config configs/scenes/breakdance_dense_test.yaml --num_frames 10
#   bash scripts/templates/run_smplx_full_pipeline.sh --scene breakdance --no_video
#
# Delta GPU (default: overwrite prior rendering + proxy artifacts for same scene):
#   bash scripts/templates/sbatch_smplx_full_pipeline.sh --scene breakdance
#   bash scripts/templates/sbatch_smplx_full_pipeline.sh --scene breakdance --no_overwrite
#
# Debug outputs:
#   outputs/prepared/<scene>/{frame}/smplx/{frame}_smplx.{npz,ply}
#   outputs/prepared/<scene>/{frame}/smplx/{frame}_smplx_world.{npz,ply}
#   outputs/prepared/<scene>/{frame}/pointcloud/{frame}_foreground_smplx_proxy.{npz,ply}
#   outputs/rendering/<scene>/arc_yaw_*/raw_images/{rendered_depths,rendered_images}/
#   outputs/rendering/<scene>/arc_yaw_*/videos/rendered_depths.mp4
#   outputs/videos/<scene>/...

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
RESUME_FROM=""
STOP_AFTER=""
PREPARE=0
NO_VIDEO=0
OVERWRITE=1
TRAJECTORY_JSON=""
TRAJECTORY_NAME=""
EXTRA_ARGS=()

STAGE_1A_STEPS=(smplx monocular smplx_align build_proxy)
FINISH_STEPS=(build_proxy render video)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --resume_from) RESUME_FROM="$2"; shift 2 ;;
        --stop_after) STOP_AFTER="$2"; shift 2 ;;
        --prepare) PREPARE=1; shift ;;
        --no_video) NO_VIDEO=1; shift ;;
        --overwrite) OVERWRITE=1; shift ;;
        --no_overwrite) OVERWRITE=0; shift ;;
        --trajectory_json) TRAJECTORY_JSON="$2"; shift 2 ;;
        --trajectory_name) TRAJECTORY_NAME="$2"; shift 2 ;;
        -h|--help)
            sed -n '1,35p' "$0"
            exit 0
            ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    [[ -n "${SCENE}" ]] || { echo "ERROR: pass --scene <name> or --config <yaml>"; exit 1; }
    CONFIG="configs/scenes/${SCENE}.yaml"
fi
[[ -f "${CONFIG}" ]] || {
    echo "ERROR: config not found: ${CONFIG}"
    echo "  Create one with: bash scripts/templates/new_smplx_scene_config.sh ${SCENE:-<scene>}"
    exit 1
}

if [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4dtest/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4dtest/bin:${PATH}"
elif [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4d/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4d/bin:${PATH}"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

SMPLEST_CKPT="${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models/smplest_x_h/smplest_x_h.pth.tar"
SMPLX_BODY="${PROJECT_ROOT}/third_party/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.pkl"

step_index() {
    local step="$1"
    shift
    local -a steps=("$@")
    local i
    for i in "${!steps[@]}"; do
        if [[ "${steps[$i]}" == "${step}" ]]; then
            echo "${i}"
            return 0
        fi
    done
    return 1
}

should_run_stage_1a=1
should_run_finish=1
STAGE_1A_RESUME=""
FINISH_RESUME=""

if [[ -n "${RESUME_FROM}" ]]; then
    if step_index "${RESUME_FROM}" "${STAGE_1A_STEPS[@]}" >/dev/null 2>&1; then
        STAGE_1A_RESUME="${RESUME_FROM}"
        should_run_finish=1
    elif step_index "${RESUME_FROM}" "${FINISH_STEPS[@]}" >/dev/null 2>&1; then
        should_run_stage_1a=0
        FINISH_RESUME="${RESUME_FROM}"
    else
        echo "ERROR: unknown --resume_from '${RESUME_FROM}'"
        echo "  Stage 1A: ${STAGE_1A_STEPS[*]}"
        echo "  Finish:   ${FINISH_STEPS[*]}"
        exit 1
    fi
fi

if [[ -n "${STOP_AFTER}" ]]; then
    if step_index "${STOP_AFTER}" "${STAGE_1A_STEPS[@]}" >/dev/null 2>&1; then
        should_run_finish=0
    elif [[ "${STOP_AFTER}" == "render" ]]; then
        NO_VIDEO=1
    elif [[ "${STOP_AFTER}" == "video" ]]; then
        :
    else
        echo "ERROR: unknown --stop_after '${STOP_AFTER}'"
        exit 1
    fi
fi

[[ "${NO_VIDEO}" -eq 1 ]] && should_run_finish=1

echo "============================================================"
echo " SMPL-X full pipeline"
echo "============================================================"
echo " Config:       ${CONFIG}"
echo " Prepare:      $([[ "${PREPARE}" -eq 1 ]] && echo yes || echo no)"
echo " Num frames:   ${NUM_FRAMES:-all}"
echo " Resume 1A:    ${STAGE_1A_RESUME:-(start)}"
echo " Resume finish:${FINISH_RESUME:-(start)}"
echo " Skip video:   $([[ "${NO_VIDEO}" -eq 1 ]] && echo yes || echo no)"
echo " Overwrite:    $([[ "${OVERWRITE}" -eq 1 ]] && echo yes || echo no)"
echo "============================================================"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA required. Use: bash scripts/templates/sbatch_smplx_full_pipeline.sh --scene ${SCENE:-...}"
    exit 1
fi

for pkg in smplx ultralytics json_tricks trimesh; do
    python -c "import ${pkg}" 2>/dev/null || {
        echo "ERROR: missing Python package '${pkg}' — run: bash scripts/install_vendor_deps.sh"
        exit 1
    }
done

if [[ "${should_run_stage_1a}" -eq 1 ]]; then
    [[ -f "${SMPLEST_CKPT}" ]] || { echo "ERROR: missing ${SMPLEST_CKPT}"; exit 1; }
    [[ -f "${SMPLX_BODY}" ]] || { echo "ERROR: missing ${SMPLX_BODY}"; exit 1; }
fi

read -r PREPARED INPUT_IMAGES RENDER_BASE <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
from utils.trajectory import format_arc_trajectory_name
c = Config("${CONFIG}")
name = format_arc_trajectory_name(
    c.get("stage_1.rendering.arc_type", "yaw"),
    c.get("stage_1.rendering.arc_angle", 90),
    c.get("stage_1.rendering.arc_radius_scale", 1.0),
)
print(
    c.get("project.output_prepared"),
    c.get("project.input_images"),
    c.get("project.output_rendering_base", "outputs/rendering") + "/" + name,
)
PY
)"

PIPELINE_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && PIPELINE_ARGS+=(--num_frames "${NUM_FRAMES}")
[[ -n "${TRAJECTORY_JSON}" ]] && PIPELINE_ARGS+=(--trajectory_json "${TRAJECTORY_JSON}")
[[ -n "${TRAJECTORY_NAME}" ]] && PIPELINE_ARGS+=(--trajectory_name "${TRAJECTORY_NAME}")
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && PIPELINE_ARGS+=("${EXTRA_ARGS[@]}")

if [[ "${OVERWRITE}" -eq 1 ]]; then
    echo ""
    if [[ -z "${RESUME_FROM}" || "${FINISH_RESUME}" == "build_proxy" ]]; then
        echo ">>> Overwrite: removing prior rendering + SMPL-X proxy artifacts"
        bash "${SCRIPT_DIR}/cleanup_smplx_regenerable_outputs.sh" --config "${CONFIG}"
    elif [[ "${FINISH_RESUME}" == "render" ]]; then
        echo ">>> Overwrite: removing prior rendering outputs (keeping proxies)"
        read -r _PREPARED RENDER_BASE _ <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
c = Config("${CONFIG}")
print(c.get("project.output_prepared"), c.get("project.output_rendering_base"), "")
PY
)"
        [[ -d "${RENDER_BASE}" ]] && rm -rf "${RENDER_BASE}"
    fi
fi

if [[ "${PREPARE}" -eq 1 ]]; then
    echo ""
    echo ">>> Stage 0: direct preparation"
    python run_pipeline.py stage_0 "${PIPELINE_ARGS[@]}"
fi

if [[ ! -d "${PREPARED}" ]]; then
    echo "ERROR: prepared data missing: ${PREPARED}"
    echo "  Run with --prepare or complete Stage 0 first."
    exit 1
fi

if [[ "${should_run_stage_1a}" -eq 1 ]]; then
    echo ""
    echo ">>> Stage 1A: smplx -> monocular -> smplx_align -> build_proxy"
    STAGE_1A_ARGS=("${PIPELINE_ARGS[@]}")
    [[ -n "${STAGE_1A_RESUME}" ]] && STAGE_1A_ARGS+=(--resume_from "${STAGE_1A_RESUME}")
    python run_pipeline.py stage_1a_smplx "${STAGE_1A_ARGS[@]}"
fi

if [[ -n "${STOP_AFTER}" ]] && step_index "${STOP_AFTER}" "${STAGE_1A_STEPS[@]}" >/dev/null 2>&1; then
    echo ""
    echo "Stopped after Stage 1A step '${STOP_AFTER}' (--stop_after)"
    exit 0
fi

if [[ "${should_run_finish}" -eq 1 ]]; then
    echo ""
    if [[ "${NO_VIDEO}" -eq 1 ]]; then
        echo ">>> Stage 1 finish (no video): build_proxy -> render"
        RUN_BUILD=0
        RUN_RENDER=0
        if [[ -z "${FINISH_RESUME}" ]]; then RUN_BUILD=1; RUN_RENDER=1; fi
        if [[ "${FINISH_RESUME}" == "build_proxy" ]]; then RUN_BUILD=1; RUN_RENDER=1; fi
        if [[ "${FINISH_RESUME}" == "render" ]]; then RUN_RENDER=1; fi
        if [[ "${FINISH_RESUME}" == "video" ]]; then
            echo "ERROR: --no_video conflicts with --resume_from video"
            exit 1
        fi
        if [[ "${RUN_BUILD}" -eq 1 ]]; then
            PROXY_ARGS=(--config "${CONFIG}")
            [[ -n "${NUM_FRAMES}" ]] && PROXY_ARGS+=(--num_frames "${NUM_FRAMES}")
            python scripts/1_2c_build_smplx_proxy.py "${PROXY_ARGS[@]}"
        fi
        if [[ "${RUN_RENDER}" -eq 1 ]]; then
            RENDER_ARGS=(--config "${CONFIG}")
            [[ -n "${NUM_FRAMES}" ]] && RENDER_ARGS+=(--num_frames "${NUM_FRAMES}")
            [[ -n "${TRAJECTORY_JSON}" ]] && RENDER_ARGS+=(--trajectory_json "${TRAJECTORY_JSON}")
            python run_pipeline.py stage_1b "${RENDER_ARGS[@]}"
        fi
    else
        echo ">>> Stage 1 finish: build_proxy -> render -> video"
        FINISH_ARGS=("${PIPELINE_ARGS[@]}")
        [[ -n "${FINISH_RESUME}" ]] && FINISH_ARGS+=(--resume_from "${FINISH_RESUME}")
        python run_pipeline.py stage_1_smplx_finish "${FINISH_ARGS[@]}"
    fi
fi

echo ""
echo "============================================================"
echo " SMPL-X full pipeline complete"
echo "============================================================"
echo " Prepared:  ${PREPARED}"
echo " Dense FG:  {frame}/pointcloud/{frame}_foreground_smplx_proxy.*"
echo " Renders:   ${RENDER_BASE}/raw_images/"
if [[ "${NO_VIDEO}" -eq 0 ]]; then
    echo " Video:     check outputs/videos/ and ${RENDER_BASE}/inference/"
fi
echo " Visualize: python scripts/1_2_visualization.py --config ${CONFIG}"
echo "============================================================"
