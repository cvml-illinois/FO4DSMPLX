#!/usr/bin/env bash
# SMPL-X finish pipeline: build geometry-complete FG proxy -> render -> Stage 2 video.
#
# Prerequisites under outputs/prepared/<scene>/:
#   - global_background.ply, global_camera.json (monocular DPG lift)
#   - {frame}/smplx/{frame}_smplx_world.npz (alignment)
#
# Usage:
#   bash scripts/templates/run_smplx_finish_pipeline.sh --scene waves
#   bash scripts/templates/run_smplx_finish_pipeline.sh --scene zou --resume_from render
#   bash scripts/templates/run_smplx_finish_pipeline.sh --config configs/scenes/run1.yaml
#
# Delta GPU (Slurm):
#   bash scripts/templates/sbatch_smplx_finish_pipeline.sh --scene waves
#   bash scripts/templates/sbatch_smplx_finish_pipeline.sh --config configs/scenes/breakdance_dense_test.yaml --num_frames 10
#
# All SMPL-X human scenes:
#   for s in run1 run2 waves zou simone vault; do
#     bash scripts/templates/run_smplx_finish_pipeline.sh --scene "$s"
#   done

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
RESUME_FROM=""
TRAJECTORY_JSON=""
TRAJECTORY_NAME=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --resume_from) RESUME_FROM="$2"; shift 2 ;;
        --trajectory_json) TRAJECTORY_JSON="$2"; shift 2 ;;
        --trajectory_name) TRAJECTORY_NAME="$2"; shift 2 ;;
        -h|--help)
            sed -n '1,20p' "$0"
            exit 0
            ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    [[ -n "${SCENE}" ]] || { echo "ERROR: pass --scene or --config"; exit 1; }
    CONFIG="configs/scenes/${SCENE}.yaml"
fi
[[ -f "${CONFIG}" ]] || { echo "ERROR: config not found: ${CONFIG}"; exit 1; }

if [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4d/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4d/bin:${PATH}"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

echo "============================================================"
echo " SMPL-X finish: proxy -> render -> video"
echo "============================================================"
echo " Config: ${CONFIG}"
echo "============================================================"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA required. Use sbatch wrapper on a GPU node."
    exit 1
fi

PIPELINE_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && PIPELINE_ARGS+=(--num_frames "${NUM_FRAMES}")
[[ -n "${RESUME_FROM}" ]] && PIPELINE_ARGS+=(--resume_from "${RESUME_FROM}")
[[ -n "${TRAJECTORY_JSON}" ]] && PIPELINE_ARGS+=(--trajectory_json "${TRAJECTORY_JSON}")
[[ -n "${TRAJECTORY_NAME}" ]] && PIPELINE_ARGS+=(--trajectory_name "${TRAJECTORY_NAME}")
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && PIPELINE_ARGS+=("${EXTRA_ARGS[@]}")

python run_pipeline.py stage_1_smplx_finish "${PIPELINE_ARGS[@]}"

echo "============================================================"
echo " SMPL-X finish complete"
echo "============================================================"
