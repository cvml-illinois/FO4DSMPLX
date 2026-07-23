#!/usr/bin/env bash
# SMPL-X human pipeline: estimation + optional monocular lift + alignment.
# Skips SV4D multiview and VGGT when stage_1.smplx.pipeline_mode: human_only.
#
# Exports per-frame posed meshes and alignment debug artifacts:
#   outputs/prepared/<scene>/{frame_id}/smplx/{frame_id}_smplx.ply
#   outputs/prepared/<scene>/{frame_id}/smplx/{frame_id}_smplx_world.ply
#   outputs/prepared/<scene>/{frame_id}/smplx/debug/{frame_id}_joints_overlay.png
#   outputs/prepared/<scene>/{frame_id}/smplx/debug/{frame_id}_mesh_projection.png
#   outputs/prepared/<scene>/{frame_id}/smplx/debug/{frame_id}_partial_fg_plus_mesh.ply
#
# Usage:
#   bash scripts/templates/run_smplx_estimation.sh --scene waves
#   bash scripts/templates/run_smplx_estimation.sh --scene waves --prepare
#   bash scripts/templates/run_smplx_estimation.sh --scene waves --monocular --align
#
# Prerequisites (once):
#   source scripts/use_freeorbit4d_env.sh
#   bash scripts/install_vendor_deps.sh
#   bash scripts/download_smplx_checkpoints.sh
#   # SMPL-X body .pkl in third_party/SMPLest-X/human_models/.../SMPLX_NEUTRAL.pkl
#
# Usage:
#   bash scripts/templates/run_smplx_estimation.sh --scene waves
#   bash scripts/templates/run_smplx_estimation.sh --config configs/scenes/waves.yaml
#   bash scripts/templates/run_smplx_estimation.sh --scene waves --prepare     # Stage 0 first
#   bash scripts/templates/run_smplx_estimation.sh --scene waves --num_frames 3
#   bash scripts/templates/run_smplx_estimation.sh --scene waves --no_refine_poses
#
# For a new scene under data/<name>/:
#   bash scripts/templates/new_smplx_scene_config.sh <name>
#   bash scripts/templates/run_smplx_estimation.sh --scene <name> --prepare

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
PREPARE=0
MONOCULAR=0
ALIGN=0
NO_REFINE=0
SHARED_BETA_METHOD=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene)
            SCENE="$2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --num_frames)
            NUM_FRAMES="$2"
            shift 2
            ;;
        --prepare)
            PREPARE=1
            shift
            ;;
        --monocular)
            MONOCULAR=1
            shift
            ;;
        --align)
            ALIGN=1
            shift
            ;;
        --no_refine_poses)
            NO_REFINE=1
            shift
            ;;
        --shared_beta_method)
            SHARED_BETA_METHOD="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '1,28p' "$0"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    if [[ -z "${SCENE}" ]]; then
        echo "ERROR: pass --scene <name> or --config <yaml>"
        exit 1
    fi
    CONFIG="configs/scenes/${SCENE}.yaml"
fi

if [[ ! -f "${CONFIG}" ]]; then
    echo "ERROR: config not found: ${CONFIG}"
    echo "  Create one with: bash scripts/templates/new_smplx_scene_config.sh ${SCENE:-<scene>}"
    exit 1
fi

SMPLEST_CKPT="${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models/smplest_x_h/smplest_x_h.pth.tar"
SMPLX_BODY="${PROJECT_ROOT}/third_party/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.pkl"
YOLO="${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models/yolov8x.pt"
SV4D_CKPT="${PROJECT_ROOT}/checkpoints/sv4d/sv4d2.safetensors"

# ---- Environment ----
if [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4d/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4d/bin:${PATH}"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

echo "============================================================"
echo " SMPL-X estimation only (SMPLest-X)"
echo "============================================================"
echo " Config:  ${CONFIG}"
echo " Prepare: $([[ "${PREPARE}" -eq 1 ]] && echo yes || echo no)"
echo "============================================================"

# ---- Preflight ----
for pkg in smplx ultralytics json_tricks trimesh; do
    python -c "import ${pkg}" 2>/dev/null || {
        echo "ERROR: missing Python package '${pkg}'"
        echo "  bash scripts/install_vendor_deps.sh"
        exit 1
    }
done
echo "  vendor imports: OK"

if [[ ! -f "${SMPLEST_CKPT}" ]]; then
    echo "ERROR: SMPLest-X checkpoint missing: ${SMPLEST_CKPT}"
    echo "  bash scripts/download_smplx_checkpoints.sh"
    exit 1
fi
echo "  SMPLest-X checkpoint: OK"

if [[ ! -f "${SMPLX_BODY}" ]]; then
    echo "ERROR: SMPL-X body model missing: ${SMPLX_BODY}"
    echo "  Register at https://smpl-x.is.tue.mpg.de/ and place SMPLX_NEUTRAL.pkl there."
    exit 1
fi
echo "  SMPL-X body model: OK"

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA is not available on this node."
    echo "  Use a GPU node or: bash scripts/templates/sbatch_smplx_estimation.sh --scene ${SCENE:-...}"
    exit 1
fi
echo "  CUDA: OK ($(python -c 'import torch; print(torch.cuda.get_device_name(0))'))"

read -r PREPARED INPUT_IMAGES PIPELINE_MODE <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
c = Config("${CONFIG}")
print(
    c.get("project.output_prepared"),
    c.get("project.input_images"),
    c.get("stage_1.smplx.pipeline_mode", "default"),
)
PY
)"

HUMAN_ONLY=0
if [[ "${PIPELINE_MODE}" == "human_only" ]]; then
    HUMAN_ONLY=1
fi

if [[ "${PREPARE}" -eq 1 ]]; then
    if [[ ! -d "${INPUT_IMAGES}" ]]; then
        echo "ERROR: Stage 0 input images missing: ${INPUT_IMAGES}"
        exit 1
    fi
    if [[ "${HUMAN_ONLY}" -eq 0 && ! -f "${SV4D_CKPT}" ]]; then
        echo "ERROR: SV4D checkpoint required for multiview --prepare: ${SV4D_CKPT}"
        echo "  bash download_checkpoints.sh required"
        echo "  Or set stage_1.smplx.pipeline_mode: human_only for direct prep"
        exit 1
    fi
    echo ""
    if [[ "${HUMAN_ONLY}" -eq 1 ]]; then
        echo "Running Stage 0 (direct preparation, no SV4D) ..."
    else
        echo "Running Stage 0 (multiview + preparation) ..."
    fi
    STAGE0_ARGS=(--config "${CONFIG}")
    if [[ -n "${NUM_FRAMES}" ]]; then
        STAGE0_ARGS+=(--num_frames "${NUM_FRAMES}")
    fi
    python run_pipeline.py stage_0 "${STAGE0_ARGS[@]}"
fi

if [[ ! -d "${PREPARED}" ]]; then
    echo "ERROR: prepared data missing: ${PREPARED}"
    echo "  Run with --prepare after placing images/masks under data/<scene>/"
    echo "  Or: python run_pipeline.py stage_0 --config ${CONFIG}"
    exit 1
fi

if [[ ! -f "${YOLO}" ]]; then
    echo "Prefetching YOLOv8x detector ..."
    mkdir -p "$(dirname "${YOLO}")"
    huggingface-cli download waanqii/SMPLest-X yolov8x.pt \
        --local-dir "${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models" 2>/dev/null || true
fi

python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
from core.smplx_estimator import SMPLestXEstimator
from core.smplx_paths import find_frame_source_image, resolve_data_dir

c = Config("${CONFIG}")
est = SMPLestXEstimator.from_config(c)
prepared = resolve_data_dir("${PREPARED}")
est.validate_setup(str(prepared))
img = find_frame_source_image(prepared, "00000")
print(f"  SMPL-X preflight: OK ({img})")
PY

# ---- Estimation (1.2a only) ----
SMPLEX_ARGS=(--config "${CONFIG}" --folder "${PREPARED}")
if [[ -n "${NUM_FRAMES}" ]]; then
    SMPLEX_ARGS+=(--num_frames "${NUM_FRAMES}")
fi
if [[ "${NO_REFINE}" -eq 1 ]]; then
    SMPLEX_ARGS+=(--no_refine_poses)
fi
if [[ -n "${SHARED_BETA_METHOD}" ]]; then
    SMPLEX_ARGS+=(--shared_beta_method "${SHARED_BETA_METHOD}")
fi

echo ""
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "Running: python scripts/1_2a_smplx.py ${SMPLEX_ARGS[*]} ${EXTRA_ARGS[*]}"
    echo ""
    python scripts/1_2a_smplx.py "${SMPLEX_ARGS[@]}" "${EXTRA_ARGS[@]}"
else
    echo "Running: python scripts/1_2a_smplx.py ${SMPLEX_ARGS[*]}"
    echo ""
    python scripts/1_2a_smplx.py "${SMPLEX_ARGS[@]}"
fi

# ---- Mesh export (idempotent safety net) ----
EXPORT_ARGS=(--config "${CONFIG}")
if [[ -n "${NUM_FRAMES}" ]]; then
    EXPORT_ARGS+=(--num_frames "${NUM_FRAMES}")
fi
echo ""
echo "Ensuring mesh exports ..."
python scripts/export_smplx_meshes.py "${EXPORT_ARGS[@]}"

# ---- Verify ----
echo ""
echo "Verifying SMPL-X outputs ..."
export VERIFY_CONFIG="${CONFIG}"
export VERIFY_NUM_FRAMES="${NUM_FRAMES}"
python - <<'PY'
import sys
from pathlib import Path

from utils.config import Config
from utils.file_io import find_frame_dirs

config_path = __import__("os").environ["VERIFY_CONFIG"]
num_frames = __import__("os").environ.get("VERIFY_NUM_FRAMES") or None
num_frames = int(num_frames) if num_frames else None

c = Config(config_path)
prepared = Path(c.get("project.output_prepared"))
if not prepared.is_dir():
    print(f"ERROR: missing prepared dir: {prepared}")
    sys.exit(1)

frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
if not frame_ids:
    print(f"ERROR: no frame directories under {prepared}")
    sys.exit(1)

npz_ok = ply_ok = 0
for fid in frame_ids:
    npz = prepared / fid / "smplx" / f"{fid}_smplx.npz"
    ply = prepared / fid / "smplx" / f"{fid}_smplx.ply"
    if npz.is_file():
        npz_ok += 1
    if ply.is_file():
        ply_ok += 1

shared_beta = prepared / "smplx" / "shared_beta.npz"
shared_ply = prepared / "smplx" / "shared_shape_rest.ply"

print(f"  SMPL-X npz:  {npz_ok}/{len(frame_ids)} frame(s)")
print(f"  SMPL-X ply:  {ply_ok}/{len(frame_ids)} frame(s)")
print(f"  shared beta: {shared_beta}" + (" OK" if shared_beta.is_file() else " MISSING"))
print(f"  shared mesh: {shared_ply}" + (" OK" if shared_ply.is_file() else " MISSING"))

if npz_ok < len(frame_ids) or ply_ok < len(frame_ids):
    print("ERROR: missing per-frame SMPL-X outputs")
    sys.exit(1)
if not shared_ply.is_file():
    print("ERROR: missing shared rest-shape mesh")
    sys.exit(1)
PY

echo ""
echo "============================================================"
echo " SMPL-X estimation complete"
echo "============================================================"
echo " Prepared:     ${PREPARED}"
echo " Per-frame:    {frame_id}/smplx/{frame_id}_smplx.ply"
echo " Shared shape: ${PREPARED}/smplx/shared_shape_rest.ply"
echo "============================================================"

if [[ "${MONOCULAR}" -eq 1 || "${ALIGN}" -eq 1 ]]; then
    STAGE1A_ARGS=(--config "${CONFIG}")
    if [[ -n "${NUM_FRAMES}" ]]; then
        STAGE1A_ARGS+=(--num_frames "${NUM_FRAMES}")
    fi
    if [[ "${MONOCULAR}" -eq 1 && "${ALIGN}" -eq 0 ]]; then
        echo ""
        echo "Running monocular DPG lift ..."
        python run_pipeline.py stage_1a_smplx "${STAGE1A_ARGS[@]}" --resume_from monocular
    elif [[ "${ALIGN}" -eq 1 ]]; then
        echo ""
        if [[ "${MONOCULAR}" -eq 1 ]]; then
            echo "Running monocular DPG lift + SMPL-X alignment ..."
            python run_pipeline.py stage_1a_smplx "${STAGE1A_ARGS[@]}" --resume_from monocular
        else
            echo "Running SMPL-X alignment (requires monocular lift) ..."
            python run_pipeline.py stage_1a_smplx "${STAGE1A_ARGS[@]}" --resume_from smplx_align
        fi
    fi
fi
