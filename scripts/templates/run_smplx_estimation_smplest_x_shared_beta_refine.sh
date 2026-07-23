#!/usr/bin/env bash
# SMPLest-X estimation: shared beta (median/mean) + per-frame pose refinement.
# Exports mesh overlay preview MP4 on the input video (alpha from config).
#
# Usage:
#   bash scripts/templates/run_smplx_estimation_smplest_x_shared_beta_refine.sh --scene breakdance
#   bash scripts/templates/run_smplx_estimation_smplest_x_shared_beta_refine.sh --scene waves --num_frames 3
#   bash scripts/templates/run_smplx_estimation_smplest_x_shared_beta_refine.sh --scene run1 --no_cleanup
#
# Output preview:
#   outputs/prepared/<scene>/smplx/smplx_cam_mesh_preview.mp4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
NO_CLEANUP=0
SHARED_BETA_METHOD=""
OVERLAY_ALPHA=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --no_cleanup) NO_CLEANUP=1; shift ;;
        --shared_beta_method) SHARED_BETA_METHOD="$2"; shift 2 ;;
        --overlay_alpha) OVERLAY_ALPHA="$2"; shift 2 ;;
        -h|--help)
            sed -n '1,18p' "$0"
            exit 0
            ;;
        *)
            # Ignore blank argv entries (e.g. callers using "${ARR[@]:-}" when empty).
            if [[ -n "$1" ]]; then
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [[ -z "${CONFIG}" ]]; then
    [[ -n "${SCENE}" ]] || { echo "ERROR: pass --scene <name> or --config <yaml>"; exit 1; }
    CONFIG="configs/scenes/${SCENE}.yaml"
fi

[[ -f "${CONFIG}" ]] || { echo "ERROR: config not found: ${CONFIG}"; exit 1; }

SMPLEST_CKPT="${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models/smplest_x_h/smplest_x_h.pth.tar"
SMPLX_BODY="${PROJECT_ROOT}/third_party/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.pkl"
YOLO="${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models/yolov8x.pt"

if [[ -x "/projects/bbug/ht28/conda_envs/freeorbit4d/bin/python" ]]; then
    export PATH="/projects/bbug/ht28/conda_envs/freeorbit4d/bin:${PATH}"
elif [[ -f "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/scripts/use_freeorbit4d_env.sh"
fi

echo "============================================================"
echo " SMPLest-X shared-beta + pose refit + mesh overlay"
echo "============================================================"
echo " Config:    ${CONFIG}"
echo " Cleanup:   $([[ "${NO_CLEANUP}" -eq 1 ]] && echo skip || echo yes)"
echo "============================================================"

for pkg in smplx ultralytics json_tricks trimesh; do
    python -c "import ${pkg}" 2>/dev/null || {
        echo "ERROR: missing Python package '${pkg}'"
        echo "  bash scripts/install_vendor_deps.sh"
        exit 1
    }
done

[[ -f "${SMPLEST_CKPT}" ]] || {
    echo "ERROR: SMPLest-X checkpoint missing: ${SMPLEST_CKPT}"
    echo "  bash scripts/download_smplx_checkpoints.sh"
    exit 1
}
[[ -f "${SMPLX_BODY}" ]] || {
    echo "ERROR: SMPL-X body model missing: ${SMPLX_BODY}"
    exit 1
}

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA is not available on this node."
    exit 1
fi
echo "  CUDA: OK ($(python -c 'import torch; print(torch.cuda.get_device_name(0))'))"

read -r PREPARED SHARED_METHOD REFINE_STEPS OVERLAY_ALPHA_CFG <<< "$(python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
c = Config("${CONFIG}")
print(
    c.get("project.output_prepared"),
    c.get("stage_1.smplx.shared_beta_method", "median"),
    c.get("stage_1.smplx.pose_refine_steps", 30),
    c.get("stage_1.smplx.visualization.overlay_alpha", 0.78),
)
PY
)"

[[ -d "${PREPARED}" ]] || {
    echo "ERROR: prepared data missing: ${PREPARED}"
    echo "  Run Stage 0 first or use run_smplx_estimation.sh --prepare"
    exit 1
}

if [[ ! -f "${YOLO}" ]]; then
    echo "Prefetching YOLOv8x detector ..."
    mkdir -p "$(dirname "${YOLO}")"
    huggingface-cli download waanqii/SMPLest-X yolov8x.pt \
        --local-dir "${PROJECT_ROOT}/third_party/SMPLest-X/pretrained_models" 2>/dev/null || true
fi

if [[ "${NO_CLEANUP}" -eq 0 ]]; then
    echo ""
    bash "${SCRIPT_DIR}/cleanup_smplx_estimation_outputs.sh" --config "${CONFIG}"
fi

SMPLEX_ARGS=(--config "${CONFIG}" --folder "${PREPARED}" --backend smplest_x --refine_poses)
[[ -n "${NUM_FRAMES}" ]] && SMPLEX_ARGS+=(--num_frames "${NUM_FRAMES}")
[[ -n "${SHARED_BETA_METHOD}" ]] && SMPLEX_ARGS+=(--shared_beta_method "${SHARED_BETA_METHOD}")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    SMPLEX_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo ""
echo "Running SMPLest-X estimation (shared beta=${SHARED_BETA_METHOD:-${SHARED_METHOD}}, pose refit steps=${REFINE_STEPS}) ..."
echo "  python scripts/1_2a_smplx.py ${SMPLEX_ARGS[*]}"
python scripts/1_2a_smplx.py "${SMPLEX_ARGS[@]}"

echo ""
echo "Ensuring per-frame mesh exports ..."
EXPORT_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && EXPORT_ARGS+=(--num_frames "${NUM_FRAMES}")
python scripts/export_smplx_meshes.py "${EXPORT_ARGS[@]}"

PREVIEW_ALPHA="${OVERLAY_ALPHA:-${OVERLAY_ALPHA_CFG}}"

PREVIEW_ARGS=(--config "${CONFIG}" --overlay --overlay_alpha "${PREVIEW_ALPHA}")
[[ -n "${NUM_FRAMES}" ]] && PREVIEW_ARGS+=(--num_frames "${NUM_FRAMES}")

echo ""
echo "Exporting cam-space mesh overlay preview (alpha=${PREVIEW_ALPHA}) ..."
bash "${SCRIPT_DIR}/run_smplx_cam_mesh_preview.sh" "${PREVIEW_ARGS[@]}"

echo ""
echo "Verifying outputs ..."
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
frame_ids = find_frame_dirs(str(prepared), max_frames=num_frames)
if not frame_ids:
    print(f"ERROR: no frame directories under {prepared}")
    sys.exit(1)

npz_ok = ply_ok = raw_ok = 0
for fid in frame_ids:
    smplx_dir = prepared / fid / "smplx"
    if (smplx_dir / f"{fid}_smplx_raw.npz").is_file():
        raw_ok += 1
    if (smplx_dir / f"{fid}_smplx.npz").is_file():
        npz_ok += 1
    if (smplx_dir / f"{fid}_smplx.ply").is_file():
        ply_ok += 1

shared_beta = prepared / "smplx" / "shared_beta.npz"
preview = prepared / "smplx" / "smplx_cam_mesh_preview.mp4"
print(f"  raw npz:      {raw_ok}/{len(frame_ids)}")
print(f"  final npz:    {npz_ok}/{len(frame_ids)}")
print(f"  final ply:    {ply_ok}/{len(frame_ids)}")
print(f"  shared beta:  {shared_beta}" + (" OK" if shared_beta.is_file() else " MISSING"))
print(f"  preview mp4:  {preview}" + (" OK" if preview.is_file() else " MISSING"))

if npz_ok < 1 or not preview.is_file() or not shared_beta.is_file():
    print("ERROR: missing SMPL-X outputs, shared beta, or preview video")
    sys.exit(1)
PY

echo ""
echo "============================================================"
echo " SMPLest-X shared-beta + pose refit complete"
echo "============================================================"
echo " Prepared:     ${PREPARED}"
echo " Shared beta:  ${PREPARED}/smplx/shared_beta.npz"
echo " Preview:      ${PREPARED}/smplx/smplx_cam_mesh_preview.mp4"
echo "============================================================"
