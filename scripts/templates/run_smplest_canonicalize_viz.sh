#!/usr/bin/env bash
# SMPLest-X mesh canonicalization + frontal mesh-raster preview (steps 1–2).
#
# Canonicalization is CPU/numpy. Mesh raster preview uses PyTorch3D (GPU preferred;
# --device cpu works but is slower).
#
# By default assumes SMPLest-X fits already exist. Pass --run-estimation to fit
# first (requires GPU). Does NOT run Pass-1 alignment.
#
# Usage:
#   bash scripts/templates/run_smplest_canonicalize_viz.sh --scene kick
#   bash scripts/templates/run_smplest_canonicalize_viz.sh --scene kick --num_frames 8
#   bash scripts/templates/run_smplest_canonicalize_viz.sh --scene kick --run-estimation
#   bash scripts/templates/run_smplest_canonicalize_viz.sh --scene kick --device cpu
#   bash scripts/templates/run_smplest_canonicalize_viz.sh --scene kick --keep_root_rot
#
# Outputs:
#   outputs/prepared/<scene>/{frame}/smplx/{frame}_smplx_canon.{npz,ply}
#   outputs/prepared/<scene>/smplx/canonicalize_size_stats.json
#   outputs/prepared/<scene>/smplx/smplx_canon_mesh_preview.mp4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
RENDER_DEVICE=""
RUN_ESTIMATION=0
KEEP_ROOT_ROT=0
SKIP_VIZ=0
KEEP_FRAMES=0
EXTRA_ARGS=()

usage() {
    sed -n '1,28p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --device|--render_device) RENDER_DEVICE="$2"; shift 2 ;;
        --run-estimation) RUN_ESTIMATION=1; shift ;;
        --keep_root_rot) KEEP_ROOT_ROT=1; shift ;;
        --skip-viz) SKIP_VIZ=1; shift ;;
        --keep_frames) KEEP_FRAMES=1; shift ;;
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

echo "============================================================"
echo " SMPLest-X canonicalize + canon mesh preview"
echo "============================================================"
echo " Config: ${CONFIG}"
echo " Scene:  ${SCENE}"
echo "============================================================"

COMMON_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && COMMON_ARGS+=(--num_frames "${NUM_FRAMES}")

if [[ "${RUN_ESTIMATION}" -eq 1 ]]; then
    if ! python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        echo "ERROR: --run-estimation requires CUDA"
        exit 1
    fi
    echo ""
    echo "[1/3] SMPLest-X estimation (shared beta + pose refine)"
    # Do not use "${EXTRA_ARGS[@]:-}" — when empty it expands to one blank
    # argument and argparse fails with "unrecognized arguments: ".
    EST_ARGS=(--config "${CONFIG}" --no_cleanup)
    [[ -n "${NUM_FRAMES}" ]] && EST_ARGS+=(--num_frames "${NUM_FRAMES}")
    [[ ${#EXTRA_ARGS[@]} -gt 0 ]] && EST_ARGS+=("${EXTRA_ARGS[@]}")
    bash scripts/templates/run_smplx_estimation_smplest_x_shared_beta_refine.sh \
        "${EST_ARGS[@]}"
else
    echo ""
    echo "[1/3] Skipping estimation (use --run-estimation to fit SMPLest-X)"
    python - <<PY
import sys
from pathlib import Path
sys.path.insert(0, ".")
from utils.config import Config
from utils.file_io import find_frame_dirs
from core.stage_1a_artifacts import smplx_output_path
c = Config("${CONFIG}")
prepared = Path(c.get("project.output_prepared"))
n = ${NUM_FRAMES:-None}
frame_ids = find_frame_dirs(str(prepared), max_frames=None if n in (None, "") else int(n) if str(n) != "None" else None)
fitted = [f for f in frame_ids if smplx_output_path(prepared, f).is_file()]
if not fitted:
    raise SystemExit(f"ERROR: no SMPL-X fits under {prepared}. Pass --run-estimation or fit first.")
print(f"  Found {len(fitted)} fit(s) under {prepared}")
PY
fi

echo ""
echo "[2/3] Canonicalize (pelvis center"
if [[ "${KEEP_ROOT_ROT}" -eq 1 ]]; then
    echo "       + keep root rotation)"
else
    echo "       + remove_root_rot)"
fi
CANON_ARGS=("${COMMON_ARGS[@]}")
[[ "${KEEP_ROOT_ROT}" -eq 1 ]] && CANON_ARGS+=(--keep_root_rot)
python scripts/1_2a_smplx_canonicalize.py "${CANON_ARGS[@]}"

if [[ "${SKIP_VIZ}" -eq 0 ]]; then
    echo ""
    echo "[3/3] Canon mesh rasterization preview"
    VIZ_ARGS=("${COMMON_ARGS[@]}")
    if [[ -n "${RENDER_DEVICE}" ]]; then
        VIZ_ARGS+=(--render_device "${RENDER_DEVICE}")
    elif ! python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        echo "  CUDA unavailable — using --render_device cpu"
        VIZ_ARGS+=(--render_device cpu)
    fi
    [[ "${KEEP_FRAMES}" -eq 1 ]] && VIZ_ARGS+=(--keep_frames)
    python scripts/export_smplx_canon_mesh_video.py "${VIZ_ARGS[@]}"
else
    echo "[3/3] Skipping visualization (--skip-viz)"
fi

echo ""
echo "============================================================"
echo " Done"
echo " Size stats: outputs/prepared/${SCENE}/smplx/canonicalize_size_stats.json"
echo " Preview:    outputs/prepared/${SCENE}/smplx/smplx_canon_mesh_preview.mp4"
echo " Next (Pass-1, do not run until preview looks good):"
echo "   bash scripts/templates/run_smplest_pass1_align.sh --scene ${SCENE}"
echo "============================================================"
