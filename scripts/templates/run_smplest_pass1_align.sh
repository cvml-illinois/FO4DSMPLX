#!/usr/bin/env bash
# SMPLest-X canonical meshes + ViTPose++ Pass-1 alignment (prepared; do not run yet).
#
# Mirrors WHAC Pass-1 flow, but:
#   - backend: smplest_x
#   - align.source: canon  (Sim(3) on pelvis-centered / R_root^{-1} meshes)
#   - temporal.enabled: false (Pass-1 only; inspect pass1/sim3_trajectory.png first)
#
# Prerequisites:
#   - Stage 0 prepared frames
#   - Existing vggt-omega mask-only lifts (foreground_1_view)
#   - Canonical meshes from run_smplest_canonicalize_viz.sh
#
# Usage (after inspecting canon preview):
#   bash scripts/templates/run_smplest_pass1_align.sh --scene kick
#   bash scripts/templates/run_smplest_pass1_align.sh --scene kick --num_frames 10
#   bash scripts/templates/run_smplest_pass1_align.sh --scene kick --run-estimation
#
# This script is prepared for step 3 — do not submit until steps 1–2 look good.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
cd "${PROJECT_ROOT}"

SCENE=""
CONFIG=""
NUM_FRAMES=""
SKIP_CLEANUP=0
RUN_ESTIMATION=0
SKIP_CANON=0
SKIP_ALIGN=0
EXTRA_ARGS=()

usage() {
    sed -n '1,28p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene) SCENE="$2"; shift 2 ;;
        --config) CONFIG="$2"; shift 2 ;;
        --num_frames) NUM_FRAMES="$2"; shift 2 ;;
        --skip-cleanup) SKIP_CLEANUP=1; shift ;;
        --run-estimation) RUN_ESTIMATION=1; shift ;;
        --skip-canon) SKIP_CANON=1; shift ;;
        --skip-align) SKIP_ALIGN=1; shift ;;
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
    echo "ERROR: CUDA required for ViTPose Pass-1"
    exit 1
fi

# ViTPose Pass-1 needs mmcv (+ mmpose stack).
if ! python - <<'PY'
import importlib.util
import sys
from pathlib import Path
if importlib.util.find_spec('mmcv') is None:
    raise SystemExit(1)
repo = Path('third_party/ViTPose').resolve()
sys.path.insert(0, str(repo))
from mmpose.apis import init_pose_model  # noqa: F401
PY
then
    echo "ERROR: ViTPose/mmcv stack not importable in $(command -v python)"
    echo "  Install into freeorbit4dtest: bash scripts/install_vitpose_deps.sh"
    exit 1
fi

echo "============================================================"
echo " SMPLest-X canon + ViTPose Pass-1 alignment"
echo "============================================================"
echo " Config: ${CONFIG}"
echo " Scene:  ${SCENE}"
echo "============================================================"

# Validate / temporarily force expected Pass-1 settings via runtime overrides in align.
python - <<PY
import sys
sys.path.insert(0, ".")
from utils.config import Config
c = Config("${CONFIG}")
backend = c.get("stage_1.smplx.backend")
joint = c.get("stage_1.smplx.align.joint_source")
temporal = c.get("stage_1.smplx.align.temporal.enabled")
prepared = c.get("project.output_prepared")
print(f" backend={backend} joint={joint} temporal={temporal}")
print(f" prepared={prepared}")
print(" NOTE: this runner forces align.source=canon and temporal.enabled=false")
if str(backend) not in ("smplest_x", "smplest-x", "smplest"):
    print(f" WARNING: config backend={backend!r}; prefer smplest_x for this experiment")
assert joint == "vitpose", f"expected joint_source=vitpose, got {joint}"
PY

COMMON_ARGS=(--config "${CONFIG}")
[[ -n "${NUM_FRAMES}" ]] && COMMON_ARGS+=(--num_frames "${NUM_FRAMES}")

if [[ "${SKIP_CLEANUP}" -eq 0 ]]; then
    echo ""
    echo "[1/4] Cleaning stale alignment / proxy outputs (keeps fits + lifts)"
    bash scripts/templates/cleanup_smplx_align_proxy_render.sh --config "${CONFIG}" || true
else
    echo "[1/4] Skipping cleanup (--skip-cleanup)"
fi

if [[ "${RUN_ESTIMATION}" -eq 1 ]]; then
    echo ""
    echo "[2/4] SMPLest-X estimation"
    # Avoid "${EXTRA_ARGS[@]:-}" — empty arrays expand to a blank argv entry.
    EST_ARGS=(--config "${CONFIG}")
    [[ -n "${NUM_FRAMES}" ]] && EST_ARGS+=(--num_frames "${NUM_FRAMES}")
    [[ ${#EXTRA_ARGS[@]} -gt 0 ]] && EST_ARGS+=("${EXTRA_ARGS[@]}")
    bash scripts/templates/run_smplx_estimation_smplest_x_shared_beta_refine.sh \
        "${EST_ARGS[@]}"
else
    echo "[2/4] Skipping estimation (pass --run-estimation to fit)"
fi

if [[ "${SKIP_CANON}" -eq 0 ]]; then
    echo ""
    echo "[3/4] Canonicalize + preview"
    CANON_ARGS=(--config "${CONFIG}")
    [[ -n "${NUM_FRAMES}" ]] && CANON_ARGS+=(--num_frames "${NUM_FRAMES}")
    bash scripts/templates/run_smplest_canonicalize_viz.sh \
        "${CANON_ARGS[@]}"
else
    echo "[3/4] Skipping canonicalize (--skip-canon)"
fi

if [[ "${SKIP_ALIGN}" -eq 0 ]]; then
    echo ""
    echo "[4/4] ViTPose++ Pass-1 alignment on CANON meshes (temporal off)"
    OVERRIDDEN_CFG="$(mktemp "${TMPDIR:-/tmp}/smplest_pass1_XXXXXX.yaml")"
    export FO4D_CONFIG="${CONFIG}"
    export FO4D_NUM_FRAMES="${NUM_FRAMES}"
    export FO4D_OVERRIDE_CFG="${OVERRIDDEN_CFG}"
    python - <<'PY'
import os
from utils.config import Config

config = Config(os.environ['FO4D_CONFIG'])
config.update('stage_1.smplx.enabled', True)
config.update('stage_1.smplx.backend', 'smplest_x')
config.update('stage_1.smplx.align.source', 'canon')
config.update('stage_1.smplx.align.joint_source', 'vitpose')
config.update('stage_1.smplx.align.temporal.enabled', False)
config.update('stage_1.smplx.align.dense_align', False)
num_frames = os.environ.get('FO4D_NUM_FRAMES') or None
if num_frames:
    config.update('common.num_frames', int(num_frames))
out = os.environ['FO4D_OVERRIDE_CFG']
config.save(out)
print(f'Wrote override config: {out}')
print(f"  source={config.get('stage_1.smplx.align.source')} "
      f"temporal={config.get('stage_1.smplx.align.temporal.enabled')}")
PY
    ALIGN_ARGS=(--config "${OVERRIDDEN_CFG}")
    [[ -n "${NUM_FRAMES}" ]] && ALIGN_ARGS+=(--num_frames "${NUM_FRAMES}")
    bash scripts/run_smplx_align_only.sh "${ALIGN_ARGS[@]}"
    rm -f "${OVERRIDDEN_CFG}"
else
    echo "[4/4] Skipping alignment (--skip-align)"
fi

echo ""
echo "============================================================"
echo " Visualize:"
echo "   python scripts/1_alignment_visualization.py --config ${CONFIG} --port 8080"
echo " Pass-1 graphs:"
echo "   outputs/prepared/${SCENE}/smplx/debug/temporal/pass1/sim3_trajectory.png"
echo "============================================================"
