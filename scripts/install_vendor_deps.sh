#!/bin/bash
# Install SMPL-X / SMPLest-X Python dependencies.
#
# Strategy:
#   1. If the active conda env is writable (freeorbit4d), pip install normally.
#   2. Otherwise fall back to project-local .vendor_py/ (shared HPC module envs).
#
# Usage:
#   conda activate /projects/bbug/ht28/conda_envs/freeorbit4d
#   bash scripts/install_vendor_deps.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENDOR_DIR="${PROJECT_ROOT}/.vendor_py"

PKGS=(
    "smplx==0.1.28"
    "ultralytics"
    "json-tricks"
    "ultralytics-thop"
    "polars"
    "polars-runtime-32"
)

echo "============================================================"
echo " Install SMPL-X / SMPLest-X Python dependencies"
echo "============================================================"
echo " Python: $(command -v python) ($(python -V 2>&1))"
echo " PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-unset}"
echo "============================================================"

if ! python -c "import open3d" >/dev/null 2>&1; then
    echo ""
    echo "WARNING: open3d is not importable. Activate freeorbit4d first:"
    echo "  conda activate /projects/bbug/ht28/conda_envs/freeorbit4d"
    echo ""
fi

SITE_PACKAGES="$(python - <<'PY'
import site
pkgs = site.getsitepackages()
print(pkgs[0] if pkgs else "")
PY
)"

INSTALL_MODE="vendor"
if [[ -n "${SITE_PACKAGES}" && -w "${SITE_PACKAGES}" ]]; then
    INSTALL_MODE="conda"
    echo "Installing into active conda env: ${SITE_PACKAGES}"
    python -m pip install "${PKGS[@]}"
else
    echo "Conda env not writable; installing into: ${VENDOR_DIR}"
    mkdir -p "${VENDOR_DIR}"
    python -m pip install \
        --target "${VENDOR_DIR}" \
        --no-deps \
        --no-warn-script-location \
        "${PKGS[@]}"
fi

echo ""
echo "Verifying imports ..."
VERIFY_ARGS=()
if [[ "${INSTALL_MODE}" == "vendor" ]]; then
    VERIFY_ARGS+=("${VENDOR_DIR}")
fi
python - "${VERIFY_ARGS[@]}" <<'PY'
import sys
from pathlib import Path

vendor_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if vendor_dir is not None and vendor_dir.is_dir():
    vendor_str = str(vendor_dir.resolve())
    if vendor_str not in sys.path:
        sys.path.append(vendor_str)

import smplx
import ultralytics
import json_tricks

print("  smplx:       OK")
print("  ultralytics:", ultralytics.__version__)
print("  json_tricks: OK")
print("  mode:       ", "vendor" if vendor_dir else "conda")
PY

echo ""
echo "Done."
