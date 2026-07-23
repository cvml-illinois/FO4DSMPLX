#!/bin/bash
# Download SMPLest-X and SMPL-X model assets for FreeOrbit4D human integration.
#
# Usage:
#   bash scripts/download_smplx_checkpoints.sh
#
# Prerequisites:
#   - huggingface-cli (installed with FreeOrbit4D requirements)
#   - SMPL-X body model files (requires registration at https://smpl-x.is.tue.mpg.de/)
#
# After download, place SMPL-X files under:
#   third_party/SMPLest-X/human_models/human_model_files/smplx/
# Expected files include SMPLX_NEUTRAL.pkl, SMPLX_MALE.pkl, SMPLX_FEMALE.pkl,
# SMPLX_to_J14.pkl, MANO_SMPLX_vertex_ids.pkl, SMPL-X__FLAME_vertex_ids.npy

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
SMPLEST_ROOT="${PROJECT_ROOT}/third_party/SMPLest-X"
CKPT_DIR="${SMPLEST_ROOT}/pretrained_models/smplest_x_h"
HUMAN_DIR="${SMPLEST_ROOT}/human_models/human_model_files"

echo "============================================================"
echo " SMPL-X / SMPLest-X checkpoint download"
echo "============================================================"
echo " SMPLest-X root: ${SMPLEST_ROOT}"
echo "============================================================"

if [ ! -d "${SMPLEST_ROOT}/.git" ]; then
    echo "Cloning SMPLest-X ..."
    git clone --depth 1 https://github.com/MotrixLab/SMPLest-X.git "${SMPLEST_ROOT}"
fi

mkdir -p "${CKPT_DIR}"
mkdir -p "${HUMAN_DIR}/smplx"
mkdir -p "${HUMAN_DIR}/smpl"

# Config for inference
if [ ! -f "${CKPT_DIR}/config_base.py" ]; then
    cp "${SMPLEST_ROOT}/configs/config_smplest_x_h.py" "${CKPT_DIR}/config_base.py"
    echo "  Installed config_base.py"
fi

# SMPLest-X-H checkpoint (~8.2GB)
if [ -f "${CKPT_DIR}/smplest_x_h.pth.tar" ]; then
    echo "  smplest_x_h.pth.tar already exists; skipping"
else
    echo "Downloading SMPLest-X-H checkpoint from Hugging Face (~8.2GB) ..."
    huggingface-cli download waanqii/SMPLest-X smplest_x_h.pth.tar \
        --local-dir "${CKPT_DIR}"
fi

# YOLO detector (auto-downloaded by ultralytics if missing, but prefetch here)
if [ -f "${SMPLEST_ROOT}/pretrained_models/yolov8x.pt" ]; then
    echo "  yolov8x.pt already exists; skipping"
else
    echo "Downloading YOLOv8x detector ..."
    huggingface-cli download waanqii/SMPLest-X yolov8x.pt \
        --local-dir "${SMPLEST_ROOT}/pretrained_models" || true
fi

# Check SMPL-X body model files
if [ -f "${HUMAN_DIR}/smplx/SMPLX_NEUTRAL.pkl" ]; then
    echo "  SMPL-X body model found"
else
    echo ""
    echo "WARNING: SMPL-X body model files not found."
    echo "  Register at https://smpl-x.is.tue.mpg.de/ and download SMPL-X v1.1."
    echo "  Extract into: ${HUMAN_DIR}/smplx/"
    echo "  Required files:"
    echo "    SMPLX_NEUTRAL.pkl, SMPLX_MALE.pkl, SMPLX_FEMALE.pkl"
    echo "    SMPLX_to_J14.pkl, MANO_SMPLX_vertex_ids.pkl, SMPL-X__FLAME_vertex_ids.npy"
    echo ""
fi

echo ""
echo "Install Python dependencies:"
echo "  bash scripts/install_vendor_deps.sh"
echo ""
echo "Done."
