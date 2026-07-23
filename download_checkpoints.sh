#!/bin/bash
# FO4DSMPLX checkpoint download script (human-only pipeline)
#
# Usage:
#   bash download_checkpoints.sh              # required weights for end-to-end runs
#   bash download_checkpoints.sh dpg          # PAGE-4D / DPG (~6.4GB)
#   bash download_checkpoints.sh vggt_omega   # VGGT-Omega (gated HF, ~4GB)
#   bash download_checkpoints.sh wan          # Wan2.2 Stage 2 (~76GB)
#   bash download_checkpoints.sh qwen         # Qwen3-VL caption (~4GB HF cache)
#   bash download_checkpoints.sh sam2         # SAM2 for own-video masks (~900MB)
#   bash download_checkpoints.sh vitpose      # ViTPose++ COCO (~2GB)
#   bash download_checkpoints.sh all          # required + sam2 + vitpose
#
# Also run after clone:
#   bash scripts/download_smplx_checkpoints.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
CKPT_DIR="${PROJECT_ROOT}/checkpoints"
TARGET="${1:-required}"

echo "============================================================"
echo " FO4DSMPLX checkpoint download"
echo "============================================================"
echo " Target directory: ${CKPT_DIR}"
echo " Download target: ${TARGET}"
echo "============================================================"

download_dpg() {
    echo -e "\n[DPG] Downloading DPG background point-cloud checkpoint (~6.4GB) ..."
    mkdir -p "${CKPT_DIR}/dpg"
    local dpg_file="${CKPT_DIR}/dpg/checkpoint_150.pt"

    fix_dpg_zip_wrapper() {
        python - "$dpg_file" <<'PY'
from pathlib import Path
import sys
import tempfile
import zipfile

path = Path(sys.argv[1])
if not zipfile.is_zipfile(path):
    raise SystemExit(0)

with zipfile.ZipFile(path) as zf:
    names = set(zf.namelist())
    if "weights/checkpoint_150.pt" not in names:
        raise SystemExit(0)
    with tempfile.NamedTemporaryFile(delete=False, dir=str(path.parent)) as tmp:
        tmp.write(zf.read("weights/checkpoint_150.pt"))
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)
    print("  Unwrapped Google Drive zip wrapper for checkpoint_150.pt")
PY
    }

    if [ -f "${dpg_file}" ]; then
        fix_dpg_zip_wrapper
        echo "  checkpoint_150.pt already exists; skipping"
    else
        echo "  https://drive.google.com/file/d/1c2G4z4sA3ouOmkPd2cZHDHnFB_n8LxU-/view"
        if python -c "import gdown" >/dev/null 2>&1; then
            python -m gdown "1c2G4z4sA3ouOmkPd2cZHDHnFB_n8LxU-" -O "${dpg_file}"
            fix_dpg_zip_wrapper
        else
            echo "  Tip: pip install gdown, or download manually to ${dpg_file}"
        fi
    fi
    echo "[DPG] Done"
}

download_vggt_omega() {
    echo -e "\n[VGGT-Omega] Downloading VGGT-Omega checkpoint (gated HF model) ..."
    bash "${PROJECT_ROOT}/scripts/download_vggt_omega_checkpoint.sh" "1B-512"
    echo "[VGGT-Omega] Done"
}

download_wan() {
    echo -e "\n[Wan2.2] Downloading Wan2.2-VACE-Fun-A14B (~76GB) ..."
    WAN_DIR="${CKPT_DIR}/wan2.2"
    mkdir -p "${WAN_DIR}"
    local required_files=(
        "high_noise_model/diffusion_pytorch_model.safetensors"
        "low_noise_model/diffusion_pytorch_model.safetensors"
        "models_t5_umt5-xxl-enc-bf16.pth"
        "Wan2.1_VAE.pth"
    )
    local missing=0
    for f in "${required_files[@]}"; do
        if [ ! -f "${WAN_DIR}/${f}" ]; then
            missing=1
            break
        fi
    done
    if [ "$missing" -eq 0 ]; then
        echo "  Wan2.2 checkpoints already exist; skipping"
    else
        huggingface-cli download alibaba-pai/Wan2.2-VACE-Fun-A14B \
            high_noise_model/diffusion_pytorch_model.safetensors \
            low_noise_model/diffusion_pytorch_model.safetensors \
            models_t5_umt5-xxl-enc-bf16.pth \
            Wan2.1_VAE.pth \
            --local-dir "${WAN_DIR}"
    fi
    mkdir -p "${WAN_DIR}/tokenizer"
    if [ ! -d "${WAN_DIR}/tokenizer/umt5-xxl" ]; then
        huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B \
            google/umt5-xxl/tokenizer.json \
            google/umt5-xxl/tokenizer_config.json \
            --local-dir "${WAN_DIR}/tokenizer_tmp"
        mv "${WAN_DIR}/tokenizer_tmp/google/umt5-xxl" "${WAN_DIR}/tokenizer/umt5-xxl"
        rm -rf "${WAN_DIR}/tokenizer_tmp"
    fi
    echo "[Wan2.2] Done"
}

download_qwen() {
    echo -e "\n[Qwen3-VL] Pre-downloading Qwen3-VL-2B-Instruct (~4GB) ..."
    huggingface-cli download Qwen/Qwen3-VL-2B-Instruct
    echo "[Qwen3-VL] Done"
}

download_sam2() {
    local sam2_file="${CKPT_DIR}/sam2/sam2_hiera_large.pt"
    if [ -f "$sam2_file" ]; then
        echo "[SAM2] Already exists; skipping"
        return
    fi
    echo -e "\n[SAM2] Downloading SAM2 (~900MB) ..."
    mkdir -p "${CKPT_DIR}/sam2"
    wget -q -O "$sam2_file" \
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
    echo "[SAM2] Done"
}

download_vitpose() {
    local out="${CKPT_DIR}/vitpose/coco.pth"
    if [ -f "$out" ]; then
        echo "[ViTPose] Already exists; skipping"
        return
    fi
    echo -e "\n[ViTPose] Downloading ViTPose++ COCO checkpoint ..."
    mkdir -p "${CKPT_DIR}/vitpose"
    # Common public mirror used by FO4D Test installs
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download AnhHo123/vitpose-plus-plus-huge coco.pth \
            --local-dir "${CKPT_DIR}/vitpose" || true
    fi
    if [ ! -f "$out" ]; then
        echo "  Place ViTPose++ huge COCO weights at: ${out}"
        echo "  See scripts/install_vitpose_deps.sh for setup notes."
    fi
    echo "[ViTPose] Done"
}

case "$TARGET" in
    dpg) download_dpg ;;
    vggt_omega) download_vggt_omega ;;
    wan) download_wan ;;
    qwen) download_qwen ;;
    sam2) download_sam2 ;;
    vitpose) download_vitpose ;;
    required)
        download_dpg
        download_vggt_omega
        download_wan
        download_qwen
        download_vitpose
        ;;
    all)
        download_dpg
        download_vggt_omega
        download_wan
        download_qwen
        download_vitpose
        download_sam2
        ;;
    *)
        echo "Usage: bash download_checkpoints.sh [dpg|vggt_omega|wan|qwen|sam2|vitpose|required|all]"
        exit 1
        ;;
esac

echo -e "\nAlso download SMPLest-X / SMPL-X assets:"
echo "  bash scripts/download_smplx_checkpoints.sh"
echo ""
case "$TARGET" in
    required|all)
        python "${PROJECT_ROOT}/scripts/check_install.py" --checkpoints || true
        ;;
esac
