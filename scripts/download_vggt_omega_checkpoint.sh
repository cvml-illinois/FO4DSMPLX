#!/usr/bin/env bash
# Download VGGT-Omega checkpoint weights.
#
# VGGT-Omega is a GATED HuggingFace model. Before running this script:
#   1. Create/login to https://huggingface.co
#   2. Accept the model terms at https://huggingface.co/facebook/VGGT-Omega
#   3. Authenticate locally:
#        huggingface-cli login
#      or set HF_TOKEN in the environment.
#
# Usage:
#   bash scripts/download_vggt_omega_checkpoint.sh [1B-512|1B-256-text]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
OUT_DIR="${PROJECT_ROOT}/checkpoints/vggt_omega"
VARIANT="${1:-1B-512}"

mkdir -p "${OUT_DIR}"

case "${VARIANT}" in
  1B-512)
    HF_FILE="vggt_omega_1b_512.pt"
    OUT="${OUT_DIR}/vggt_omega_1b_512.pt"
    ;;
  1B-256-text)
    HF_FILE="vggt_omega_1b_256_text.pt"
    OUT="${OUT_DIR}/vggt_omega_1b_256_text.pt"
    ;;
  *)
    echo "Unknown variant: ${VARIANT}. Use 1B-512 or 1B-256-text."
    exit 1
    ;;
esac

if [[ -f "${OUT}" ]]; then
  echo "Checkpoint already exists: ${OUT}"
  exit 0
fi

echo "============================================================"
echo " Download VGGT-Omega ${VARIANT}"
echo "============================================================"
echo " Output: ${OUT}"
echo ""
echo " NOTE: facebook/VGGT-Omega is gated on HuggingFace."
echo "       Accept terms + run 'huggingface-cli login' first."
echo "============================================================"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "ERROR: huggingface-cli not found."
  echo "Install with: pip install 'huggingface-hub>=0.34,<1.0'"
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]] && ! huggingface-cli whoami >/dev/null 2>&1; then
  echo ""
  echo "ERROR: Not logged in to HuggingFace."
  echo ""
  echo "Steps:"
  echo "  1. Open https://huggingface.co/facebook/VGGT-Omega and accept the license"
  echo "  2. Run: huggingface-cli login"
  echo "  3. Re-run: bash scripts/download_vggt_omega_checkpoint.sh ${VARIANT}"
  echo ""
  exit 1
fi

echo "Downloading via huggingface-cli ..."
if ! huggingface-cli download facebook/VGGT-Omega "${HF_FILE}" \
    --local-dir "${OUT_DIR}" \
    --local-dir-use-symlinks False; then
  echo ""
  echo "ERROR: Download failed."
  echo "If you see 401/403, accept the model terms at:"
  echo "  https://huggingface.co/facebook/VGGT-Omega"
  echo "Then run: huggingface-cli login"
  exit 1
fi

# huggingface-cli writes to OUT_DIR/HF_FILE; ensure expected filename
if [[ -f "${OUT_DIR}/${HF_FILE}" && "${OUT_DIR}/${HF_FILE}" != "${OUT}" ]]; then
  mv "${OUT_DIR}/${HF_FILE}" "${OUT}"
fi

if [[ ! -f "${OUT}" ]]; then
  echo "ERROR: Expected checkpoint not found after download: ${OUT}"
  exit 1
fi

echo "Done: ${OUT} ($(du -h "${OUT}" | cut -f1))"
