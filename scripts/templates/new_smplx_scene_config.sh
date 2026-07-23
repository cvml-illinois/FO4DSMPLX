#!/usr/bin/env bash
# Create configs/scenes/<scene>.yaml from the SMPL-X estimation template.
#
# Usage:
#   bash scripts/templates/new_smplx_scene_config.sh waves
#   bash scripts/templates/new_smplx_scene_config.sh my_scene --force

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <scene_name> [--force]"
    exit 1
fi

SCENE="$1"
FORCE=0
if [[ "${2:-}" == "--force" ]]; then
    FORCE=1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "${SCRIPT_DIR}")")"
TEMPLATE="${PROJECT_ROOT}/configs/scenes/_template_smplx.yaml"
OUT="${PROJECT_ROOT}/configs/scenes/${SCENE}.yaml"
DATA_DIR="${PROJECT_ROOT}/data/${SCENE}"

cd "${PROJECT_ROOT}"

if [[ ! -f "${TEMPLATE}" ]]; then
    echo "ERROR: missing template: ${TEMPLATE}"
    exit 1
fi

if [[ -f "${OUT}" && "${FORCE}" -ne 1 ]]; then
    echo "ERROR: config already exists: ${OUT}"
    echo "  Pass --force to overwrite."
    exit 1
fi

if [[ ! -d "${DATA_DIR}" ]]; then
    echo "WARNING: data directory not found: ${DATA_DIR}"
    echo "  Config will still be written; create data/${SCENE}/{images,masks} before Stage 0."
fi

sed "s/SCENE_NAME/${SCENE}/g" "${TEMPLATE}" > "${OUT}"
echo "Wrote ${OUT}"
