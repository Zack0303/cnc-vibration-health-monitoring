#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/data/raw/CNC_Machining"
REPO_URL="https://github.com/boschresearch/CNC_Machining.git"

mkdir -p "${ROOT_DIR}/data/raw"

if [ -d "${TARGET_DIR}/.git" ]; then
    echo "Dataset repo already exists at ${TARGET_DIR}. Pulling latest..."
    git -C "${TARGET_DIR}" pull --ff-only
else
    echo "Cloning ${REPO_URL} (depth=1) into ${TARGET_DIR}..."
    git clone --depth 1 "${REPO_URL}" "${TARGET_DIR}"
fi

echo "Done. Raw data located at: ${TARGET_DIR}/data"
