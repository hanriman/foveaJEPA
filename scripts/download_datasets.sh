#!/usr/bin/env bash
# Download Push-T 5k and/or Visual AntMaze 10k HDF5 datasets from HuggingFace into $HJEPA_HOME.
# Usage:
#   bash scripts/download_datasets.sh pusht
#   bash scripts/download_datasets.sh ant
#   bash scripts/download_datasets.sh all
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HJEPA_HOME="${HJEPA_HOME:-$HOME/.stable_worldmodel}"
mkdir -p "${HJEPA_HOME}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

TARGET="${1:-all}"  # pusht | ant | all
PUSHT_HF_REPO="${PUSHT_HF_REPO:-Hanifanrn/pusht-5k}"
ANT_HF_REPO="${ANT_HF_REPO:-Hanifanrn/antmaze-10k}"

download_hf_files() {
  local repo_id=$1
  shift
  "${PYTHON_BIN}" - "${repo_id}" "${HJEPA_HOME}" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
local_dir = sys.argv[2]
patterns = sys.argv[3:]
print(f"Downloading {patterns} from {repo_id} -> {local_dir}")
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=local_dir,
    allow_patterns=patterns,
)
EOF
}

if [[ "${TARGET}" == "pusht" || "${TARGET}" == "all" ]]; then
  download_hf_files "${PUSHT_HF_REPO}" \
    "pusht_expert_train.h5" \
    "pusht_expert_val.h5" \
    "SHA256SUMS"
  if [[ -f "${HJEPA_HOME}/SHA256SUMS" ]]; then
    cp -f "${HJEPA_HOME}/SHA256SUMS" "${HJEPA_HOME}/SHA256SUMS.pusht"
    # Verify before optional in-place block_ori injection (skip failure if already mutated).
    (cd "${HJEPA_HOME}" && sha256sum -c --ignore-missing SHA256SUMS.pusht) || \
      echo "Note: Push-T checksum differs from raw archive (expected if block_ori was already injected)."
  fi
  # Ensure block_ori exists (required by h_jepa/config/train/base/pusht.yaml)
  for h5_name in pusht_expert_train.h5 pusht_expert_val.h5; do
    h5_path="${HJEPA_HOME}/${h5_name}"
    if [[ -f "${h5_path}" ]]; then
      has_ori=$("${PYTHON_BIN}" -c "import h5py, sys; f=h5py.File(sys.argv[1],'r'); print(int('block_ori' in f)); f.close()" "${h5_path}")
      if [[ "${has_ori}" == "0" ]]; then
        echo "Adding missing 'block_ori' column to ${h5_path} ..."
        "${PYTHON_BIN}" "${REPO_ROOT}/scripts/data/add_pusht_block_ori.py" "${h5_path}"
      fi
    fi
  done
fi

if [[ "${TARGET}" == "ant" || "${TARGET}" == "all" ]]; then
  download_hf_files "${ANT_HF_REPO}" \
    "visual_antmaze_medium_explore_stitch_train.h5" \
    "visual_antmaze_medium_stitch_val.h5" \
    "SHA256SUMS"
  if [[ -f "${HJEPA_HOME}/SHA256SUMS" ]]; then
    cp -f "${HJEPA_HOME}/SHA256SUMS" "${HJEPA_HOME}/SHA256SUMS.ant"
    (cd "${HJEPA_HOME}" && sha256sum -c --ignore-missing SHA256SUMS.ant)
  fi
fi

echo "Datasets ready in ${HJEPA_HOME}."
