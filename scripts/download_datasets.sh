#!/usr/bin/env bash
# Download HDF5 datasets from HuggingFace into $HJEPA_HOME.
# Usage:
#   bash scripts/download_datasets.sh pusht
#   bash scripts/download_datasets.sh ant
#   bash scripts/download_datasets.sh fourroom
#   bash scripts/download_datasets.sh cube
#   bash scripts/download_datasets.sh all   # downloads pusht + ant (lightweight subsets)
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

TARGET="${1:-all}"  # pusht | ant | fourroom | cube | all
PUSHT_HF_REPO="${PUSHT_HF_REPO:-Hanifanrn/pusht-5k}"
ANT_HF_REPO="${ANT_HF_REPO:-Hanifanrn/antmaze-10k}"
FOURROOM_HF_REPO="${FOURROOM_HF_REPO:-jepa-world-models/h-jepa}"
CUBE_HF_REPO="${CUBE_HF_REPO:-quentinll/lewm-cube}"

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

if [[ "${TARGET}" == "fourroom" ]]; then
  download_hf_files "${FOURROOM_HF_REPO}" \
    "fourroom_tp35_d1.h5" \
    "fourroom_tp35_d1_val.h5" \
    "SHA256SUMS"
  if [[ -f "${HJEPA_HOME}/SHA256SUMS" ]]; then
    cp -f "${HJEPA_HOME}/SHA256SUMS" "${HJEPA_HOME}/SHA256SUMS.fourroom"
    (cd "${HJEPA_HOME}" && sha256sum -c --ignore-missing SHA256SUMS.fourroom)
  fi
fi

if [[ "${TARGET}" == "cube" ]]; then
  if [[ -f "${HJEPA_HOME}/cube_single_expert_train.h5" && -f "${HJEPA_HOME}/cube_single_expert_val.h5" ]]; then
    echo "Found existing cube_single_expert_{train,val}.h5 in ${HJEPA_HOME}; skipping download."
  else
    has_presplit=$("${PYTHON_BIN}" - "${CUBE_HF_REPO}" <<'EOF'
import sys
from huggingface_hub import HfApi

files = set(HfApi().list_repo_files(sys.argv[1], repo_type="dataset"))
print(int("cube_single_expert_train.h5" in files and "cube_single_expert_val.h5" in files))
EOF
)
    if [[ "${has_presplit}" == "1" ]]; then
      download_hf_files "${CUBE_HF_REPO}" \
        "cube_single_expert_train.h5" \
        "cube_single_expert_val.h5" \
        "SHA256SUMS"
      if [[ -f "${HJEPA_HOME}/SHA256SUMS" ]]; then
        cp -f "${HJEPA_HOME}/SHA256SUMS" "${HJEPA_HOME}/SHA256SUMS.cube"
        (cd "${HJEPA_HOME}" && sha256sum -c --ignore-missing SHA256SUMS.cube)
      fi
    else
      if [[ ! -f "${HJEPA_HOME}/cube_single_expert.h5" ]]; then
        cube_url=$("${PYTHON_BIN}" - "${CUBE_HF_REPO}" <<'EOF'
import sys
from huggingface_hub import hf_hub_url
print(hf_hub_url(repo_id=sys.argv[1], filename="cube_single_expert.tar.zst", repo_type="dataset"))
EOF
)
        if command -v curl >/dev/null 2>&1 && command -v unzstd >/dev/null 2>&1; then
          echo "Streaming ${cube_url} directly into tar -I unzstd -> ${HJEPA_HOME} (avoids storing 46.2 GB archive on disk)..."
          curl -fL --retry 5 --retry-delay 5 "${cube_url}" | tar --use-compress-program=unzstd -xf - -C "${HJEPA_HOME}"
        else
          download_hf_files "${CUBE_HF_REPO}" "cube_single_expert.tar.zst"
          tar --use-compress-program=unzstd -xf "${HJEPA_HOME}/cube_single_expert.tar.zst" -C "${HJEPA_HOME}"
          rm -f "${HJEPA_HOME}/cube_single_expert.tar.zst"
        fi
      fi
      echo "Splitting cube_single_expert.h5 into train (9,800 eps) and val (200 eps)..."
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/data/split_cube.py"
      rm -f "${HJEPA_HOME}/cube_single_expert.h5"
    fi
  fi
fi

echo "Datasets ready in ${HJEPA_HOME}."
