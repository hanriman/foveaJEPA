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
PUSHT_DATASET="${PUSHT_DATASET:-}"  # optional: "full" (quentinll/lewm-pusht) or "5k" (Hanifanrn/pusht-5k)
if [[ -z "${PUSHT_HF_REPO:-}" ]]; then
  if [[ "${PUSHT_DATASET}" == "full" ]]; then
    PUSHT_HF_REPO="quentinll/lewm-pusht"
  else
    PUSHT_HF_REPO="Hanifanrn/pusht-5k"
  fi
fi
PUSHT_VAL_HF_REPO="${PUSHT_VAL_HF_REPO:-jepa-world-models/h-jepa}"
ANT_HF_REPO="${ANT_HF_REPO:-Hanifanrn/antmaze-10k}"
FOURROOM_HF_REPO="${FOURROOM_HF_REPO:-jepa-world-models/h-jepa}"
CUBE_HF_REPO="${CUBE_HF_REPO:-quentinll/lewm-cube}"

require_nonempty_h5() {
  local fname=$1
  local fpath="${HJEPA_HOME}/${fname}"
  if [[ ! -s "${fpath}" ]]; then
    echo "ERROR: Expected non-empty HDF5 file was not created: ${fpath}" >&2
    ls -la "${HJEPA_HOME}" >&2 || true
    exit 1
  fi
}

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
  PUSHT_VAL_ONLY="${PUSHT_VAL_ONLY:-0}"
  if [[ "${PUSHT_VAL_ONLY}" == "1" ]]; then
    if [[ ! -f "${HJEPA_HOME}/pusht_expert_val.h5" ]]; then
      has_val_in_repo=$("${PYTHON_BIN}" - "${PUSHT_HF_REPO}" <<'EOF'
import sys
from huggingface_hub import HfApi

files = set(HfApi().list_repo_files(sys.argv[1], repo_type="dataset"))
print(int("pusht_expert_val.h5" in files))
EOF
)
      if [[ "${has_val_in_repo}" == "1" ]]; then
        download_hf_files "${PUSHT_HF_REPO}" "pusht_expert_val.h5" "SHA256SUMS"
      else
        download_hf_files "${PUSHT_VAL_HF_REPO}" "pusht_expert_val.h5" "SHA256SUMS"
      fi
    else
      echo "Found existing pusht_expert_val.h5 in ${HJEPA_HOME}; skipping download."
    fi
  elif [[ -f "${HJEPA_HOME}/pusht_expert_train.h5" && -f "${HJEPA_HOME}/pusht_expert_val.h5" ]]; then
    echo "Found existing pusht_expert_{train,val}.h5 in ${HJEPA_HOME}; skipping download."
  else
    pusht_repo_mode=$("${PYTHON_BIN}" - "${PUSHT_HF_REPO}" <<'EOF'
import sys
from huggingface_hub import HfApi

files = set(HfApi().list_repo_files(sys.argv[1], repo_type="dataset"))
if "pusht_expert_train.h5" in files:
    print("uncompressed")
elif "pusht_expert_train.h5.zst" in files:
    print("zst")
else:
    raise SystemExit(
        f"Expected pusht_expert_train.h5 or pusht_expert_train.h5.zst in {sys.argv[1]}, found: {sorted(files)}"
    )
EOF
)
    if [[ "${pusht_repo_mode}" == "uncompressed" ]]; then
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
    else
      if [[ ! -f "${HJEPA_HOME}/pusht_expert_train.h5" ]]; then
        pusht_train_url=$("${PYTHON_BIN}" - "${PUSHT_HF_REPO}" <<'EOF'
import sys
from huggingface_hub import hf_hub_url
print(hf_hub_url(repo_id=sys.argv[1], filename="pusht_expert_train.h5.zst", repo_type="dataset"))
EOF
)
        if command -v curl >/dev/null 2>&1 && command -v zstd >/dev/null 2>&1; then
          echo "Streaming ${pusht_train_url} directly through zstd -d -> ${HJEPA_HOME}/pusht_expert_train.h5 ..."
          curl_args=(-fL --retry 5 --retry-delay 5)
          if [[ -n "${HF_TOKEN:-}" ]]; then
            curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
          fi
          rm -f "${HJEPA_HOME}/pusht_expert_train.h5.tmp"
          curl "${curl_args[@]}" "${pusht_train_url}" | zstd -d -c > "${HJEPA_HOME}/pusht_expert_train.h5.tmp"
          mv -f "${HJEPA_HOME}/pusht_expert_train.h5.tmp" "${HJEPA_HOME}/pusht_expert_train.h5"
        else
          download_hf_files "${PUSHT_HF_REPO}" "pusht_expert_train.h5.zst"
          zstd -d --rm -f "${HJEPA_HOME}/pusht_expert_train.h5.zst" -o "${HJEPA_HOME}/pusht_expert_train.h5"
        fi
      fi
      if [[ ! -f "${HJEPA_HOME}/pusht_expert_val.h5" ]]; then
        download_hf_files "${PUSHT_VAL_HF_REPO}" "pusht_expert_val.h5"
      fi
    fi
  fi
  # Verify required Push-T HDF5 files exist and are non-empty before proceeding
  require_nonempty_h5 "pusht_expert_val.h5"
  if [[ "${PUSHT_VAL_ONLY}" != "1" ]]; then
    require_nonempty_h5 "pusht_expert_train.h5"
  fi
  ls -lh "${HJEPA_HOME}"/pusht_expert_*.h5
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
  require_nonempty_h5 "visual_antmaze_medium_explore_stitch_train.h5"
  require_nonempty_h5 "visual_antmaze_medium_stitch_val.h5"
fi

if [[ "${TARGET}" == "fourroom" ]]; then
  FOURROOM_VAL_ONLY="${FOURROOM_VAL_ONLY:-0}"
  if [[ "${FOURROOM_VAL_ONLY}" == "1" ]]; then
    download_hf_files "${FOURROOM_HF_REPO}" \
      "fourroom_tp35_d1_val.h5" \
      "SHA256SUMS"
  else
    download_hf_files "${FOURROOM_HF_REPO}" \
      "fourroom_tp35_d1.h5" \
      "fourroom_tp35_d1_val.h5" \
      "SHA256SUMS"
  fi
  if [[ -f "${HJEPA_HOME}/SHA256SUMS" ]]; then
    cp -f "${HJEPA_HOME}/SHA256SUMS" "${HJEPA_HOME}/SHA256SUMS.fourroom"
    (cd "${HJEPA_HOME}" && sha256sum -c --ignore-missing SHA256SUMS.fourroom)
  fi
  require_nonempty_h5 "fourroom_tp35_d1_val.h5"
  if [[ "${FOURROOM_VAL_ONLY}" != "1" ]]; then
    require_nonempty_h5 "fourroom_tp35_d1.h5"
  fi
  ls -lh "${HJEPA_HOME}"/fourroom_tp35_d1*.h5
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
  require_nonempty_h5 "cube_single_expert_train.h5"
  require_nonempty_h5 "cube_single_expert_val.h5"
fi

echo "Datasets ready in ${HJEPA_HOME}."
