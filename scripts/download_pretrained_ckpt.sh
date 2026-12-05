#!/usr/bin/env bash
# Download official pretrained conv (lambda=0) checkpoints from jepa-world-models/h-jepa.
# Usage:
#   bash scripts/download_pretrained_ckpt.sh pusht pusht_lewm 42
#   bash scripts/download_pretrained_ckpt.sh pusht pusht_hjepa_l2 42
#   bash scripts/download_pretrained_ckpt.sh fourroom fourroom_lewm 42
#   bash scripts/download_pretrained_ckpt.sh fourroom fourroom_hjepa_l2 42
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HJEPA_HOME="${HJEPA_HOME:-$HOME/.stable_worldmodel}"
TARGET_ROOT="${TARGET_ROOT:-${HJEPA_HOME}/ckpts}"

ENV_NAME="${1:?Usage: $0 <env> <model> [seed] [dest_dir]}"
MODEL_NAME="${2:?Usage: $0 <env> <model> [seed] [dest_dir]}"
SEED="${3:-42}"
DEST_DIR="${4:-${TARGET_ROOT}/${ENV_NAME}/${MODEL_NAME}/seed${SEED}}"
HF_MODEL_REPO="${HF_MODEL_REPO:-jepa-world-models/h-jepa}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

mkdir -p "${DEST_DIR}"

"${PYTHON_BIN}" - "${HF_MODEL_REPO}" "${ENV_NAME}" "${MODEL_NAME}" "${SEED}" "${DEST_DIR}" <<'EOF'
import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, env_name, model_name, seed, dest_dir = sys.argv[1:6]
dest = Path(dest_dir)
dest.mkdir(parents=True, exist_ok=True)

files = [
    f"{env_name}/{model_name}/seed{seed}/{model_name}_object.ckpt",
    f"{env_name}/{model_name}/seed{seed}/normalizer.pt",
]
for rel_path in files:
    fname = os.path.basename(rel_path)
    out_path = dest / fname
    if out_path.is_file() and out_path.stat().st_size > 0:
        print(f"Already present, skipping: {out_path}")
        continue
    print(f"Downloading {repo_id}:{rel_path} -> {out_path}")
    cached = hf_hub_download(
        repo_id=repo_id,
        repo_type="model",
        filename=rel_path,
    )
    shutil.copy2(cached, out_path)

print(f"Pretrained checkpoint ready in {dest}")
EOF
