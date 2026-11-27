#!/usr/bin/env bash
# Download fixed 50-task evaluation trajectories from jepa-world-models/h-jepa into h_jepa/assets/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${REPO_ROOT}/h_jepa/assets"
mkdir -p "${TARGET_DIR}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

"${PYTHON_BIN}" - "${TARGET_DIR}" <<'EOF'
import sys
from huggingface_hub import snapshot_download

target_dir = sys.argv[1]
print(f"Downloading Push-T & Visual AntMaze eval trajectories -> {target_dir}/eval_trajs")
snapshot_download(
    repo_id="jepa-world-models/h-jepa",
    repo_type="dataset",
    local_dir=target_dir,
    allow_patterns=[
        "eval_trajs/pusht/*",
        "eval_trajs/ant/*",
        "eval_trajs/SHA256SUMS",
    ],
)
EOF

if [[ -f "${TARGET_DIR}/eval_trajs/SHA256SUMS" ]]; then
  (cd "${TARGET_DIR}/eval_trajs" && sha256sum -c --ignore-missing SHA256SUMS)
fi

echo "Evaluation trajectories ready in ${TARGET_DIR}/eval_trajs."
