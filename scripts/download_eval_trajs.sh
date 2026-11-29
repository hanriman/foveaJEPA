#!/usr/bin/env bash
# Download fixed 50-task evaluation trajectories from jepa-world-models/h-jepa into h_jepa/assets/.
# Usage:
#   bash scripts/download_eval_trajs.sh           # all (pusht, ant, fourroom, cube)
#   bash scripts/download_eval_trajs.sh fourroom  # single env: pusht | ant | fourroom | cube | all
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${REPO_ROOT}/h_jepa/assets"
mkdir -p "${TARGET_DIR}"

TARGET="${1:-all}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

"${PYTHON_BIN}" - "${TARGET_DIR}" "${TARGET}" <<'EOF'
import sys
from huggingface_hub import snapshot_download

target_dir = sys.argv[1]
target = sys.argv[2]

env_patterns = {
    "pusht": "eval_trajs/pusht/*",
    "ant": "eval_trajs/ant/*",
    "fourroom": "eval_trajs/fourroom/*",
    "cube": "eval_trajs/ogbench/*",
}
if target == "all":
    patterns = list(env_patterns.values())
elif target in env_patterns:
    patterns = [env_patterns[target]]
else:
    raise SystemExit(f"Unknown eval_trajs target: {target!r} (expected: pusht | ant | fourroom | cube | all)")
patterns.append("eval_trajs/SHA256SUMS")

print(f"Downloading eval trajectories ({target}) -> {target_dir}/eval_trajs")
snapshot_download(
    repo_id="jepa-world-models/h-jepa",
    repo_type="dataset",
    local_dir=target_dir,
    allow_patterns=patterns,
)
EOF

if [[ -f "${TARGET_DIR}/eval_trajs/SHA256SUMS" ]]; then
  (cd "${TARGET_DIR}/eval_trajs" && sha256sum -c --ignore-missing SHA256SUMS)
fi

echo "Evaluation trajectories ready in ${TARGET_DIR}/eval_trajs."
