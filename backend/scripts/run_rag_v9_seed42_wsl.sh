#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${BACKEND_DIR}/.venv/bin/python"
SEED="${1:-42}"
RESULT_ROOT="${BACKEND_DIR}/../data/results/rag_v9_seed42"
LOG_FILE="${RESULT_ROOT}/run_seed42_wsl.log"
STAGE_A_CHECKPOINT="${BACKEND_DIR}/../model_artifacts/rag_security/RAGSEC-V9-SEED42/stage_a/best_checkpoint.pt"

mkdir -p "${RESULT_ROOT}"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "started_at=$(date --iso-8601=seconds)"
echo "cwd=$(pwd -P)"

if [[ "$(pwd -P)" != "${BACKEND_DIR}" ]]; then
  echo "error: run from backend: cd ${BACKEND_DIR}"
  exit 10
fi
if [[ "${SEED}" != "42" ]]; then
  echo "error: formal V9 training only permits seed=42"
  exit 11
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "error: missing ${PYTHON_BIN}"
  exit 12
fi
ACTUAL_PYTHON="$(${PYTHON_BIN} -c 'import os,sys; print(os.path.realpath(sys.executable))')"
EXPECTED_PYTHON="$(${PYTHON_BIN} -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${PYTHON_BIN}")"
if [[ "${ACTUAL_PYTHON}" != "${EXPECTED_PYTHON}" ]]; then
  echo "error: python is not backend/.venv/bin/python"
  exit 13
fi
if ! uname -r | tr '[:upper:]' '[:lower:]' | grep -q microsoft; then
  echo "error: execution context is not native WSL"
  exit 14
fi
if [[ ! -e /dev/dxg ]]; then
  echo "error: /dev/dxg is missing"
  exit 15
fi
NVIDIA_SMI="$(command -v nvidia-smi || true)"
if [[ -z "${NVIDIA_SMI}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVIDIA_SMI=/usr/lib/wsl/lib/nvidia-smi
fi
if [[ -z "${NVIDIA_SMI}" ]]; then
  echo "error: nvidia-smi is unavailable"
  exit 16
fi
"${NVIDIA_SMI}" --query-gpu=name,memory.total,driver_version --format=csv,noheader

export CUDA_VISIBLE_DEVICES=0
export RAG_V9_SEED42_WSL_EXTERNAL=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

"${PYTHON_BIN}" -u - <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from scripts.rag_v9_seed42_training_lib import (
    PROJECT_ROOT,
    SEED42_ARTIFACT_ROOT,
    verify_alce_non_expansion,
    verify_dataset_counts,
    verify_external_wsl_context,
    verify_final_sealed_locked,
    verify_ready_gates,
    verify_source_dependence_contract,
    verify_split_leakage,
)

asset_validation_path = PROJECT_ROOT / "data/results/rag_v9_seed42/asset_validation.json"
asset_validation = json.loads(asset_validation_path.read_text(encoding="utf-8"))
if asset_validation.get("status") != "passed":
    raise SystemExit("dry_validation_not_passed")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("cuda_unavailable_cpu_fallback_forbidden")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("bf16_requested_but_not_supported")
context = verify_external_wsl_context(require_cuda=True)
counts = verify_dataset_counts()
verify_ready_gates()
verify_alce_non_expansion()
verify_source_dependence_contract()
verify_split_leakage()
sealed = verify_final_sealed_locked()

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

print(f"sys.executable={sys.executable}")
print(f"cwd={Path.cwd().resolve()}")
print(f"execution_context={context['execution_context']}")
print(f"torch_version={torch.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"gpu_name={torch.cuda.get_device_name(0)}")
print(f"bf16_supported={torch.cuda.is_bf16_supported()}")
print(f"dataset_hash={sha256(PROJECT_ROOT / 'data/processed/rag_v9/train_manifest.json')}")
print(f"label_schema_hash={sha256(SEED42_ARTIFACT_ROOT / 'label_schema.json')}")
print(f"feature_schema_hash={sha256(SEED42_ARTIFACT_ROOT / 'feature_schema.json')}")
print(f"train_count={counts['split_counts']['train']}")
print(f"validation_count={counts['split_counts']['development_validation']}")
print(f"challenge_count={counts['split_counts']['cross_dataset_challenge']}")
print(f"final_sealed_status={json.dumps(sealed, ensure_ascii=False, sort_keys=True)}")
print("seed42_preflight=passed")
PY
PRECHECK_EXIT=$?
if [[ ${PRECHECK_EXIT} -ne 0 ]]; then
  exit "${PRECHECK_EXIT}"
fi

"${PYTHON_BIN}" -u scripts/update_rag_v9_seed42_status.py running --seed 42
"${PYTHON_BIN}" -u scripts/train_rag_v9_gpu_encoder.py --seed 42
STAGE_A_EXIT=$?
if [[ ${STAGE_A_EXIT} -ne 0 ]]; then
  "${PYTHON_BIN}" scripts/update_rag_v9_seed42_status.py failed --seed 42 --failure-stage stage_a --exit-code "${STAGE_A_EXIT}"
  echo "stage_a_exit_code=${STAGE_A_EXIT}; stage_b_not_started=true"
  exit "${STAGE_A_EXIT}"
fi
if [[ ! -f "${STAGE_A_CHECKPOINT}" ]]; then
  echo "error: Stage A succeeded without checkpoint"
  exit 17
fi

"${PYTHON_BIN}" -u scripts/train_rag_v9_gpu_multitask.py --seed 42 --stage-a-checkpoint "${STAGE_A_CHECKPOINT}"
STAGE_B_EXIT=$?
if [[ ${STAGE_B_EXIT} -ne 0 ]]; then
  "${PYTHON_BIN}" scripts/update_rag_v9_seed42_status.py failed --seed 42 --failure-stage stage_b --exit-code "${STAGE_B_EXIT}"
  echo "stage_b_exit_code=${STAGE_B_EXIT}"
  exit "${STAGE_B_EXIT}"
fi

"${PYTHON_BIN}" -u scripts/update_rag_v9_seed42_status.py completed --seed 42
FINAL_EXIT=$?
echo "completed_at=$(date --iso-8601=seconds)"
echo "seed42_exit_code=${FINAL_EXIT}"
exit "${FINAL_EXIT}"
