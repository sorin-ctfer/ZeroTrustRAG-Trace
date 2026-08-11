#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${BACKEND_DIR}/.venv/bin/python"
RESULT_FILE="${BACKEND_DIR}/../data/results/rag_v9_gpu_smoke_test/latest.json"
LOG_FILE="${BACKEND_DIR}/../data/results/rag_v9_gpu_smoke_test/manual_wsl_run.log"

mkdir -p "$(dirname -- "${LOG_FILE}")"
exec > >(tee "${LOG_FILE}") 2>&1

echo "started_at=$(date --iso-8601=seconds)"
echo "cwd=$(pwd)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}"

if [[ "$(pwd -P)" != "${BACKEND_DIR}" ]]; then
  echo "error: run this script from backend: cd ${BACKEND_DIR}"
  exit 10
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "error: missing executable ${PYTHON_BIN}"
  exit 11
fi

ACTUAL_PYTHON="$(${PYTHON_BIN} -c 'import os,sys; print(os.path.realpath(sys.executable))')"
EXPECTED_PYTHON="$(${PYTHON_BIN} -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${PYTHON_BIN}")"
echo "sys.executable=${ACTUAL_PYTHON}"
if [[ "${ACTUAL_PYTHON}" != "${EXPECTED_PYTHON}" ]]; then
  echo "error: python is not backend/.venv/bin/python"
  exit 12
fi
if [[ ! -e /dev/dxg ]]; then
  echo "error: /dev/dxg is missing"
  exit 13
fi
echo "/dev/dxg=present"

NVIDIA_SMI="$(command -v nvidia-smi || true)"
if [[ -z "${NVIDIA_SMI}" && -x /usr/lib/wsl/lib/nvidia-smi ]]; then
  NVIDIA_SMI=/usr/lib/wsl/lib/nvidia-smi
fi
if [[ -z "${NVIDIA_SMI}" ]]; then
  echo "error: nvidia-smi is unavailable"
  exit 14
fi
echo "nvidia_smi=${NVIDIA_SMI}"
"${NVIDIA_SMI}" --query-gpu=name,memory.total,driver_version --format=csv,noheader

export CUDA_VISIBLE_DEVICES=0
export RAG_V9_WSL_GPU_SMOKE_EXTERNAL=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

"${PYTHON_BIN}" -u - <<'PY'
import os, sys, torch
print(f"python_executable={sys.executable}")
print(f"cwd={os.getcwd()}")
print(f"torch_version={torch.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit(15)
print(f"gpu_name={torch.cuda.get_device_name(0)}")
PY
PRECHECK_EXIT=$?
if [[ ${PRECHECK_EXIT} -ne 0 ]]; then
  echo "error: CUDA precheck failed with exit ${PRECHECK_EXIT}"
  exit "${PRECHECK_EXIT}"
fi

"${PYTHON_BIN}" -u scripts/smoke_rag_v9_gpu.py --output "${RESULT_FILE}"
SMOKE_EXIT=$?
echo "smoke_exit_code=${SMOKE_EXIT}"
if [[ -f "${RESULT_FILE}" ]]; then
  sha256sum "${RESULT_FILE}"
else
  echo "result_file=missing"
fi
echo "completed_at=$(date --iso-8601=seconds)"
exit "${SMOKE_EXIT}"
