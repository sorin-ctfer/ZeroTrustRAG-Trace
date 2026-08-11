#!/usr/bin/env python
"""Check whether the local WSL environment can perform real CUDA training.

Windows Anaconda is audited as host-side reference only.  It never makes the
WSL-native V9 GPU gate pass.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], timeout: int = 30) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return proc.returncode, proc.stdout
    except Exception as exc:
        return 999, f"{type(exc).__name__}: {exc}"


def _windows_anaconda() -> dict:
    result = {
        "windows_anaconda_detected": False,
        "windows_python_executable": None,
        "windows_python_version": None,
        "windows_torch_version": None,
        "windows_torch_cuda_runtime": None,
        "windows_torch_cuda_available": False,
        "windows_gpu_name": None,
        "windows_check_error": None,
    }
    python_exe = Path("/mnt/e/anaconda/python.exe")
    result["windows_anaconda_detected"] = Path("/mnt/e/anaconda").exists()
    if not python_exe.exists():
        return result
    code, output = _run([
        str(python_exe),
        "-c",
        (
            "import json, sys\n"
            "payload={'python_executable':sys.executable,'python_version':sys.version}\n"
            "try:\n"
            " import torch\n"
            " payload.update({'torch_version':torch.__version__,'torch_cuda_runtime':torch.version.cuda,"
            "'cuda_available':torch.cuda.is_available(),"
            "'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})\n"
            "except Exception as exc:\n"
            " payload['error']=repr(exc)\n"
            "print(json.dumps(payload, ensure_ascii=False))\n"
        ),
    ])
    if code != 0:
        result["windows_check_error"] = output.strip()
        return result
    try:
        payload = json.loads(output.strip().splitlines()[-1])
    except Exception:
        result["windows_check_error"] = output.strip()
        return result
    result["windows_python_executable"] = payload.get("python_executable")
    result["windows_python_version"] = payload.get("python_version")
    result["windows_torch_version"] = payload.get("torch_version")
    result["windows_torch_cuda_runtime"] = payload.get("torch_cuda_runtime")
    result["windows_torch_cuda_available"] = bool(payload.get("cuda_available"))
    result["windows_gpu_name"] = payload.get("gpu_name")
    result["windows_check_error"] = payload.get("error")
    return result


def _wsl_driver() -> dict:
    result = {
        "wsl_version": None,
        "wsl_nvidia_driver_available": False,
        "wsl_nvidia_smi_path": None,
        "wsl_nvidia_smi_error": None,
        "driver_version": None,
        "nvidia_smi_cuda_compatibility": None,
        "gpu_name": None,
        "gpu_memory_gb": None,
        "dev_dxg_exists": Path("/dev/dxg").exists(),
        "libcuda_visible": False,
    }
    code, output = _run(["powershell.exe", "-NoProfile", "-Command", "wsl.exe -l -v"])
    if code == 0:
        clean = output.replace("\x00", "")
        match = re.search(r"Ubuntu\s+Running\s+(\d+)", clean)
        if match:
            result["wsl_version"] = int(match.group(1))
    if result["wsl_version"] is None:
        try:
            version_text = Path("/proc/version").read_text(encoding="utf-8", errors="replace")
            if "WSL2" in version_text or "microsoft-standard-WSL2" in version_text:
                result["wsl_version"] = 2
        except Exception:
            pass
    candidates = []
    if shutil.which("nvidia-smi"):
        candidates.append(shutil.which("nvidia-smi"))
    for candidate in ("/usr/lib/wsl/lib/nvidia-smi", "/mnt/c/Windows/System32/nvidia-smi.exe"):
        if Path(candidate).exists():
            candidates.append(candidate)
    for candidate in candidates:
        code, output = _run([str(candidate)])
        if code == 0 and "NVIDIA-SMI" in output:
            result["wsl_nvidia_driver_available"] = True
            result["wsl_nvidia_smi_path"] = str(candidate)
            driver = re.search(r"Driver Version:\s*([^\s|]+)", output)
            cuda = re.search(r"CUDA Version:\s*([^\s|]+)", output)
            if driver:
                result["driver_version"] = driver.group(1)
            if cuda:
                result["nvidia_smi_cuda_compatibility"] = cuda.group(1)
            query_code, query = _run([str(candidate), "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            if query_code == 0 and query.strip():
                parts = [part.strip() for part in query.strip().splitlines()[0].split(",")]
                result["gpu_name"] = parts[0] if parts else None
                if len(parts) > 1:
                    try:
                        result["gpu_memory_gb"] = round(float(parts[1]) / 1024, 2)
                    except Exception:
                        pass
            break
        if not result["wsl_nvidia_smi_error"]:
            result["wsl_nvidia_smi_path"] = str(candidate)
            result["wsl_nvidia_smi_error"] = output.strip()
    code, output = _run(["bash", "-lc", "ldconfig -p 2>/dev/null | grep -E 'libcuda|libnvidia' || true"])
    result["libcuda_visible"] = "libcuda.so" in output
    shell_code, _ = _run(["bash", "-lc", "test -e /dev/dxg"])
    result["dev_dxg_exists"] = Path("/dev/dxg").exists() or shell_code == 0
    return result


def check() -> dict:
    windows = _windows_anaconda()
    driver = _wsl_driver()
    result = {
        "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "environment_type": "wsl_native_linux_venv",
        **windows,
        **driver,
        "torch_available": False,
        "wsl_torch_installed": False,
        "wsl_torch_cuda_available": False,
        "cuda_available": False,
        "gpu_training_ready": False,
        "status": "blocked_gpu_unavailable",
        "reason": "torch_not_installed",
        "torch_version": None,
        "cuda_version": None,
        "gpu_name": driver.get("gpu_name"),
        "gpu_memory_gb": driver.get("gpu_memory_gb"),
        "bf16_supported": False,
        "flash_attention_available": False,
        "encoder_cache_available": False,
        "cached_models": _cached_models(),
        "recommended_batch_size": None,
    }
    passthrough_ready = (
        result.get("wsl_version") == 2
        and result.get("dev_dxg_exists") is True
        and result.get("wsl_nvidia_driver_available") is True
        and result.get("libcuda_visible") is True
    )
    if not passthrough_ready:
        result["reason"] = "blocked_host_gpu_passthrough"
        _write_host_fix_instructions()
        return result
    try:
        import torch  # type: ignore
    except Exception as exc:
        result["import_error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["torch_available"] = True
    result["wsl_torch_installed"] = True
    result["torch_version"] = torch.__version__
    result["cuda_version"] = torch.version.cuda
    result["cuda_available"] = bool(torch.cuda.is_available())
    result["wsl_torch_cuda_available"] = bool(torch.cuda.is_available())
    if not result["cuda_available"]:
        result["reason"] = "cuda_unavailable"
        return result
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    result["gpu_name"] = properties.name
    result["gpu_memory_gb"] = round(properties.total_memory / (1024 ** 3), 2)
    result["bf16_supported"] = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    try:
        import flash_attn  # type: ignore  # noqa: F401
        result["flash_attention_available"] = True
    except Exception:
        result["flash_attention_available"] = False
    result["recommended_batch_size"] = 4 if result["gpu_memory_gb"] < 16 else 8 if result["gpu_memory_gb"] < 24 else 16
    result["status"] = "completed"
    result["reason"] = None
    result["gpu_training_ready"] = True
    return result


def _cached_models() -> list[str]:
    roots = [Path.home() / ".cache" / "huggingface" / "hub"]
    output: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.glob("models--*"))[:20]:
            output.append(str(path))
    return output


def _write_host_fix_instructions() -> None:
    output = PROJECT_ROOT / "data" / "results" / "rag_v9_gpu_setup" / "host_gpu_passthrough_fix.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            [
                "# WSL GPU Passthrough Blocked",
                "",
                "WSL-native CUDA training is blocked because WSL cannot successfully run NVIDIA-SMI.",
                "Do not install Linux `nvidia-driver-*`, `cuda-drivers`, `cuda`, `cuda-12-*`, or `cuda-13-*` inside WSL.",
                "",
                "Run these commands in Windows Administrator PowerShell:",
                "",
                "```powershell",
                "wsl --update",
                "wsl --shutdown",
                "wsl -l -v",
                "```",
                "",
                "Also verify that the Windows NVIDIA driver supports WSL GPU compute and update it if needed.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    result = check()
    output = PROJECT_ROOT / "data" / "results" / "rag_v9_training" / "gpu_environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    setup_output = PROJECT_ROOT / "data" / "results" / "rag_v9_gpu_setup" / "check_rag_v9_gpu_environment.json"
    setup_output.parent.mkdir(parents=True, exist_ok=True)
    setup_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
