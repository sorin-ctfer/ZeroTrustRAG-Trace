#!/usr/bin/env python
"""Validate an externally executed WSL V9 GPU smoke result and update gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT = PROJECT_ROOT / "data/results/rag_v9_gpu_smoke_test/latest.json"
DEFAULT_LOG = PROJECT_ROOT / "data/results/rag_v9_gpu_smoke_test/manual_wsl_run.log"
DEFAULT_SETUP = PROJECT_ROOT / "data/results/rag_v9_gpu_setup/latest.json"
DEFAULT_TRAINING = PROJECT_ROOT / "data/results/rag_v9_training/latest.json"
DEFAULT_SHORTCUT = PROJECT_ROOT / "data/results/rag_v9_training/shortcut_audit.json"


class SmokeResultValidationError(ValueError):
    pass


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeResultValidationError(f"invalid_json:{path}:{exc}") from exc
    if not isinstance(value, dict):
        raise SmokeResultValidationError(f"json_object_required:{path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical_result_sha256(result: dict[str, Any]) -> str:
    canonical = {key: value for key, value in result.items() if key != "result_sha256"}
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, reason: str, errors: list[str]) -> None:
    if not condition:
        errors.append(reason)


def validate_external_result(result_path: Path, log_path: Path) -> dict[str, Any]:
    result = read_json(result_path)
    try:
        log_text = log_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SmokeResultValidationError(f"invalid_log:{log_path}:{exc}") from exc
    errors: list[str] = []
    _require(result.get("status") == "passed", "status_not_passed", errors)
    _require(result.get("exit_code") == 0, "exit_code_nonzero", errors)
    _require(result.get("execution_context") == "wsl_native_user_terminal", "invalid_execution_context", errors)
    _require(result.get("executed_by") == "external_local_execution", "invalid_executor", errors)
    _require(result.get("eligible_for_gpu_gate_decision") is True, "gpu_gate_ineligible", errors)
    _require(result.get("wsl_detected") is True, "wsl_not_detected", errors)
    _require(result.get("dev_dxg_present") is True, "dev_dxg_missing", errors)
    _require(result.get("nvidia_smi_available") is True, "nvidia_smi_unavailable", errors)
    _require(result.get("cuda_available") is True, "cuda_unavailable", errors)
    _require(isinstance(result.get("cuda_device_count"), int) and result["cuda_device_count"] >= 1, "cuda_device_count_invalid", errors)
    _require(result.get("cpu_fallback") is False, "cpu_fallback_detected", errors)
    _require(result.get("train_samples") == 128, "train_sample_count_invalid", errors)
    _require(result.get("validation_samples") == 64, "validation_sample_count_invalid", errors)
    _require(isinstance(result.get("optimizer_steps"), int) and result["optimizer_steps"] > 0, "optimizer_steps_invalid", errors)
    _require(result.get("parameters_changed") is True, "parameters_unchanged", errors)
    _require(result.get("checkpoint_saved") is True, "checkpoint_not_saved", errors)
    _require(result.get("checkpoint_reloaded") is True, "checkpoint_not_reloaded", errors)
    peak = result.get("peak_gpu_memory_mib")
    _require(isinstance(peak, (int, float)) and math.isfinite(peak) and peak > 0, "peak_gpu_memory_invalid", errors)
    for key in ("train_loss", "validation_loss"):
        value = result.get(key)
        _require(isinstance(value, (int, float)) and math.isfinite(value), f"{key}_invalid", errors)
    expected_python = (BACKEND_ROOT / ".venv/bin/python").resolve()
    try:
        actual_python = Path(str(result.get("python_executable"))).resolve()
        actual_cwd = Path(str(result.get("working_directory"))).resolve()
    except (OSError, TypeError, ValueError):
        actual_python = Path("/")
        actual_cwd = Path("/")
    _require(actual_python == expected_python, "python_executable_mismatch", errors)
    _require(actual_cwd == BACKEND_ROOT.resolve(), "working_directory_mismatch", errors)
    expected_payload_hash = canonical_result_sha256(result)
    _require(result.get("result_sha256") == expected_payload_hash, "result_payload_hash_mismatch", errors)
    actual_file_hash = file_sha256(result_path)
    _require(actual_file_hash in log_text, "result_file_hash_missing_from_log", errors)
    _require("smoke_exit_code=0" in log_text, "successful_exit_missing_from_log", errors)
    if errors:
        raise SmokeResultValidationError(";".join(errors))
    return {
        "status": "passed",
        "result_payload_sha256": expected_payload_hash,
        "result_file_sha256": actual_file_hash,
        "execution_context": result["execution_context"],
    }


def waiting_state(shortcut_audit: dict[str, Any]) -> dict[str, Any]:
    shortcut_passed = shortcut_audit.get("status") == "passed"
    return {
        "stage_status": "partial_waiting_for_local_gpu_smoke_test",
        "gpu_environment_status": "ready",
        "blocked_gpu_unavailable": False,
        "shortcut_audit_status": "passed" if shortcut_passed else shortcut_audit.get("status"),
        "blocked_dataset_shortcut": not shortcut_passed,
        "gpu_smoke_status": "waiting_for_local_wsl_gpu_execution",
        "training_status": "waiting_for_local_wsl_gpu_execution",
        "blocked_missing_human_pilot": True,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "production_active": False,
    }


def update_waiting_state(setup_path: Path, training_path: Path, shortcut_path: Path) -> dict[str, Any]:
    shortcut = read_json(shortcut_path)
    state = waiting_state(shortcut)
    setup = read_json(setup_path)
    setup.update(state)
    atomic_json(setup_path, setup)
    training = read_json(training_path) if training_path.exists() else {}
    training.update(state)
    training["gpu_environment"] = {
        "environment_type": setup.get("environment", "wsl_native_linux_venv"),
        "status": "completed",
        "reason": None,
        "torch_version": setup.get("torch_version"),
        "cuda_version": setup.get("cuda_runtime", setup.get("torch_cuda_runtime")),
        "cuda_available": setup.get("cuda_available") is True,
        "gpu_training_ready": setup.get("gpu_environment_status") == "ready",
        "gpu_name": setup.get("gpu_name"),
        "gpu_memory_gb": setup.get("gpu_memory_gib"),
        "bf16_supported": setup.get("bf16_supported") is True,
    }
    training["model_status"] = "diagnostic_only"
    training["rejection_reasons"] = ["blocked_missing_human_pilot", "waiting_for_local_wsl_gpu_execution"]
    atomic_json(training_path, training)
    return state


def update_passed_state(setup_path: Path, training_path: Path, validation: dict[str, Any]) -> None:
    updates = {
        "gpu_smoke_status": "passed",
        "training_status": "ready_for_seed_42",
        "stage_status": "partial_ready_for_seed_42",
        "blocked_missing_human_pilot": True,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "production_active": False,
        "gpu_smoke_validation": validation,
    }
    setup = read_json(setup_path)
    setup.update(updates)
    atomic_json(setup_path, setup)
    training = read_json(training_path) if training_path.exists() else {}
    training.update(updates)
    training["model_status"] = "diagnostic_only"
    training["rejection_reasons"] = ["blocked_missing_human_pilot"]
    atomic_json(training_path, training)


def main() -> int:
    parser = argparse.ArgumentParser(description="Import and validate a real local WSL V9 GPU smoke result.")
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING)
    parser.add_argument("--shortcut-audit", type=Path, default=DEFAULT_SHORTCUT)
    parser.add_argument("--sync-waiting-state", action="store_true")
    args = parser.parse_args()
    if args.sync_waiting_state:
        state = update_waiting_state(args.setup, args.training, args.shortcut_audit)
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0
    try:
        validation = validate_external_result(args.result, args.log)
    except SmokeResultValidationError as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    update_passed_state(args.setup, args.training, validation)
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
