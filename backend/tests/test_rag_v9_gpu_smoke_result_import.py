from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from scripts.import_rag_v9_gpu_smoke_result import (
    BACKEND_ROOT,
    SmokeResultValidationError,
    canonical_result_sha256,
    main,
    update_waiting_state,
    validate_external_result,
    waiting_state,
)


def _valid_result() -> dict:
    result = {
        "status": "passed",
        "exit_code": 0,
        "execution_context": "wsl_native_user_terminal",
        "executed_by": "external_local_execution",
        "eligible_for_gpu_gate_decision": True,
        "python_executable": str((BACKEND_ROOT / ".venv/bin/python").resolve()),
        "working_directory": str(BACKEND_ROOT.resolve()),
        "hostname": "wsl-host",
        "kernel_version": "6.6.87.2-microsoft-standard-WSL2",
        "wsl_detected": True,
        "dev_dxg_present": True,
        "nvidia_smi_available": True,
        "cuda_visible_devices": "0",
        "torch_version": "2.7.1+cu128",
        "cuda_runtime": "12.8",
        "cuda_available": True,
        "cuda_device_count": 1,
        "gpu_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
        "cpu_fallback": False,
        "train_samples": 128,
        "validation_samples": 64,
        "optimizer_steps": 8,
        "parameters_changed": True,
        "checkpoint_saved": True,
        "checkpoint_reloaded": True,
        "peak_gpu_memory_mib": 1024.5,
        "train_loss": 0.7,
        "validation_loss": 0.8,
    }
    result["result_sha256"] = canonical_result_sha256(result)
    return result


def _write_result(tmp_path: Path, result: dict) -> tuple[Path, Path]:
    result = dict(result)
    result["result_sha256"] = canonical_result_sha256(result)
    result_path = tmp_path / "latest.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    actual_hash = hashlib.sha256(result_path.read_bytes()).hexdigest()
    log_path = tmp_path / "manual_wsl_run.log"
    log_path.write_text(f"smoke_exit_code=0\n{actual_hash}  {result_path}\n", encoding="utf-8")
    return result_path, log_path


def test_external_wsl_smoke_result_passes_hash_and_gate_validation(tmp_path: Path) -> None:
    result_path, log_path = _write_result(tmp_path, _valid_result())
    validation = validate_external_result(result_path, log_path)
    assert validation["status"] == "passed"
    assert validation["result_file_sha256"] == hashlib.sha256(result_path.read_bytes()).hexdigest()


def test_valid_import_updates_gpu_gate_only_after_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result_path, log_path = _write_result(tmp_path, _valid_result())
    setup_path = tmp_path / "setup.json"
    training_path = tmp_path / "training.json"
    shortcut_path = tmp_path / "shortcut.json"
    setup_path.write_text(json.dumps({"gpu_environment_status": "ready"}), encoding="utf-8")
    training_path.write_text("{}", encoding="utf-8")
    shortcut_path.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "import_rag_v9_gpu_smoke_result.py", "--result", str(result_path), "--log", str(log_path),
        "--setup", str(setup_path), "--training", str(training_path), "--shortcut-audit", str(shortcut_path),
    ])
    assert main() == 0
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    assert setup["gpu_smoke_status"] == "passed"
    assert setup["training_status"] == "ready_for_seed_42"


def test_rejected_import_does_not_mutate_gpu_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _valid_result()
    result.update({"execution_context": "codex_sandbox_without_gpu_passthrough", "eligible_for_gpu_gate_decision": False})
    result_path, log_path = _write_result(tmp_path, result)
    setup_path = tmp_path / "setup.json"
    training_path = tmp_path / "training.json"
    shortcut_path = tmp_path / "shortcut.json"
    original = {"gpu_smoke_status": "waiting_for_local_wsl_gpu_execution"}
    setup_path.write_text(json.dumps(original), encoding="utf-8")
    training_path.write_text("{}", encoding="utf-8")
    shortcut_path.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "import_rag_v9_gpu_smoke_result.py", "--result", str(result_path), "--log", str(log_path),
        "--setup", str(setup_path), "--training", str(training_path), "--shortcut-audit", str(shortcut_path),
    ])
    assert main() == 2
    assert json.loads(setup_path.read_text(encoding="utf-8")) == original


@pytest.mark.parametrize(
    ("updates", "expected_reason"),
    [
        ({"exit_code": 1}, "exit_code_nonzero"),
        ({"cpu_fallback": True}, "cpu_fallback_detected"),
        ({"optimizer_steps": 0}, "optimizer_steps_invalid"),
        ({"checkpoint_reloaded": False}, "checkpoint_not_reloaded"),
        ({"execution_context": "codex_sandbox_without_gpu_passthrough", "eligible_for_gpu_gate_decision": False}, "invalid_execution_context"),
        ({"executed_by": "codex_tool_execution"}, "invalid_executor"),
    ],
)
def test_invalid_external_smoke_results_cannot_pass(tmp_path: Path, updates: dict, expected_reason: str) -> None:
    result = _valid_result()
    result.update(updates)
    result_path, log_path = _write_result(tmp_path, result)
    with pytest.raises(SmokeResultValidationError, match=expected_reason):
        validate_external_result(result_path, log_path)


def test_tampered_smoke_result_hash_cannot_pass(tmp_path: Path) -> None:
    result_path, log_path = _write_result(tmp_path, _valid_result())
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["train_loss"] = 0.123
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(SmokeResultValidationError, match="result_payload_hash_mismatch"):
        validate_external_result(result_path, log_path)


def test_shortcut_passed_clears_only_dataset_shortcut_gate() -> None:
    state = waiting_state({"status": "passed"})
    assert state["blocked_dataset_shortcut"] is False
    assert state["shortcut_audit_status"] == "passed"
    assert state["training_status"] == "waiting_for_local_wsl_gpu_execution"
    assert state["blocked_missing_human_pilot"] is True


def test_codex_context_does_not_overwrite_verified_gpu_setup(tmp_path: Path) -> None:
    setup = {
        "gpu_environment_status": "ready",
        "blocked_gpu_unavailable": False,
        "torch_version": "2.7.1+cu128",
        "cuda_available": True,
    }
    setup_path = tmp_path / "setup.json"
    training_path = tmp_path / "training.json"
    shortcut_path = tmp_path / "shortcut.json"
    setup_path.write_text(json.dumps(setup), encoding="utf-8")
    training_path.write_text("{}", encoding="utf-8")
    shortcut_path.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    update_waiting_state(setup_path, training_path, shortcut_path)
    updated = json.loads(setup_path.read_text(encoding="utf-8"))
    assert updated["gpu_environment_status"] == "ready"
    assert updated["blocked_gpu_unavailable"] is False
    assert updated["torch_version"] == "2.7.1+cu128"
    assert updated["cuda_available"] is True
    training = json.loads(training_path.read_text(encoding="utf-8"))
    assert training["gpu_environment"]["status"] == "completed"
    assert training["gpu_environment"]["cuda_available"] is True
    assert training["gpu_environment"]["torch_version"] == "2.7.1+cu128"


def test_state_updates_do_not_touch_v6_final_sealed(tmp_path: Path) -> None:
    v6 = tmp_path / "v6_final_sealed.json"
    v6.write_text(json.dumps({"evaluation_count": 0, "consumed": False}), encoding="utf-8")
    before = hashlib.sha256(v6.read_bytes()).hexdigest()
    setup_path = tmp_path / "setup.json"
    training_path = tmp_path / "training.json"
    shortcut_path = tmp_path / "shortcut.json"
    setup_path.write_text(json.dumps({"cuda_available": True}), encoding="utf-8")
    training_path.write_text("{}", encoding="utf-8")
    shortcut_path.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    update_waiting_state(setup_path, training_path, shortcut_path)
    assert hashlib.sha256(v6.read_bytes()).hexdigest() == before
    assert json.loads(v6.read_text(encoding="utf-8")) == {"evaluation_count": 0, "consumed": False}
