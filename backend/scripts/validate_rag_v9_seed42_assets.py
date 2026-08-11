#!/usr/bin/env python
"""Run non-GPU V9 seed=42 data, label, gate, and sealed-state validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import (  # noqa: E402
    DEFAULT_ENCODER,
    SEED42_RESULT_ROOT,
    STAGE_A_TASKS,
    STAGE_B_TASKS,
    V9TrainingError,
    atomic_json,
    label_distribution,
    load_v9_split,
    now_iso,
    verify_dataset_counts,
    verify_alce_non_expansion,
    verify_final_sealed_locked,
    verify_label_readiness,
    verify_ready_gates,
    verify_runtime_feature_guard,
    verify_source_dependence_contract,
    verify_split_leakage,
    write_feature_schema,
    write_label_schema,
)
from scripts.train_rag_v9_gpu_encoder import StageADataset, collate_stage_a  # noqa: E402


def _capture(check):
    try:
        return {"status": "passed", "details": check()}
    except V9TrainingError as exc:
        try:
            details = json.loads(str(exc))
        except json.JSONDecodeError:
            details = {"reason": str(exc)}
        return {"status": "blocked", "details": details}


def _collator_check(train: list[dict]) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_ENCODER, local_files_only=True)
    dataset = StageADataset(train[:2], tokenizer, 256)
    batch = collate_stage_a(tokenizer, [dataset[0], dataset[1]])
    return {
        "input_ids": list(batch["input_ids"].shape),
        "attention_mask": list(batch["attention_mask"].shape),
        "task_label_shapes": {name: list(value.shape) for name, value in batch["labels"].items()},
        "optimizer_steps": 0,
    }


def _public_asset_audit() -> dict:
    path = PROJECT_ROOT / "data/results/rag_v9_dataset_audit/latest.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "completed" or report.get("missing_datasets"):
        raise V9TrainingError("public_dataset_asset_audit_not_completed")
    return {
        "status": report.get("status"),
        "dataset_count": report.get("dataset_count"),
        "records_used_for_v9": {
            key: value.get("records_used_for_v9")
            for key, value in (report.get("datasets") or {}).items()
        },
    }


def _shortcut_check(name: str) -> dict:
    path = PROJECT_ROOT / "data/results/rag_v9_training/shortcut_audit.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "passed" or report.get("high_risk_shortcuts"):
        raise V9TrainingError("shortcut_audit_not_passed")
    tasks = report.get("tasks") or {}
    missing = [task for task, values in tasks.items() if not isinstance(values, dict) or name not in values]
    if missing:
        raise V9TrainingError(f"shortcut_baseline_missing:{name}:{missing}")
    return {task: values[name] for task, values in tasks.items()}


def main() -> int:
    train = load_v9_split("train")
    validation = load_v9_split("development_validation")
    checks = {
        "public_dataset_asset_audit": _capture(_public_asset_audit),
        "dataset_counts": _capture(verify_dataset_counts),
        "stage_a_train_labels": _capture(lambda: verify_label_readiness(train, STAGE_A_TASKS, stage="stage_a")),
        "stage_b_train_labels": _capture(lambda: verify_label_readiness(train, STAGE_B_TASKS, stage="stage_b")),
        "alce_non_expansion": _capture(verify_alce_non_expansion),
        "source_dependence_four_class": _capture(verify_source_dependence_contract),
        "runtime_feature_guard": _capture(lambda: verify_runtime_feature_guard(train)),
        "split_leakage": _capture(verify_split_leakage),
        "metadata_only": _capture(lambda: _shortcut_check("metadata_only")),
        "dataset_only": _capture(lambda: _shortcut_check("dataset_only")),
        "source_count_only": _capture(lambda: _shortcut_check("source_count_only")),
        "length_only": _capture(lambda: _shortcut_check("length_only")),
        "similarity_only": _capture(lambda: _shortcut_check("similarity_only")),
        "missing_pattern_only": _capture(lambda: _shortcut_check("missing_pattern_only")),
        "id_prefix_only": _capture(lambda: _shortcut_check("id_prefix_only")),
        "ready_gates": _capture(verify_ready_gates),
        "final_sealed": _capture(verify_final_sealed_locked),
        "cpu_data_collator": _capture(lambda: _collator_check(train)),
    }
    report = {
        "created_at": now_iso(),
        "status": "passed" if all(item["status"] == "passed" for item in checks.values()) else "blocked",
        "formal_training_executed": False,
        "checkpoint_created": False,
        "checks": checks,
        "label_distribution": {
            "train_stage_a": label_distribution(train, STAGE_A_TASKS, stage="stage_a"),
            "validation_stage_a": label_distribution(validation, STAGE_A_TASKS, stage="stage_a"),
            "train_stage_b": label_distribution(train, STAGE_B_TASKS, stage="stage_b"),
            "validation_stage_b": label_distribution(validation, STAGE_B_TASKS, stage="stage_b"),
        },
    }
    write_label_schema()
    write_feature_schema()
    atomic_json(SEED42_RESULT_ROOT / "asset_validation.json", report)
    blocked = report["status"] != "passed"
    atomic_json(SEED42_RESULT_ROOT / "status.json", {
        "created_at": report["created_at"],
        "seed": 42,
        "stage_status": "blocked_training_asset_contract" if blocked else "partial_waiting_for_local_seed42_training",
        "training_status": "blocked_waiting_for_v9_data_label_remediation" if blocked else "ready_for_local_seed42_execution",
        "model_status": "not_trained",
        "blocked_missing_human_pilot": True,
        "blocked_training_assets": blocked,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "production_active": False,
        "formal_training_executed": False,
        "checkpoint_created": False,
        "asset_validation": "data/results/rag_v9_seed42/asset_validation.json",
    })
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
