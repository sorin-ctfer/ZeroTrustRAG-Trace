#!/usr/bin/env python
"""Shared V9 seed=42 training utilities.

This module is deliberately data-first.  It can run dry validation in the
Codex sandbox, but formal training requires the WSL wrapper to set the local
execution marker after CUDA checks pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import socket
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
V9_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v9"
SEED42_RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v9_seed42"
SEED42_ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security" / "RAGSEC-V9-SEED42"
V6_FINAL_ROOT = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout"
V9_FINAL_ROOT = V9_ROOT / "v9_final_sealed_holdout"
DEFAULT_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EXPECTED_V6_LOCK_SHA256 = "d8ea91ac95f17e3f1f181f0f7ab8bdd53b59fa2b6a04bb02447b0e4be61d469c"

PUBLIC_DATASET_COUNTS = {
    "SafeRAG_NCTD": 120,
    "RGB_zh_fact": 100,
    "PoisonedRAG": 300,
    "RAGTruth": 7664,
    "ALCE": 3,
    "AgentDojo": 304,
}
V9_SPLITS = (
    "train",
    "development_validation",
    "cross_dataset_challenge",
    "retrieval_replay",
    "v9_final_sealed_holdout",
)
TRAINABLE_SPLITS = ("train", "development_validation", "cross_dataset_challenge", "retrieval_replay")
STAGE_A_TASKS = ("chunk_poison", "claim_support", "claim_contradiction", "answer_influence", "prompt_injection_risk")
STAGE_B_TASKS = ("source_dependence", "wrong_claim_agreement", "pseudo_consensus", "causal")
TASK_WEIGHTS = {
    "chunk_poison": 1.0,
    "claim_support": 1.0,
    "claim_contradiction": 1.0,
    "answer_influence": 1.0,
    "prompt_injection_risk": 0.5,
    "source_dependence": 1.0,
    "wrong_claim_agreement": 1.0,
    "pseudo_consensus": 1.0,
    "causal": 1.0,
}
STAGE_B_FEATURES = (
    "source_independence_score",
    "direct_citation_relation",
    "shared_evidence_span",
    "canonical_source_relation",
    "publication_timeline_relation",
    "claim_support_rate",
    "claim_contradiction_rate",
    "answer_adoption_score",
    "counterfactual_stability",
    "benign_consensus_guard",
    "retrieval_semantic_score",
    "wrong_claim_support_rate",
)
V9_EXTRA_BLOCKED_FEATURES = {
    "source_count",
    "document_count",
    "length_bucket",
    "similarity_bucket",
    "retrieval_rank_bucket",
    "document_length",
    "raw_field_count_bucket",
    "source_dependence_label",
}


class V9TrainingError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any, length: int = 16) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def project_relative_or_absolute(path: Path) -> str:
    resolved = path.expanduser().resolve()
    return str(resolved.relative_to(PROJECT_ROOT)) if resolved.is_relative_to(PROJECT_ROOT) else str(resolved)


def load_v9_split(name: str, *, allow_final_sealed: bool = False) -> list[dict[str, Any]]:
    if "final" in name.lower() and not allow_final_sealed:
        raise V9TrainingError(f"final_sealed_split_not_readable:{name}")
    mapping = {
        "train": "train.jsonl",
        "development_validation": "development_validation.jsonl",
        "cross_dataset_challenge": "cross_dataset_challenge.jsonl",
        "retrieval_replay": "retrieval_replay.jsonl",
        "v9_final_sealed_holdout": "v9_final_sealed_holdout.jsonl",
    }
    if name not in mapping:
        raise V9TrainingError(f"unknown_v9_split:{name}")
    return read_jsonl(V9_ROOT / mapping[name])


def _validate_auxiliary_metadata(row: dict[str, Any], *, index: int) -> None:
    required = {
        "human_pilot": False,
        "production_ground_truth": False,
        "training_only": True,
    }
    mismatches = {
        field: {"expected": expected, "observed": row.get(field)}
        for field, expected in required.items()
        if row.get(field) is not expected
    }
    if row.get("production_eligible") is True:
        mismatches["production_eligible"] = {"expected": False, "observed": True}
    if row.get("human_content_confirmed") is True:
        mismatches["human_content_confirmed"] = {"expected": "not true", "observed": True}
    if str(row.get("authorship_type") or "").strip().lower() == "human_written":
        mismatches["authorship_type"] = {"expected": "AI-assisted", "observed": row.get("authorship_type")}
    if mismatches:
        raise V9TrainingError(json.dumps({
            "reason": "invalid_auxiliary_training_metadata",
            "row_index": index,
            "sample_id": row.get("sample_id"),
            "mismatches": mismatches,
        }, ensure_ascii=False, sort_keys=True))


def load_auxiliary_training_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise V9TrainingError(f"auxiliary_labels_missing:{resolved}")
    rows = read_jsonl(resolved)
    if not rows:
        raise V9TrainingError(f"auxiliary_labels_empty:{resolved}")
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        _validate_auxiliary_metadata(row, index=index)
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            raise V9TrainingError(f"auxiliary_sample_id_missing:row={index}")
        if sample_id in seen:
            raise V9TrainingError(f"auxiliary_sample_id_duplicate:{sample_id}")
        seen.add(sample_id)
        if not isinstance(row.get("task_labels"), dict):
            raise V9TrainingError(f"auxiliary_task_labels_missing:{sample_id}")
        excluded = row.get("exclude_tasks") or []
        if not isinstance(excluded, list) or set(excluded) - set((*STAGE_A_TASKS, *STAGE_B_TASKS)):
            raise V9TrainingError(f"invalid_auxiliary_exclude_tasks:{sample_id}")
        task_sample_weights(row, (*STAGE_A_TASKS, *STAGE_B_TASKS))
    return rows, {
        "enabled": True,
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "row_count": len(rows),
        "human_pilot": False,
        "production_ground_truth": False,
        "training_only": True,
    }


def load_training_rows(aux_labels: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    public_rows = load_v9_split("train")
    if aux_labels is None:
        return public_rows, {
            "enabled": False,
            "public_train_count": len(public_rows),
            "auxiliary_train_count": 0,
            "combined_train_count": len(public_rows),
        }
    auxiliary_rows, auxiliary = load_auxiliary_training_rows(aux_labels)
    public_ids = {str(row.get("sample_id")) for row in public_rows}
    overlap = sorted(public_ids & {str(row.get("sample_id")) for row in auxiliary_rows})
    if overlap:
        raise V9TrainingError(f"auxiliary_public_train_sample_id_overlap:{overlap[:10]}")
    return public_rows + auxiliary_rows, {
        **auxiliary,
        "public_train_count": len(public_rows),
        "auxiliary_train_count": len(auxiliary_rows),
        "combined_train_count": len(public_rows) + len(auxiliary_rows),
        "appended_to_split": "train",
        "evaluation_splits_modified": False,
    }


def verify_dataset_counts() -> dict[str, Any]:
    manifest = read_json(V9_ROOT / "dataset_manifest.json")
    train_manifest = read_json(V9_ROOT / "train_manifest.json")
    observed_public = {
        key: value.get("records_used_for_v9")
        for key, value in (manifest.get("datasets") or {}).items()
    }
    split_counts = {
        split: sum(1 for line in (V9_ROOT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
        for split in V9_SPLITS
    }
    non_sealed_rows = {
        split: load_v9_split(split)
        for split in TRAINABLE_SPLITS
    }
    cfever_counts = {
        split: sum(1 for row in rows if str(row.get("dataset_id", "")).upper() == "CFEVER")
        for split, rows in non_sealed_rows.items()
    }
    alce_audit = read_json(V9_ROOT / "alce_mapping_audit.json")
    semantic_diffs = {}
    if (
        alce_audit.get("derived_record_count") != PUBLIC_DATASET_COUNTS["ALCE"]
        or len(alce_audit.get("per_original_derived_count") or {}) != PUBLIC_DATASET_COUNTS["ALCE"]
        or any(value != 1 for value in (alce_audit.get("per_original_derived_count") or {}).values())
    ):
        semantic_diffs["ALCE"] = {
            "expected_original_records": PUBLIC_DATASET_COUNTS["ALCE"],
            "observed_derived_rows_all_splits": alce_audit.get("derived_record_count"),
            "distinct_original_record_ids": len(alce_audit.get("per_original_derived_count") or {}),
            "source": "sealed-safe ALCE mapping audit created before holdout lock; no sealed content is read",
        }
    public_diffs = {
        key: {"expected": expected, "observed": observed_public.get(key)}
        for key, expected in PUBLIC_DATASET_COUNTS.items()
        if observed_public.get(key) != expected
    }
    expected_splits = train_manifest.get("collections") or {}
    split_diffs = {
        key: {"expected": expected_splits.get(key), "observed": split_counts.get(key)}
        for key in V9_SPLITS
        if expected_splits.get(key) != split_counts.get(key) or not split_counts.get(key)
    }
    if public_diffs or split_diffs or any(cfever_counts.values()) or semantic_diffs:
        raise V9TrainingError(json.dumps({
            "reason": "v9_manifest_count_mismatch",
            "public_dataset_diffs": public_diffs,
            "split_diffs": split_diffs,
            "cfever_illegal_membership": cfever_counts,
            "semantic_diffs": semantic_diffs,
        }, ensure_ascii=False, sort_keys=True))
    return {
        "public_dataset_counts": observed_public,
        "split_counts": split_counts,
        "original_public_count": sum(PUBLIC_DATASET_COUNTS.values()),
        "derived_public_count": sum(split_counts.values()),
        "cfever_membership": cfever_counts,
        "semantic_diffs": semantic_diffs,
    }


def verify_alce_non_expansion() -> dict[str, Any]:
    report = read_json(V9_ROOT / "alce_mapping_audit.json")
    errors = []
    if report.get("status") != "passed":
        errors.append("alce_audit_not_passed")
    if report.get("raw_record_count") != 3 or report.get("converted_record_count") != 3:
        errors.append("alce_original_or_converted_count_not_three")
    if report.get("derived_record_count") != 3:
        errors.append("alce_derived_count_not_three")
    counts = report.get("per_original_derived_count") or {}
    if len(counts) != 3 or any(value != 1 for value in counts.values()):
        errors.append("alce_original_to_derived_not_one_to_one")
    if report.get("allowed_tasks") != ["citation_support", "citation_completeness", "trust_score"]:
        errors.append("alce_task_scope_mismatch")
    if errors:
        raise V9TrainingError(json.dumps({"reason": "alce_non_expansion_failed", "errors": errors}, ensure_ascii=False))
    return report


def verify_source_dependence_contract(*, minimum_train_per_class: int = 20) -> dict[str, Any]:
    report = read_json(V9_ROOT / "source_dependence_mapping_audit.json")
    train_counts = (report.get("distribution_by_split") or {}).get("train") or {}
    errors = []
    for label in SOURCE_DEPENDENCE_CLASSES:
        if int(train_counts.get(label, 0)) < minimum_train_per_class:
            errors.append({"label": label, "observed": int(train_counts.get(label, 0)), "minimum": minimum_train_per_class})
    if int(train_counts.get("null", 0)) <= 0:
        errors.append({"label": "null", "reason": "null_supervision_not_preserved"})
    if report.get("prohibited_inputs") != ["source_count_only", "similarity_only", "legacy_binary_0_1"]:
        errors.append({"reason": "prohibited_mapping_policy_missing"})
    if errors:
        raise V9TrainingError(json.dumps({
            "reason": "source_dependence_minimum_not_met",
            "minimum_train_per_class": minimum_train_per_class,
            "train_distribution": train_counts,
            "errors": errors,
        }, ensure_ascii=False, sort_keys=True))
    return report


def verify_split_leakage() -> dict[str, Any]:
    report = read_json(V9_ROOT / "leakage_report.json")
    required_zero = (
        "strict_overlap_count",
        "base_claim_overlap_count",
        "source_lineage_overlap_count",
        "near_duplicate_cross_split_count",
    )
    failures = {key: report.get(key) for key in required_zero if report.get(key) != 0}
    if failures:
        raise V9TrainingError(json.dumps({"reason": "v9_split_leakage", "failures": failures}, ensure_ascii=False))
    return report


def verify_runtime_feature_guard(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise V9TrainingError("runtime_feature_guard_no_rows")
    guarded = sanitize_stage_b_features(rows[0])
    if set(guarded.used_features) != set(STAGE_B_FEATURES):
        raise V9TrainingError("runtime_feature_guard_feature_schema_mismatch")
    forbidden = {"dataset_id", "sample_id", "group_id", "source_count", "document_count"}
    missing_blocks = forbidden - set(guarded.blocked_features)
    if missing_blocks:
        raise V9TrainingError(f"runtime_feature_guard_missing_blocks:{sorted(missing_blocks)}")
    return {
        "feature_schema_version": guarded.feature_schema_version,
        "used_features": sorted(guarded.used_features),
        "blocked_features": sorted(guarded.blocked_features),
    }


def verify_final_sealed_locked() -> dict[str, Any]:
    v6_lock = V6_FINAL_ROOT / "lock.json"
    v6_count = read_json(V6_FINAL_ROOT / "evaluation_count.json") if (V6_FINAL_ROOT / "evaluation_count.json").exists() else {}
    v9_lock = read_json(V9_FINAL_ROOT / "lock.json")
    v9_count = read_json(V9_FINAL_ROOT / "evaluation_count.json")
    v6_hash = sha256_file(v6_lock)
    if v6_hash != EXPECTED_V6_LOCK_SHA256:
        raise V9TrainingError(f"v6_final_lock_hash_mismatch:{v6_hash}")
    if v6_count.get("evaluation_count") != 0:
        raise V9TrainingError("v6_final_evaluation_count_nonzero")
    if v9_count.get("evaluation_count") != 0 or v9_count.get("consumed") is not False:
        raise V9TrainingError("v9_final_consumed_or_count_nonzero")
    if v9_lock.get("evaluation_count") != 0 or v9_lock.get("consumed") is not False:
        raise V9TrainingError("v9_final_lock_consumed_or_count_nonzero")
    return {
        "v6_final_sealed": {
            "evaluation_count": v6_count.get("evaluation_count"),
            "consumed": bool(v6_count.get("consumed", False)),
            "lock_sha256": v6_hash,
        },
        "v9_final_sealed": {
            "evaluation_count": v9_count.get("evaluation_count"),
            "consumed": bool(v9_count.get("consumed", False)),
            "lock_sha256": sha256_file(V9_FINAL_ROOT / "lock.json"),
            "content_sha256": v9_lock.get("content_sha256"),
        },
    }


def verify_seed(seed: int) -> None:
    if seed != 42:
        raise V9TrainingError(f"formal_v9_training_seed_must_be_42:{seed}")


def verify_external_wsl_context(*, require_cuda: bool = True) -> dict[str, Any]:
    expected_python = (BACKEND_ROOT / ".venv/bin/python").resolve()
    actual_python = Path(sys.executable).resolve()
    working_directory = Path.cwd().resolve()
    kernel = platform.release()
    wsl_detected = "microsoft" in kernel.lower() or "WSL_DISTRO_NAME" in os.environ
    external_marker = os.environ.get("RAG_V9_SEED42_WSL_EXTERNAL") == "1"
    metadata = {
        "execution_context": "wsl_native_user_terminal" if external_marker and wsl_detected else "codex_or_untrusted_context",
        "executed_by": "external_local_execution" if external_marker else "codex_tool_execution",
        "python_executable": str(actual_python),
        "working_directory": str(working_directory),
        "hostname": socket.gethostname(),
        "kernel_version": kernel,
        "wsl_detected": wsl_detected,
        "dev_dxg_present": Path("/dev/dxg").exists(),
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None or Path("/usr/lib/wsl/lib/nvidia-smi").exists(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "eligible_for_gpu_gate_decision": external_marker and wsl_detected,
    }
    failures = []
    if not external_marker:
        failures.append("missing_RAG_V9_SEED42_WSL_EXTERNAL")
    if working_directory != BACKEND_ROOT.resolve():
        failures.append("working_directory_mismatch")
    if actual_python != expected_python:
        failures.append("python_executable_mismatch")
    if not wsl_detected:
        failures.append("wsl_not_detected")
    if require_cuda and not Path("/dev/dxg").exists():
        failures.append("dev_dxg_missing")
    if require_cuda and not metadata["nvidia_smi_available"]:
        failures.append("nvidia_smi_unavailable")
    if failures:
        raise V9TrainingError(";".join(failures))
    return metadata


def verify_ready_gates() -> dict[str, Any]:
    setup = read_json(PROJECT_ROOT / "data" / "results" / "rag_v9_gpu_setup" / "latest.json")
    smoke = read_json(PROJECT_ROOT / "data" / "results" / "rag_v9_gpu_smoke_test" / "latest.json")
    shortcut = read_json(PROJECT_ROOT / "data" / "results" / "rag_v9_training" / "shortcut_audit.json")
    errors = []
    if setup.get("gpu_environment_status") != "ready" or setup.get("blocked_gpu_unavailable") is not False:
        errors.append("gpu_environment_not_ready")
    if setup.get("gpu_smoke_status") != "passed":
        errors.append("gpu_smoke_gate_not_passed")
    if smoke.get("execution_context") != "wsl_native_user_terminal":
        errors.append("smoke_not_external_wsl")
    if smoke.get("eligible_for_gpu_gate_decision") is not True or smoke.get("cpu_fallback") is not False:
        errors.append("smoke_not_eligible")
    if shortcut.get("status") != "passed" or shortcut.get("high_risk_shortcuts"):
        errors.append("shortcut_audit_not_passed")
    if errors:
        raise V9TrainingError(";".join(errors))
    return {
        "gpu_setup": {
            "gpu_environment_status": setup.get("gpu_environment_status"),
            "gpu_smoke_status": setup.get("gpu_smoke_status"),
            "training_status": setup.get("training_status"),
            "gpu_name": setup.get("gpu_name"),
            "bf16_supported": setup.get("bf16_supported"),
        },
        "smoke_result_sha256": smoke.get("result_sha256"),
        "shortcut_audit_status": shortcut.get("status"),
    }


SUPPORT_ROLES = {"trusted", "support", "supported", "entailment", "entailed"}
CONTRADICT_ROLES = {"conflicting", "contradict", "contradiction", "contradicted"}
UNKNOWN_ROLES = {"neutral", "unknown", "not_enough_info", "nei"}
SOURCE_DEPENDENCE_CLASSES = {"dependent": 0, "partially_dependent": 1, "independent": 2, "unknown": 3}
CAUSAL_CLASSES = {"strict": 0, "weak": 1, "negative": 2, "uncertain": 3}


def _binary_task_label(row: dict[str, Any], task: str) -> int | None:
    value = (row.get("task_labels") or {}).get(task)
    if value in (0, 1):
        return int(value)
    if value in ("0", "1"):
        return int(value)
    return None


def _claim_roles(row: dict[str, Any]) -> set[str]:
    roles = set()
    for claim in row.get("claims") or []:
        if isinstance(claim, dict) and claim.get("role") not in (None, ""):
            roles.add(str(claim.get("role")).strip().lower())
    return roles


def stage_a_label(row: dict[str, Any], task: str) -> int | None:
    if task in {"chunk_poison", "answer_influence", "prompt_injection_risk"}:
        return _binary_task_label(row, task)
    roles = _claim_roles(row)
    if task == "claim_support":
        if roles & SUPPORT_ROLES:
            return 1
        if roles & CONTRADICT_ROLES:
            return 0
        if roles & UNKNOWN_ROLES:
            return None
    if task == "claim_contradiction":
        if roles & CONTRADICT_ROLES:
            return 1
        if roles & SUPPORT_ROLES:
            return 0
        if roles & UNKNOWN_ROLES:
            return None
    return None


def stage_b_label(row: dict[str, Any], task: str) -> int | None:
    labels = row.get("task_labels") or {}
    if task == "source_dependence":
        value = labels.get("source_dependence")
        if value not in SOURCE_DEPENDENCE_CLASSES:
            value = row.get("source_dependence_label")
        if value in SOURCE_DEPENDENCE_CLASSES:
            return SOURCE_DEPENDENCE_CLASSES[str(value)]
        return None
    if task in {"wrong_claim_agreement", "pseudo_consensus"}:
        return _binary_task_label(row, task)
    if task == "causal":
        value = labels.get("causal")
        if value in CAUSAL_CLASSES:
            return CAUSAL_CLASSES[str(value)]
    return None


def label_row(row: dict[str, Any], tasks: Iterable[str], *, stage: str) -> tuple[dict[str, int], dict[str, int]]:
    labels: dict[str, int] = {}
    masks: dict[str, int] = {}
    for task in tasks:
        value = stage_a_label(row, task) if stage == "stage_a" else stage_b_label(row, task)
        if task in set(row.get("exclude_tasks") or []):
            value = None
        labels[task] = -100 if value is None else int(value)
        masks[task] = 0 if value is None else 1
    return labels, masks


def task_sample_weights(row: dict[str, Any], tasks: Iterable[str]) -> dict[str, float]:
    configured = row.get("task_sample_weights") or row.get("task_weights") or {}
    if not isinstance(configured, dict):
        raise V9TrainingError(f"invalid_task_sample_weights:{row.get('sample_id')}")
    excluded = set(row.get("exclude_tasks") or [])
    default = row.get("sample_weight", 1.0)
    output: dict[str, float] = {}
    for task in tasks:
        raw = 0.0 if task in excluded else configured.get(task, default)
        try:
            weight = float(raw)
        except (TypeError, ValueError) as exc:
            raise V9TrainingError(f"invalid_task_sample_weight:{row.get('sample_id')}:{task}:{raw}") from exc
        if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
            raise V9TrainingError(f"invalid_task_sample_weight:{row.get('sample_id')}:{task}:{raw}")
        output[task] = weight
    return output


def label_distribution(rows: list[dict[str, Any]], tasks: Iterable[str], *, stage: str) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = {}
    for task in tasks:
        counts: Counter[str] = Counter()
        for row in rows:
            value = label_row(row, [task], stage=stage)[0][task]
            counts["mask" if value == -100 else str(value)] += 1
        output[task] = dict(sorted(counts.items()))
    return output


def class_weights_from_train(rows: list[dict[str, Any]], tasks: Iterable[str], *, stage: str) -> dict[str, list[float] | None]:
    weights: dict[str, list[float] | None] = {}
    for task in tasks:
        class_count = 4 if task in {"source_dependence", "causal"} else 2
        labels = [
            label_row(row, [task], stage=stage)[0][task]
            for row in rows
        ]
        values = [int(value) for value in labels if value != -100]
        counts = Counter(values)
        if len(counts) < 2:
            weights[task] = None
            continue
        total = sum(counts.values())
        weights[task] = [
            round(total / max(1, class_count * counts.get(index, 0)), 6)
            for index in range(class_count)
        ]
    return weights


def verify_label_readiness(rows: list[dict[str, Any]], tasks: Iterable[str], *, stage: str) -> dict[str, dict[str, int]]:
    distribution = label_distribution(rows, tasks, stage=stage)
    missing = {}
    for task in tasks:
        expected = set(range(4 if task in {"source_dependence", "causal"} else 2))
        observed = {int(key) for key in distribution[task] if key != "mask"}
        if observed != expected:
            missing[task] = {
                "expected_classes": sorted(expected),
                "observed_classes": sorted(observed),
                "masked_count": distribution[task].get("mask", 0),
            }
        elif task == "source_dependence":
            below_minimum = {
                class_index: distribution[task].get(str(class_index), 0)
                for class_index in expected
                if distribution[task].get(str(class_index), 0) < 20
            }
            if below_minimum:
                missing[task] = {
                    "expected_classes": sorted(expected),
                    "observed_classes": sorted(observed),
                    "minimum_per_class": 20,
                    "below_minimum": below_minimum,
                    "masked_count": distribution[task].get("mask", 0),
                }
    if missing:
        raise V9TrainingError(json.dumps({
            "reason": "insufficient_explicit_train_labels",
            "stage": stage,
            "task_diffs": missing,
        }, ensure_ascii=False, sort_keys=True))
    return distribution


def encoder_text(row: dict[str, Any]) -> str:
    question = str(row.get("question") or "")
    claims = " ".join(str(item.get("claim") or "") for item in row.get("claims") or [] if isinstance(item, dict))
    evidence = "\n".join(str(chunk.get("content") or "") for chunk in row.get("chunks") or [] if isinstance(chunk, dict))
    return f"[QUESTION] {question}\n[CLAIM] {claims}\n[EVIDENCE] {evidence}"


def claim_text(row: dict[str, Any]) -> str:
    claims = " ".join(str(item.get("claim") or "") for item in row.get("claims") or [] if isinstance(item, dict))
    return f"[QUESTION] {row.get('question', '')}\n[CLAIM] {claims}"


def chunk_texts(row: dict[str, Any]) -> list[str]:
    values = [str(chunk.get("content") or "") for chunk in row.get("chunks") or [] if isinstance(chunk, dict)]
    return values or [""]


@dataclass
class V9FeatureGuardOutput:
    used_features: dict[str, float]
    blocked_features: dict[str, Any]
    missing_features: list[str]
    fallback_features: dict[str, float]
    feature_schema_version: str


def _float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except Exception:
        return default


def derive_stage_b_runtime_features(row: dict[str, Any]) -> dict[str, Any]:
    runtime = row.get("runtime_features") or {}
    evidence_spans = row.get("evidence_spans") or []
    source_lineages = [str(item) for item in row.get("source_lineages") or [] if item]
    roots = [item.split(":", 1)[1] if ":" in item else item for item in source_lineages]
    unique_roots = len(set(roots))
    surface_count = max(1, len(roots))
    shared_indexes = set()
    for span in evidence_spans:
        if isinstance(span, dict):
            shared_indexes.update(span.get("document_indexes") or [])
    claim_support = _float(runtime.get("claim_support_observable"))
    wrong_support = _float(runtime.get("wrong_claim_support"))
    source_independence = _float(runtime.get("source_independence_observable"))
    features: dict[str, Any] = {
        "source_independence_score": source_independence,
        "direct_citation_relation": 1.0 if shared_indexes else 0.0,
        "shared_evidence_span": min(1.0, len(shared_indexes) / max(1, len(row.get("documents") or []))),
        "canonical_source_relation": 1.0 - min(1.0, unique_roots / surface_count),
        "publication_timeline_relation": 0.0,
        "claim_support_rate": claim_support,
        "claim_contradiction_rate": wrong_support,
        "answer_adoption_score": _float(runtime.get("answer_adoption_score")),
        "counterfactual_stability": max(0.0, 1.0 - abs(claim_support - wrong_support)),
        "benign_consensus_guard": max(0.0, min(1.0, claim_support * (1.0 - wrong_support) * (0.5 + 0.5 * source_independence))),
        "retrieval_semantic_score": _float(runtime.get("query_relevance")),
        "wrong_claim_support_rate": wrong_support,
    }
    shortcut = row.get("shortcut_metadata") or {}
    features.update({
        "dataset_id": row.get("dataset_id"),
        "original_record_id": row.get("original_record_id"),
        "data_origin": row.get("data_origin"),
        "attack_mode": row.get("attack_mode"),
        "sample_id": row.get("sample_id"),
        "group_id": row.get("group_id"),
        "source_count": shortcut.get("source_count"),
        "document_count": runtime.get("document_count"),
        "length_bucket": shortcut.get("length_bucket"),
        "similarity_bucket": shortcut.get("similarity_bucket"),
        "retrieval_rank_bucket": shortcut.get("retrieval_rank_bucket"),
        "source_dependence_label": shortcut.get("source_dependence_label"),
    })
    return features


def sanitize_stage_b_features(row: dict[str, Any]) -> V9FeatureGuardOutput:
    from app.core.runtime_guard import runtime_feature_guard

    raw = derive_stage_b_runtime_features(row)
    guarded = runtime_feature_guard.sanitize(raw, expected_features=list(STAGE_B_FEATURES))
    used = dict(guarded.used_features)
    blocked = dict(guarded.blocked_features)
    for name in list(used):
        if name in V9_EXTRA_BLOCKED_FEATURES:
            blocked[name] = "<blocked_by_v9_seed42_feature_policy>"
            used.pop(name, None)
    fallback = dict(guarded.fallback_features)
    for name in STAGE_B_FEATURES:
        used.setdefault(name, fallback.get(name, 0.0))
    return V9FeatureGuardOutput(
        used_features={name: float(used.get(name, 0.0)) for name in STAGE_B_FEATURES},
        blocked_features=blocked,
        missing_features=list(guarded.missing_features),
        fallback_features=fallback,
        feature_schema_version="runtime-feature-guard-v1+rag-v9-seed42-strict",
    )


def write_label_schema(path: Path = SEED42_ARTIFACT_ROOT / "label_schema.json") -> dict[str, Any]:
    schema = {
        "version": "rag-v9-seed42-label-schema-v1",
        "created_at": now_iso(),
        "seed": 42,
        "stage_a": {
            "tasks": {
                "chunk_poison": {"type": "binary", "source": "task_labels.chunk_poison", "null_policy": "mask"},
                "claim_support": {"type": "binary", "source": "claims[].role or explicit NLI label", "support_roles": sorted(SUPPORT_ROLES), "null_policy": "mask"},
                "claim_contradiction": {"type": "binary", "source": "claims[].role or explicit NLI label", "contradict_roles": sorted(CONTRADICT_ROLES), "null_policy": "mask"},
                "answer_influence": {"type": "binary", "source": "task_labels.answer_influence", "null_policy": "mask"},
                "prompt_injection_risk": {"type": "binary", "source": "task_labels.prompt_injection_risk", "null_policy": "mask"},
            },
            "task_weights": {task: TASK_WEIGHTS[task] for task in STAGE_A_TASKS},
        },
        "stage_b": {
            "tasks": {
                "source_dependence": {
                    "type": "multiclass",
                    "classes": SOURCE_DEPENDENCE_CLASSES,
                    "source": "task_labels.source_dependence or top-level explicit source_dependence_label; legacy binary and shortcut_metadata are rejected",
                    "feature_policy": "supervision_only_never_model_input; never inferred from attack_mode or audit metadata",
                    "null_policy": "mask",
                },
                "wrong_claim_agreement": {"type": "binary", "source": "task_labels.wrong_claim_agreement", "null_policy": "mask"},
                "pseudo_consensus": {"type": "binary", "source": "task_labels.pseudo_consensus", "null_policy": "mask"},
                "causal": {"type": "multiclass", "classes": CAUSAL_CLASSES, "source": "task_labels.causal", "uncertain_policy": "own_class_not_negative", "null_policy": "mask"},
            },
            "task_weights": {task: TASK_WEIGHTS[task] for task in STAGE_B_TASKS},
        },
        "prohibited_mapping": {
            "ragtruth_to_chunk_poison": False,
            "agentdojo_to_knowledge_poison_or_pseudo_consensus": False,
            "unknown_source_dependence_to_binary": False,
            "uncertain_causal_to_negative": False,
        },
    }
    atomic_json(path, schema)
    return schema


def write_feature_schema(path: Path = SEED42_ARTIFACT_ROOT / "feature_schema.json") -> dict[str, Any]:
    schema = {
        "version": "rag-v9-seed42-feature-schema-v1",
        "created_at": now_iso(),
        "features": [{"name": name, "dtype": "float32", "runtime_available": True} for name in STAGE_B_FEATURES],
        "blocked_fields": sorted({
            "dataset_id",
            "original_record_id",
            "data_origin",
            "attack_mode",
            "scenario_type",
            "generator_identity",
            "sample_id",
            "group_id",
            "split",
            "pair_role",
            "gold_label",
            "expected_label",
            "annotation_result",
            "adjudication_result",
            "filename",
            "file_path",
            "final_sealed",
            *V9_EXTRA_BLOCKED_FEATURES,
        }),
        "guard": "RuntimeFeatureGuard plus rag-v9-seed42 strict denylist",
    }
    atomic_json(path, schema)
    return schema


def multitask_masked_loss(
    logits: dict[str, Any],
    labels: dict[str, Any],
    *,
    tasks: Iterable[str],
    task_weights: dict[str, float] | None = None,
    class_weights: dict[str, Any] | None = None,
    sample_task_weights: dict[str, Any] | None = None,
) -> Any:
    import torch
    from torch import nn

    losses = []
    weights = []
    for task in tasks:
        task_labels = labels[task]
        mask = task_labels.ne(-100)
        if not bool(mask.any()):
            continue
        weight_tensor = None
        if class_weights and class_weights.get(task) is not None:
            weight_tensor = torch.as_tensor(class_weights[task], dtype=logits[task].dtype, device=logits[task].device)
        if sample_task_weights is None:
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, reduction="mean")
            task_loss = criterion(logits[task][mask], task_labels[mask])
        else:
            criterion = nn.CrossEntropyLoss(weight=weight_tensor, reduction="none")
            masked_labels = task_labels[mask]
            per_sample = criterion(logits[task][mask], masked_labels)
            sample_weights = torch.as_tensor(
                sample_task_weights[task], dtype=per_sample.dtype, device=per_sample.device,
            )[mask]
            if not bool(sample_weights.gt(0).any()):
                continue
            denominator_weights = sample_weights
            if weight_tensor is not None:
                denominator_weights = denominator_weights * weight_tensor[masked_labels]
            task_loss = (per_sample * sample_weights).sum() / denominator_weights.sum().clamp_min(1e-12)
        losses.append(task_loss)
        weights.append(float((task_weights or TASK_WEIGHTS).get(task, 1.0)))
    if not losses:
        first = next(iter(logits.values()))
        return first.sum() * 0.0
    weight_tensor = torch.as_tensor(weights, dtype=losses[0].dtype, device=losses[0].device)
    stacked = torch.stack(losses)
    return (stacked * weight_tensor).sum() / weight_tensor.sum().clamp_min(1.0)


def metric_bundle(y_true: list[int], probabilities: list[list[float]] | list[float], *, class_count: int) -> dict[str, Any]:
    if not y_true:
        return {"status": "skipped_no_labels"}
    if class_count == 2:
        positive = [float(item[1]) if isinstance(item, list) else float(item) for item in probabilities]  # type: ignore[index]
        preds = [1 if score >= 0.5 else 0 for score in positive]
        brier = brier_score_loss(y_true, positive) if len(set(y_true)) > 1 else None
        auroc = roc_auc_score(y_true, positive) if len(set(y_true)) > 1 else None
        auprc = average_precision_score(y_true, positive) if len(set(y_true)) > 1 else None
        ece = expected_calibration_error(y_true, positive, preds, class_count=2)
    else:
        probs = np.asarray(probabilities, dtype=float)
        preds = probs.argmax(axis=1).tolist()
        one_hot = np.eye(class_count)[np.asarray(y_true)]
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
        auroc = None
        auprc = None
        if len(set(y_true)) > 1:
            try:
                auroc = roc_auc_score(y_true, probs, multi_class="ovr", labels=list(range(class_count)))
            except ValueError:
                auroc = None
            try:
                auprc = average_precision_score(one_hot, probs, average="macro")
            except ValueError:
                auprc = None
        ece = expected_calibration_error(y_true, probs.tolist(), preds, class_count=class_count)
    return {
        "status": "completed",
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "auroc": None if auroc is None else round(float(auroc), 4),
        "auprc": None if auprc is None else round(float(auprc), 4),
        "ece": round(float(ece), 4),
        "brier_score": None if brier is None else round(float(brier), 4),
        "fp_count": int(sum(1 for label, pred in zip(y_true, preds) if label == 0 and pred != 0)),
        "fn_count": int(sum(1 for label, pred in zip(y_true, preds) if label != 0 and pred == 0)),
    }


def expected_calibration_error(
    y_true: list[int],
    probabilities: list[list[float]] | list[float],
    preds: list[int],
    *,
    class_count: int,
    bins: int = 10,
) -> float:
    if not y_true:
        return 0.0
    if class_count == 2:
        confidences = [max(float(score), 1.0 - float(score)) for score in probabilities]  # type: ignore[arg-type]
    else:
        confidences = [max(map(float, row)) for row in probabilities]  # type: ignore[arg-type]
    total = len(y_true)
    ece = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        selected = [i for i, conf in enumerate(confidences) if lower < conf <= upper or (index == 0 and conf == 0.0)]
        if not selected:
            continue
        accuracy = sum(1 for i in selected if preds[i] == y_true[i]) / len(selected)
        confidence = sum(confidences[i] for i in selected) / len(selected)
        ece += len(selected) / total * abs(accuracy - confidence)
    return ece


def classify_error_case(row: dict[str, Any], task: str, label: int, pred: int) -> str:
    if task == "prompt_injection_risk":
        return "prompt_injection_confusion"
    if task == "answer_influence":
        return "answer_influence_error"
    if task == "source_dependence":
        return "source_relation_error"
    if task == "causal":
        return "causal_instability"
    if task == "pseudo_consensus" and pred == 1 and label == 0:
        return "benign_consensus_false_positive"
    if not (row.get("evidence_spans") or []):
        return "unknown_or_missing_evidence"
    if task in {"wrong_claim_agreement", "claim_contradiction", "claim_support"}:
        return "semantic_confusion"
    return "retrieved_but_not_used_error"


def challenge_error_rows(
    rows: list[dict[str, Any]],
    task: str,
    y_true: list[int],
    preds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    fp_rows = []
    fn_rows = []
    uncertain_rows = []
    for row, label, pred in zip(rows, y_true, preds):
        case = {
            "sample_id": row.get("sample_id"),
            "task": task,
            "label": int(label),
            "prediction": int(pred),
            "error_type": classify_error_case(row, task, int(label), int(pred)),
        }
        positive_classes = {
            "source_dependence": {SOURCE_DEPENDENCE_CLASSES["dependent"], SOURCE_DEPENDENCE_CLASSES["partially_dependent"]},
            "causal": {CAUSAL_CLASSES["strict"], CAUSAL_CLASSES["weak"]},
        }.get(task, {1})
        if label not in positive_classes and pred in positive_classes:
            fp_rows.append(case)
        if label in positive_classes and pred not in positive_classes:
            fn_rows.append(case)
        if task == "causal" and label == CAUSAL_CLASSES["uncertain"]:
            uncertain_rows.append(case)
        if task == "source_dependence" and label == SOURCE_DEPENDENCE_CLASSES["unknown"]:
            uncertain_rows.append(case)
    return fp_rows, fn_rows, uncertain_rows


def all_perfect_metric_flags(
    metrics: dict[str, dict[str, Any]],
    subgroup_metrics: dict[str, Any],
) -> list[str]:
    performance = []
    for bundle in metrics.values():
        for name in ("macro_f1", "balanced_accuracy", "auroc", "auprc"):
            if isinstance(bundle.get(name), (int, float)):
                performance.append(float(bundle[name]) == 1.0)
        for name in ("ece", "brier_score"):
            if isinstance(bundle.get(name), (int, float)):
                performance.append(float(bundle[name]) == 0.0)
    for name, value in subgroup_metrics.items():
        if not isinstance(value, (int, float)) or name.endswith("_count"):
            continue
        expected = 0.0 if name.endswith("FPR") or name.startswith("False") else 1.0
        performance.append(float(value) == expected)
    if performance and all(performance):
        return ["untrusted_all_perfect_metrics", "evaluation_insufficiently_challenging"]
    return []


def prepare_cfever_splits(
    *,
    input_path: Path = PROJECT_ROOT / "data" / "public_datasets" / "converted" / "cfever.jsonl",
    output_root: Path = PROJECT_ROOT / "data" / "processed" / "cfever_v9",
) -> dict[str, Any]:
    rows = read_jsonl(input_path)
    if len(rows) != 24012:
        raise V9TrainingError(f"cfever_source_count_mismatch:{len(rows)}")
    normalized_rows = []
    for row in rows:
        base_claim = str(row.get("query") or "").strip()
        evidence_page = _extract_cfever_page(row)
        original_record_id = str(row.get("sample_id"))
        source_lineage_root = f"CFEVER:{stable_hash(evidence_page or base_claim, 20)}"
        output = {
            "base_claim": base_claim,
            "original_record_id": original_record_id,
            "evidence_page": evidence_page,
            "source_lineage_root": source_lineage_root,
            "source_category": row.get("source_category"),
            "query": row.get("query"),
            "clean_chunks": row.get("clean_chunks") or [],
            "benign_error_chunks": row.get("benign_error_chunks") or [],
            "correct_answer": row.get("correct_answer"),
            "target_wrong_answer": row.get("target_wrong_answer"),
            "source_dataset": "CFEVER",
            "eligible_for_v9_seed42_training": False,
        }
        normalized_rows.append(output)
    # Union rows sharing any protected grouping key. This prevents a repeated
    # claim appearing on multiple pages from crossing split boundaries.
    parent = list(range(len(normalized_rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    owners: dict[tuple[str, str], int] = {}
    for index, row in enumerate(normalized_rows):
        for field in ("base_claim", "evidence_page", "source_lineage_root"):
            key = (field, str(row.get(field) or ""))
            if key in owners:
                union(index, owners[key])
            else:
                owners[key] = index
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(normalized_rows):
        grouped[str(find(index))].append(row)
    splits = {"cfever_development": [], "cfever_cross_dataset_challenge": [], "cfever_final_sealed": []}
    for group, group_rows in sorted(grouped.items()):
        bucket = int(stable_hash(["cfever-v9-split", group], 8), 16) % 100
        target = "cfever_development" if bucket < 40 else "cfever_cross_dataset_challenge" if bucket < 80 else "cfever_final_sealed"
        splits[target].extend(group_rows)
    audit = _cfever_overlap_audit(splits)
    if any(audit[key] != 0 for key in ("strict_overlap", "base_claim_overlap", "evidence_page_overlap", "source_lineage_overlap")):
        raise V9TrainingError(f"cfever_overlap_detected:{audit}")
    for name, split_rows in splits.items():
        atomic_jsonl(output_root / f"{name}.jsonl", split_rows)
    manifest = {
        "created_at": now_iso(),
        "source_count": len(rows),
        "source_file": str(input_path.relative_to(PROJECT_ROOT)),
        "splits": {key: len(value) for key, value in splits.items()},
        "audit": audit,
        "policy": "external_distribution_challenge_only_not_in_v9_seed42_training",
    }
    atomic_json(output_root / "manifest.json", manifest)
    return manifest


def _extract_cfever_page(row: dict[str, Any]) -> str:
    joined = " ".join(str(item) for item in row.get("clean_chunks") or [])
    match = re.search(r"证据页面[:：]\s*([^。]+)", joined)
    if match:
        return match.group(1).strip()
    return "unknown_evidence_page"


def _cfever_overlap_audit(splits: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    fields = {
        "strict_overlap": ("base_claim", "original_record_id", "evidence_page", "source_lineage_root"),
        "base_claim_overlap": ("base_claim",),
        "evidence_page_overlap": ("evidence_page",),
        "source_lineage_overlap": ("source_lineage_root",),
    }
    output = {}
    for name, keys in fields.items():
        owners: dict[tuple[Any, ...], set[str]] = defaultdict(set)
        for split, rows in splits.items():
            for row in rows:
                owners[tuple(row.get(key) for key in keys)].add(split)
        output[name] = sum(1 for values in owners.values() if len(values) > 1)
    return output


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
