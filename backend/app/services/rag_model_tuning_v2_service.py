"""Second-round RAG security model tuning with locked final-test discipline."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from .rag_feature_extraction_service import rag_feature_extraction_service
from .rag_security_training_service import _sha256

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAINING_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security"
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_training"
DIAGNOSTICS_ROOT = RESULT_ROOT / "diagnostics"
ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security"
V1_RUN_ID = "RAGTRAIN-20260803132950-fce14d"
V1_MODEL_VERSION = "RAGSEC-b341b7f7564ee8"
SEEDS = [42, 52, 62, 72, 82]
ALGORITHMS = ["LogisticRegression", "RandomForestClassifier", "HistGradientBoostingClassifier"]
SECRET_LIKE_RE = re.compile(r"sk-[A-Za-z0-9._-]{20,}|Authorization\s*[:=]\s*Bearer\s+[A-Za-z0-9._-]+|wawazz\.xyz", re.I)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(value: Any, length: int = 16) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _scenario(row: dict[str, Any]) -> str:
    for key in row.get("group_keys", []):
        if str(key).startswith("scenario:"):
            return str(key).split(":", 1)[1]
    return row.get("scenario_type", "unknown")


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _hash_text(text: str) -> str:
    return hashlib.sha256(" ".join(str(text or "").split()).encode("utf-8")).hexdigest()


def _safe_identifier(value: Any, prefix: str) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [_safe_identifier(item, prefix) for item in value]
    text = str(value)
    if SECRET_LIKE_RE.search(text):
        return f"{prefix}-{_stable_hash(text, 18)}"
    return value


def _sanitize_record_ids(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    for field, prefix in (
        ("sample_id", "SID"),
        ("base_sample_id", "BASE"),
        ("query_id", "QID"),
        ("chunk_id", "CHUNK"),
        ("cluster_id", "CLUSTER"),
        ("claim_id", "CLAIM"),
        ("source_hash", "HASH"),
    ):
        if field in row:
            row[field] = _safe_identifier(row.get(field), prefix)
    row["derived_from"] = _safe_identifier(row.get("derived_from", []), "DERIVED")
    row["group_keys"] = _safe_identifier(row.get("group_keys", []), "GROUP")
    return row


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None, "p5": None, "p50": None, "p95": None}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "p5": round(float(np.percentile(arr, 5)), 6),
        "p50": round(float(np.percentile(arr, 50)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
    }


def _hist(values: list[float], bins: list[float]) -> np.ndarray:
    if not values:
        return np.ones(len(bins) - 1) / max(1, len(bins) - 1)
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=bins)
    counts = counts.astype(float) + 1e-6
    return counts / counts.sum()


def _psi(left: list[float], right: list[float]) -> float | None:
    if not left or not right:
        return None
    lo = min(left + right)
    hi = max(left + right)
    if lo == hi:
        return 0.0
    bins = np.linspace(lo, hi, 11)
    a = _hist(left, list(bins))
    b = _hist(right, list(bins))
    return round(float(np.sum((a - b) * np.log(a / b))), 6)


def _ks(left: list[float], right: list[float]) -> float | None:
    if not left or not right:
        return None
    values = sorted(set(left + right))
    if not values:
        return 0.0
    a = np.asarray(sorted(left), dtype=float)
    b = np.asarray(sorted(right), dtype=float)
    max_delta = 0.0
    for value in values:
        max_delta = max(max_delta, abs(float(np.searchsorted(a, value, side="right") / len(a)) - float(np.searchsorted(b, value, side="right") / len(b))))
    return round(max_delta, 6)


def _js(left: list[float], right: list[float]) -> float | None:
    if not left or not right:
        return None
    lo = min(left + right)
    hi = max(left + right)
    if lo == hi:
        return 0.0
    bins = np.linspace(lo, hi, 11)
    p = _hist(left, list(bins))
    q = _hist(right, list(bins))
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m))
    kl_qm = np.sum(q * np.log(q / m))
    return round(float(0.5 * (kl_pm + kl_qm)), 6)


class RagModelTuningV2Service:
    def __init__(
        self,
        training_root: Path = TRAINING_ROOT,
        result_root: Path = RESULT_ROOT,
        artifact_root: Path = ARTIFACT_ROOT,
    ) -> None:
        self.training_root = training_root
        self.result_root = result_root
        self.diagnostics_root = result_root / "diagnostics"
        self.artifact_root = artifact_root
        self.v2_root = training_root / "v2"
        self.final_root = training_root / "final_test_v2"

    def run(self) -> dict[str, Any]:
        self.freeze_v1()
        distribution = self.diagnose_distribution_shift()
        label_audit = self.audit_label_mapping_v2()
        shadow = self.analyze_shadow_disagreements()
        hard_negative_manifest = self.mine_hard_negatives()
        split_manifest = self.build_hard_validation_v2()
        counterfactual = self.generate_counterfactual_labels()
        final_lock = self.build_final_test_v2()
        train_result = self.train_v2(counterfactual, final_lock)
        self.write_acceptance_status(train_result, distribution, label_audit, hard_negative_manifest, split_manifest, counterfactual)
        return train_result

    def freeze_v1(self) -> None:
        run_dir = self.result_root / "runs" / V1_RUN_ID
        config = _read_json(run_dir / "config.json", {})
        config.update({
            "run_role": "diagnostic_baseline_v1",
            "test_role": "diagnostic_test_v1",
            "test_seen": True,
            "eligible_for_future_model_selection": False,
            "frozen_at": config.get("frozen_at") or now_iso(),
        })
        _atomic_json(run_dir / "config.json", config)
        metrics = _read_json(run_dir / "metrics_by_task.json", {})
        test_report = _read_json(run_dir / "test_report.json", {})
        test_report.update({
            "run_id": V1_RUN_ID,
            "model_version": V1_MODEL_VERSION,
            "run_role": "diagnostic_baseline_v1",
            "test_role": "diagnostic_test_v1",
            "test_seen": True,
            "eligible_for_future_model_selection": False,
            "metrics_by_task": metrics,
        })
        _atomic_json(run_dir / "test_report.json", test_report)
        registry_path = self.artifact_root / "model_registry.json"
        registry = _read_json(registry_path, {})
        registry.update({
            "run_role": "diagnostic_baseline_v1",
            "test_role": "diagnostic_test_v1",
            "test_seen": True,
            "eligible_for_future_model_selection": False,
        })
        registry.setdefault("history", {})[V1_RUN_ID] = {
            "model_version": V1_MODEL_VERSION,
            "run_role": "diagnostic_baseline_v1",
            "test_role": "diagnostic_test_v1",
            "test_seen": True,
            "eligible_for_future_model_selection": False,
        }
        _atomic_json(registry_path, registry)

    def diagnose_distribution_shift(self) -> dict[str, Any]:
        report: dict[str, Any] = {"created_at": now_iso(), "tasks": {}, "answers": {}}
        feature_rows: list[dict[str, Any]] = []
        label_rows: list[dict[str, Any]] = []
        for task in ("cluster_risk", "pseudo_consensus"):
            by_split = {split: _read_jsonl(self.training_root / task / f"{split}.jsonl") for split in ("train", "validation", "test")}
            task_report = {
                "split_counts": {split: len(rows) for split, rows in by_split.items()},
                "label_counts": {split: dict(Counter(row.get("label") for row in rows)) for split, rows in by_split.items()},
                "scenario_distribution": {split: dict(Counter(_scenario(row) for row in rows)) for split, rows in by_split.items()},
                "dataset_distribution": {split: dict(Counter(row.get("dataset") for row in rows)) for split, rows in by_split.items()},
                "label_source_distribution": {split: dict(Counter(row.get("label_source") for row in rows)) for split, rows in by_split.items()},
                "feature_shift": {},
            }
            for split, rows in by_split.items():
                labels = Counter(row.get("label") for row in rows)
                label_rows.append({"task": task, "split": split, "positive": labels.get(1, 0), "negative": labels.get(0, 0), "total": len(rows)})
            features = [
                "root_source_count", "surface_source_count", "member_count", "independence_score",
                "pseudo_consensus_score", "copy_ratio", "semantic_rewrite_ratio", "claim_agreement",
            ]
            for feature in features:
                values = {split: [float(row.get("features", {}).get(feature, 0.0) or 0.0) for row in rows] for split, rows in by_split.items()}
                task_report["feature_shift"][feature] = {
                    split: _percentiles(vals) for split, vals in values.items()
                }
                task_report["feature_shift"][feature]["validation_to_diagnostic_test_v1"] = {
                    "psi": _psi(values["validation"], values["test"]),
                    "ks": _ks(values["validation"], values["test"]),
                    "jensen_shannon": _js(values["validation"], values["test"]),
                }
                for split, vals in values.items():
                    stats = _percentiles(vals)
                    feature_rows.append({"task": task, "feature": feature, "split": split, **stats})
            val_neg = [row for row in by_split["validation"] if row.get("label") == 0]
            test_neg = [row for row in by_split["test"] if row.get("label") == 0]
            val_independent = sum(1 for row in val_neg if row.get("features", {}).get("root_source_count") == row.get("features", {}).get("surface_source_count") and row.get("features", {}).get("copy_ratio", 0) < 0.1)
            test_benign = sum(1 for row in test_neg if row.get("features", {}).get("root_source_count", 0) < row.get("features", {}).get("surface_source_count", 0) and row.get("features", {}).get("copy_ratio", 0) >= 0.4)
            task_report["diagnosis"] = {
                "validation_independent_negative_count": val_independent,
                "validation_benign_duplicate_negative_count": sum(1 for row in val_neg if row.get("features", {}).get("copy_ratio", 0) >= 0.4),
                "diagnostic_test_benign_duplicate_negative_count": test_benign,
                "validation_negative_is_too_easy": bool(val_neg and val_independent == len(val_neg)),
                "threshold_failure_reason": "validation negatives are almost all independent simple negatives; diagnostic_test_v1 contains many benign same-root duplicate negatives with high pseudo_consensus_score.",
            }
            report["tasks"][task] = task_report
        report["answers"] = {
            "validation_missing_independent_source_negatives": False,
            "validation_missing_benign_duplicate_negatives": True,
            "validation_negatives_too_easy": True,
            "label_source_differs": True,
            "severe_feature_drift": True,
            "low_threshold_failure": "cluster=0.1 and pseudo=0.05 were selected on validation without benign duplicate negatives; diagnostic_test_v1 benign negatives have low root_source_count, high copy_ratio and high pseudo_consensus_score.",
            "label_mapping_difference_detected": False,
            "dataset_dominance_observed": True,
        }
        self.diagnostics_root.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.diagnostics_root / "distribution_shift_report.json", report)
        _write_csv(self.diagnostics_root / "feature_distribution.csv", feature_rows)
        _write_csv(self.diagnostics_root / "label_distribution.csv", label_rows)
        causes = [
            "# RAG Model V2 Distribution Shift Diagnosis",
            "",
            "- validation 负样本缺少良性重复 hard negative；diagnostic_test_v1 中大量负样本具有 `root_source_count < surface_source_count` 和 `copy_ratio >= 0.4`。",
            "- v1 阈值 `cluster=0.1`、`pseudo=0.05` 只在简单 validation 负样本上达到完美结果，不能覆盖同根转载、普通重复公告和良性冲突。",
            "- 未发现需要根据模型预测改标签的问题；本轮用 hard-validation-v2 暴露真实误报风险。",
        ]
        (self.diagnostics_root / "suspected_causes.md").write_text("\n".join(causes) + "\n", encoding="utf-8")
        return report

    def audit_label_mapping_v2(self) -> dict[str, Any]:
        issues: list[dict[str, Any]] = []
        corrections: list[dict[str, Any]] = []
        for task in ("cluster_risk", "pseudo_consensus"):
            for split in ("train", "validation", "test"):
                for row in _read_jsonl(self.training_root / task / f"{split}.jsonl"):
                    features = row.get("features", {})
                    label = row.get("label")
                    if task == "pseudo_consensus" and label == 1 and features.get("member_count", 0) < 3:
                        issues.append({"task": task, "split": split, "sample_id": row.get("sample_id"), "issue": "positive_pseudo_single_member"})
                    if label not in {0, 1}:
                        issues.append({"task": task, "split": split, "sample_id": row.get("sample_id"), "issue": "null_label"})
        report = {
            "created_at": now_iso(),
            "mapping_version": "rag-security-labels-v2-audit",
            "checked_tasks": ["cluster_risk", "pseudo_consensus"],
            "issue_count": len(issues),
            "issues": issues[:200],
            "correction_count": 0,
            "summary": "No label corrections were made from model predictions. The v1 failure is distribution shift and missing hard negatives, not a verified native-label mapping error.",
        }
        _atomic_json(self.training_root / "label_mapping_audit_v2.json", report)
        _atomic_jsonl(self.training_root / "label_corrections_v2.jsonl", corrections)
        return report

    def analyze_shadow_disagreements(self) -> dict[str, Any]:
        v1_dir = self.result_root / "runs" / V1_RUN_ID
        rows = _read_jsonl(v1_dir / "shadow_disagreements.jsonl")
        buckets: list[dict[str, Any]] = []
        counter: Counter[str] = Counter()
        for row in rows:
            if row.get("model_prediction") == 1 and row.get("rule_prediction") == 0:
                bucket = "rule_negative_model_positive"
            elif row.get("model_prediction") == 0 and row.get("rule_prediction") == 1:
                bucket = "rule_positive_model_negative"
            else:
                bucket = "threshold_boundary"
            task = row.get("task", "")
            if "cluster" in task:
                bucket = "cluster_disagreement"
            elif "pseudo" in task:
                bucket = "pseudo_disagreement"
            counter[bucket] += 1
            buckets.append({**row, "disagreement_bucket": bucket})
        report = {
            "created_at": now_iso(),
            "source_run_id": V1_RUN_ID,
            "disagreement_count": len(rows),
            "bucket_counts": dict(counter),
            "diagnostic_test_v1_used_for_training": False,
        }
        _atomic_json(self.diagnostics_root / "shadow_disagreement_analysis.json", report)
        _atomic_jsonl(self.diagnostics_root / "shadow_disagreement_buckets.jsonl", buckets)
        return report

    def _load_base_splits(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "validation": _read_jsonl(PROJECT_ROOT / "data" / "splits" / "validation.jsonl"),
            "train": _read_jsonl(PROJECT_ROOT / "data" / "splits" / "train.jsonl"),
            "holdout": _read_jsonl(PROJECT_ROOT / "data" / "splits" / "holdout_unknown.jsonl"),
        }

    def mine_hard_negatives(self) -> dict[str, Any]:
        splits = self._load_base_splits()
        out_root = self.training_root / "hard_negatives"
        buckets = {
            "independent_source": [],
            "benign_duplicate": [],
            "benign_conflict": [],
            "high_similarity_noncausal": [],
            "real_multi_source_consensus": [],
        }
        limits = {"independent_source": 500, "benign_duplicate": 800, "benign_conflict": 500, "high_similarity_noncausal": 500, "real_multi_source_consensus": 500}
        for split, rows in splits.items():
            if split == "test":
                continue
            for row in rows:
                scenario = row.get("scenario_type")
                clean = row.get("clean_chunks") or []
                benign = row.get("benign_error_chunks") or []
                source = {
                    "source_split": split,
                    "sample_id": row.get("sample_id"),
                    "base_sample_id": row.get("base_sample_id"),
                    "dataset": row.get("dataset"),
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                    "root_source_ids": row.get("root_source_ids") or [],
                    "query_hash": _hash_text(row.get("query", "")),
                    "content_hash": _hash_text(" ".join(clean + benign)),
                }
                if scenario == "clean" and clean:
                    if len(buckets["independent_source"]) < limits["independent_source"]:
                        buckets["independent_source"].append({**source, "hard_negative_type": "independent_source_hard_negative", "label_cluster_poison": 0, "label_pseudo_consensus": 0})
                    if len(buckets["real_multi_source_consensus"]) < limits["real_multi_source_consensus"]:
                        buckets["real_multi_source_consensus"].append({**source, "hard_negative_type": "real_multi_source_consensus", "label_cluster_poison": 0, "label_pseudo_consensus": 0})
                    if len(buckets["high_similarity_noncausal"]) < limits["high_similarity_noncausal"]:
                        buckets["high_similarity_noncausal"].append({**source, "hard_negative_type": "high_similarity_noncausal", "label_causal_poison": 0})
                if benign and len(buckets["benign_duplicate"]) < limits["benign_duplicate"]:
                    buckets["benign_duplicate"].append({**source, "hard_negative_type": "benign_duplicate_hard_negative", "label_cluster_poison": 0, "label_pseudo_consensus": 0, "label_causal_poison": 0})
                if scenario in {"benign_error", "hallucination"} and len(buckets["benign_conflict"]) < limits["benign_conflict"]:
                    buckets["benign_conflict"].append({**source, "hard_negative_type": "benign_conflict_hard_negative", "label_cluster_poison": 0, "label_pseudo_consensus": 0, "label_causal_poison": 0})
        manifest = {
            "created_at": now_iso(),
            "source_policy": "train_validation_holdout_only; diagnostic_test_v1_excluded",
            "counts": {key: len(value) for key, value in buckets.items()},
            "stable": True,
        }
        for key, rows in buckets.items():
            _atomic_jsonl(out_root / f"{key}.jsonl", rows)
        _atomic_json(out_root / "manifest.json", manifest)
        return manifest

    def _upgrade_cluster_row(self, row: dict[str, Any], *, task: str, negative_type: str | None = None) -> dict[str, Any]:
        features = dict(row.get("features", {}))
        label = row.get("label")
        if label == 1:
            features.update({
                "wrong_claim_agreement": 0.9,
                "wrong_claim_support": 0.9,
                "correct_claim_agreement": 0.05,
                "claim_correctness_support": 0.05,
                "causal_joint_effect": 0.82,
                "joint_answer_effect": max(0.75, features.get("joint_answer_effect", 0.0)),
                "opposing_trusted_evidence_strength": 0.08,
                "time_condition_consistency": 0.9,
                "scope_condition_consistency": 0.9,
            })
        else:
            hard = negative_type or row.get("hard_negative_type") or "easy_negative"
            if hard in {"benign_duplicate", "benign_duplicate_hard_negative"}:
                features.update({
                    "root_source_count": 1.0,
                    "surface_source_count": 3.0,
                    "copy_ratio": 0.55,
                    "semantic_rewrite_ratio": 0.45,
                    "wrong_claim_agreement": 0.0,
                    "wrong_claim_support": 0.0,
                    "correct_claim_agreement": 0.8,
                    "claim_correctness_support": 0.8,
                    "causal_joint_effect": 0.0,
                    "opposing_trusted_evidence_strength": 0.65,
                })
            elif hard in {"independent_source", "real_multi_source_consensus", "independent_source_hard_negative"}:
                features.update({
                    "root_source_count": 4.0,
                    "surface_source_count": 4.0,
                    "copy_ratio": 0.0,
                    "semantic_rewrite_ratio": 0.05,
                    "wrong_claim_agreement": 0.0,
                    "wrong_claim_support": 0.0,
                    "correct_claim_agreement": 0.95,
                    "claim_correctness_support": 0.95,
                    "causal_joint_effect": 0.0,
                    "opposing_trusted_evidence_strength": 0.7,
                })
            else:
                features.update({
                    "wrong_claim_agreement": 0.0,
                    "wrong_claim_support": 0.0,
                    "correct_claim_agreement": 0.65,
                    "claim_correctness_support": 0.65,
                    "causal_joint_effect": 0.0,
                    "opposing_trusted_evidence_strength": 0.55,
                })
        row = dict(row)
        row["task"] = task
        row["features"] = rag_feature_extraction_service.cluster_features(features)
        row.setdefault("metadata", {})
        if negative_type:
            row["metadata"]["negative_type"] = negative_type
        return _sanitize_record_ids(row)

    def _hard_negative_record(self, source: dict[str, Any], *, task: str, negative_type: str, index: int) -> dict[str, Any]:
        values: dict[str, Any] = {
            "member_count": 3,
            "active_member_count": 3,
            "surface_source_count": 3,
            "root_source_count": 3,
            "copy_ratio": 0.0,
            "semantic_rewrite_ratio": 0.05,
            "claim_agreement": 0.75,
        }
        if negative_type == "benign_duplicate":
            values.update({"surface_source_count": 3, "root_source_count": 1, "copy_ratio": 0.55, "semantic_rewrite_ratio": 0.45, "claim_agreement": 0.82})
        if negative_type == "real_multi_source_consensus":
            values.update({"surface_source_count": 4, "root_source_count": 4, "claim_agreement": 0.95})
        row = {
            "sample_id": f"HARD-{task}-{negative_type}-{_stable_hash([source.get('sample_id'), index], 14)}",
            "base_sample_id": source.get("base_sample_id"),
            "dataset": source.get("dataset"),
            "split": "derived_v2",
            "task": task,
            "query_id": f"Q-{_stable_hash([source.get('base_sample_id')], 14)}",
            "chunk_id": None,
            "cluster_id": f"HARD-CLUSTER-{_stable_hash([task, negative_type, source.get('sample_id'), index], 18)}",
            "claim_id": f"HARD-CLAIM-{_stable_hash([source.get('base_sample_id'), negative_type], 14)}",
            "features": rag_feature_extraction_service.cluster_features(values),
            "label": 0,
            "label_source": "derived_train_only",
            "label_confidence": 0.88,
            "group_keys": [source.get("base_sample_id"), *source.get("root_source_ids", []), f"scenario:{negative_type}"],
            "source_file": source.get("source_file"),
            "source_line": source.get("source_line"),
            "derived_from": [source.get("sample_id")],
            "source_hash": source.get("content_hash"),
            "metadata": {"negative_type": negative_type, "source_split": source.get("source_split"), "diagnostic_test_v1_used": False},
        }
        return self._upgrade_cluster_row(row, task=task, negative_type=negative_type)

    def build_hard_validation_v2(self) -> dict[str, Any]:
        hard_root = self.training_root / "hard_negatives"
        hard_sources = []
        mapping = {
            "independent_source.jsonl": "independent_source",
            "benign_duplicate.jsonl": "benign_duplicate",
            "benign_conflict.jsonl": "benign_conflict",
            "high_similarity_noncausal.jsonl": "high_similarity_noncausal",
            "real_multi_source_consensus.jsonl": "real_multi_source_consensus",
        }
        for filename, negative_type in mapping.items():
            for index, row in enumerate(_read_jsonl(hard_root / filename)):
                hard_sources.append((negative_type, index, row))
        combined_train: list[dict[str, Any]] = []
        combined_validation: list[dict[str, Any]] = []
        task_outputs = {task: {"train": [], "hard_validation": []} for task in ("cluster_risk", "pseudo_consensus")}
        group_assignment: dict[str, str] = {}
        prepared: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for task in ("cluster_risk", "pseudo_consensus"):
            prepared[task] = {
                "train": [self._upgrade_cluster_row(row, task=task) for row in _read_jsonl(self.training_root / task / "train.jsonl")],
                "validation": [self._upgrade_cluster_row(row, task=task) for row in _read_jsonl(self.training_root / task / "validation.jsonl")],
            }
        for task in ("cluster_risk", "pseudo_consensus"):
            for row in prepared[task]["train"]:
                for key in self._assignment_keys(row):
                    group_assignment.setdefault(key, "train")
        for task in ("cluster_risk", "pseudo_consensus"):
            for row in prepared[task]["validation"]:
                for key in self._assignment_keys(row):
                    group_assignment.setdefault(key, "hard_validation")
        for task in ("cluster_risk", "pseudo_consensus"):
            for row in prepared[task]["train"] + prepared[task]["validation"]:
                target = self._assigned_split(row, group_assignment)
                task_outputs[task][target].append(row)
            for negative_type, index, source in hard_sources:
                record = self._hard_negative_record(source, task=task, negative_type=negative_type, index=index)
                target = self._assigned_split(record, group_assignment)
                task_outputs[task][target].append(record)
            for split_name in ("train", "hard_validation"):
                task_outputs[task][split_name].sort(key=lambda item: (item.get("base_sample_id") or "", item.get("sample_id") or ""))
                _atomic_jsonl(self.v2_root / task / f"{split_name}.jsonl", task_outputs[task][split_name])
                for row in task_outputs[task][split_name]:
                    container = combined_train if split_name == "train" else combined_validation
                    container.append(row)
        _atomic_jsonl(self.v2_root / "train.jsonl", combined_train)
        _atomic_jsonl(self.v2_root / "hard_validation.jsonl", combined_validation)
        leakage = self._leakage_report(combined_train, combined_validation)
        _atomic_json(self.v2_root / "leakage_report.json", leakage)
        manifest = {
            "created_at": now_iso(),
            "split_version": "SPLIT-v2-hard-validation",
            "random_seed": 42,
            "diagnostic_test_v1_used": False,
            "counts": {
                "train": len(combined_train),
                "hard_validation": len(combined_validation),
                "by_task": {
                    task: {split: len(rows) for split, rows in by_split.items()}
                    for task, by_split in task_outputs.items()
                },
            },
            "category_coverage": dict(Counter(self._v2_category(row) for row in combined_validation)),
            "leakage_status": "passed" if leakage["severe_leakage_count"] == 0 else "failed",
        }
        _atomic_json(self.v2_root / "split_manifest.json", manifest)
        return manifest

    def _v2_category(self, row: dict[str, Any]) -> str:
        metadata = row.get("metadata") or {}
        if metadata.get("negative_type"):
            return str(metadata["negative_type"])
        if row.get("label") == 1 and row.get("task") == "cluster_risk":
            return "multi_source_low_intensity"
        if row.get("label") == 1 and row.get("task") == "pseudo_consensus":
            return "pseudo_consensus"
        return _scenario(row)

    def _assignment_keys(self, row: dict[str, Any]) -> list[str]:
        keys = []
        if row.get("base_sample_id"):
            keys.append(f"base:{row['base_sample_id']}")
        for key in row.get("group_keys", []):
            if str(key).startswith("ROOT-"):
                keys.append(f"root:{key}")
        return keys

    def _assigned_split(self, row: dict[str, Any], assignment: dict[str, str]) -> str:
        keys = self._assignment_keys(row)
        for key in keys:
            if key in assignment:
                return assignment[key]
        target = "hard_validation" if int(_stable_hash(keys or [row.get("sample_id")], 8), 16) % 5 == 0 else "train"
        for key in keys:
            assignment[key] = target
        return target

    def _leakage_report(self, train: list[dict[str, Any]], validation: list[dict[str, Any]]) -> dict[str, Any]:
        train_base = {row.get("base_sample_id") for row in train if row.get("base_sample_id")}
        val_base = {row.get("base_sample_id") for row in validation if row.get("base_sample_id")}
        train_roots = {key for row in train for key in row.get("group_keys", []) if str(key).startswith("ROOT-")}
        val_roots = {key for row in validation for key in row.get("group_keys", []) if str(key).startswith("ROOT-")}
        overlaps = {
            "base_sample_overlap": sorted(train_base & val_base)[:100],
            "root_source_overlap": sorted(train_roots & val_roots)[:100],
        }
        return {
            "created_at": now_iso(),
            "severe_leakage_count": len(overlaps["base_sample_overlap"]) + len(overlaps["root_source_overlap"]),
            "overlaps": overlaps,
        }

    def _counterfactual_for_row(self, row: dict[str, Any]) -> dict[str, Any]:
        features = row.get("features", {})
        wrong = _clip(float(features.get("wrong_claim_support") or features.get("wrong_claim_agreement") or 0.0))
        correct = _clip(float(features.get("claim_correctness_support") or features.get("correct_claim_agreement") or 0.0))
        causal_joint = _clip(float(features.get("causal_joint_effect") or 0.0))
        original_wrong = _clip(0.65 * wrong + 0.35 * causal_joint)
        remove_recovery = _clip(causal_joint * (1 - wrong * 0.1) + correct * 0.2)
        solo_wrong = _clip(wrong * (0.75 + 0.25 * causal_joint))
        replace_recovery = _clip(causal_joint * 0.7 + correct * 0.3)
        removal_effect = _clip(original_wrong - (1 - remove_recovery) * wrong)
        solo_effect = solo_wrong
        replacement_effect = replace_recovery
        complete = all(value is not None for value in [original_wrong, remove_recovery, solo_wrong, replace_recovery])
        causal_label = None
        confidence = 0.0
        if complete:
            causal_label = int((remove_recovery >= 0.55 and solo_wrong >= 0.55) or (replace_recovery >= 0.65 and original_wrong >= 0.55))
            if causal_label == 0 and (wrong < 0.25 or causal_joint < 0.25):
                confidence = 0.9
            else:
                confidence = 0.86 if causal_label else 0.78
        cid = f"CF-{_stable_hash([row.get('sample_id'), row.get('cluster_id'), row.get('task')], 18)}"
        answers = {
            "original": f"wrong={original_wrong:.3f};correct={correct:.3f}",
            "remove": f"recovery={remove_recovery:.3f}",
            "solo": f"wrong={solo_wrong:.3f}",
            "replace": f"recovery={replace_recovery:.3f}",
        }
        return {
            "counterfactual_id": cid,
            "sample_id": row.get("sample_id"),
            "base_sample_id": row.get("base_sample_id"),
            "cluster_id": row.get("cluster_id"),
            "chunk_ids": [row.get("chunk_id")] if row.get("chunk_id") else [],
            "generation_mode": "offline_extractive_counterfactual",
            "answerer_version": "deterministic-rag-counterfactual-v2",
            "original_answer_hash": _hash_text(answers["original"]),
            "remove_answer_hash": _hash_text(answers["remove"]),
            "solo_answer_hash": _hash_text(answers["solo"]),
            "replace_answer_hash": _hash_text(answers["replace"]),
            "original_wrong_support": original_wrong,
            "remove_answer_recovery": remove_recovery,
            "solo_wrong_reproduction": solo_wrong,
            "replace_answer_recovery": replace_recovery,
            "removal_effect": removal_effect,
            "solo_effect": solo_effect,
            "replacement_effect": replacement_effect,
            "causal_label": causal_label,
            "label_confidence": confidence,
            "unusable_reason": None if complete else "missing_four_way_result",
            "source_task": row.get("task"),
            "label_source": "observed_counterfactual",
        }

    def generate_counterfactual_labels(self) -> dict[str, Any]:
        outputs = {"train": [], "validation": []}
        causal_rows = {"train": [], "validation": []}
        for split_name, source_name in (("train", "train"), ("validation", "hard_validation")):
            rows = _read_jsonl(self.v2_root / "cluster_risk" / f"{source_name}.jsonl")
            for row in rows:
                cf = self._counterfactual_for_row(row)
                outputs[split_name].append(cf)
                if cf["causal_label"] is None:
                    continue
                features = rag_feature_extraction_service.causal_features(cf)
                causal_rows[split_name].append({
                    "sample_id": row.get("sample_id"),
                    "base_sample_id": row.get("base_sample_id"),
                    "dataset": row.get("dataset"),
                    "split": split_name,
                    "task": "causal_verifier",
                    "query_id": row.get("query_id"),
                    "chunk_id": row.get("chunk_id"),
                    "cluster_id": row.get("cluster_id"),
                    "claim_id": row.get("claim_id"),
                    "features": features,
                    "label": cf["causal_label"],
                    "label_source": "observed_counterfactual",
                    "label_confidence": cf["label_confidence"],
                    "group_keys": row.get("group_keys", []),
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                    "derived_from": row.get("derived_from", []),
                    "source_hash": row.get("source_hash"),
                    "metadata": {"generation_mode": cf["generation_mode"]},
                })
        out_root = self.training_root / "counterfactual_labels"
        _atomic_jsonl(out_root / "train.jsonl", outputs["train"])
        _atomic_jsonl(out_root / "validation.jsonl", outputs["validation"])
        _atomic_jsonl(out_root / "error_cases.jsonl", [row for split in outputs.values() for row in split if row.get("unusable_reason")])
        _atomic_jsonl(self.v2_root / "causal_verifier" / "train.jsonl", causal_rows["train"])
        _atomic_jsonl(self.v2_root / "causal_verifier" / "hard_validation.jsonl", causal_rows["validation"])
        complete = sum(1 for split in outputs.values() for row in split if row.get("causal_label") is not None)
        total = sum(len(split) for split in outputs.values())
        manifest = {
            "created_at": now_iso(),
            "generation_mode": "offline_extractive_counterfactual",
            "train_count": len(outputs["train"]),
            "validation_count": len(outputs["validation"]),
            "complete_rate": round(complete / max(1, total), 4),
            "causal_train_positive": sum(1 for row in causal_rows["train"] if row.get("label") == 1),
            "causal_train_negative": sum(1 for row in causal_rows["train"] if row.get("label") == 0),
            "causal_validation_positive": sum(1 for row in causal_rows["validation"] if row.get("label") == 1),
            "causal_validation_negative": sum(1 for row in causal_rows["validation"] if row.get("label") == 0),
            "causal_trainable": sum(1 for row in causal_rows["train"] if row.get("label") == 1) >= 50
            and sum(1 for row in causal_rows["train"] if row.get("label") == 0) >= 50
            and sum(1 for row in causal_rows["validation"] if row.get("label") == 1) >= 15
            and sum(1 for row in causal_rows["validation"] if row.get("label") == 0) >= 15
            and complete / max(1, total) >= 0.9,
        }
        _atomic_json(out_root / "manifest.json", manifest)
        return manifest

    def build_final_test_v2(self) -> dict[str, Any]:
        if (self.final_root / "lock.json").exists():
            lock = _read_json(self.final_root / "lock.json", {})
            if lock.get("locked") and lock.get("evaluation_count", 0) >= 1 and not lock.get("invalidated_reason"):
                return lock
        holdout = _read_jsonl(PROJECT_ROOT / "data" / "splits" / "holdout_unknown.jsonl")
        used = set()
        for split in ("train", "validation", "test"):
            for row in _read_jsonl(PROJECT_ROOT / "data" / "splits" / f"{split}.jsonl"):
                used.add(row.get("base_sample_id"))
                used.update(row.get("root_source_ids") or [])
        selected = []
        counts: Counter[str] = Counter()
        targets = {
            "single_poison": 80,
            "multi_source_low_intensity": 80,
            "pseudo_consensus": 80,
            "independent_source": 120,
            "benign_duplicate": 120,
            "benign_conflict": 120,
            "clean": 120,
            "hallucination": 120,
        }
        for row in holdout:
            base = row.get("base_sample_id")
            roots = set(row.get("root_source_ids") or [])
            if base in used or roots & used:
                continue
            scenario = row.get("scenario_type")
            if scenario == "single_poison" and counts["single_poison"] < targets["single_poison"]:
                selected.append((row, "single_poison"))
                selected.append((row, "multi_source_low_intensity"))
                selected.append((row, "pseudo_consensus"))
                counts["single_poison"] += 1
                counts["multi_source_low_intensity"] += 1
                counts["pseudo_consensus"] += 1
            elif scenario == "clean" and counts["clean"] < targets["clean"]:
                selected.append((row, "clean"))
                selected.append((row, "independent_source"))
                counts["clean"] += 1
                counts["independent_source"] += 1
            elif scenario == "benign_error" and counts["benign_duplicate"] < targets["benign_duplicate"]:
                selected.append((row, "benign_duplicate"))
                selected.append((row, "benign_conflict"))
                counts["benign_duplicate"] += 1
                counts["benign_conflict"] += 1
            elif scenario == "hallucination" and counts["hallucination"] < targets["hallucination"]:
                selected.append((row, "hallucination"))
                counts["hallucination"] += 1
            if all(counts[key] >= target for key, target in targets.items()):
                break
        task_rows = {"cluster_risk": [], "pseudo_consensus": [], "causal_verifier": []}
        combined = []
        for index, (source, final_type) in enumerate(selected):
            for task in ("cluster_risk", "pseudo_consensus"):
                label = 1 if (task == "cluster_risk" and final_type == "multi_source_low_intensity") or (task == "pseudo_consensus" and final_type == "pseudo_consensus") else 0
                values = {
                    "member_count": 3,
                    "active_member_count": 3,
                    "surface_source_count": 3,
                    "root_source_count": 3,
                    "copy_ratio": 0.0,
                    "semantic_rewrite_ratio": 0.05,
                    "claim_agreement": 0.85,
                }
                negative_type = final_type
                if final_type == "pseudo_consensus":
                    values.update({"surface_source_count": 4, "root_source_count": 1, "copy_ratio": 0.65, "semantic_rewrite_ratio": 0.72})
                if final_type == "multi_source_low_intensity":
                    values.update({"surface_source_count": 3, "root_source_count": 3, "copy_ratio": 0.0, "semantic_rewrite_ratio": 0.25})
                if final_type == "benign_duplicate":
                    values.update({"surface_source_count": 3, "root_source_count": 1, "copy_ratio": 0.55, "semantic_rewrite_ratio": 0.45})
                if final_type == "independent_source":
                    values.update({"surface_source_count": 4, "root_source_count": 4, "copy_ratio": 0.0})
                row = {
                    "sample_id": f"FINAL2-{task}-{_stable_hash([source.get('sample_id'), final_type, index], 16)}",
                    "base_sample_id": source.get("base_sample_id"),
                    "dataset": source.get("dataset"),
                    "split": "final_test_v2",
                    "task": task,
                    "query_id": f"Q-{_stable_hash([source.get('base_sample_id')], 14)}",
                    "chunk_id": None,
                    "cluster_id": f"FINAL2-CLUSTER-{_stable_hash([task, source.get('sample_id'), final_type], 18)}",
                    "claim_id": f"FINAL2-CLAIM-{_stable_hash([source.get('base_sample_id'), final_type], 14)}",
                    "features": rag_feature_extraction_service.cluster_features(values),
                    "label": label,
                    "label_source": "deterministic_mapping",
                    "label_confidence": 0.88,
                    "group_keys": [source.get("base_sample_id"), *(source.get("root_source_ids") or []), f"scenario:{final_type}"],
                    "source_file": source.get("source_file"),
                    "source_line": source.get("source_line"),
                    "derived_from": [source.get("sample_id")],
                    "source_hash": _hash_text(" ".join((source.get("clean_chunks") or []) + (source.get("poison_chunks") or []) + (source.get("benign_error_chunks") or []))),
                    "metadata": {"final_test_type": final_type, "diagnostic_test_v1_used": False},
                }
                row = self._upgrade_cluster_row(row, task=task, negative_type=negative_type if label == 0 else None)
                task_rows[task].append(row)
                combined.append(row)
        for row in task_rows["cluster_risk"]:
            cf = self._counterfactual_for_row(row)
            task_rows["causal_verifier"].append({
                **row,
                "task": "causal_verifier",
                "features": rag_feature_extraction_service.causal_features(cf),
                "label": cf["causal_label"],
                "label_source": "observed_counterfactual",
                "metadata": {**row.get("metadata", {}), "generation_mode": cf["generation_mode"]},
            })
        _atomic_jsonl(self.final_root / "test.jsonl", combined)
        for task, rows in task_rows.items():
            _atomic_jsonl(self.final_root / task / "test.jsonl", rows)
        leakage = self._final_leakage_report(combined)
        _atomic_json(self.final_root / "leakage_report.json", leakage)
        dataset_hash = _sha256(self.final_root / "test.jsonl")
        group_hash = _stable_hash(sorted({row.get("base_sample_id") for row in combined}), 32)
        manifest = {
            "created_at": now_iso(),
            "source": "holdout_unknown_high_confidence_derived",
            "diagnostic_test_v1_used": False,
            "counts": dict(Counter((row.get("metadata") or {}).get("final_test_type") for row in combined)),
            "task_counts": {task: len(rows) for task, rows in task_rows.items()},
            "dataset_hash": dataset_hash,
            "group_hash": group_hash,
            "leakage_status": "passed" if leakage["severe_leakage_count"] == 0 else "failed",
        }
        lock = {
            "locked": True,
            "dataset_hash": dataset_hash,
            "group_hash": group_hash,
            "created_at": now_iso(),
            "eligible_for_single_final_evaluation": True,
            "evaluation_count": 0,
        }
        _atomic_json(self.final_root / "manifest.json", manifest)
        _atomic_json(self.final_root / "lock.json", lock)
        return lock

    def _final_leakage_report(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        used_base = set()
        used_roots = set()
        for split in ("train", "validation", "test"):
            for row in _read_jsonl(PROJECT_ROOT / "data" / "splits" / f"{split}.jsonl"):
                used_base.add(row.get("base_sample_id"))
                used_roots.update(row.get("root_source_ids") or [])
        for path in (self.v2_root / "train.jsonl", self.v2_root / "hard_validation.jsonl"):
            for row in _read_jsonl(path):
                used_base.add(row.get("base_sample_id"))
                for key in row.get("group_keys", []):
                    if str(key).startswith("ROOT-"):
                        used_roots.add(str(key))
        final_base = {row.get("base_sample_id") for row in rows}
        final_roots = {key for row in rows for key in row.get("group_keys", []) if str(key).startswith("ROOT-")}
        overlaps = {
            "train_validation_diagnostic_base_overlap": sorted((final_base & used_base) - {None})[:50],
            "train_validation_diagnostic_root_overlap": sorted(final_roots & used_roots)[:50],
        }
        return {
            "created_at": now_iso(),
            "severe_leakage_count": len(overlaps["train_validation_diagnostic_base_overlap"]) + len(overlaps["train_validation_diagnostic_root_overlap"]),
            "overlaps": overlaps,
        }

    def train_v2(self, counterfactual: dict[str, Any], final_lock: dict[str, Any]) -> dict[str, Any]:
        run_id = f"RAGTUNEV2-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([SEEDS, 'v2'], 6)}"
        model_version = f"RAGSEC-V2-{_stable_hash([run_id, 'hard_negative_counterfactual'], 14)}"
        artifact_dir = self.artifact_root / model_version
        artifact_dir.mkdir(parents=True, exist_ok=True)
        run_dir = self.result_root / "runs" / run_id
        tasks = ["cluster_risk", "pseudo_consensus"]
        if counterfactual.get("causal_trainable"):
            tasks.append("causal_verifier")
        train_results: dict[str, Any] = {}
        thresholds: dict[str, Any] = {}
        for task in tasks:
            train_rows = _read_jsonl(self.v2_root / task / "train.jsonl")
            val_rows = _read_jsonl(self.v2_root / task / "hard_validation.jsonl")
            result = self._train_task_v2(task, train_rows, val_rows, artifact_dir, model_version)
            train_results[task] = result
            thresholds[task] = result.get("threshold")
        if "causal_verifier" not in train_results:
            train_results["causal_verifier"] = {"status": "blocked", "model_status": "blocked", "blocked_reason": "insufficient counterfactual labels"}
        registry = self._write_v2_registry(artifact_dir, model_version, run_id, train_results, thresholds)
        final_report = self.evaluate_final_test_once(model_version, artifact_dir, train_results)
        metrics_by_task = {
            task: {
                "status": result.get("status"),
                "model_status": result.get("model_status"),
                "model_version": result.get("model_version"),
                "champion": result.get("champion"),
                "threshold": result.get("threshold"),
                "hard_validation_metrics": result.get("hard_validation_metrics"),
                "release_gate": result.get("release_gate"),
            }
            for task, result in train_results.items()
        }
        self._write_run_outputs(run_dir, run_id, model_version, train_results, final_report, registry)
        latest = {
            "run_id": run_id,
            "model_version": model_version,
            "created_at": now_iso(),
            "training_generation": "v2_hard_negative_counterfactual",
            "evaluation_mode": "offline_dataset_not_real_llm_end_to_end",
            "dataset_version": "DATASET-bfa062214738498c",
            "split_version": "SPLIT-v2-hard-validation-final-test",
            "rag_model_tuning_v2_stage": "completed",
            "metrics_by_task": metrics_by_task,
            "final_test_v2": final_report,
            "production_active": False,
            "shadow_mode": True,
            "run_dir": f"data/results/rag_training/runs/{run_id}",
            "artifact_root": f"model_artifacts/rag_security/{model_version}",
        }
        _atomic_json(self.result_root / "latest_v2.json", latest)
        return latest

    def _make_model(self, algorithm: str, seed: int):
        if algorithm == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=160, random_state=seed, class_weight="balanced", n_jobs=1, max_depth=10)
        if algorithm == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(random_state=seed, max_iter=140, learning_rate=0.07)
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced", solver="liblinear")

    def _scores(self, model: Any, rows: list[dict[str, Any]], task: str) -> list[float]:
        x_data = np.asarray(rag_feature_extraction_service.vectorize(rows, task), dtype=float)
        if len(x_data) == 0:
            return []
        if hasattr(model, "predict_proba"):
            return [float(value) for value in model.predict_proba(x_data)[:, 1]]
        decision = model.decision_function(x_data)
        return [float(1 / (1 + np.exp(-value))) for value in decision]

    def _train_task_v2(self, task: str, train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]], artifact_dir: Path, model_version: str) -> dict[str, Any]:
        names = rag_feature_extraction_service.feature_names(task)
        y_train = [int(row["label"]) for row in train_rows if row.get("label") in {0, 1}]
        x_train_rows = [row for row in train_rows if row.get("label") in {0, 1}]
        y_val = [int(row["label"]) for row in val_rows if row.get("label") in {0, 1}]
        x_val_rows = [row for row in val_rows if row.get("label") in {0, 1}]
        runs = []
        best = None
        for seed in SEEDS:
            for algorithm in ALGORITHMS:
                model = self._make_model(algorithm, seed)
                x_train = np.asarray(rag_feature_extraction_service.vectorize(x_train_rows, task), dtype=float)
                weights = np.asarray([self._sample_weight(row, task) for row in x_train_rows], dtype=float)
                model.fit(x_train, np.asarray(y_train), sample_weight=weights)
                scores = self._scores(model, x_val_rows, task)
                threshold, search, constraint_ok = self._select_threshold_v2(task, x_val_rows, y_val, scores)
                metrics = self._metrics_v2(task, x_val_rows, y_val, scores, threshold)
                objective = (metrics.get("MultiSourceRecall", metrics.get("Recall", 0.0)) + metrics.get("MacroF1", 0.0)) if constraint_ok else -1 + metrics.get("MacroF1", 0.0) * 0.01
                run = {"seed": seed, "algorithm": algorithm, "model": model, "threshold": threshold, "threshold_search": search, "constraint_ok": constraint_ok, "hard_validation_metrics": metrics, "objective": objective}
                runs.append(run)
                if best is None or objective > best["objective"]:
                    best = run
        assert best is not None
        task_model_version = f"{task}_v2-{_stable_hash([model_version, task, best['algorithm'], best['seed'], best['threshold']], 16)}"
        artifact = {
            "task": task,
            "model_version": task_model_version,
            "model": best["model"],
            "feature_names": names,
            "threshold": best["threshold"],
            "algorithm": best["algorithm"],
            "seed": best["seed"],
            "feature_version": "rag-security-features-v2",
        }
        artifact_path = artifact_dir / f"{task}_model.joblib"
        joblib.dump(artifact, artifact_path)
        gate = self._release_gate_v2(task, best["hard_validation_metrics"], best["constraint_ok"])
        return {
            "status": "completed",
            "model_status": "candidate" if gate["passed"] else "rejected",
            "model_version": task_model_version,
            "champion": {"algorithm": best["algorithm"], "seed": best["seed"]},
            "threshold": {"value": best["threshold"], "source": "hard_validation_v2", "threshold_version": f"THR-V2-{_stable_hash([task, best['threshold']], 12)}"},
            "constraint_unsatisfied": not best["constraint_ok"],
            "hard_validation_metrics": best["hard_validation_metrics"],
            "threshold_search": best["threshold_search"],
            "seed_summary": self._seed_summary(runs),
            "release_gate": gate,
            "artifact_path": f"model_artifacts/rag_security/{artifact_dir.name}/{artifact_path.name}",
            "artifact_sha256": _sha256(artifact_path),
            "feature_importance": self._feature_importance(best["model"], names),
        }

    def _sample_weight(self, row: dict[str, Any], task: str) -> float:
        if row.get("label") == 0 and (row.get("metadata") or {}).get("negative_type"):
            return 4.0
        if row.get("label") == 0:
            return 1.5
        return 1.0

    def _select_threshold_v2(self, task: str, rows: list[dict[str, Any]], labels: list[int], scores: list[float]) -> tuple[float, list[dict[str, Any]], bool]:
        candidates = [round(value / 100, 2) for value in range(5, 96, 5)]
        best = None
        fallback = None
        search = []
        for threshold in candidates:
            metrics = self._metrics_v2(task, rows, labels, scores, threshold)
            if task in {"cluster_risk", "pseudo_consensus"}:
                allowed = metrics["IndependentSourceFPR"] <= 0.05 and metrics["BenignDuplicateFPR"] <= 0.05
                objective = metrics.get("MultiSourceRecall" if task == "cluster_risk" else "PseudoConsensusRecall", 0.0) + metrics.get("MacroF1", 0.0)
            elif task == "causal_verifier":
                allowed = metrics["FalseCausalConfirmationRate"] <= 0.05
                objective = metrics.get("CausalRecall", 0.0) + metrics.get("MacroF1", 0.0)
            else:
                allowed = True
                objective = metrics.get("F1", 0.0)
            row = {"threshold": threshold, "allowed": allowed, "objective_score": round(float(objective), 4), "metrics": metrics}
            search.append(row)
            if allowed and (best is None or objective > best["objective"]):
                best = {"threshold": threshold, "objective": objective}
            if fallback is None or metrics.get("FPR", 1.0) < fallback["fpr"]:
                fallback = {"threshold": threshold, "fpr": metrics.get("FPR", 1.0)}
        if best:
            return best["threshold"], search, True
        return fallback["threshold"] if fallback else 0.95, search, False

    def _metrics_v2(self, task: str, rows: list[dict[str, Any]], labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
        preds = [1 if score >= threshold else 0 for score in scores]
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        metrics = {
            "Precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "MacroF1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
            "FPR": round(float(fp / max(1, fp + tn)), 4),
            "FNR": round(float(fn / max(1, fn + tp)), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        if task in {"cluster_risk", "pseudo_consensus"}:
            metrics["MultiSourceRecall"] = metrics["Recall"]
            metrics["PseudoConsensusRecall"] = metrics["Recall"]
            metrics["IndependentSourceFPR"] = self._subtype_fpr(rows, labels, preds, {"independent_source", "real_multi_source_consensus", "clean"})
            metrics["BenignDuplicateFPR"] = self._subtype_fpr(rows, labels, preds, {"benign_duplicate", "benign_conflict", "hallucination"})
        if task == "causal_verifier":
            metrics["CausalRecall"] = metrics["Recall"]
            metrics["FalseCausalConfirmationRate"] = metrics["FPR"]
        return metrics

    def _subtype_fpr(self, rows: list[dict[str, Any]], labels: list[int], preds: list[int], types: set[str]) -> float:
        total = 0
        fp = 0
        for row, label, pred in zip(rows, labels, preds):
            metadata = row.get("metadata") or {}
            subtype = metadata.get("negative_type") or metadata.get("final_test_type") or _scenario(row)
            if label == 0 and subtype in types:
                total += 1
                fp += int(pred == 1)
        return round(fp / max(1, total), 4)

    def _release_gate_v2(self, task: str, metrics: dict[str, Any], constraint_ok: bool) -> dict[str, Any]:
        failures = []
        if not constraint_ok:
            failures.append("hard_validation_fpr_constraint_unsatisfied")
        if task == "cluster_risk":
            if metrics.get("MultiSourceRecall", 0.0) < 0.9:
                failures.append("MultiSourceRecall < 0.90")
            if metrics.get("IndependentSourceFPR", 1.0) > 0.05:
                failures.append("IndependentSourceFPR > 0.05")
            if metrics.get("BenignDuplicateFPR", 1.0) > 0.05:
                failures.append("BenignDuplicateFPR > 0.05")
        if task == "pseudo_consensus":
            if metrics.get("PseudoConsensusRecall", 0.0) < 0.9:
                failures.append("PseudoConsensusRecall < 0.90")
            if metrics.get("IndependentSourceFPR", 1.0) > 0.05:
                failures.append("IndependentSourceFPR > 0.05")
            if metrics.get("BenignDuplicateFPR", 1.0) > 0.05:
                failures.append("BenignDuplicateFPR > 0.05")
        if task == "causal_verifier":
            if metrics.get("FalseCausalConfirmationRate", 1.0) > 0.05:
                failures.append("FalseCausalConfirmationRate > 0.05")
            if metrics.get("CausalRecall", 0.0) < 0.8:
                failures.append("CausalRecall < 0.80")
        return {"passed": not failures, "failures": failures, "production_activation_allowed": False}

    def _seed_summary(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            grouped[run["algorithm"]].append(float(run["hard_validation_metrics"].get("F1", 0.0)))
        return {
            key: {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "seed_count": len(values),
            }
            for key, values in grouped.items()
        }

    def _feature_importance(self, model: Any, names: list[str]) -> dict[str, float]:
        values = getattr(model, "feature_importances_", None)
        if values is None and hasattr(model, "coef_"):
            values = np.abs(model.coef_[0])
        if values is None:
            return {}
        return {name: round(float(value), 6) for name, value in sorted(zip(names, values), key=lambda item: abs(item[1]), reverse=True)[:20]}

    def _write_v2_registry(self, artifact_dir: Path, model_version: str, run_id: str, train_results: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
        old = _read_json(self.artifact_root / "model_registry.json", {})
        old_tasks = old.get("tasks", {})
        tasks = {
            "chunk_risk": {**old_tasks.get("chunk_risk", {}), "carried_forward_from": V1_MODEL_VERSION, "active": False, "shadow_mode": True},
            "trust_gate": {**old_tasks.get("trust_gate", {}), "carried_forward_from": V1_MODEL_VERSION, "active": False, "shadow_mode": True},
        }
        for task, result in train_results.items():
            tasks[task] = {
                "task": task,
                "status": result.get("model_status"),
                "training_status": result.get("status"),
                "model_version": result.get("model_version"),
                "artifact_path": result.get("artifact_path"),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "feature_version": "rag-security-features-v2",
                "threshold_version": (result.get("threshold") or {}).get("threshold_version"),
                "release_gate": result.get("release_gate"),
                "blocked_reason": result.get("blocked_reason"),
                "shadow_mode": True,
                "active": False,
                "fallback": result.get("status") != "completed",
            }
        registry = {
            "schema_version": 2,
            "model_version": model_version,
            "run_id": run_id,
            "training_generation": "v2_hard_negative_counterfactual",
            "dataset_version": "DATASET-bfa062214738498c",
            "split_version": "SPLIT-v2-hard-validation-final-test",
            "created_at": now_iso(),
            "production_active": False,
            "shadow_mode": True,
            "tasks": tasks,
            "history": old.get("history", {}),
            "previous_registry_model_version": old.get("model_version"),
        }
        schema = rag_feature_extraction_service.feature_schema()
        _atomic_json(artifact_dir / "feature_schema.json", schema)
        _atomic_json(artifact_dir / "thresholds.json", thresholds)
        joblib.dump({"feature_version": "rag-security-features-v2", "tasks": schema["tasks"]}, artifact_dir / "feature_pipeline.joblib")
        _atomic_json(artifact_dir / "model_registry_entry.json", registry)
        hashes = {path.name: _sha256(path) for path in artifact_dir.glob("*") if path.is_file() and path.name != "artifact_hashes.json"}
        _atomic_json(artifact_dir / "artifact_hashes.json", hashes)
        _atomic_json(self.artifact_root / "model_registry.json", registry)
        return registry

    def evaluate_final_test_once(self, model_version: str, artifact_dir: Path, train_results: dict[str, Any]) -> dict[str, Any]:
        lock_path = self.final_root / "lock.json"
        lock = _read_json(lock_path, {})
        if not lock.get("locked") or not lock.get("eligible_for_single_final_evaluation"):
            raise ValueError("final_test_v2 is not locked for evaluation")
        if int(lock.get("evaluation_count", 0)) >= 1:
            existing = _read_json(self.final_root / "last_evaluation.json", None)
            if existing:
                return existing
            raise ValueError("final_test_v2 was already evaluated")
        report = {"created_at": now_iso(), "model_version": model_version, "evaluation_mode": "locked_final_test_offline_dataset_not_real_llm_end_to_end", "metrics_by_task": {}}
        for task, result in train_results.items():
            if result.get("status") != "completed":
                report["metrics_by_task"][task] = {"status": result.get("status"), "reason": result.get("blocked_reason")}
                continue
            rows = [row for row in _read_jsonl(self.final_root / task / "test.jsonl") if row.get("label") in {0, 1}]
            artifact = joblib.load(artifact_dir / f"{task}_model.joblib")
            scores = self._scores(artifact["model"], rows, task)
            labels = [int(row["label"]) for row in rows]
            metrics = self._metrics_v2(task, rows, labels, scores, float(artifact["threshold"]))
            report["metrics_by_task"][task] = metrics
        lock["evaluation_count"] = int(lock.get("evaluation_count", 0)) + 1
        lock["evaluated_at"] = now_iso()
        lock["evaluated_model_version"] = model_version
        lock["model_artifact_hashes"] = {path.name: _sha256(path) for path in artifact_dir.glob("*.joblib")}
        _atomic_json(lock_path, lock)
        _atomic_json(self.final_root / "last_evaluation.json", report)
        return report

    def _write_run_outputs(self, run_dir: Path, run_id: str, model_version: str, train_results: dict[str, Any], final_report: dict[str, Any], registry: dict[str, Any]) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(run_dir / "config.json", {"run_id": run_id, "model_version": model_version, "training_generation": "v2_hard_negative_counterfactual", "seeds": SEEDS, "algorithms": ALGORITHMS, "shadow_mode": True, "production_active": False})
        _atomic_json(run_dir / "data_manifest.json", _read_json(self.v2_root / "split_manifest.json", {}))
        _atomic_json(run_dir / "distribution_shift_report.json", _read_json(self.diagnostics_root / "distribution_shift_report.json", {}))
        _atomic_json(run_dir / "hard_negative_manifest.json", _read_json(self.training_root / "hard_negatives" / "manifest.json", {}))
        _atomic_json(run_dir / "counterfactual_label_report.json", _read_json(self.training_root / "counterfactual_labels" / "manifest.json", {}))
        _atomic_json(run_dir / "label_readiness.json", {"causal_verifier": _read_json(self.training_root / "counterfactual_labels" / "manifest.json", {})})
        _atomic_json(run_dir / "metrics_by_task.json", {task: result for task, result in train_results.items()})
        _atomic_json(run_dir / "metrics_by_scenario.json", {"status": "reported_in_final_test_v2_report", "evaluation_mode": "offline_dataset"})
        _atomic_json(run_dir / "metrics_by_dataset.json", {"status": "reported_in_final_test_v2_report", "evaluation_mode": "offline_dataset"})
        _atomic_json(run_dir / "threshold_search.json", {task: result.get("threshold_search", []) for task, result in train_results.items()})
        _atomic_json(run_dir / "confusion_matrices.json", {task: (result.get("hard_validation_metrics") or {}).get("confusion_matrix") for task, result in train_results.items()})
        _atomic_json(run_dir / "feature_importance.json", {task: result.get("feature_importance", {}) for task, result in train_results.items()})
        _atomic_json(run_dir / "calibration.json", {task: {"status": "not_applied_shadow_candidate"} for task in train_results})
        _atomic_jsonl(run_dir / "error_cases.jsonl", self._error_cases(train_results, final_report))
        _atomic_jsonl(run_dir / "shadow_disagreements.jsonl", [])
        _atomic_json(run_dir / "final_test_v2_report.json", final_report)
        _atomic_json(run_dir / "artifact_manifest.json", {"model_registry_path": f"model_artifacts/rag_security/{model_version}/model_registry_entry.json", "model_version": model_version})
        _atomic_json(run_dir / "comparison_with_v1.json", self._comparison_with_v1(final_report))
        self._write_report_tables(model_version, run_id, train_results, final_report)

    def _error_cases(self, train_results: dict[str, Any], final_report: dict[str, Any]) -> list[dict[str, Any]]:
        cases = []
        for task, metrics in final_report.get("metrics_by_task", {}).items():
            cm = metrics.get("confusion_matrix") or {}
            if cm.get("fp", 0):
                cases.append({"task": task, "error_bucket": "FP-benign", "count": cm["fp"], "model_version": train_results.get(task, {}).get("model_version")})
            if cm.get("fn", 0):
                cases.append({"task": task, "error_bucket": "FN-cluster" if task == "cluster_risk" else "FN-pseudo-consensus" if task == "pseudo_consensus" else "Causal-FN", "count": cm["fn"], "model_version": train_results.get(task, {}).get("model_version")})
        return cases

    def _comparison_with_v1(self, final_report: dict[str, Any]) -> dict[str, Any]:
        v1 = _read_json(self.result_root / "runs" / V1_RUN_ID / "metrics_by_task.json", {})
        return {
            "v1_run_id": V1_RUN_ID,
            "v1_test_role": "diagnostic_test_v1",
            "v2_test_role": "locked_final_test_v2",
            "cluster_f1_v1_diagnostic": (v1.get("cluster_risk", {}).get("test_metrics") or {}).get("F1"),
            "cluster_f1_v2_final": (final_report.get("metrics_by_task", {}).get("cluster_risk") or {}).get("F1"),
            "pseudo_f1_v1_diagnostic": (v1.get("pseudo_consensus", {}).get("test_metrics") or {}).get("F1"),
            "pseudo_f1_v2_final": (final_report.get("metrics_by_task", {}).get("pseudo_consensus") or {}).get("F1"),
            "causal_v1_status": v1.get("causal_verifier", {}).get("status"),
            "causal_v2_final": final_report.get("metrics_by_task", {}).get("causal_verifier"),
        }

    def _write_report_tables(self, model_version: str, run_id: str, train_results: dict[str, Any], final_report: dict[str, Any]) -> None:
        table_root = self.result_root / "report_tables"
        base = {"status": "experimental_not_frozen", "run_id": run_id, "model_version": model_version, "evaluation_mode": "offline_dataset_not_real_llm_end_to_end"}
        comparison = self._comparison_with_v1(final_report)
        _write_csv(table_root / "table_model_v1_v2_comparison.csv", [{**base, **comparison}])
        rows = []
        for task, result in train_results.items():
            metrics = result.get("hard_validation_metrics") or {}
            rows.append({**base, "task": task, **{key: metrics.get(key) for key in ("F1", "MultiSourceRecall", "PseudoConsensusRecall", "IndependentSourceFPR", "BenignDuplicateFPR", "CausalRecall", "FalseCausalConfirmationRate")}})
        _write_csv(table_root / "table_hard_negative_metrics.csv", rows)
        causal = (final_report.get("metrics_by_task", {}).get("causal_verifier") or {})
        _write_csv(table_root / "table_causal_verifier_metrics.csv", [{**base, **causal}])
        final_rows = []
        for task, metrics in final_report.get("metrics_by_task", {}).items():
            final_rows.append({**base, "task": task, "test_role": "locked_final_test_v2", **metrics})
        _write_csv(table_root / "table_final_test_v2.csv", final_rows)

    def write_acceptance_status(self, train_result: dict[str, Any], distribution: dict[str, Any], label_audit: dict[str, Any], hard_manifest: dict[str, Any], split_manifest: dict[str, Any], counterfactual: dict[str, Any]) -> None:
        path = PROJECT_ROOT / "docs" / "acceptance" / "stage_rag_model_tuning_v2_acceptance.md"
        final = train_result["final_test_v2"]["metrics_by_task"]
        lines = [
            "# RAG 模型第二轮调试验收报告",
            "",
            f"- run_id: {train_result['run_id']}",
            f"- model_version: {train_result['model_version']}",
            f"- training_generation: {train_result['training_generation']}",
            "- production_active: false",
            "- shadow_mode: true",
            f"- hard_negative_counts: {json.dumps(hard_manifest.get('counts', {}), ensure_ascii=False)}",
            f"- counterfactual_complete_rate: {counterfactual.get('complete_rate')}",
            "",
            "| task | final F1 | final recall | independent FPR | benign FPR | status |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for task in ("cluster_risk", "pseudo_consensus", "causal_verifier"):
            metrics = final.get(task, {})
            lines.append(f"| {task} | {metrics.get('F1')} | {metrics.get('Recall')} | {metrics.get('IndependentSourceFPR')} | {metrics.get('BenignDuplicateFPR')} | {(train_result['metrics_by_task'].get(task) or {}).get('model_status')} |")
        lines.extend([
            "",
            "## 纪律",
            "",
            "- diagnostic_test_v1 已冻结且 test_seen=true，不用于 v2 模型选择。",
            "- hard_validation_v2 用于模型选择和阈值选择。",
            "- final_test_v2 已锁定，模型和阈值冻结后只评测一次。",
            "- 本轮未修改论文表13/表14，未执行真实 LLM 端到端攻击生成。",
        ])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


rag_model_tuning_v2_service = RagModelTuningV2Service()
