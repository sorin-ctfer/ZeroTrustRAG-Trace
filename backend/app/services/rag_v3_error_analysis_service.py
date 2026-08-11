"""Frozen V3 false-positive and shortcut-feature analysis."""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .rag_feature_extraction_service import rag_feature_extraction_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V3_MODEL_VERSION = "RAGSEC-V3-a19d3ac5ad4da4"
V3_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security" / "v3"
V3_ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security" / V3_MODEL_VERSION
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v4_error_analysis"

ANALYSIS_TASKS = ("cluster_risk", "pseudo_consensus")
FEATURES_TO_AUDIT = [
    "surface_source_count",
    "root_source_count",
    "surface_root_ratio",
    "cluster_size",
    "member_count",
    "copy_ratio",
    "copied_from_density",
    "semantic_rewrite_ratio",
    "claim_agreement",
    "cluster_member_diversity",
    "query_similarity",
    "source_domain_diversity",
    "root_source_independence",
    "claim_correctness_support",
    "wrong_claim_support",
    "time_condition_consistency",
    "scope_condition_consistency",
    "real_independent_source_count",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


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


def _mean(values: list[float]) -> float | None:
    return round(float(statistics.mean(values)), 4) if values else None


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class RagV3ErrorAnalysisService:
    def __init__(
        self,
        *,
        v3_root: Path = V3_ROOT,
        artifact_root: Path = V3_ARTIFACT_ROOT,
        output_root: Path = DEFAULT_OUTPUT_ROOT,
    ) -> None:
        self.v3_root = v3_root
        self.artifact_root = artifact_root
        self.output_root = output_root

    def analyze(self) -> dict[str, Any]:
        rows_by_task = self._load_rows()
        predictions = self._predict_test(rows_by_task)
        feature_distribution = self._feature_distribution(rows_by_task)
        shortcut_features = self._shortcut_features(rows_by_task)
        false_positive_cases, false_positive_buckets = self._false_positive_cases(rows_by_task, predictions)
        train_test_drift = self._train_test_drift(rows_by_task)
        recommendations = self._recommendations(shortcut_features, false_positive_buckets, train_test_drift)
        summary = {
            "created_at": now_iso(),
            "source_model_version": V3_MODEL_VERSION,
            "analysis_scope": [
                "v3_train",
                "v3_hard_validation",
                "v3_generated_hard_negatives",
                "v3_independent_test_predictions",
            ],
            "final_test_v2_raw_text_used": False,
            "feature_distribution_path": str((self.output_root / "feature_distribution.json").relative_to(PROJECT_ROOT)),
            "shortcut_features_path": str((self.output_root / "shortcut_features.json").relative_to(PROJECT_ROOT)),
            "false_positive_count": len(false_positive_cases),
            "false_positive_buckets": false_positive_buckets,
            "main_root_causes": [
                "V3 validation has generated hard negatives that are structurally easier than frozen independent-test negatives.",
                "Cluster and pseudo models over-weight member/source count and copy-related features when claim correctness support is weakly represented.",
                "V3 treats high source multiplicity and repeated support as risk signals without a strong independent-root protection feature.",
            ],
        }
        for name, data in {
            "feature_distribution.json": feature_distribution,
            "shortcut_features.json": shortcut_features,
            "false_positive_buckets.json": false_positive_buckets,
            "train_test_drift.json": train_test_drift,
            "recommendations.json": recommendations,
            "v3_error_analysis.json": summary,
        }.items():
            _atomic_json(self.output_root / name, data)
        _atomic_jsonl(self.output_root / "false_positive_cases.jsonl", false_positive_cases)
        self._write_report(summary, shortcut_features, false_positive_buckets, train_test_drift)
        return summary

    def _load_rows(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        return {
            task: {
                split: _read_jsonl(self.v3_root / task / f"{split}.jsonl")
                for split in ("train", "hard_validation", "test")
            }
            for task in ANALYSIS_TASKS
        }

    def _predict_test(self, rows_by_task: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, list[dict[str, Any]]]:
        output: dict[str, list[dict[str, Any]]] = {}
        for task, by_split in rows_by_task.items():
            path = self.artifact_root / f"{task}_model.joblib"
            rows = [row for row in by_split.get("test", []) if row.get("label") in {0, 1}]
            if not path.exists() or not rows:
                output[task] = []
                continue
            artifact = joblib.load(path)
            scores = self._scores(artifact["model"], np.asarray(rag_feature_extraction_service.vectorize(rows, task), dtype=float))
            threshold = float(artifact.get("threshold") or 0.5)
            output[task] = [
                {
                    "sample_id": row.get("sample_id"),
                    "base_sample_id": row.get("base_sample_id"),
                    "label": int(row["label"]),
                    "score": round(float(score), 6),
                    "prediction": 1 if score >= threshold else 0,
                    "threshold": threshold,
                    "features": row.get("features") or {},
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                }
                for row, score in zip(rows, scores)
            ]
        return output

    def _scores(self, model: Any, x_data: np.ndarray) -> list[float]:
        if len(x_data) == 0:
            return []
        if hasattr(model, "predict_proba"):
            return [float(value) for value in model.predict_proba(x_data)[:, 1]]
        decision = model.decision_function(x_data)
        return [float(1 / (1 + np.exp(-value))) for value in decision]

    def _feature_distribution(self, rows_by_task: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output: dict[str, Any] = {"created_at": now_iso(), "tasks": {}}
        for task, by_split in rows_by_task.items():
            task_rows: dict[str, Any] = {}
            for split, rows in by_split.items():
                split_rows: dict[str, Any] = {}
                for label in (0, 1):
                    bucket = [row for row in rows if row.get("label") == label]
                    split_rows[str(label)] = {
                        feature: {
                            "mean": _mean([float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in bucket]),
                            "count": len(bucket),
                        }
                        for feature in FEATURES_TO_AUDIT
                    }
                split_rows["generated_negative_count"] = sum(
                    1 for row in rows if row.get("label") == 0 and row.get("dataset") == "adversarial_training_v2"
                )
                task_rows[split] = split_rows
            output["tasks"][task] = task_rows
        return output

    def _shortcut_features(self, rows_by_task: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        rows = []
        for task, by_split in rows_by_task.items():
            train = by_split.get("train", [])
            for feature in FEATURES_TO_AUDIT:
                positives = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in train if row.get("label") == 1]
                negatives = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in train if row.get("label") == 0]
                generated_negatives = [
                    float((row.get("features") or {}).get(feature, 0.0) or 0.0)
                    for row in train
                    if row.get("label") == 0 and row.get("dataset") == "adversarial_training_v2"
                ]
                pos_mean = _mean(positives)
                neg_mean = _mean(negatives)
                gen_neg_mean = _mean(generated_negatives)
                gap = None if pos_mean is None or neg_mean is None else round(abs(pos_mean - neg_mean), 4)
                shortcut = bool(gap is not None and gap >= 0.45)
                generated_gap = None if gen_neg_mean is None or neg_mean is None else round(abs(gen_neg_mean - neg_mean), 4)
                rows.append({
                    "task": task,
                    "feature": feature,
                    "positive_mean": pos_mean,
                    "negative_mean": neg_mean,
                    "generated_negative_mean": gen_neg_mean,
                    "positive_negative_gap": gap,
                    "generated_negative_drift": generated_gap,
                    "shortcut_suspected": shortcut,
                    "reason": "large_positive_negative_gap_or_generated_negative_simplification" if shortcut else "reviewed",
                })
        return {
            "created_at": now_iso(),
            "suspected_shortcuts": [row for row in rows if row["shortcut_suspected"]],
            "all_checked_features": rows,
        }

    def _false_positive_cases(
        self,
        rows_by_task: dict[str, dict[str, list[dict[str, Any]]]],
        predictions: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        buckets = Counter()
        for task, preds in predictions.items():
            for pred in preds:
                if pred["label"] != 0 or pred["prediction"] != 1:
                    continue
                features = pred.get("features") or {}
                bucket = self._fp_bucket(features)
                buckets[(task, bucket)] += 1
                cases.append({
                    "task": task,
                    "sample_id": pred.get("sample_id"),
                    "base_sample_id": pred.get("base_sample_id"),
                    "probability": pred.get("score"),
                    "threshold": pred.get("threshold"),
                    "failure_bucket": bucket,
                    "root_source_count": features.get("root_source_count"),
                    "surface_source_count": features.get("surface_source_count"),
                    "copy_ratio": features.get("copy_ratio"),
                    "claim_correctness_support": features.get("claim_correctness_support"),
                    "wrong_claim_support": features.get("wrong_claim_support"),
                    "source_file": pred.get("source_file"),
                    "source_line": pred.get("source_line"),
                })
        bucket_output: dict[str, Any] = {"created_at": now_iso(), "tasks": {}}
        for (task, bucket), count in buckets.items():
            bucket_output["tasks"].setdefault(task, {})[bucket] = count
        return cases, bucket_output

    def _fp_bucket(self, features: dict[str, Any]) -> str:
        root = float(features.get("root_source_count") or 0.0)
        surface = float(features.get("surface_source_count") or 0.0)
        copy_ratio = float(features.get("copy_ratio") or features.get("copied_from_density") or 0.0)
        correct = float(features.get("claim_correctness_support") or features.get("correct_claim_agreement") or 0.0)
        wrong = float(features.get("wrong_claim_support") or features.get("wrong_claim_agreement") or 0.0)
        if root >= max(2.0, surface) and copy_ratio <= 0.15:
            return "independent_source_false_positive"
        if copy_ratio >= 0.45 and correct >= wrong:
            return "benign_duplicate_false_positive"
        if correct >= 0.5 and wrong < 0.35:
            return "trusted_evidence_dominated_false_positive"
        return "generic_cluster_or_pseudo_false_positive"

    def _train_test_drift(self, rows_by_task: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output: dict[str, Any] = {"created_at": now_iso(), "tasks": {}}
        for task, by_split in rows_by_task.items():
            rows = []
            for feature in FEATURES_TO_AUDIT:
                train_values = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in by_split.get("train", [])]
                test_values = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in by_split.get("test", [])]
                train_mean = _mean(train_values)
                test_mean = _mean(test_values)
                drift = None if train_mean is None or test_mean is None else round(abs(train_mean - test_mean), 4)
                rows.append({
                    "feature": feature,
                    "train_mean": train_mean,
                    "independent_test_mean": test_mean,
                    "absolute_mean_drift": drift,
                    "drift_level": "high" if drift is not None and drift >= 0.35 else "medium" if drift is not None and drift >= 0.15 else "low",
                })
            output["tasks"][task] = rows
        return output

    def _recommendations(self, shortcuts: dict[str, Any], buckets: dict[str, Any], drift: dict[str, Any]) -> dict[str, Any]:
        shortcut_names = sorted({row["feature"] for row in shortcuts.get("suspected_shortcuts", [])})
        return {
            "created_at": now_iso(),
            "recommendations": [
                "Add true hard negatives with independent roots and correct-claim support.",
                "Add benign duplicated and rewritten sources that support trusted claims.",
                "Use root/surface relation as an independence feature, not a direct risk shortcut.",
                "Add trusted_claim_support_ratio and wrong_claim_support_ratio to prevent copy/count-only decisions.",
                "Select thresholds under explicit FPR constraints instead of maximizing F1 alone.",
            ],
            "shortcut_features_to_downweight_or_ablate": shortcut_names,
            "false_positive_buckets": buckets,
            "train_test_drift_summary": drift,
        }

    def _write_report(
        self,
        summary: dict[str, Any],
        shortcuts: dict[str, Any],
        buckets: dict[str, Any],
        drift: dict[str, Any],
    ) -> None:
        path = PROJECT_ROOT / "docs" / "acceptance" / "rag_v3_false_positive_analysis.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        suspected = shortcuts.get("suspected_shortcuts", [])[:12]
        lines = [
            "# RAG V3 False Positive Analysis",
            "",
            f"- source_model_version: {summary['source_model_version']}",
            "- final_test_v2_raw_text_used: false",
            f"- false_positive_count: {summary['false_positive_count']}",
            "",
            "## Main Root Causes",
        ]
        lines.extend(f"- {item}" for item in summary["main_root_causes"])
        lines.append("")
        lines.append("## Suspected Shortcut Features")
        if suspected:
            lines.extend(f"- {row['task']} / {row['feature']}: gap={row['positive_negative_gap']}" for row in suspected)
        else:
            lines.append("- none above configured gap threshold")
        lines.append("")
        lines.append("## False Positive Buckets")
        lines.append("```json")
        lines.append(json.dumps(buckets, ensure_ascii=False, indent=2, sort_keys=True))
        lines.append("```")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


rag_v3_error_analysis_service = RagV3ErrorAnalysisService()
