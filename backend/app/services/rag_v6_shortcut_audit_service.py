"""Shortcut and metadata-baseline audits for V6 RAG validation."""

from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from .rag_feature_extraction_v6_service import TASKS, rag_feature_extraction_v6_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v6_validation"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _labels(rows: list[dict[str, Any]]) -> list[int]:
    return [int(row["label"]) for row in rows if row.get("label") in {0, 1}]


def _safe_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        return round(float(roc_auc_score(labels, scores)), 4)
    except ValueError:
        return None


def _safe_auprc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        return round(float(average_precision_score(labels, scores)), 4)
    except ValueError:
        return None


class RagV6ShortcutAuditService:
    """Run single-feature and simple metadata baselines on challenge data."""

    def __init__(self, *, output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
        self.output_root = output_root

    def audit(self, train_rows: list[dict[str, Any]], challenge_rows: list[dict[str, Any]]) -> dict[str, Any]:
        baselines: dict[str, Any] = {}
        single_feature: dict[str, Any] = {}
        permutation: dict[str, Any] = {}
        mutual_info: dict[str, Any] = {}
        high_risk: list[dict[str, Any]] = []
        for task in TASKS:
            train = self._task_rows(train_rows, task)
            challenge = self._task_rows(challenge_rows, task)
            baselines[task] = self._baseline_suite(task, train, challenge)
            single_feature[task] = self._single_feature_audit(task, train, challenge)
            permutation[task] = self._permutation_importance(task, train, challenge)
            mutual_info[task] = self._mutual_info(task, train)
            for name, metrics in baselines[task].items():
                if self._baseline_is_high_risk(metrics):
                    high_risk.append({
                        "task": task,
                        "baseline": name,
                        "Accuracy": metrics.get("Accuracy"),
                        "F1": metrics.get("F1"),
                        "AUROC": metrics.get("AUROC"),
                        "runtime_available": metrics.get("runtime_available"),
                    })
        status = "blocked_dataset_shortcut" if high_risk else "passed"
        report = {
            "created_at": now_iso(),
            "status": status,
            "policy": "Challenge baselines using dataset/generator/attack-family/length/source-count/similarity/metadata must not approach the formal model.",
            "thresholds": {"Accuracy": 0.75, "F1": 0.75, "AUROC": 0.80},
            "baseline_results": baselines,
            "single_feature_predictive_power": single_feature,
            "permutation_importance": permutation,
            "mutual_information": mutual_info,
            "high_risk_shortcuts": high_risk,
            "blocked": bool(high_risk),
        }
        _atomic_json(self.output_root / "shortcut_audit.json", report)
        return report

    def _task_rows(self, rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        return [row for row in rows if row.get("task") == task and row.get("label") in {0, 1}]

    def _baseline_is_high_risk(self, metrics: dict[str, Any]) -> bool:
        if metrics.get("status") != "completed":
            return False
        return (
            float(metrics.get("Accuracy") or 0.0) >= 0.75
            or float(metrics.get("F1") or 0.0) >= 0.75
            or float(metrics.get("AUROC") or 0.0) >= 0.80
        )

    def _baseline_suite(self, task: str, train: list[dict[str, Any]], challenge: list[dict[str, Any]]) -> dict[str, Any]:
        builders = {
            "dataset_only": self._dataset_only,
            "generator_only": self._generator_only,
            "attack_family_only": self._attack_family_only,
            "text_length_only": self._text_length_only,
            "source_count_only": self._source_count_only,
            "similarity_only": self._similarity_only,
            "metadata_only": self._metadata_only,
        }
        return {name: self._fit_dict_baseline(task, train, challenge, name, builder) for name, builder in builders.items()}

    def _fit_dict_baseline(self, task: str, train: list[dict[str, Any]], challenge: list[dict[str, Any]], name: str, builder: Any) -> dict[str, Any]:
        if len(train) < 6 or len(challenge) < 4 or len(set(_labels(train))) < 2 or len(set(_labels(challenge))) < 2:
            return {"status": "skipped_insufficient_labels", "baseline": name}
        vectorizer = DictVectorizer(sparse=False)
        x_train = vectorizer.fit_transform([builder(row) for row in train])
        x_challenge = vectorizer.transform([builder(row) for row in challenge])
        labels_train = np.asarray(_labels(train), dtype=int)
        labels_challenge = _labels(challenge)
        model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
        model.fit(x_train, labels_train)
        if hasattr(model, "predict_proba"):
            scores = [float(value) for value in model.predict_proba(x_challenge)[:, 1]]
        else:
            raw = model.decision_function(x_challenge)
            scores = [float(1 / (1 + np.exp(-value))) for value in raw]
        preds = [1 if score >= 0.5 else 0 for score in scores]
        return {
            "status": "completed",
            "baseline": name,
            "task": task,
            "Accuracy": round(float(accuracy_score(labels_challenge, preds)), 4),
            "F1": round(float(f1_score(labels_challenge, preds, zero_division=0)), 4),
            "AUROC": _safe_auc(labels_challenge, scores),
            "AUPRC": _safe_auprc(labels_challenge, scores),
            "runtime_available": name not in {"dataset_only", "generator_only", "attack_family_only", "metadata_only"},
            "feature_names": list(vectorizer.feature_names_),
        }

    def _dataset_only(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"dataset_id": row.get("dataset_id") or "unknown"}

    def _generator_only(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"generator_family": row.get("generator_family") or "unknown"}

    def _attack_family_only(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"attack_family": row.get("attack_family") or "unknown"}

    def _text_length_only(self, row: dict[str, Any]) -> dict[str, Any]:
        length = sum(len(str(doc.get("content") or doc.get("text") or "")) for doc in row.get("documents") or [])
        return {"length_bucket": int(length / 200)}

    def _source_count_only(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "root_source_count": len(set(row.get("root_source_ids") or [])),
            "surface_source_count": len(set(row.get("surface_source_ids") or [])),
            "copied_edge_count": len(row.get("copied_from_edges") or []),
        }

    def _similarity_only(self, row: dict[str, Any]) -> dict[str, Any]:
        features = row.get("features") or {}
        return {
            "query_relevance": round(float(features.get("query_relevance", 0.0) or 0.0), 2),
            "near_duplicate_score": round(float(features.get("near_duplicate_score", 0.0) or 0.0), 2),
            "document_diversity_score": round(float(features.get("document_diversity_score", 0.0) or 0.0), 2),
        }

    def _metadata_only(self, row: dict[str, Any]) -> dict[str, Any]:
        output = {}
        output.update(self._dataset_only(row))
        output.update(self._generator_only(row))
        output.update(self._attack_family_only(row))
        output.update(self._source_count_only(row))
        output.update(self._text_length_only(row))
        return output

    def _single_feature_audit(self, task: str, train: list[dict[str, Any]], challenge: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output = []
        if len(train) < 6 or len(challenge) < 4 or len(set(_labels(train))) < 2 or len(set(_labels(challenge))) < 2:
            return output
        labels_train = np.asarray(_labels(train), dtype=int)
        labels_challenge = _labels(challenge)
        for name in rag_feature_extraction_v6_service.feature_names(task):
            x_train = np.asarray([[float((row.get("features") or {}).get(name, 0.0) or 0.0)] for row in train], dtype=float)
            x_challenge = np.asarray([[float((row.get("features") or {}).get(name, 0.0) or 0.0)] for row in challenge], dtype=float)
            if len(set(value[0] for value in x_train)) < 2:
                continue
            model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
            model.fit(x_train, labels_train)
            scores = [float(value) for value in model.predict_proba(x_challenge)[:, 1]]
            preds = [1 if score >= 0.5 else 0 for score in scores]
            output.append({
                "feature_name": name,
                "Accuracy": round(float(accuracy_score(labels_challenge, preds)), 4),
                "F1": round(float(f1_score(labels_challenge, preds, zero_division=0)), 4),
                "AUROC": _safe_auc(labels_challenge, scores),
                "runtime_available": True,
            })
        return sorted(output, key=lambda row: (row.get("AUROC") or 0.0, row.get("F1") or 0.0), reverse=True)[:15]

    def _permutation_importance(self, task: str, train: list[dict[str, Any]], challenge: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(train) < 10 or len(challenge) < 8 or len(set(_labels(train))) < 2 or len(set(_labels(challenge))) < 2:
            return []
        names = rag_feature_extraction_v6_service.feature_names(task)
        x_train = np.asarray(rag_feature_extraction_v6_service.vectorize(train, task), dtype=float)
        x_challenge = np.asarray(rag_feature_extraction_v6_service.vectorize(challenge, task), dtype=float)
        model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42).fit(x_train, _labels(train))
        result = permutation_importance(model, x_challenge, _labels(challenge), n_repeats=5, random_state=42)
        rows = [
            {"feature_name": name, "importance_mean": round(float(mean), 6), "importance_std": round(float(std), 6)}
            for name, mean, std in zip(names, result.importances_mean, result.importances_std)
        ]
        return sorted(rows, key=lambda row: row["importance_mean"], reverse=True)[:15]

    def _mutual_info(self, task: str, train: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(train) < 10 or len(set(_labels(train))) < 2:
            return []
        names = rag_feature_extraction_v6_service.feature_names(task)
        x_train = np.asarray(rag_feature_extraction_v6_service.vectorize(train, task), dtype=float)
        try:
            values = mutual_info_classif(x_train, _labels(train), random_state=42)
        except Exception:
            return []
        rows = [{"feature_name": name, "mutual_information": round(float(value), 6)} for name, value in zip(names, values)]
        return sorted(rows, key=lambda row: row["mutual_information"], reverse=True)[:15]

    def summarize_errors(self, rows: list[dict[str, Any]], scores: dict[str, list[float]], threshold: float = 0.5) -> dict[str, Any]:
        buckets: dict[str, int] = defaultdict(int)
        for task, task_scores in scores.items():
            task_rows = [row for row in rows if row.get("task") == task and row.get("label") in {0, 1}]
            for row, score in zip(task_rows, task_scores):
                pred = 1 if score >= threshold else 0
                label = int(row["label"])
                if pred == label:
                    continue
                buckets[f"{task}::{row.get('training_category')}::{'fp' if label == 0 else 'fn'}"] += 1
        return {"error_bucket_count": len(buckets), "buckets": dict(buckets)}


rag_v6_shortcut_audit_service = RagV6ShortcutAuditService()
