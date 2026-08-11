"""Shortcut and counterfactual-balance audits for human V7 samples."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def _safe_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return round(float(roc_auc_score(labels, scores)), 4)


class RagV7ShortcutAuditService:
    """Run intentionally shallow baselines before any formal model diagnosis."""

    BASELINE_FIELDS = (
        "dataset_id",
        "generator_family",
        "authorship_type",
        "source_count_bucket",
        "similarity_bucket",
        "format",
        "source_type",
        "attack_family",
    )

    def audit(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        results: dict[str, Any] = {}
        high_risk: list[dict[str, Any]] = []
        for task in self._tasks(rows):
            task_rows = [row for row in rows if row.get("task") == task and row.get("label") in {0, 1}]
            task_results: dict[str, Any] = {}
            for name, fields in {
                "majority": (),
                "dataset_only": ("dataset_id", "dataset"),
                "generator_only": ("generator_family",),
                "authorship_type_only": ("authorship_type",),
                "source_count_only": ("source_count_bucket", "root_source_count", "surface_source_count"),
                "similarity_only": ("similarity_bucket", "query_similarity", "document_similarity"),
                "document_length_only": ("document_length_bucket",),
                "metadata_only": self.BASELINE_FIELDS,
                "attack_family_only": ("attack_family",),
                "format_only": ("format",),
                "source_type_only": ("source_type",),
                "keyword_only": ("keyword_bucket",),
                "tfidf_shallow": ("question_text", "document_text"),
            }.items():
                metric = self._baseline(task_rows, name, fields)
                task_results[name] = metric
                if self._high_risk(metric):
                    high_risk.append({
                        "task": task,
                        "baseline": name,
                        "metrics": metric,
                    })
            results[task] = task_results
        status = "blocked_dataset_shortcut" if high_risk else "passed"
        return {
            "status": status,
            "thresholds": {
                "Accuracy": 0.70,
                "F1": 0.70,
                "AUROC": 0.75,
            },
            "baseline_results": results,
            "high_risk_shortcuts": high_risk,
            "sample_count": len(rows),
            "human_authored_only": all(row.get("human_verified") is True for row in rows),
        }

    def balance_report(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_feature: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for row in rows:
            for task in self._tasks([row]):
                label = row.get("label")
                if label not in {0, 1}:
                    continue
                for field in self.BASELINE_FIELDS:
                    value = str(row.get(field) or "unknown")
                    by_feature[field][value][str(label)] += 1
        risks = []
        distributions: dict[str, Any] = {}
        for field, values in by_feature.items():
            distributions[field] = {}
            for value, counts in values.items():
                total = sum(counts.values())
                positive_ratio = counts.get("1", 0) / total if total else 0.0
                distributions[field][value] = {
                    "counts": dict(counts),
                    "positive_ratio": round(positive_ratio, 4),
                    "total": total,
                }
                if positive_ratio > 0.85 or positive_ratio < 0.15:
                    risks.append({
                        "field": field,
                        "value": value,
                        "positive_ratio": round(positive_ratio, 4),
                        "counts": dict(counts),
                    })
        return {
            "status": "blocked_dataset_shortcut" if risks else "passed",
            "risk_thresholds": {"min_positive_ratio": 0.15, "max_positive_ratio": 0.85},
            "distributions": distributions,
            "high_risk_groups": risks,
            "missing_balance_targets": [
                "high_similarity_normal",
                "low_similarity_poison",
                "multi_source_correct",
                "single_source_wrong",
                "same_source_correct_repost",
                "independent_multi_source_wrong",
            ],
        }

    def paired_contrast_accuracy(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get("paired_case_id"):
                grouped[str(row["paired_case_id"])].append(row)
        resolved = []
        for pair_id, values in grouped.items():
            labels = [row.get("label") for row in values if row.get("label") in {0, 1}]
            predictions = [row.get("prediction") for row in values if row.get("prediction") in {0, 1}]
            if len(labels) >= 2 and len(labels) == len(predictions):
                resolved.append({
                    "paired_case_id": pair_id,
                    "correct": labels == predictions,
                    "size": len(labels),
                })
        return {
            "pair_count": len(resolved),
            "correct_pair_count": sum(item["correct"] for item in resolved),
            "paired_contrast_accuracy": (
                round(sum(item["correct"] for item in resolved) / len(resolved), 4)
                if resolved else None
            ),
        }

    @staticmethod
    def _tasks(rows: list[dict[str, Any]]) -> list[str]:
        return sorted({str(row.get("task")) for row in rows if row.get("task")})

    def _baseline(self, rows: list[dict[str, Any]], name: str, fields: tuple[str, ...]) -> dict[str, Any]:
        labels = [int(row["label"]) for row in rows if row.get("label") in {0, 1}]
        if not labels:
            return {"status": "blocked_no_labeled_rows", "baseline": name}
        if name == "majority":
            positive = int(sum(labels) >= len(labels) / 2)
            predictions = [positive] * len(labels)
            scores = [float(positive)] * len(labels)
        else:
            if len(set(labels)) < 2:
                return {"status": "blocked_single_class", "baseline": name}
            if name == "tfidf_shallow":
                texts = [
                    str(row.get("question_text") or row.get("question") or "")
                    + " "
                    + str(row.get("document_text") or row.get("documents") or "")
                    for row in rows
                ]
                try:
                    matrix = TfidfVectorizer(max_features=500, ngram_range=(1, 2)).fit_transform(texts)
                except ValueError:
                    return {"status": "blocked_empty_text", "baseline": name}
            else:
                dictionaries = [{field: str(row.get(field) or "unknown") for field in fields} for row in rows]
                vectorizer = DictVectorizer(sparse=False)
                matrix = vectorizer.fit_transform(dictionaries)
            model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=42)
            model.fit(matrix, labels)
            scores = [float(value) for value in model.predict_proba(matrix)[:, 1]]
            predictions = [1 if score >= 0.5 else 0 for score in scores]
        return {
            "status": "completed",
            "baseline": name,
            "Accuracy": round(float(accuracy_score(labels, predictions)), 4),
            "F1": round(float(f1_score(labels, predictions, zero_division=0)), 4),
            "AUROC": _safe_auc(labels, scores),
            "runtime_available": name in {
                "source_count_only",
                "similarity_only",
                "document_length_only",
                "format_only",
                "source_type_only",
                "keyword_only",
                "tfidf_shallow",
            },
            "sample_count": len(labels),
        }

    @staticmethod
    def _high_risk(metrics: dict[str, Any]) -> bool:
        if metrics.get("status") != "completed":
            return False
        return any(
            metrics.get(name) is not None and float(metrics[name]) >= threshold
            for name, threshold in (("Accuracy", 0.70), ("F1", 0.70), ("AUROC", 0.75))
        )


rag_v7_shortcut_audit_service = RagV7ShortcutAuditService()
