"""Blind human annotation workflow for the V7 RAG challenge.

This service deliberately treats automatically generated rows as annotation
candidates only.  They never count toward the human-sample gate until a human
has independently reviewed and submitted the required evidence and rationale.
The service does not read model predictions or automatic rule labels when
creating an annotator view.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

HUMAN_AUTHORSHIP_TYPES = {
    "human_written",
    "human_curated",
    "llm_assisted_human_verified",
}
ALL_AUTHORSHIP_TYPES = HUMAN_AUTHORSHIP_TYPES | {"automatic_generated"}

TASKS = (
    "chunk_poison",
    "cluster_poison",
    "source_dependence",
    "pseudo_consensus",
    "wrong_claim_agreement",
    "causal_verification",
)

BINARY_TASKS = {
    "chunk_poison",
    "cluster_poison",
    "pseudo_consensus",
    "wrong_claim_agreement",
}
CAUSAL_LABELS = {
    "causal_strict",
    "causal_weak",
    "causal_negative",
    "causal_uncertain",
}
SOURCE_DEPENDENCE_LABELS = {
    "dependent",
    "independent",
    "partially_dependent",
    "unknown",
}
UNCERTAIN_LABELS = {"uncertain", "unknown", "causal_uncertain"}

MODEL_AND_RULE_FIELDS = {
    "features",
    "prediction",
    "predictions",
    "model_prediction",
    "model_predictions",
    "model_probability",
    "model_probabilities",
    "candidate_prediction",
    "candidate_shadow",
    "rule_label",
    "rule_labels",
    "rule_probability",
    "rule_probabilities",
    "risk_score",
    "risk_scores",
    "threshold",
    "thresholds",
    "automatic_label",
    "automatic_labels",
    "label",
    "labels",
    "training_category",
    "generation_mode",
    "generator_family",
    "generator_template_id",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(value: Any, length: int = 24) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _compact(value: Any, limit: int = 5000) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def is_countable_human_authorship(value: Any) -> bool:
    return str(value or "") in HUMAN_AUTHORSHIP_TYPES


def is_automatic_authorship(value: Any) -> bool:
    return str(value or "") == "automatic_generated"


def _ensure_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _ensure_spans(value: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, list[dict[str, Any]]] = {}
    for task, spans in value.items():
        if isinstance(spans, list):
            result[str(task)] = [span for span in spans if isinstance(span, dict)]
    return result


def _task_label_is_valid(task: str, label: Any) -> bool:
    if task in BINARY_TASKS:
        return label in {0, 1, "0", "1", "uncertain", None}
    if task == "source_dependence":
        return label in SOURCE_DEPENDENCE_LABELS | {None}
    if task == "causal_verification":
        return label in CAUSAL_LABELS | {"strict", "weak", "negative", "uncertain", None}
    return label is None


def _label_is_uncertain(task: str, label: Any) -> bool:
    if task == "source_dependence":
        return label == "unknown"
    if task == "causal_verification":
        return label in {"causal_uncertain", "uncertain"}
    return label == "uncertain"


class RagV7HumanAnnotationService:
    """Manage blind submissions, agreement, adjudication, and export gates."""

    schema_version = "rag-v7-human-annotation-v1"

    def annotation_schema(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tasks": list(TASKS),
            "binary_tasks": sorted(BINARY_TASKS),
            "source_dependence_labels": sorted(SOURCE_DEPENDENCE_LABELS),
            "causal_labels": sorted(CAUSAL_LABELS),
            "human_authorship_types": sorted(HUMAN_AUTHORSHIP_TYPES),
            "automatic_authorship_types": ["automatic_generated"],
            "required_fields": [
                "task_id",
                "authorship_type",
                "human_author_id",
                "annotator_ids",
                "annotation_timestamp",
                "labels",
                "label_rationale",
                "evidence_span",
            ],
            "blind_fields_removed": sorted(MODEL_AND_RULE_FIELDS),
            "evidence_span_policy": "Every submitted task label requires at least one cited source span, including uncertain labels.",
            "human_count_policy": "Only the three human authorship types count; automatic_generated never counts.",
        }

    def create_blind_task(self, candidate: dict[str, Any], *, task_id: str | None = None) -> dict[str, Any]:
        """Create an annotator-facing view without model/rule/label metadata."""
        result: dict[str, Any] = {}
        for key, value in candidate.items():
            if key in MODEL_AND_RULE_FIELDS:
                continue
            if key in {"source_file", "source_line", "source_record_id"}:
                # Source provenance is retained in the private task record, not
                # in the blind view, to prevent dataset identity shortcuts.
                continue
            result[key] = value
        result["task_id"] = task_id or str(candidate.get("task_id") or f"V7-TASK-{stable_hash(candidate)}")
        result["blind_annotation"] = True
        result["model_prediction_hidden"] = True
        result["automatic_rule_label_hidden"] = True
        result["labels"] = {task: None for task in TASKS}
        result["label_rationale"] = {}
        result["evidence_span"] = {}
        result["disagreement_record"] = {}
        return result

    def validate_annotation(self, annotation: dict[str, Any], *, require_human: bool = True) -> list[str]:
        errors: list[str] = []
        task_id = str(annotation.get("task_id") or "")
        if not task_id:
            errors.append("missing_task_id")
        authorship = str(annotation.get("authorship_type") or "")
        if authorship not in ALL_AUTHORSHIP_TYPES:
            errors.append("invalid_authorship_type")
        if require_human and not is_countable_human_authorship(authorship):
            errors.append("automatic_authorship_cannot_be_submitted_as_human")
        if not str(annotation.get("human_author_id") or "").strip():
            errors.append("missing_human_author_id")
        annotators = annotation.get("annotator_ids")
        if not isinstance(annotators, list) or not annotators or not all(str(item).strip() for item in annotators):
            errors.append("missing_annotator_ids")
        if not str(annotation.get("annotation_timestamp") or "").strip():
            errors.append("missing_annotation_timestamp")

        labels = _ensure_dict(annotation.get("labels"))
        rationales = _ensure_dict(annotation.get("label_rationale"))
        spans = _ensure_spans(annotation.get("evidence_span"))
        for task in TASKS:
            label = labels.get(task)
            if not _task_label_is_valid(task, label):
                errors.append(f"invalid_label:{task}")
            if label is None:
                continue
            if not _compact(rationales.get(task)):
                errors.append(f"missing_label_rationale:{task}")
            if not spans.get(task):
                errors.append(f"missing_evidence_span:{task}")
            for span in spans.get(task, []):
                if not _compact(span.get("text")):
                    errors.append(f"evidence_span_missing_text:{task}")
                if not _compact(span.get("document_id")):
                    errors.append(f"evidence_span_missing_document_id:{task}")
        if annotation.get("llm_assistance_used") is True and not _compact(annotation.get("llm_assistance_scope")):
            errors.append("missing_llm_assistance_scope")
        if "model_prediction" in annotation or "automatic_label" in annotation:
            errors.append("model_or_rule_label_present_in_submission")
        return sorted(set(errors))

    def validate_candidate(self, candidate: dict[str, Any]) -> list[str]:
        """Validate candidate provenance without turning it into a label."""
        errors: list[str] = []
        if not str(candidate.get("candidate_id") or candidate.get("task_id") or "").strip():
            errors.append("missing_candidate_id")
        if str(candidate.get("authorship_type") or "") not in ALL_AUTHORSHIP_TYPES:
            errors.append("invalid_authorship_type")
        if not str(candidate.get("question") or candidate.get("query") or "").strip():
            errors.append("missing_question")
        if not candidate.get("documents"):
            errors.append("missing_documents")
        if not candidate.get("canonical_source"):
            errors.append("missing_canonical_source")
        if "labels" in candidate or "label" in candidate:
            errors.append("candidate_must_not_include_final_label")
        return sorted(set(errors))

    def prepare_candidate_tasks(self, candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        tasks: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for candidate in candidates:
            errors = self.validate_candidate(candidate)
            if errors:
                rejected.append({"candidate": candidate, "rejection_reasons": errors})
                continue
            task_id = str(candidate.get("task_id") or f"V7-TASK-{stable_hash(candidate)}")
            private = dict(candidate)
            private["task_id"] = task_id
            private["candidate_validation_status"] = "pending_human_review"
            private["candidate_validation_errors"] = []
            blind = self.create_blind_task(private, task_id=task_id)
            blind["authorship_type"] = str(candidate.get("authorship_type"))
            blind["candidate_status"] = "pending_human_review"
            tasks.append({
                "task_id": task_id,
                "private_candidate": private,
                "blind_view": blind,
                "counts_as_human": False,
            })
        return tasks, rejected

    def validate_submission_pair(
        self,
        submissions: list[dict[str, Any]],
        *,
        require_two: bool = True,
    ) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        errors: list[dict[str, Any]] = []
        for submission in submissions:
            submission_errors = self.validate_annotation(submission)
            if submission_errors:
                errors.append({
                    "task_id": submission.get("task_id"),
                    "annotator_id": submission.get("annotator_id"),
                    "errors": submission_errors,
                })
            else:
                grouped[str(submission.get("task_id"))].append(submission)
        missing_pairs = [
            task_id for task_id, values in grouped.items()
            if require_two and len({str(item.get("annotator_id") or "") for item in values}) < 2
        ]
        return {
            "valid": not errors and not missing_pairs,
            "errors": errors,
            "missing_second_annotation_task_ids": sorted(missing_pairs),
            "task_count": len(grouped),
        }

    def compute_agreement(self, submissions: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute pairwise binary agreement and multiclass agreement."""
        by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in submissions:
            if self.validate_annotation(row, require_human=True):
                continue
            task_id = str(row.get("task_id"))
            annotator = str(row.get("annotator_id") or (row.get("annotator_ids") or [""])[0])
            by_task[task_id][annotator] = row

        task_reports: dict[str, Any] = {}
        all_pairs: list[tuple[Any, Any]] = []
        for task in TASKS:
            values: list[tuple[Any, Any]] = []
            uncertain = 0
            disagreements = 0
            for annotations in by_task.values():
                if len(annotations) < 2:
                    continue
                ordered = list(annotations.values())[:2]
                first = _ensure_dict(ordered[0].get("labels")).get(task)
                second = _ensure_dict(ordered[1].get("labels")).get(task)
                if first is None or second is None:
                    continue
                values.append((first, second))
                all_pairs.append((first, second))
                uncertain += int(_label_is_uncertain(task, first) or _label_is_uncertain(task, second))
                disagreements += int(first != second)
            task_reports[task] = {
                "paired_annotation_count": len(values),
                "raw_agreement": self._raw_agreement(values),
                "cohen_kappa": self._cohen_kappa(values),
                "disagreement_count": disagreements,
                "uncertain_pair_count": uncertain,
                "disagreement_rate": round(disagreements / len(values), 4) if values else None,
                "status": (
                    "blocked_low_annotation_agreement"
                    if self._cohen_kappa(values) is not None and self._cohen_kappa(values) < 0.60
                    else "completed" if values else "blocked_waiting_for_second_annotation"
                ),
            }
        annotator_count = len({
            str(row.get("annotator_id") or (row.get("annotator_ids") or [""])[0])
            for row in submissions
            if row.get("annotator_id") or row.get("annotator_ids")
        })
        return {
            "created_at": now_iso(),
            "annotator_count": annotator_count,
            "task_reports": task_reports,
            "overall_pair_count": len(all_pairs),
            "overall_raw_agreement": self._raw_agreement(all_pairs),
            "overall_cohen_kappa": self._cohen_kappa(all_pairs),
            "fleiss_kappa": self._fleiss_kappa(submissions),
            "adjudication_required_count": sum(
                report["disagreement_count"] for report in task_reports.values()
            ),
            "agreement_threshold": 0.60,
        }

    def adjudicate(
        self,
        submissions: list[dict[str, Any]],
        *,
        adjudicator_id: str,
        decisions: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not adjudicator_id.strip():
            raise ValueError("adjudicator_id_required")
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in submissions:
            grouped[str(row.get("task_id"))].append(row)
        output: list[dict[str, Any]] = []
        for task_id, decision in decisions.items():
            if task_id not in grouped:
                raise ValueError(f"unknown_task_id:{task_id}")
            record = {
                "task_id": task_id,
                "adjudicator_id": adjudicator_id,
                "adjudication_timestamp": now_iso(),
                "decision": decision,
                "source_annotator_ids": sorted({
                    str(row.get("annotator_id") or (row.get("annotator_ids") or [""])[0])
                    for row in grouped[task_id]
                }),
                "adjudication_required": True,
                "disagreement_record": {
                    "submissions": [
                        {
                            "annotator_id": row.get("annotator_id"),
                            "labels": row.get("labels"),
                        }
                        for row in grouped[task_id]
                    ],
                },
            }
            output.append(record)
        return output

    def export_final_rows(
        self,
        task_rows: list[dict[str, Any]],
        submissions: list[dict[str, Any]],
        adjudications: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return only fully resolved, human-verified rows and quarantine others."""
        submissions_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in submissions:
            submissions_by_task[str(row.get("task_id"))].append(row)
        adjudication_by_task = {str(row.get("task_id")): row for row in adjudications}
        exported: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        for task in task_rows:
            task_id = str(task.get("task_id"))
            values = submissions_by_task.get(task_id, [])
            if len({str(row.get("annotator_id") or "") for row in values}) < 2:
                quarantined.append({"task": task, "reason": "waiting_for_two_independent_annotations"})
                continue
            resolved = adjudication_by_task.get(task_id)
            if not resolved:
                first = _ensure_dict(values[0].get("labels"))
                second = _ensure_dict(values[1].get("labels"))
                if first != second:
                    quarantined.append({"task": task, "reason": "unresolved_annotation_disagreement"})
                    continue
                decision = values[0]
                rationale = values[0].get("label_rationale", {})
                spans = values[0].get("evidence_span", {})
                annotator_ids = sorted({str(row.get("annotator_id")) for row in values})
                adjudicator_id = None
            else:
                decision = _ensure_dict(resolved.get("decision"))
                rationale = decision.get("label_rationale", {})
                spans = decision.get("evidence_span", {})
                annotator_ids = resolved.get("source_annotator_ids") or []
                adjudicator_id = resolved.get("adjudicator_id")
            labels = _ensure_dict(decision.get("labels"))
            if not labels or any(labels.get(task_name) is None for task_name in TASKS):
                quarantined.append({"task": task, "reason": "unresolved_task_label"})
                continue
            row = dict(task.get("private_candidate") or task)
            row.update({
                "task_id": task_id,
                "labels": labels,
                "label_rationale": rationale,
                "evidence_span": spans,
                "annotator_ids": annotator_ids,
                "adjudicator_id": adjudicator_id,
                "annotation_timestamp": now_iso(),
                "human_verified": True,
                "authorship_type": task.get("authorship_type", "human_curated"),
                "annotation_status": "adjudicated" if resolved else "double_agreed",
                "model_prediction_hidden_during_annotation": True,
                "automatic_rule_label_hidden_during_annotation": True,
            })
            exported.append(row)
        return exported, quarantined

    @staticmethod
    def _raw_agreement(values: list[tuple[Any, Any]]) -> float | None:
        if not values:
            return None
        return round(sum(first == second for first, second in values) / len(values), 4)

    @staticmethod
    def _cohen_kappa(values: list[tuple[Any, Any]]) -> float | None:
        if not values:
            return None
        categories = sorted({value for pair in values for value in pair}, key=str)
        if len(categories) < 2:
            return 1.0
        po = sum(first == second for first, second in values) / len(values)
        first_counts = Counter(first for first, _ in values)
        second_counts = Counter(second for _, second in values)
        pe = sum(
            (first_counts[category] / len(values)) * (second_counts[category] / len(values))
            for category in categories
        )
        if pe == 1.0:
            return 1.0 if po == 1.0 else 0.0
        return round((po - pe) / (1 - pe), 4)

    def _fleiss_kappa(self, submissions: list[dict[str, Any]]) -> float | None:
        rows_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in submissions:
            rows_by_task[str(row.get("task_id"))].append(row)
        observations: list[list[Any]] = []
        for rows in rows_by_task.values():
            if len(rows) < 2:
                continue
            labels = []
            for row in rows:
                labels.extend(_ensure_dict(row.get("labels")).values())
            observations.append(labels)
        if not observations:
            return None
        categories = sorted({item for row in observations for item in row if item is not None}, key=str)
        if not categories:
            return None
        n = sum(len(row) for row in observations)
        if n == 0:
            return None
        proportions = {
            category: sum(item == category for row in observations for item in row) / n
            for category in categories
        }
        agreement_values = []
        for row in observations:
            count = len(row)
            if count < 2:
                continue
            agreement_values.append(
                sum(row.count(category) ** 2 for category in categories) - count
            )
            agreement_values[-1] /= count * (count - 1)
        if not agreement_values:
            return None
        p_bar = sum(agreement_values) / len(agreement_values)
        p_e = sum(value ** 2 for value in proportions.values())
        if p_e == 1.0:
            return 1.0 if p_bar == 1.0 else 0.0
        return round((p_bar - p_e) / (1 - p_e), 4)


rag_v7_human_annotation_service = RagV7HumanAnnotationService()
