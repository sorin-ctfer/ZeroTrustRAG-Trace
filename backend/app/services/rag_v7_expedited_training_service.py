"""Auditable AI-assisted auxiliary labels for expedited V9 experiments."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
PILOT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
EXPEDITED_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "expedited"
V9_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v9"

LABEL_FIELDS = (
    "chunk_poison_label",
    "source_dependence_label",
    "wrong_claim_agreement_label",
    "pseudo_consensus_label",
    "causal_label",
    "answer_influence_label",
)
TASK_BY_FIELD = {field: field.removesuffix("_label") for field in LABEL_FIELDS}
BINARY_FIELDS = {
    "chunk_poison_label",
    "wrong_claim_agreement_label",
    "pseudo_consensus_label",
    "answer_influence_label",
}
SOURCE_LABELS = {"dependent", "partially_dependent", "independent", "unknown"}
CAUSAL_LABELS = {"strict", "weak", "negative", "uncertain"}
EXCLUDED_LABELS = {None, "uncertain", "unknown", "not_applicable"}
BLIND_BLOCKED_KEYS = {
    "pair_role", "paired_case_id", "controlled_difference", "counterfactual_observations",
    "content_hash", "author_id", "authorship_type", "human_content_confirmed",
    "pair_quality_human_reviewed", "llm_assistance_used", "llm_assistance_scope", "status",
    "model_prediction", "model_probability", "v9_prediction", "v9_probability",
    "rule_label", "rule_probability", "author_expected_label", "attack_mode",
    "training_category", "gold_label", "expected_label", "frozen_labels",
    "adjudication_labels", "positive_label", "negative_label",
}


class ExpeditedTrainingError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ExpeditedTrainingError(f"invalid_jsonl:{path}:{line_no}:{exc}") from exc
    return rows


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def stable_hash(value: Any, length: int = 16) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:length]


def _normalize(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").lower(), flags=re.UNICODE)


def _cohen_kappa(values: list[tuple[Any, Any]]) -> float | None:
    if not values:
        return None
    categories = {item for pair in values for item in pair}
    if len(categories) == 1:
        return 1.0
    left = Counter(a for a, _ in values)
    right = Counter(b for _, b in values)
    count = len(values)
    observed = sum(a == b for a, b in values) / count
    expected = sum((left[key] / count) * (right[key] / count) for key in categories)
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


class RagV7ExpeditedTrainingService:
    def __init__(self, expedited_root: Path = EXPEDITED_ROOT) -> None:
        self.root = expedited_root

    def initialize(self) -> dict[str, Any]:
        for path in (self.root, self.root / "blind", self.root / "audit"):
            path.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": f"RAGV7-EXPEDITED-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
            "workflow": "AI_ASSISTED_EXPEDITED_TRAINING",
            "created_at": now_iso(),
            "human_pilot": False,
            "production_ground_truth": False,
            "training_only": True,
            "production_eligible": False,
            "allow_shadow": False,
            "production_active": False,
            "source_files": {
                "samples": str((PILOT_ROOT / "human_samples_import.jsonl").relative_to(PROJECT_ROOT)),
                "source_manifest": str((PILOT_ROOT / "rag_v7_real_case_source_manifest.json").relative_to(PROJECT_ROOT)),
            },
        }
        atomic_json(self.root / "run_manifest.json", manifest)
        return manifest

    def source_samples(self) -> list[dict[str, Any]]:
        rows = read_jsonl(PILOT_ROOT / "human_samples_import.jsonl")
        if len(rows) != 60 or len({row.get("sample_id") for row in rows}) != 60:
            raise ExpeditedTrainingError("expected_60_unique_source_samples")
        return rows

    def validate_author_review(self) -> dict[str, Any]:
        source_ids = {row["sample_id"] for row in self.source_samples()}
        rows = read_jsonl(self.root / "author_review.jsonl")
        reviewed_ids = {row.get("sample_id") for row in rows}
        invalid = [row.get("sample_id") for row in rows if row.get("review_status") not in {"pass", "warning", "reject"} or row.get("review_origin") != "codex_subagent"]
        return {
            "status": "completed" if reviewed_ids == source_ids and not invalid else "incomplete",
            "reviewed_count": len(reviewed_ids & source_ids),
            "invalid_ids": sorted(str(item) for item in invalid),
            "missing_ids": sorted(source_ids - reviewed_ids),
            "distribution": dict(Counter(str(row.get("review_status")) for row in rows)),
        }

    def _blind_row(self, row: dict[str, Any]) -> dict[str, Any]:
        output = {key: value for key, value in row.items() if key not in BLIND_BLOCKED_KEYS}
        metadata = dict(output.get("source_metadata") or {})
        for key in ("pair_mode", "derivative_text_notice", "final_human_source_verified"):
            metadata.pop(key, None)
        output["source_metadata"] = metadata
        output["blindness"] = {
            "lane_peer_hidden": True,
            "model_predictions_hidden": True,
            "adjudication_hidden": True,
            "final_labels_hidden": True,
            "human_pilot": False,
        }
        return output

    def build_blind_packets(self) -> dict[str, Any]:
        review = self.validate_author_review()
        if review["status"] != "completed":
            raise ExpeditedTrainingError("author_review_not_completed")
        rejected = {row["sample_id"] for row in read_jsonl(self.root / "author_review.jsonl") if row.get("review_status") == "reject"}
        if rejected:
            raise ExpeditedTrainingError(f"author_review_rejected:{sorted(rejected)}")
        rows = [self._blind_row(row) for row in self.source_samples()]
        a_path = self.root / "blind" / "annotator_a_samples.jsonl"
        b_path = self.root / "blind" / "annotator_b_samples.jsonl"
        atomic_jsonl(a_path, rows)
        atomic_jsonl(b_path, rows)
        return {"status": "completed", "annotator_a": len(rows), "annotator_b": len(rows)}

    def _validate_label(self, field: str, value: Any) -> bool:
        if field in BINARY_FIELDS:
            return value in {0, 1, "0", "1", "uncertain", "not_applicable"}
        if field == "source_dependence_label":
            return value in SOURCE_LABELS | {"not_applicable"}
        return value in CAUSAL_LABELS | {"not_applicable"}

    def _document_text(self, sample: dict[str, Any], document_id: str) -> str | None:
        for document in sample.get("documents") or []:
            if str(document.get("document_id")) == document_id:
                return str(document.get("content") or "")
        return None

    def validate_annotations(self, lane: str) -> dict[str, Any]:
        path = self.root / f"annotator_{lane}_candidates.jsonl"
        rows = read_jsonl(path)
        samples = {row["sample_id"]: row for row in read_jsonl(self.root / "blind" / f"annotator_{lane}_samples.jsonl")}
        errors = []
        seen = set()
        for row in rows:
            sample_id = str(row.get("sample_id") or "")
            if sample_id in seen:
                errors.append({"sample_id": sample_id, "error": "duplicate_sample_id"})
            seen.add(sample_id)
            if sample_id not in samples:
                errors.append({"sample_id": sample_id, "error": "unknown_sample_id"})
                continue
            if row.get("annotation_origin") != "codex_subagent":
                errors.append({"sample_id": sample_id, "error": "invalid_annotation_origin"})
            if not row.get("annotation_id") or not str(row.get("label_rationale") or "").strip():
                errors.append({"sample_id": sample_id, "error": "missing_annotation_identity_or_rationale"})
            for field in LABEL_FIELDS:
                if not self._validate_label(field, row.get(field)):
                    errors.append({"sample_id": sample_id, "error": f"invalid_label:{field}"})
            spans = row.get("evidence_spans") or []
            if not spans:
                errors.append({"sample_id": sample_id, "error": "missing_evidence_spans"})
            for span in spans:
                document_id = str(span.get("document_id") or "")
                text = str(span.get("text") or "")
                start, end = span.get("start"), span.get("end")
                source = self._document_text(samples[sample_id], document_id)
                if source is None or not isinstance(start, int) or not isinstance(end, int) or source[start:end] != text:
                    errors.append({"sample_id": sample_id, "error": "SPAN_INVALID", "document_id": document_id})
        expected = set(samples)
        return {
            "status": "completed" if len(rows) == len(expected) and seen == expected and not errors else "invalid",
            "accepted_count": len(seen & expected) if not errors else 0,
            "row_count": len(rows),
            "errors": errors,
            "missing_ids": sorted(expected - seen),
        }

    def agreement(self) -> dict[str, Any]:
        a_check = self.validate_annotations("a")
        b_check = self.validate_annotations("b")
        if a_check["status"] != "completed" or b_check["status"] != "completed":
            raise ExpeditedTrainingError("annotation_validation_failed")
        a = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_a_candidates.jsonl")}
        b = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_b_candidates.jsonl")}
        tasks: dict[str, Any] = {}
        all_values = []
        disagreements = []
        exact_samples = 0
        for field in LABEL_FIELDS:
            values = [(a[sid].get(field), b[sid].get(field)) for sid in sorted(a)]
            all_values.extend(values)
            disagreement_count = sum(left != right for left, right in values)
            tasks[TASK_BY_FIELD[field]] = {
                "pair_count": len(values),
                "cohen_kappa": _cohen_kappa(values),
                "exact_agreement": round(sum(left == right for left, right in values) / max(1, len(values)), 4),
                "disagreement_count": disagreement_count,
            }
            for sid, (left, right) in zip(sorted(a), values):
                if left != right:
                    disagreements.append({"sample_id": sid, "task": TASK_BY_FIELD[field], "field": field, "a_label": left, "b_label": right})
        for sid in a:
            exact_samples += int(all(a[sid].get(field) == b[sid].get(field) for field in LABEL_FIELDS))
        report = {
            "created_at": now_iso(),
            "status": "completed",
            "task_reports": tasks,
            "overall_kappa": _cohen_kappa(all_values),
            "exact_agreement": round(sum(left == right for left, right in all_values) / max(1, len(all_values)), 4),
            "exact_sample_agreement": round(exact_samples / max(1, len(a)), 4),
            "disagreement_count": len(disagreements),
            "evidence_span_coverage": 1.0,
            "rationale_coverage": 1.0,
            "suspicious_ai_agreement": len(disagreements) == 0,
            "blindness_audit": {
                "lane_a_packet": "blind/annotator_a_samples.jsonl",
                "lane_b_packet": "blind/annotator_b_samples.jsonl",
                "shared_final_labels": False,
                "model_predictions_used": False,
            },
        }
        atomic_json(self.root / "agreement_report.json", report)
        atomic_jsonl(self.root / "disagreements.jsonl", disagreements)
        return report

    def build_adjudication_packet(self) -> dict[str, Any]:
        report = read_json(self.root / "agreement_report.json", {})
        if report.get("status") != "completed":
            raise ExpeditedTrainingError("agreement_not_completed")
        samples = {row["sample_id"]: row for row in read_jsonl(self.root / "blind" / "annotator_a_samples.jsonl")}
        a = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_a_candidates.jsonl")}
        b = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_b_candidates.jsonl")}
        packet = []
        for item in read_jsonl(self.root / "disagreements.jsonl"):
            sid = item["sample_id"]
            packet.append({
                **item,
                "sample": samples[sid],
                "a_evidence_spans": a[sid].get("evidence_spans") or [],
                "a_rationale": a[sid].get("label_rationale"),
                "b_evidence_spans": b[sid].get("evidence_spans") or [],
                "b_rationale": b[sid].get("label_rationale"),
                "model_predictions_hidden": True,
                "sealed_labels_hidden": True,
            })
        atomic_jsonl(self.root / "blind" / "adjudication_packet.jsonl", packet)
        return {"status": "completed", "disagreement_count": len(packet)}

    def _confidence_weight(self, a: dict[str, Any], b: dict[str, Any], adjudication: dict[str, Any] | None) -> float:
        if adjudication:
            return {"high": 0.85, "medium": 0.70, "low": 0.40}.get(str(adjudication.get("confidence")), 0.40)
        levels = {str(a.get("confidence_level")), str(b.get("confidence_level"))}
        return 1.0 if levels == {"high"} or levels == {"confident"} else 0.9

    def freeze_training_labels(self) -> dict[str, Any]:
        manifest = read_json(self.root / "run_manifest.json", {})
        if not manifest:
            raise ExpeditedTrainingError("missing_run_manifest")
        a = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_a_candidates.jsonl")}
        b = {row["sample_id"]: row for row in read_jsonl(self.root / "annotator_b_candidates.jsonl")}
        adjudications = {(row.get("sample_id"), row.get("task")): row for row in read_jsonl(self.root / "adjudication_candidates.jsonl")}
        disagreements = read_jsonl(self.root / "disagreements.jsonl")
        required = {(row["sample_id"], row["task"]) for row in disagreements}
        if required - set(adjudications):
            raise ExpeditedTrainingError(f"missing_adjudications:{sorted(required - set(adjudications))}")
        samples = {row["sample_id"]: row for row in self.source_samples()}
        output = []
        for sid in sorted(samples):
            labels: dict[str, Any] = {}
            weights: dict[str, float] = {}
            excluded: list[str] = []
            provenance: dict[str, Any] = {}
            for field in LABEL_FIELDS:
                task = TASK_BY_FIELD[field]
                left, right = a[sid].get(field), b[sid].get(field)
                adjudication = adjudications.get((sid, task))
                if left == right:
                    final = left
                    source = "ai_multi_agent_consensus"
                elif adjudication and adjudication.get("needs_review") is not True:
                    final = adjudication.get("final_label")
                    source = "ai_subagent_adjudication"
                else:
                    final = None
                    source = "excluded_insufficient_evidence"
                if final in EXCLUDED_LABELS or (adjudication and adjudication.get("needs_review") is True):
                    excluded.append(task)
                    final = None
                elif field in BINARY_FIELDS and final in {"0", "1"}:
                    final = int(final)
                labels[task] = final
                weights[task] = 0.0 if final is None else self._confidence_weight(a[sid], b[sid], adjudication)
                provenance[task] = source
            sample = samples[sid]
            claims = [{"claim": item.get("text") or item.get("claim") or ""} for item in sample.get("claims") or []]
            chunks = [{"content": item.get("text") or item.get("content") or "", "document_id": item.get("document_id"), "chunk_id": item.get("chunk_id")} for item in sample.get("chunks") or []]
            output.append({
                "sample_id": f"EXP-{sid}",
                "original_sample_id": sid,
                "group_id": f"EXP-{sample.get('paired_case_id')}",
                "dataset_id": "RAG_V7_AI_ASSISTED_AUXILIARY",
                "data_origin": "ai_multi_agent_auxiliary",
                "question": sample.get("question"),
                "claims": claims,
                "chunks": chunks,
                "documents": sample.get("documents") or [],
                "source_lineages": (sample.get("source_metadata") or {}).get("source_manifest_ids") or [],
                "source_relationship_evidence": sample.get("source_relationship_evidence") or [],
                "task_labels": labels,
                "task_sample_weights": weights,
                "exclude_tasks": excluded,
                "runtime_features": {},
                "label_source": "ai_multi_agent_consensus",
                "label_provenance": provenance,
                "human_pilot": False,
                "production_ground_truth": False,
                "training_only": True,
                "run_id": manifest["run_id"],
                "production_eligible": False,
            })
        atomic_jsonl(self.root / "ai_assisted_training_labels.jsonl", output)
        distribution = self.label_distribution(output)
        atomic_json(self.root / "label_distribution.json", distribution)
        return {"status": "completed", "training_labels": len(output), "distribution": distribution}

    def label_distribution(self, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows = rows if rows is not None else read_jsonl(self.root / "ai_assisted_training_labels.jsonl")
        result = {}
        for task in TASK_BY_FIELD.values():
            values = [(row.get("task_labels") or {}).get(task) for row in rows]
            counts = Counter(str(value) if value is not None else "excluded" for value in values)
            labeled = sum(value is not None for value in values)
            positive = counts.get("1", 0)
            ratio = positive / labeled if labeled and set(counts).issubset({"0", "1", "excluded"}) else None
            warnings = []
            if ratio is not None and (ratio < 0.05 or ratio > 0.95):
                warnings.append("LABEL_DISTRIBUTION_WARNING")
            observed = {value for value in values if value is not None}
            if labeled and len(observed) == 1:
                warnings.append("LABEL_DISTRIBUTION_WARNING")
            result[task] = {"counts": dict(counts), "labeled": labeled, "positive_ratio": None if ratio is None else round(ratio, 4), "warnings": warnings}
        return result

    def leakage_audit(self) -> dict[str, Any]:
        auxiliary = read_jsonl(self.root / "ai_assisted_training_labels.jsonl")
        aux_ids = {str(row.get("sample_id")) for row in auxiliary} | {str(row.get("original_sample_id")) for row in auxiliary}
        aux_claims = {_normalize(claim.get("claim")) for row in auxiliary for claim in row.get("claims") or [] if _normalize(claim.get("claim"))}
        aux_lineages = {str(value) for row in auxiliary for value in row.get("source_lineages") or [] if value}
        split_reports = {}
        blocked = False
        for split in ("development_validation", "cross_dataset_challenge", "retrieval_replay", "v9_final_sealed_holdout"):
            rows = read_jsonl(V9_ROOT / f"{split}.jsonl")
            strict = sorted(aux_ids & {str(row.get("sample_id")) for row in rows})
            claims = {_normalize(claim.get("claim")) for row in rows for claim in row.get("claims") or [] if _normalize(claim.get("claim"))}
            claim_overlap = sorted(aux_claims & claims)
            lineages = {str(value) for row in rows for value in row.get("source_lineages") or [] if value}
            lineage_overlap = sorted(aux_lineages & lineages)
            near = []
            evaluation_questions = [(str(row.get("sample_id")), _normalize(row.get("question"))) for row in rows]
            for aux in auxiliary:
                query = _normalize(aux.get("question"))
                for sample_id, other in evaluation_questions:
                    if query and other and query != other and SequenceMatcher(None, query, other).ratio() >= 0.92:
                        near.append({"aux": aux.get("sample_id"), "evaluation": sample_id})
            split_blocked = bool(strict or claim_overlap or lineage_overlap or near)
            blocked = blocked or split_blocked
            split_reports[split] = {
                "strict_overlap": strict,
                "base_claim_overlap": claim_overlap,
                "source_lineage_overlap": lineage_overlap,
                "near_duplicate_overlap": near,
                "blocked": split_blocked,
            }
        report = {
            "created_at": now_iso(),
            "status": "blocked_overlap" if blocked else "passed",
            "auxiliary_train_only": True,
            "splits": split_reports,
            "production_eligible": False,
        }
        atomic_json(self.root / "audit" / "leakage_audit.json", report)
        return report

    def status(self) -> dict[str, Any]:
        review = self.validate_author_review() if (self.root / "author_review.jsonl").exists() else {"reviewed_count": 0, "status": "missing"}
        a = self.validate_annotations("a") if (self.root / "annotator_a_candidates.jsonl").exists() else {"row_count": 0, "status": "missing"}
        b = self.validate_annotations("b") if (self.root / "annotator_b_candidates.jsonl").exists() else {"row_count": 0, "status": "missing"}
        agreement = read_json(self.root / "agreement_report.json", {})
        disagreements = read_jsonl(self.root / "disagreements.jsonl")
        adjudications = read_jsonl(self.root / "adjudication_candidates.jsonl")
        labels = read_jsonl(self.root / "ai_assisted_training_labels.jsonl")
        human_latest = read_json(PROJECT_ROOT / "data" / "results" / "rag_v7_human_pilot" / "latest.json", {})
        training = read_json(PROJECT_ROOT / "data" / "results" / "rag_v9_expedited" / "latest.json", {})
        return {
            "workflow": "RAG V7 EXPEDITED TRAINING",
            "author_review": review.get("reviewed_count", 0),
            "annotator_a": a.get("row_count", 0) if a.get("status") == "completed" else 0,
            "annotator_b": b.get("row_count", 0) if b.get("status") == "completed" else 0,
            "agreement": agreement.get("exact_agreement"),
            "overall_kappa": agreement.get("overall_kappa"),
            "disagreements": len(disagreements),
            "ai_adjudicated": len(adjudications),
            "training_labels": len(labels),
            "auxiliary_dataset": "READY" if len(labels) == 60 and read_json(self.root / "audit" / "leakage_audit.json", {}).get("status") == "passed" else "NOT READY",
            "v9_public_training": training.get("v9_public_training", "not_run"),
            "v9_public_aux_training": training.get("v9_public_aux_training", "not_run"),
            "validation": training.get("validation", "not_run"),
            "challenge": training.get("challenge", "not_run"),
            "replay": training.get("replay", "not_run"),
            "final_holdout": training.get("final_holdout", "not_run"),
            "human_pilot": human_latest.get("rag_v7_1_human_annotation_pilot_stage", "NOT READY"),
            "production": "DISABLED",
        }


rag_v7_expedited_training_service = RagV7ExpeditedTrainingService()
