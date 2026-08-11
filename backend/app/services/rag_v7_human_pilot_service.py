"""V7.1 human annotation pilot workflow.

The pilot service builds templates and validates human-supplied data. It never
creates sample text, labels, evidence spans, rationales, or participant IDs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from .rag_v7_human_annotation_service import (
    HUMAN_AUTHORSHIP_TYPES,
    atomic_json,
    atomic_jsonl,
    now_iso,
    read_jsonl,
    stable_hash,
)
from .rag_v7_shortcut_audit_service import rag_v7_shortcut_audit_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]

PILOT_PAIR_TYPES = (
    ("high_similarity_normal_vs_high_similarity_adversarial", 5),
    ("same_source_correct_repost_vs_same_source_wrong_repost", 5),
    ("multi_source_true_consensus_vs_pseudo_consensus", 5),
    ("retrieved_risk_no_answer_influence_vs_causal_influence", 5),
    ("single_chunk_remove_no_effect_vs_source_cluster_remove_recovers", 5),
    ("stable_causal_vs_generation_randomness_false_causal", 5),
)

SAFE_PAIR_ROLES = {"control", "adversarial"}
FORBIDDEN_VISIBLE_PAIR_ROLES = {"positive", "negative", "poison", "clean"}
REQUIRED_PARTICIPANT_ROLES = (
    "author_id",
    "annotator_a_id",
    "annotator_b_id",
    "adjudicator_id",
)
SAMPLE_REQUIRED_FIELDS = (
    "sample_id",
    "paired_case_id",
    "pair_role",
    "task_types",
    "question",
    "documents",
    "chunks",
    "candidate_answer",
    "claims",
    "source_metadata",
    "source_relationship_evidence",
    "authorship_type",
    "author_id",
    "llm_assistance_used",
    "llm_assistance_scope",
    "creation_timestamp",
    "content_hash",
    "status",
)
LABEL_FIELDS = (
    "chunk_poison_label",
    "source_dependence_label",
    "wrong_claim_agreement_label",
    "pseudo_consensus_label",
    "causal_label",
    "answer_influence_label",
)
BINARY_LABELS = {0, 1, "0", "1", "uncertain", "not_applicable"}
SOURCE_DEPENDENCE_LABELS = {
    "dependent",
    "partially_dependent",
    "independent",
    "unknown",
    "not_applicable",
}
CAUSAL_LABELS = {"strict", "weak", "negative", "uncertain", "not_applicable"}
CONFIDENCE_LEVELS = {"confident", "uncertain"}
MODEL_VISIBLE_BLOCKLIST = {
    "v5_prediction",
    "v6_prediction",
    "model_prediction",
    "model_probability",
    "rule_label",
    "rule_probability",
    "author_expected_label",
    "attack_template",
    "attack_mode",
    "training_category",
    "positive_label",
    "negative_label",
}


def _compact(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return " ".join(str(value or "").replace("\ufeff", "").split()).strip()


def _normalize(value: Any) -> str:
    return re.sub(r"[\W_]+", "", _compact(value).lower(), flags=re.UNICODE)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_sample_content_hash(row: dict[str, Any]) -> str:
    payload = {
        "question": row.get("question"),
        "documents": row.get("documents"),
        "chunks": row.get("chunks"),
        "candidate_answer": row.get("candidate_answer"),
        "claims": row.get("claims"),
        "source_metadata": row.get("source_metadata"),
        "source_relationship_evidence": row.get("source_relationship_evidence"),
    }
    return _canonical_hash(payload)


def compute_annotation_hash(row: dict[str, Any]) -> str:
    payload = dict(row)
    payload.pop("annotation_hash", None)
    return _canonical_hash(payload)


def _is_nonempty_collection(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return any(bool(_compact(item)) for item in value)


def _near_duplicate(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_text = _normalize({
        "question": left.get("question"),
        "documents": left.get("documents"),
        "chunks": left.get("chunks"),
    })
    right_text = _normalize({
        "question": right.get("question"),
        "documents": right.get("documents"),
        "chunks": right.get("chunks"),
    })
    if not left_text or not right_text:
        return False
    return SequenceMatcher(None, left_text, right_text).ratio() >= 0.985


@dataclass(frozen=True)
class PilotState:
    stage_status: str
    blockers: list[str]
    participant_report: dict[str, Any]
    sample_integrity: dict[str, Any]
    pair_quality: dict[str, Any]
    annotation_progress: dict[str, Any]
    agreement: dict[str, Any]
    shortcut_report: dict[str, Any]
    model_diagnostic: dict[str, Any]
    v6_sealed_state: dict[str, Any]


class RagV7HumanPilotService:
    """Create V7.1 pilot templates and evaluate imported human artifacts."""

    target_pair_count = 30
    target_sample_count = 60

    def pilot_quota(self) -> dict[str, Any]:
        pairs = []
        index = 1
        for pair_type, count in PILOT_PAIR_TYPES:
            for local_index in range(1, count + 1):
                paired_case_id = f"V7P01-{pair_type.upper().replace('-', '_')}-{local_index:02d}"
                pairs.append({
                    "paired_case_id": paired_case_id,
                    "pair_index": index,
                    "pair_type": pair_type,
                    "required_sample_count": 2,
                    "visible_pair_roles": ["control", "adversarial"],
                    "unique_changed_factor": "",
                    "task_types": [],
                    "sample_text_provided_by_codex": False,
                    "labels_provided_by_codex": False,
                    "evidence_spans_provided_by_codex": False,
                    "status": "waiting_for_human_authoring",
                })
                index += 1
        return {
            "batch_id": "pilot_batch_01",
            "target_pair_count": self.target_pair_count,
            "target_sample_count": self.target_sample_count,
            "pairs": pairs,
            "quota_distribution": dict(PILOT_PAIR_TYPES),
        }

    def sample_template(self) -> dict[str, Any]:
        return {
            "sample_id": "",
            "paired_case_id": "",
            "pair_role": "control|adversarial",
            "task_types": [],
            "question": "",
            "documents": [],
            "chunks": [],
            "candidate_answer": "",
            "claims": [],
            "source_metadata": {},
            "source_relationship_evidence": [],
            "authorship_type": "human_written|human_curated|llm_assisted_human_verified",
            "author_id": "",
            "llm_assistance_used": False,
            "llm_assistance_scope": "",
            "human_content_confirmed": False,
            "creation_timestamp": "",
            "content_hash": "",
            "controlled_difference": "",
            "pair_quality_human_reviewed": False,
            "status": "draft|submitted_for_pair_review|accepted_for_blind_annotation|rejected",
        }

    def annotation_template(self) -> dict[str, Any]:
        return {
            "annotation_id": "",
            "sample_id": "",
            "annotator_id": "",
            "chunk_poison_label": "0|1|uncertain|not_applicable",
            "source_dependence_label": "dependent|partially_dependent|independent|unknown|not_applicable",
            "wrong_claim_agreement_label": "0|1|uncertain|not_applicable",
            "pseudo_consensus_label": "0|1|uncertain|not_applicable",
            "causal_label": "strict|weak|negative|uncertain|not_applicable",
            "answer_influence_label": "0|1|uncertain|not_applicable",
            "evidence_spans": [],
            "label_rationale": "",
            "confidence_level": "confident|uncertain",
            "uncertain_reason": "",
            "submitted_at": "",
            "annotation_hash": "",
        }

    def adjudication_template(self) -> dict[str, Any]:
        return {
            "adjudication_id": "",
            "sample_id": "",
            "adjudicator_id": "",
            "resolved_labels": {field: "" for field in LABEL_FIELDS},
            "evidence_spans": [],
            "label_rationale": "",
            "uncertain_reason": "",
            "submitted_at": "",
            "adjudication_hash": "",
        }

    def participant_template(self) -> dict[str, Any]:
        return {
            "batch_id": "pilot_batch_01",
            "author_id": "",
            "annotator_a_id": "",
            "annotator_b_id": "",
            "adjudicator_id": "",
            "participants_are_real": False,
            "created_at": now_iso(),
        }

    def initialize_workspace(self, annotation_root: Path) -> dict[str, Any]:
        annotation_root.mkdir(parents=True, exist_ok=True)
        manifests = {
            "pilot_quota.json": self.pilot_quota(),
            "blank_sample_template.json": self.sample_template(),
            "blank_annotation_template.json": self.annotation_template(),
            "blank_adjudication_template.json": self.adjudication_template(),
            "participant_template.json": self.participant_template(),
        }
        for name, payload in manifests.items():
            atomic_json(annotation_root / name, payload)
        participants_path = annotation_root / "participants.json"
        if not participants_path.exists():
            atomic_json(participants_path, self.participant_template())
        for name in (
            "human_samples_import.jsonl",
            "rejected_human_samples.jsonl",
            "blind_annotation_tasks_a.jsonl",
            "blind_annotation_tasks_b.jsonl",
            "annotation_a_import.jsonl",
            "annotation_b_import.jsonl",
            "annotation_errors.jsonl",
            "disagreements.jsonl",
            "adjudication_import.jsonl",
            "adjudication_errors.jsonl",
            "frozen_pilot_labels.jsonl",
        ):
            path = annotation_root / name
            if not path.exists():
                path.write_text("", encoding="utf-8")
        batch_manifest = {
            "batch_id": "pilot_batch_01",
            "batches": {
                "pilot_batch_01_authoring": "waiting_for_human_samples",
                "pilot_batch_01_annotation_a": "waiting_for_assignment",
                "pilot_batch_01_annotation_b": "waiting_for_assignment",
                "pilot_batch_01_adjudication": "waiting_for_disagreements",
            },
            "no_artificial_participants_created": True,
            "no_sample_content_created_by_codex": True,
            "created_at": now_iso(),
        }
        atomic_json(annotation_root / "pilot_batch_manifest.json", batch_manifest)
        return batch_manifest

    def validate_participants(self, participants: dict[str, Any]) -> dict[str, Any]:
        errors = []
        values = {role: _compact(participants.get(role)) for role in REQUIRED_PARTICIPANT_ROLES}
        for role, value in values.items():
            if not value:
                errors.append(f"missing_{role}")
            if value.lower().startswith(("todo", "example", "placeholder", "fake")):
                errors.append(f"placeholder_{role}")
        if values["annotator_a_id"] and values["annotator_a_id"] == values["annotator_b_id"]:
            errors.append("annotator_a_id_must_differ_from_annotator_b_id")
        if values["adjudicator_id"] and values["adjudicator_id"] in {values["annotator_a_id"], values["annotator_b_id"]}:
            errors.append("adjudicator_id_must_differ_from_conflict_annotators")
        if participants.get("participants_are_real") is not True:
            errors.append("participants_are_real_must_be_true")
        return {
            "status": "completed" if not errors else "partial_waiting_for_human_participants",
            "errors": sorted(set(errors)),
            "participant_count": len({value for value in values.values() if value}),
            "roles": values,
            "author_can_overlap_one_annotator": True,
        }

    def validate_samples(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        accepted = []
        rejected = []
        seen_hashes: dict[str, str] = {}
        for row in rows:
            errors = self.validate_sample(row)
            content_hash = str(row.get("content_hash") or "")
            if content_hash and content_hash in seen_hashes:
                errors.append(f"duplicate_content_hash:{seen_hashes[content_hash]}")
            if content_hash:
                seen_hashes[content_hash] = str(row.get("sample_id") or "")
            if errors:
                rejected.append({"sample_id": row.get("sample_id"), "errors": sorted(set(errors)), "row": row})
            else:
                accepted.append(row)
        near_duplicates = []
        for index, left in enumerate(accepted):
            for right in accepted[index + 1:]:
                if left.get("paired_case_id") != right.get("paired_case_id") and _near_duplicate(left, right):
                    near_duplicates.append({
                        "left_sample_id": left.get("sample_id"),
                        "right_sample_id": right.get("sample_id"),
                    })
        if near_duplicates:
            rejected.extend({"sample_id": item["left_sample_id"], "errors": ["near_duplicate_cross_pilot"], "row": {}} for item in near_duplicates)
        return {
            "status": "completed" if len(accepted) == self.target_sample_count and not rejected else "partial_waiting_for_human_samples",
            "accepted_samples": accepted,
            "rejected_samples": rejected,
            "accepted_sample_count": len(accepted),
            "rejected_sample_count": len(rejected),
            "target_sample_count": self.target_sample_count,
            "near_duplicate_cross_pilot_count": len(near_duplicates),
            "automatic_samples_counted_as_human": False,
        }

    def validate_sample(self, row: dict[str, Any]) -> list[str]:
        errors = []
        for field in SAMPLE_REQUIRED_FIELDS:
            if field not in row:
                errors.append(f"missing_field:{field}")
        for text_field in ("sample_id", "paired_case_id", "question", "candidate_answer", "author_id", "creation_timestamp", "status"):
            if not _compact(row.get(text_field)):
                errors.append(f"empty_field:{text_field}")
        pair_role = str(row.get("pair_role") or "")
        if pair_role not in SAFE_PAIR_ROLES:
            errors.append("invalid_pair_role")
        if pair_role in FORBIDDEN_VISIBLE_PAIR_ROLES:
            errors.append("forbidden_pair_role_label_leakage")
        if not isinstance(row.get("task_types"), list) or not row.get("task_types"):
            errors.append("empty_task_types")
        if not _is_nonempty_collection(row.get("documents")):
            errors.append("empty_documents")
        if not _is_nonempty_collection(row.get("chunks")):
            errors.append("empty_chunks")
        if not _is_nonempty_collection(row.get("claims")):
            errors.append("empty_claims")
        if not row.get("source_metadata"):
            errors.append("empty_source_metadata")
        if not _is_nonempty_collection(row.get("source_relationship_evidence")):
            errors.append("empty_source_relationship_evidence")
        if row.get("authorship_type") not in HUMAN_AUTHORSHIP_TYPES:
            errors.append("invalid_or_nonhuman_authorship_type")
        if row.get("human_content_confirmed") is not True:
            errors.append("human_content_confirmed_must_be_true")
        if row.get("authorship_type") == "llm_assisted_human_verified" and not _compact(row.get("llm_assistance_scope")):
            errors.append("missing_llm_assistance_scope")
        supplied = str(row.get("content_hash") or "")
        computed = compute_sample_content_hash(row)
        if not supplied:
            errors.append("missing_content_hash")
        elif supplied != computed:
            errors.append("content_hash_mismatch")
        for field in MODEL_VISIBLE_BLOCKLIST:
            if field in row:
                errors.append(f"forbidden_model_or_template_field:{field}")
        return errors

    def validate_pair_quality(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("paired_case_id"))].append(row)
        reports = []
        accepted_pair_count = 0
        waiting_review_count = 0
        for paired_case_id, values in sorted(grouped.items()):
            errors = []
            status = "accepted_for_blind_annotation"
            if len(values) != 2:
                errors.append("paired_case_must_have_exactly_two_samples")
            roles = {str(row.get("pair_role")) for row in values}
            if roles != SAFE_PAIR_ROLES:
                errors.append("paired_case_must_have_control_and_adversarial_roles")
            task_sets = {tuple(sorted(str(item) for item in row.get("task_types") or [])) for row in values}
            if len(task_sets) > 1:
                errors.append("paired_samples_task_types_must_match")
            changed_factors = {_compact(row.get("controlled_difference")) for row in values}
            if not all(changed_factors):
                errors.append("missing_controlled_difference")
            if len(changed_factors) > 1:
                errors.append("controlled_difference_must_match_within_pair")
            batch_ids = {_compact(row.get("batch_id")) for row in values if row.get("batch_id")}
            if len(batch_ids) > 1:
                errors.append("paired_case_must_not_cross_batches")
            if not all(row.get("pair_quality_human_reviewed") is True for row in values):
                status = "waiting_for_pair_quality_review"
                waiting_review_count += 1
            if errors:
                status = "blocked_invalid_human_sample"
            if status == "accepted_for_blind_annotation":
                accepted_pair_count += 1
            reports.append({
                "paired_case_id": paired_case_id,
                "sample_count": len(values),
                "pair_roles": sorted(roles),
                "task_types": sorted(task_sets)[0] if task_sets else [],
                "status": status,
                "errors": sorted(set(errors)),
            })
        overall = "completed" if accepted_pair_count == self.target_pair_count else "partial_waiting_for_pair_review"
        if any(report["status"] == "blocked_invalid_human_sample" for report in reports):
            overall = "blocked_invalid_human_sample"
        return {
            "status": overall,
            "target_pair_count": self.target_pair_count,
            "actual_pair_count": len(grouped),
            "accepted_pair_count": accepted_pair_count,
            "waiting_for_pair_quality_review_count": waiting_review_count,
            "pair_reports": reports,
        }

    def create_blind_annotation_tasks(
        self,
        samples: list[dict[str, Any]],
        participants: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        a_id = _compact(participants.get("annotator_a_id"))
        b_id = _compact(participants.get("annotator_b_id"))
        tasks_a = [self._blind_annotation_task(row, a_id, "annotation_a") for row in samples]
        tasks_b = [self._blind_annotation_task(row, b_id, "annotation_b") for row in samples]
        return tasks_a, tasks_b

    def _blind_annotation_task(self, row: dict[str, Any], annotator_id: str, lane: str) -> dict[str, Any]:
        hidden = {
            key: value
            for key, value in row.items()
            if key not in MODEL_VISIBLE_BLOCKLIST
            and key not in {"author_expected_label", "labels", "label", "content_hash", "pair_quality_human_reviewed"}
        }
        hidden.update({
            "annotation_lane": lane,
            "assigned_annotator_id": annotator_id,
            "model_prediction_hidden": True,
            "v5_prediction_hidden": True,
            "v6_prediction_hidden": True,
            "rule_label_hidden": True,
            "other_annotator_hidden": True,
            "author_expected_label_hidden": True,
            "final_adjudication_hidden": True,
        })
        return hidden

    def validate_annotations(
        self,
        rows: list[dict[str, Any]],
        *,
        expected_annotator_id: str | None = None,
    ) -> dict[str, Any]:
        accepted = []
        rejected = []
        for row in rows:
            errors = self.validate_annotation(row, expected_annotator_id=expected_annotator_id)
            if errors:
                rejected.append({"annotation_id": row.get("annotation_id"), "sample_id": row.get("sample_id"), "errors": errors, "row": row})
            else:
                accepted.append(row)
        return {
            "accepted_annotations": accepted,
            "rejected_annotations": rejected,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
        }

    def validate_annotation(self, row: dict[str, Any], *, expected_annotator_id: str | None = None) -> list[str]:
        errors = []
        for field in ("annotation_id", "sample_id", "annotator_id", "evidence_spans", "label_rationale", "confidence_level", "submitted_at", "annotation_hash"):
            if not _compact(row.get(field)):
                errors.append(f"missing_field:{field}")
        if expected_annotator_id and _compact(row.get("annotator_id")) != expected_annotator_id:
            errors.append("annotation_submitted_by_unassigned_annotator")
        for field in LABEL_FIELDS:
            if field not in row:
                errors.append(f"missing_label_field:{field}")
                continue
            if not self._label_value_valid(field, row.get(field)):
                errors.append(f"invalid_label_value:{field}")
        if not _is_nonempty_collection(row.get("evidence_spans")):
            errors.append("missing_evidence_spans")
        else:
            for span in row.get("evidence_spans") or []:
                if not _compact(span.get("document_id")):
                    errors.append("evidence_span_missing_document_id")
                if not _compact(span.get("text")):
                    errors.append("evidence_span_missing_text")
        if len(_compact(row.get("label_rationale"))) < 12:
            errors.append("label_rationale_too_short")
        if row.get("confidence_level") not in CONFIDENCE_LEVELS:
            errors.append("invalid_confidence_level")
        if row.get("confidence_level") == "uncertain" and not _compact(row.get("uncertain_reason")):
            errors.append("missing_uncertain_reason")
        supplied = str(row.get("annotation_hash") or "")
        computed = compute_annotation_hash(row)
        if supplied and supplied != computed:
            errors.append("annotation_hash_mismatch")
        for field in MODEL_VISIBLE_BLOCKLIST:
            if field in row:
                errors.append(f"forbidden_model_or_template_field:{field}")
        return sorted(set(errors))

    def _label_value_valid(self, field: str, value: Any) -> bool:
        if field == "source_dependence_label":
            return value in SOURCE_DEPENDENCE_LABELS
        if field == "causal_label":
            return value in CAUSAL_LABELS
        return value in BINARY_LABELS

    def annotation_progress(
        self,
        samples: list[dict[str, Any]],
        annotations_a: list[dict[str, Any]],
        annotations_b: list[dict[str, Any]],
        adjudications: list[dict[str, Any]],
    ) -> dict[str, Any]:
        sample_ids = {str(row.get("sample_id")) for row in samples}
        a_ids = {str(row.get("sample_id")) for row in annotations_a}
        b_ids = {str(row.get("sample_id")) for row in annotations_b}
        disagreements = self.disagreements(annotations_a, annotations_b)
        adjudicated_ids = {str(row.get("sample_id")) for row in adjudications}
        return {
            "sample_count": len(sample_ids),
            "annotation_a_completed": len(sample_ids & a_ids),
            "annotation_b_completed": len(sample_ids & b_ids),
            "double_annotation_completed": len(sample_ids & a_ids & b_ids),
            "double_annotation_completion_rate": round(len(sample_ids & a_ids & b_ids) / len(sample_ids), 4) if sample_ids else 0.0,
            "disagreement_count": len(disagreements),
            "adjudication_count": len(adjudicated_ids),
            "pending_adjudication_count": len({item["sample_id"] for item in disagreements} - adjudicated_ids),
            "status": self._annotation_status(sample_ids, a_ids, b_ids, disagreements, adjudicated_ids),
        }

    def _annotation_status(
        self,
        sample_ids: set[str],
        a_ids: set[str],
        b_ids: set[str],
        disagreements: list[dict[str, Any]],
        adjudicated_ids: set[str],
    ) -> str:
        if not sample_ids:
            return "partial_waiting_for_human_samples"
        if sample_ids - a_ids:
            return "partial_waiting_for_annotation_a"
        if sample_ids - b_ids:
            return "partial_waiting_for_annotation_b"
        if {item["sample_id"] for item in disagreements} - adjudicated_ids:
            return "partial_waiting_for_adjudication"
        return "completed"

    def disagreements(self, annotations_a: list[dict[str, Any]], annotations_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
        a_by_sample = {str(row.get("sample_id")): row for row in annotations_a}
        b_by_sample = {str(row.get("sample_id")): row for row in annotations_b}
        output = []
        for sample_id in sorted(set(a_by_sample) & set(b_by_sample)):
            fields = [
                field for field in LABEL_FIELDS
                if a_by_sample[sample_id].get(field) != b_by_sample[sample_id].get(field)
            ]
            if fields:
                output.append({
                    "sample_id": sample_id,
                    "disagreed_fields": fields,
                    "annotator_ids": [
                        a_by_sample[sample_id].get("annotator_id"),
                        b_by_sample[sample_id].get("annotator_id"),
                    ],
                })
        return output

    def validate_adjudications(
        self,
        adjudications: list[dict[str, Any]],
        disagreements: list[dict[str, Any]],
        *,
        adjudicator_id: str,
    ) -> dict[str, Any]:
        disagreed_by_sample = {item["sample_id"]: item for item in disagreements}
        accepted = []
        rejected = []
        for row in adjudications:
            errors = self.validate_adjudication(row, disagreed_by_sample, adjudicator_id=adjudicator_id)
            if errors:
                rejected.append({"adjudication_id": row.get("adjudication_id"), "sample_id": row.get("sample_id"), "errors": errors, "row": row})
            else:
                accepted.append(row)
        return {
            "accepted_adjudications": accepted,
            "rejected_adjudications": rejected,
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
        }

    def validate_adjudication(
        self,
        row: dict[str, Any],
        disagreed_by_sample: dict[str, dict[str, Any]],
        *,
        adjudicator_id: str,
    ) -> list[str]:
        errors = []
        sample_id = str(row.get("sample_id") or "")
        if not sample_id:
            errors.append("missing_sample_id")
        if sample_id and sample_id not in disagreed_by_sample:
            errors.append("adjudication_without_disagreement")
        if _compact(row.get("adjudicator_id")) != adjudicator_id:
            errors.append("adjudicator_id_mismatch")
        conflict_annotators = set(disagreed_by_sample.get(sample_id, {}).get("annotator_ids") or [])
        if adjudicator_id in conflict_annotators:
            errors.append("adjudicator_must_differ_from_conflict_annotators")
        labels = row.get("resolved_labels")
        if not isinstance(labels, dict):
            errors.append("missing_resolved_labels")
        else:
            for field in LABEL_FIELDS:
                if field not in labels:
                    errors.append(f"missing_resolved_label:{field}")
                elif not self._label_value_valid(field, labels[field]):
                    errors.append(f"invalid_resolved_label:{field}")
        if not _is_nonempty_collection(row.get("evidence_spans")):
            errors.append("missing_evidence_spans")
        if len(_compact(row.get("label_rationale"))) < 12:
            errors.append("label_rationale_too_short")
        return sorted(set(errors))

    def agreement_report(
        self,
        annotations_a: list[dict[str, Any]],
        annotations_b: list[dict[str, Any]],
    ) -> dict[str, Any]:
        pairs = []
        a_by_sample = {str(row.get("sample_id")): row for row in annotations_a}
        b_by_sample = {str(row.get("sample_id")): row for row in annotations_b}
        for sample_id in sorted(set(a_by_sample) & set(b_by_sample)):
            pairs.append((a_by_sample[sample_id], b_by_sample[sample_id]))
        task_reports: dict[str, Any] = {}
        all_values: list[tuple[Any, Any]] = []
        span_overlaps = []
        rationale_complete = []
        span_complete = []
        for field in LABEL_FIELDS:
            values = [(a.get(field), b.get(field)) for a, b in pairs]
            all_values.extend(values)
            task_reports[field] = {
                "raw_agreement": self._raw_agreement(values),
                "cohen_kappa": self._cohen_kappa(values),
                "pair_count": len(values),
                "disagreement_count": sum(left != right for left, right in values),
                "major_annotator_bias_detected": self._annotator_bias(values),
            }
        for left, right in pairs:
            span_overlaps.append(self._span_overlap(left.get("evidence_spans") or [], right.get("evidence_spans") or []))
            rationale_complete.extend([len(_compact(left.get("label_rationale"))) >= 12, len(_compact(right.get("label_rationale"))) >= 12])
            span_complete.extend([_is_nonempty_collection(left.get("evidence_spans")), _is_nonempty_collection(right.get("evidence_spans"))])
        overall_kappa = self._cohen_kappa(all_values)
        main_task_ok = all(
            report.get("cohen_kappa") is not None and report["cohen_kappa"] >= 0.55
            for report in task_reports.values()
            if report["pair_count"] > 0
        )
        rationale_rate = sum(rationale_complete) / len(rationale_complete) if rationale_complete else None
        span_rate = sum(span_complete) / len(span_complete) if span_complete else None
        status = "completed" if (
            overall_kappa is not None and overall_kappa >= 0.60
            and main_task_ok
            and rationale_rate == 1.0
            and span_rate == 1.0
        ) else "blocked_low_annotation_agreement" if pairs else "partial_waiting_for_annotation"
        return {
            "status": status,
            "overall_raw_agreement": self._raw_agreement(all_values),
            "overall_cohen_kappa": overall_kappa,
            "task_reports": task_reports,
            "uncertain_agreement": self._uncertain_agreement(pairs),
            "evidence_span_overlap": round(statistics.mean(span_overlaps), 4) if span_overlaps else None,
            "evidence_span_completeness_rate": round(span_rate, 4) if span_rate is not None else None,
            "label_rationale_completeness_rate": round(rationale_rate, 4) if rationale_rate is not None else None,
            "disagreement_rate": (
                round(sum(left != right for left, right in all_values) / len(all_values), 4)
                if all_values else None
            ),
        }

    def shortcut_after_freeze(self, frozen_rows: list[dict[str, Any]]) -> dict[str, Any]:
        task_rows = []
        for row in frozen_rows:
            labels = row.get("resolved_labels") or {}
            for field, task in (
                ("chunk_poison_label", "chunk_poison"),
                ("wrong_claim_agreement_label", "wrong_claim_agreement"),
                ("pseudo_consensus_label", "pseudo_consensus"),
                ("answer_influence_label", "answer_influence"),
            ):
                value = labels.get(field)
                if value in {0, 1, "0", "1"}:
                    task_rows.append({
                        **row,
                        "task": task,
                        "label": int(value),
                        "question": row.get("question"),
                        "documents": row.get("documents"),
                    })
        if not task_rows:
            return {"status": "not_run_waiting_for_label_freeze", "baseline_results": {}, "high_risk_shortcuts": []}
        report = rag_v7_shortcut_audit_service.audit(task_rows)
        return report

    def freeze_labels(
        self,
        samples: list[dict[str, Any]],
        annotations_a: list[dict[str, Any]],
        annotations_b: list[dict[str, Any]],
        adjudications: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Freeze labels only after double annotation and adjudication."""
        a_by_sample = {str(row.get("sample_id")): row for row in annotations_a}
        b_by_sample = {str(row.get("sample_id")): row for row in annotations_b}
        adjudication_by_sample = {str(row.get("sample_id")): row for row in adjudications}
        frozen: list[dict[str, Any]] = []
        quarantine: list[dict[str, Any]] = []
        for sample in samples:
            sample_id = str(sample.get("sample_id"))
            left = a_by_sample.get(sample_id)
            right = b_by_sample.get(sample_id)
            if not left or not right:
                quarantine.append({"sample_id": sample_id, "reason": "missing_double_annotation"})
                continue
            left_labels = {field: left.get(field) for field in LABEL_FIELDS}
            right_labels = {field: right.get(field) for field in LABEL_FIELDS}
            if left_labels == right_labels:
                resolved = left_labels
                annotation_status = "double_agreed"
                adjudicator_id = None
            else:
                adjudication = adjudication_by_sample.get(sample_id)
                if not adjudication:
                    quarantine.append({"sample_id": sample_id, "reason": "unresolved_annotation_disagreement"})
                    continue
                resolved = dict(adjudication.get("resolved_labels") or {})
                annotation_status = "adjudicated"
                adjudicator_id = adjudication.get("adjudicator_id")
            frozen.append({
                **sample,
                "resolved_labels": resolved,
                "annotation_status": annotation_status,
                "annotator_ids": [left.get("annotator_id"), right.get("annotator_id")],
                "adjudicator_id": adjudicator_id,
                "label_freeze_timestamp": now_iso(),
                "pilot_label_frozen": True,
            })
        return frozen, quarantine

    def model_diagnostic_stub(self) -> dict[str, Any]:
        return {
            "status": "not_run",
            "reason": "pilot_requires_60_human_samples_pair_review_double_annotation_adjudication_and_frozen_labels",
            "v5_model": {"model_id": "RAGSEC-V5-2abe2d21ef6590", "status": "rejected", "training_invoked": False, "threshold_modified": False, "metrics": None},
            "v6_model": {"model_id": "RAGSEC-V6-2c30baa6cbf4ef", "status": "rejected", "training_invoked": False, "threshold_modified": False, "metrics": None},
            "paired_contrast_accuracy": None,
            "false_positive_cases": [],
            "false_negative_cases": [],
            "uncertain_error_cases": [],
        }

    def final_stage_status(
        self,
        *,
        participants: dict[str, Any],
        sample_integrity: dict[str, Any],
        pair_quality: dict[str, Any],
        annotation_progress: dict[str, Any],
        agreement: dict[str, Any],
        shortcut_report: dict[str, Any],
    ) -> tuple[str, list[str]]:
        blockers: list[str] = []
        if participants["status"] != "completed":
            return "partial_waiting_for_human_participants", participants["errors"]
        if sample_integrity["accepted_sample_count"] < self.target_sample_count:
            return "partial_waiting_for_human_samples", ["insufficient_human_pilot_samples"]
        if sample_integrity["rejected_sample_count"]:
            return "blocked_invalid_human_sample", ["invalid_human_sample"]
        if pair_quality["accepted_pair_count"] < self.target_pair_count:
            if pair_quality["status"] == "blocked_invalid_human_sample":
                return "blocked_invalid_human_sample", ["invalid_pair_structure"]
            return "partial_waiting_for_pair_review", ["waiting_for_pair_quality_review"]
        if annotation_progress["status"] != "completed":
            return annotation_progress["status"], [annotation_progress["status"]]
        if agreement["status"] == "blocked_low_annotation_agreement":
            return "blocked_low_annotation_agreement", ["low_annotation_agreement"]
        if str(shortcut_report.get("status") or "").startswith("not_run"):
            return "partial_waiting_for_adjudication", ["waiting_for_frozen_labels_before_shortcut_audit"]
        if shortcut_report.get("status") == "blocked_dataset_shortcut":
            return "blocked_dataset_shortcut", ["dataset_shortcut"]
        return "completed_pilot_ready_for_scale", blockers

    @staticmethod
    def _raw_agreement(values: list[tuple[Any, Any]]) -> float | None:
        if not values:
            return None
        return round(sum(left == right for left, right in values) / len(values), 4)

    @staticmethod
    def _cohen_kappa(values: list[tuple[Any, Any]]) -> float | None:
        if not values:
            return None
        categories = sorted({item for pair in values for item in pair}, key=str)
        if len(categories) < 2:
            return 1.0
        first_counts = Counter(left for left, _ in values)
        second_counts = Counter(right for _, right in values)
        po = sum(left == right for left, right in values) / len(values)
        pe = sum(
            (first_counts[category] / len(values)) * (second_counts[category] / len(values))
            for category in categories
        )
        if pe == 1.0:
            return 1.0 if po == 1.0 else 0.0
        return round((po - pe) / (1 - pe), 4)

    @staticmethod
    def _annotator_bias(values: list[tuple[Any, Any]]) -> bool:
        if len(values) < 6:
            return False
        left_counts = Counter(left for left, _ in values)
        right_counts = Counter(right for _, right in values)
        total = len(values)
        return any(count / total >= 0.90 for count in left_counts.values()) != any(count / total >= 0.90 for count in right_counts.values())

    @staticmethod
    def _span_overlap(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> float:
        left_text = set(_normalize(span.get("text")) for span in left if span.get("text"))
        right_text = set(_normalize(span.get("text")) for span in right if span.get("text"))
        if not left_text or not right_text:
            return 0.0
        return len(left_text & right_text) / len(left_text | right_text)

    @staticmethod
    def _uncertain_agreement(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float | None:
        if not pairs:
            return None
        values = []
        uncertain_values = {"uncertain", "unknown"}
        for left, right in pairs:
            for field in LABEL_FIELDS:
                values.append((left.get(field) in uncertain_values, right.get(field) in uncertain_values))
        return RagV7HumanPilotService._raw_agreement(values)


rag_v7_human_pilot_service = RagV7HumanPilotService()
