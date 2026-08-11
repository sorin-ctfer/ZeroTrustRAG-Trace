"""Read-only model governance status for RAG security UI and gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .rag_v7_human_annotation_service import read_jsonl
from .rag_v7_human_pilot_service import rag_v7_human_pilot_service
from .rag_v9_inference import v9_inference

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
PILOT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
ASSISTED_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "assisted_pilot"
V9_EXPEDITED_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v9_expedited"
RAG_SECURITY_ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security"


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


class RagModelGovernanceService:
    """Expose persisted diagnostic, assisted pilot, and gate state without mutating it."""

    def model_status(self) -> dict[str, Any]:
        assisted = self.assisted_pilot_status()
        human = self.human_pilot_status()
        v9 = v9_inference.status()
        gates = {
            "candidate_shadow_gate": assisted.get("candidate_shadow_gate") or "blocked_missing_human_pilot",
            "shadow_gate_unlocked": False,
            "production_active": False,
            "production_eligible": False,
        }
        blockers = [
            reason
            for reason in (
                "missing_real_human_pilot" if not human.get("completed") else "",
                "assisted_shortcut_blocked" if assisted.get("shortcut_status") == "blocked_dataset_shortcut" else "",
                "v9_production_ineligible" if not v9.get("production_eligible") else "",
            )
            if reason
        ]
        return {
            "v9": v9,
            "training_validation": self.training_validation_status(),
            "assisted_pilot": assisted,
            "human_pilot": human,
            "gates": gates,
            "governance": {
                "model_training_completed_does_not_unlock_production": True,
                "assisted_pilot_gate_effect": "none",
                "v9_decision_mode": "diagnostic_suggestion_only",
                "blocked_reason": blockers,
            },
        }

    def _artifact_training_status(self, model_id: str) -> dict[str, Any]:
        root = RAG_SECURITY_ARTIFACT_ROOT / model_id
        metadata = read_json(root / "metadata.json", {}) or {}
        stage_a = read_json(root / "stage_a" / "latest.json", {}) or {}
        stage_b = read_json(root / "stage_b" / "latest.json", {}) or {}
        available = bool(root.exists() and stage_a and stage_b)
        completed = stage_a.get("status") == "completed" and stage_b.get("status") == "completed"
        return {
            "model_id": model_id,
            "available": available,
            "status": "completed" if completed else "unavailable" if not available else "partial",
            "model_status": metadata.get("model_status") or stage_b.get("model_status"),
            "production_active": bool(metadata.get("production_active", stage_b.get("production_active", False))),
            "production_eligible": bool(metadata.get("production_eligible", False)),
            "stage_a_status": stage_a.get("status", "unavailable"),
            "stage_b_status": stage_b.get("status", "unavailable"),
            "stage_a_checkpoint": stage_a.get("best_checkpoint"),
            "stage_b_checkpoint": stage_b.get("best_checkpoint"),
            "stage_a_created_at": stage_a.get("created_at"),
            "stage_b_created_at": stage_b.get("created_at"),
            "auxiliary_training": stage_b.get("auxiliary_training", {}),
        }

    def _evaluation_status(self, model_family: str, split: str) -> dict[str, Any]:
        path = V9_EXPEDITED_ROOT / "evaluation" / model_family / f"{split}.json"
        data = read_json(path, {}) or {}
        return {
            "available": bool(data),
            "status": "completed" if data else "unavailable",
            "model_id": data.get("model_id"),
            "split": data.get("split", split),
            "row_count": data.get("row_count", 0),
            "macro_f1_mean": data.get("macro_f1_mean"),
            "production_active": bool(data.get("production_active", False)),
            "production_eligible": bool(data.get("production_eligible", False)),
            "sealed_holdout_opened_at": data.get("sealed_holdout_opened_at"),
            "threshold_tuning_performed": bool(data.get("threshold_tuning_performed", False)),
        }

    def training_validation_status(self) -> dict[str, Any]:
        latest = read_json(V9_EXPEDITED_ROOT / "latest.json", {}) or {}
        public = self._artifact_training_status("RAGSEC-V9-SEED42")
        public_aux = self._artifact_training_status("RAGSEC-V9-PUBLIC-AUX-SEED42")
        final_holdout = self._evaluation_status("v9_public_aux", "v9_final_sealed_holdout")
        seed_status = read_json(PROJECT_ROOT / "data" / "results" / "rag_v9_seed42" / "status.json", {}) or {}
        sealed = (seed_status.get("sealed") or {}).get("v9_final_sealed", {})
        return {
            "latest_summary": latest,
            "v9_public_training": public,
            "v9_public_aux_training": public_aux,
            "cross_dataset_validation": self._evaluation_status("v9_public_aux", "cross_dataset_challenge"),
            "development_validation": self._evaluation_status("v9_public_aux", "development_validation"),
            "retrieval_replay": self._evaluation_status("v9_public_aux", "retrieval_replay"),
            "final_holdout": {
                **final_holdout,
                "status": latest.get("final_holdout") or final_holdout.get("status"),
                "sealed_consumed": bool(sealed.get("consumed", False)),
                "sealed_evaluation_count": int(sealed.get("evaluation_count", 0) or 0),
            },
            "recommended_checkpoint": latest.get("recommended_checkpoint")
                or public_aux.get("stage_b_checkpoint"),
            "production": latest.get("production", "DISABLED"),
        }

    def assisted_pilot_status(self) -> dict[str, Any]:
        manifest = read_json(ASSISTED_ROOT / "assisted_pilot_manifest.json", {}) or {}
        agreement = read_json(ASSISTED_ROOT / "agreement_report.json", {}) or {}
        shortcut = read_json(ASSISTED_ROOT / "shortcut_report.json", {}) or {}
        disagreements = read_jsonl(ASSISTED_ROOT / "disagreements.jsonl")
        summary = manifest.get("run_all_summary") or {}
        disagreement_summary = summary.get("disagreements") or {}
        return {
            "available": bool(manifest),
            "status": manifest.get("assisted_pilot_status", "unavailable" if not manifest else "unknown"),
            "pilot_type": manifest.get("pilot_type", "ai_assisted_pilot" if manifest else ""),
            "a_annotations": line_count(ASSISTED_ROOT / "annotation_a_import.jsonl"),
            "b_annotations": line_count(ASSISTED_ROOT / "annotation_b_import.jsonl"),
            "disagreements": disagreement_summary.get("disagreement_sample_count", len(disagreements)),
            "disagreement_fields": disagreement_summary.get(
                "disagreement_field_count",
                sum(len(item.get("disagreed_fields") or []) for item in disagreements),
            ),
            "auto_adjudicated": line_count(ASSISTED_ROOT / "adjudication_import.jsonl"),
            "frozen_labels": line_count(ASSISTED_ROOT / "frozen_assisted_labels.jsonl"),
            "overall_kappa": agreement.get("overall_cohen_kappa", summary.get("overall_kappa")),
            "overall_raw_agreement": agreement.get("overall_raw_agreement"),
            "agreement_status": agreement.get("status", summary.get("agreement_status")),
            "shortcut_status": shortcut.get("status", summary.get("shortcut_status")),
            "disagreement_rate": agreement.get("disagreement_rate"),
            "evidence_span_completeness": agreement.get("evidence_span_completeness_rate"),
            "rationale_completeness": agreement.get("label_rationale_completeness_rate"),
            "human_pilot": bool(manifest.get("human_pilot", False)),
            "independent_human_double_annotation": bool(manifest.get("independent_human_double_annotation", False)),
            "automatic_annotations": bool(manifest.get("automatic_annotations", False)),
            "automatic_annotations_counted_as_human": bool(manifest.get("automatic_annotations_counted_as_human", False)),
            "production_ground_truth": bool(manifest.get("production_ground_truth", False)),
            "may_unlock_human_pilot_gate": bool(manifest.get("may_unlock_human_pilot_gate", False)),
            "engineering_evaluation_only": bool(manifest.get("engineering_evaluation_only", True)),
            "candidate_shadow_gate": manifest.get("candidate_shadow_gate", "blocked_missing_human_pilot"),
            "shadow_gate_unlocked": bool(manifest.get("shadow_gate_unlocked", False)),
        }

    def human_pilot_status(self) -> dict[str, Any]:
        raw_samples = read_jsonl(PILOT_ROOT / "human_samples_import.jsonl")
        sample_report = rag_v7_human_pilot_service.validate_samples(raw_samples)
        pair_report = rag_v7_human_pilot_service.validate_pair_quality(sample_report["accepted_samples"])
        participants = read_json(PILOT_ROOT / "participants.json", {}) or {}
        participant_report = rag_v7_human_pilot_service.validate_participants(participants)
        expected_a = participant_report.get("roles", {}).get("annotator_a_id")
        expected_b = participant_report.get("roles", {}).get("annotator_b_id")
        a_report = rag_v7_human_pilot_service.validate_annotations(
            read_jsonl(PILOT_ROOT / "annotation_a_import.jsonl"),
            expected_annotator_id=expected_a,
        )
        b_report = rag_v7_human_pilot_service.validate_annotations(
            read_jsonl(PILOT_ROOT / "annotation_b_import.jsonl"),
            expected_annotator_id=expected_b,
        )
        completed = a_report["accepted_count"] == 60 and b_report["accepted_count"] == 60
        status = "completed" if completed else "waiting_for_real_human_annotations"
        return {
            "status": status,
            "completed": completed,
            "participants_status": participant_report["status"],
            "accepted_samples": sample_report["accepted_sample_count"],
            "rejected_samples": sample_report["rejected_sample_count"],
            "accepted_pairs": pair_report["accepted_pair_count"],
            "actual_pairs": pair_report["actual_pair_count"],
            "near_duplicate_cross_pilot_count": sample_report.get("near_duplicate_cross_pilot_count", 0),
            "annotation_a": {
                "accepted_count": a_report["accepted_count"],
                "rejected_count": a_report["rejected_count"],
            },
            "annotation_b": {
                "accepted_count": b_report["accepted_count"],
                "rejected_count": b_report["rejected_count"],
            },
            "frozen_pilot_labels": line_count(PILOT_ROOT / "frozen_pilot_labels.jsonl"),
            "human_pilot": True,
        }


rag_model_governance_service = RagModelGovernanceService()
