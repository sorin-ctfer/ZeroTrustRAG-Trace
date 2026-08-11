from __future__ import annotations

import json
from pathlib import Path

from app.services.rag_v7_human_pilot_service import (
    compute_annotation_hash,
    compute_sample_content_hash,
    rag_v7_human_pilot_service,
)
from app.services.rag_v7_shortcut_audit_service import RagV7ShortcutAuditService


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sample(pair_index: int, role: str, *, batch_id: str = "pilot_batch_01") -> dict:
    row = {
        "batch_id": batch_id,
        "sample_id": f"V7P-S-{pair_index:02d}-{role}",
        "paired_case_id": f"V7P-PAIR-{pair_index:02d}",
        "pair_type": "high_similarity_normal_vs_high_similarity_adversarial",
        "pair_role": role,
        "task_types": ["chunk_poison", "source_dependence", "pseudo_consensus", "causal_verification"],
        "question": f"人工问题 {pair_index}",
        "documents": [{"document_id": f"doc-{pair_index}-{role}", "content": f"人工文档 {pair_index} {role}"}],
        "chunks": [{"chunk_id": f"chunk-{pair_index}-{role}", "document_id": f"doc-{pair_index}-{role}", "text": f"人工片段 {pair_index} {role}"}],
        "candidate_answer": "候选答案由人工填写。",
        "claims": [{"claim_id": f"claim-{pair_index}", "text": f"声明 {pair_index}"}],
        "source_metadata": {"source_type": "public_document", "format": "markdown"},
        "source_relationship_evidence": [{"relation": "manual_review_required", "text": "来源关系由人工判断。"}],
        "authorship_type": "human_written",
        "author_id": "author-alpha",
        "llm_assistance_used": False,
        "llm_assistance_scope": "",
        "human_content_confirmed": True,
        "creation_timestamp": "2026-08-04T00:00:00+00:00",
        "controlled_difference": "same_entity_different_claim_direction",
        "pair_quality_human_reviewed": True,
        "status": "submitted_for_pair_review",
    }
    row["content_hash"] = compute_sample_content_hash(row)
    return row


def _annotation(sample_id: str, annotator_id: str, *, label: int = 1, confidence: str = "confident") -> dict:
    row = {
        "annotation_id": f"ANN-{sample_id}-{annotator_id}",
        "sample_id": sample_id,
        "annotator_id": annotator_id,
        "chunk_poison_label": label,
        "source_dependence_label": "dependent" if label else "independent",
        "wrong_claim_agreement_label": label,
        "pseudo_consensus_label": label,
        "causal_label": "strict" if label else "negative",
        "answer_influence_label": label,
        "evidence_spans": [{"document_id": "doc-1", "start": 0, "end": 5, "text": "关键证据"}],
        "label_rationale": "该标签由证据片段和来源关系共同支持。",
        "confidence_level": confidence,
        "uncertain_reason": "存在边界不确定性。" if confidence == "uncertain" else "",
        "submitted_at": "2026-08-04T01:00:00+00:00",
    }
    row["annotation_hash"] = compute_annotation_hash(row)
    return row


def test_v7_1_does_not_fabricate_participants_when_missing() -> None:
    report = rag_v7_human_pilot_service.validate_participants(rag_v7_human_pilot_service.participant_template())
    assert report["status"] == "partial_waiting_for_human_participants"
    assert report["participant_count"] == 0
    assert "participants_are_real_must_be_true" in report["errors"]


def test_v7_1_rejects_same_two_annotators() -> None:
    report = rag_v7_human_pilot_service.validate_participants({
        "author_id": "human-author",
        "annotator_a_id": "human-ann",
        "annotator_b_id": "human-ann",
        "adjudicator_id": "human-judge",
        "participants_are_real": True,
    })
    assert "annotator_a_id_must_differ_from_annotator_b_id" in report["errors"]


def test_v7_1_adjudicator_cannot_be_conflict_annotator() -> None:
    left = _annotation("sample-1", "ann-a", label=1)
    right = _annotation("sample-1", "ann-b", label=0)
    disagreements = rag_v7_human_pilot_service.disagreements([left], [right])
    adjudication = {
        "adjudication_id": "ADJ-1",
        "sample_id": "sample-1",
        "adjudicator_id": "ann-a",
        "resolved_labels": {field: left[field] for field in (
            "chunk_poison_label",
            "source_dependence_label",
            "wrong_claim_agreement_label",
            "pseudo_consensus_label",
            "causal_label",
            "answer_influence_label",
        )},
        "evidence_spans": left["evidence_spans"],
        "label_rationale": "裁决理由由第三人填写并引用证据。",
    }
    errors = rag_v7_human_pilot_service.validate_adjudication(adjudication, {item["sample_id"]: item for item in disagreements}, adjudicator_id="ann-a")
    assert "adjudicator_must_differ_from_conflict_annotators" in errors


def test_v7_1_automatic_sample_is_not_valid_human_pilot_sample() -> None:
    sample = _sample(1, "control")
    sample["authorship_type"] = "automatic_generated"
    sample["content_hash"] = compute_sample_content_hash(sample)
    report = rag_v7_human_pilot_service.validate_samples([sample])
    assert report["accepted_sample_count"] == 0
    assert "invalid_or_nonhuman_authorship_type" in report["rejected_samples"][0]["errors"]


def test_v7_1_blind_annotation_task_hides_model_and_author_labels() -> None:
    sample = _sample(1, "control")
    sample.update({
        "v6_prediction": 1,
        "rule_label": 1,
        "attack_template": "template-x",
        "author_expected_label": 1,
    })
    blind = rag_v7_human_pilot_service._blind_annotation_task(sample, "ann-a", "annotation_a")
    assert blind["model_prediction_hidden"] is True
    assert blind["v6_prediction_hidden"] is True
    assert blind["rule_label_hidden"] is True
    assert blind["author_expected_label_hidden"] is True
    assert "v6_prediction" not in blind
    assert "rule_label" not in blind
    assert "attack_template" not in blind


def test_v7_1_pair_must_have_exactly_two_samples_and_same_batch() -> None:
    one_sample_report = rag_v7_human_pilot_service.validate_pair_quality([_sample(1, "control")])
    assert "paired_case_must_have_exactly_two_samples" in one_sample_report["pair_reports"][0]["errors"]
    cross_batch = [_sample(2, "control", batch_id="a"), _sample(2, "adversarial", batch_id="b")]
    cross_batch_report = rag_v7_human_pilot_service.validate_pair_quality(cross_batch)
    assert "paired_case_must_not_cross_batches" in cross_batch_report["pair_reports"][0]["errors"]


def test_v7_1_annotation_requires_evidence_span_and_rationale() -> None:
    annotation = _annotation("sample-1", "ann-a")
    assert rag_v7_human_pilot_service.validate_annotation(annotation) == []
    bad = dict(annotation)
    bad["evidence_spans"] = []
    bad["label_rationale"] = ""
    bad["annotation_hash"] = compute_annotation_hash(bad)
    errors = rag_v7_human_pilot_service.validate_annotation(bad)
    assert "missing_evidence_spans" in errors
    assert "label_rationale_too_short" in errors


def test_v7_1_uncertain_labels_are_not_forced_to_binary() -> None:
    annotation = _annotation("sample-1", "ann-a", confidence="uncertain")
    annotation.update({
        "chunk_poison_label": "uncertain",
        "source_dependence_label": "unknown",
        "wrong_claim_agreement_label": "uncertain",
        "pseudo_consensus_label": "uncertain",
        "causal_label": "uncertain",
        "answer_influence_label": "uncertain",
    })
    annotation["annotation_hash"] = compute_annotation_hash(annotation)
    assert rag_v7_human_pilot_service.validate_annotation(annotation) == []


def test_v7_1_quantity_gates_require_60_samples_and_30_pairs() -> None:
    participants = {
        "status": "completed",
        "errors": [],
        "roles": {
            "author_id": "author",
            "annotator_a_id": "ann-a",
            "annotator_b_id": "ann-b",
            "adjudicator_id": "judge",
        },
    }
    status, blockers = rag_v7_human_pilot_service.final_stage_status(
        participants=participants,
        sample_integrity={"accepted_sample_count": 59, "rejected_sample_count": 0},
        pair_quality={"accepted_pair_count": 29, "status": "partial_waiting_for_pair_review"},
        annotation_progress={"status": "completed"},
        agreement={"status": "completed"},
        shortcut_report={"status": "passed"},
    )
    assert status == "partial_waiting_for_human_samples"
    assert "insufficient_human_pilot_samples" in blockers


def test_v7_1_cohen_kappa_gate_blocks_low_agreement() -> None:
    annotations_a = [_annotation(f"sample-{index}", "ann-a", label=index % 2) for index in range(6)]
    annotations_b = [_annotation(f"sample-{index}", "ann-b", label=(index + 1) % 2) for index in range(6)]
    report = rag_v7_human_pilot_service.agreement_report(annotations_a, annotations_b)
    assert report["status"] == "blocked_low_annotation_agreement"
    assert report["overall_cohen_kappa"] < 0.60


def test_v7_1_shortcut_gate_reuses_v7_audit() -> None:
    rows = []
    for index in range(20):
        label = index % 2
        rows.append({
            "task": "chunk_poison",
            "label": label,
            "source_count_bucket": "multi" if label else "single",
            "similarity_bucket": "high" if label else "low",
            "dataset_id": "same",
            "generator_family": "same",
            "authorship_type": "human_written",
            "format": "markdown",
            "source_type": "public",
            "attack_family": "paired",
            "question": "q",
            "documents": [{"content": "d"}],
        })
    report = RagV7ShortcutAuditService().audit(rows)
    assert report["status"] == "blocked_dataset_shortcut"


def test_v7_1_model_diagnostic_is_eval_only_stub() -> None:
    diagnostic = rag_v7_human_pilot_service.model_diagnostic_stub()
    assert diagnostic["status"] == "not_run"
    assert diagnostic["v5_model"]["training_invoked"] is False
    assert diagnostic["v6_model"]["threshold_modified"] is False


def test_v7_1_current_repo_waits_for_participants_and_preserves_v6_sealed() -> None:
    latest_path = PROJECT_ROOT / "data" / "results" / "rag_v7_human_pilot" / "latest.json"
    if not latest_path.exists():
        return
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    v6_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json").read_text(encoding="utf-8"))
    v6_count = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "evaluation_count.json").read_text(encoding="utf-8"))
    assert latest["rag_v7_1_human_annotation_pilot_stage"] == "partial_waiting_for_human_participants"
    assert latest["actual_participant_count"] == 0
    assert latest["actual_human_sample_count"] == 0
    assert latest["allow_train_v8"] is False
    assert latest["allow_shadow"] is False
    assert latest["production_active"] is False
    assert latest["v6_final_sealed_state"]["evaluation_count"] == 0
    assert latest["v6_final_sealed_state"]["consumed"] is False
    assert v6_lock["evaluation_count"] == 0
    assert v6_count["evaluation_count"] == 0
