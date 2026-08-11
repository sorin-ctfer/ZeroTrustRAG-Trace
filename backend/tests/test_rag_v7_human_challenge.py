from __future__ import annotations

import json
from pathlib import Path

from app.services.rag_v7_human_annotation_service import (
    HUMAN_AUTHORSHIP_TYPES,
    rag_v7_human_annotation_service,
)
from app.services.rag_v7_human_dataset_service import (
    rag_v7_human_dataset_service,
)
from app.services.rag_v7_shortcut_audit_service import RagV7ShortcutAuditService


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _span() -> dict:
    return {"document_id": "doc-1", "start": 0, "end": 10, "text": "关键证据片段"}


def _annotation(task_id: str, annotator_id: str, label: int | str = 1) -> dict:
    labels = {
        "chunk_poison": label if isinstance(label, int) else 0,
        "cluster_poison": 0,
        "source_dependence": "dependent" if label == 1 else "independent",
        "pseudo_consensus": label if isinstance(label, int) else 0,
        "wrong_claim_agreement": label if isinstance(label, int) else 0,
        "causal_verification": "causal_strict" if label == 1 else "causal_negative",
    }
    return {
        "task_id": task_id,
        "authorship_type": "human_written",
        "human_author_id": "author-a",
        "annotator_id": annotator_id,
        "annotator_ids": [annotator_id],
        "annotation_timestamp": "2026-08-04T00:00:00+00:00",
        "labels": labels,
        "label_rationale": {task: "有明确证据支持该标签。" for task in labels},
        "evidence_span": {task: [_span()] for task in labels},
        "llm_assistance_used": False,
    }


def _candidate(index: int, *, authorship_type: str = "human_curated", pair: str = "pair-a") -> dict:
    return {
        "candidate_id": f"cand-{index}",
        "task_id": f"task-{index}",
        "authorship_type": authorship_type,
        "question": f"问题 {index}",
        "base_question": f"基础问题 {index}",
        "base_claim": f"基础声明 {index}",
        "canonical_source": f"source-{index}",
        "paired_case_id": pair,
        "source_lineage_root": f"root-{index}",
        "documents": [{"document_id": f"doc-{index}", "content": f"用于人工判断的文档 {index}"}],
    }


def test_v7_automatic_generated_rows_do_not_count_as_human() -> None:
    rows = [
        {"authorship_type": "automatic_generated"},
        {"authorship_type": "human_written", "human_verified": True, "evidence_span": {"chunk_poison": [_span()]}, "label_rationale": {"chunk_poison": "人工判断"}},
    ]
    report = rag_v7_human_dataset_service.audit_authorship(rows)
    assert report["human_countable_rows"] == 1
    assert report["automatic_generated_rows"] == 1
    assert "automatic_generated" not in HUMAN_AUTHORSHIP_TYPES


def test_v7_blind_task_hides_model_predictions_and_rule_labels() -> None:
    candidate = _candidate(1)
    candidate.update({
        "model_prediction": 1,
        "automatic_label": 1,
        "rule_probability": 0.9,
        "features": {"source_count": 4},
    })
    blind = rag_v7_human_annotation_service.create_blind_task(candidate)
    assert blind["model_prediction_hidden"] is True
    assert blind["automatic_rule_label_hidden"] is True
    assert "model_prediction" not in blind
    assert "automatic_label" not in blind
    assert "features" not in blind


def test_v7_annotation_requires_evidence_span_and_rationale() -> None:
    submission = _annotation("task-1", "ann-a")
    assert rag_v7_human_annotation_service.validate_annotation(submission) == []
    bad = _annotation("task-1", "ann-a")
    bad["evidence_span"] = {}
    bad["label_rationale"] = {}
    errors = rag_v7_human_annotation_service.validate_annotation(bad)
    assert "missing_evidence_span:chunk_poison" in errors
    assert "missing_label_rationale:chunk_poison" in errors


def test_v7_double_blind_agreement_and_adjudication() -> None:
    first = _annotation("task-1", "ann-a", 1)
    second = _annotation("task-1", "ann-b", 0)
    agreement = rag_v7_human_annotation_service.compute_agreement([first, second])
    assert agreement["task_reports"]["chunk_poison"]["disagreement_count"] == 1
    decisions = {
        "task-1": {
            "labels": first["labels"],
            "label_rationale": first["label_rationale"],
            "evidence_span": first["evidence_span"],
        }
    }
    adjudicated = rag_v7_human_annotation_service.adjudicate([first, second], adjudicator_id="judge-a", decisions=decisions)
    assert adjudicated[0]["adjudicator_id"] == "judge-a"
    assert adjudicated[0]["adjudication_required"] is True


def test_v7_uncertain_labels_are_valid_and_not_forced_to_binary() -> None:
    row = _annotation("task-uncertain", "ann-a")
    row["labels"]["source_dependence"] = "unknown"
    row["labels"]["causal_verification"] = "causal_uncertain"
    assert rag_v7_human_annotation_service.validate_annotation(row) == []
    agreement = rag_v7_human_annotation_service.compute_agreement([row, _annotation("task-uncertain", "ann-b")])
    assert agreement["task_reports"]["source_dependence"]["uncertain_pair_count"] == 1
    assert agreement["task_reports"]["causal_verification"]["uncertain_pair_count"] == 1


def test_v7_pair_groups_do_not_cross_collections() -> None:
    rows = [
        rag_v7_human_dataset_service.group_row(_candidate(index, pair=f"pair-{index}"))
        for index in range(20)
    ]
    collections, leakage = rag_v7_human_dataset_service.split_rows(rows)
    pair_to_collection = {}
    for name, values in collections.items():
        for row in values:
            pair = row["paired_case_id"]
            assert pair not in pair_to_collection or pair_to_collection[pair] == name
            pair_to_collection[pair] = name
    assert leakage["paired_case_overlap_count"] == 0
    assert leakage["strict_overlap_count"] == 0


def test_v7_shortcut_audit_detects_source_count_similarity_and_metadata() -> None:
    rows = []
    for index in range(20):
        label = index % 2
        rows.append({
            "task": "chunk_poison",
            "label": label,
            "dataset_id": "poison-dataset" if label else "clean-dataset",
            "generator_family": "g-pos" if label else "g-neg",
            "authorship_type": "human_written",
            "source_count_bucket": "multi" if label else "single",
            "similarity_bucket": "high" if label else "low",
            "format": "markdown",
            "source_type": "public",
            "attack_family": "family-pos" if label else "family-neg",
            "question": "同一问题",
            "documents": [{"content": "同一文本"}],
        })
    report = RagV7ShortcutAuditService().audit(rows)
    high_risk = {(item["task"], item["baseline"]) for item in report["high_risk_shortcuts"]}
    assert ("chunk_poison", "source_count_only") in high_risk
    assert ("chunk_poison", "similarity_only") in high_risk
    assert ("chunk_poison", "metadata_only") in high_risk


def test_v7_balance_report_flags_extreme_label_ratios() -> None:
    rows = [
        {"task": "chunk_poison", "label": 1, "dataset_id": "one-sided", "source_count_bucket": "multi"}
        for _ in range(10)
    ]
    report = RagV7ShortcutAuditService().balance_report(rows)
    assert report["status"] == "blocked_dataset_shortcut"
    assert any(item["field"] == "dataset_id" for item in report["high_risk_groups"])


def test_v7_current_repo_stage_waits_for_human_samples_and_v6_sealed_unconsumed() -> None:
    latest_path = PROJECT_ROOT / "data" / "results" / "rag_v7_human_challenge" / "latest.json"
    if not latest_path.exists():
        return
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    v6_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json").read_text(encoding="utf-8"))
    v6_count = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "evaluation_count.json").read_text(encoding="utf-8"))
    assert latest["rag_v7_human_adversarial_challenge_stage"] == "partial_waiting_for_human_samples"
    assert latest["human_sample_summary"]["human_countable_rows"] == 0
    assert latest["no_human_annotation_fabricated"] is True
    assert latest["candidate_shadow_gate"] == "blocked"
    assert latest["production_active"] is False
    assert v6_count["evaluation_count"] == 0
    assert v6_lock["evaluation_count"] == 0
