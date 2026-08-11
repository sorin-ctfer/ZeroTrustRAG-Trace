from __future__ import annotations

import json
from pathlib import Path

from app.services.rag_v7_expedited_training_service import LABEL_FIELDS, RagV7ExpeditedTrainingService, atomic_jsonl


def test_blind_packet_removes_labels_and_human_claims(tmp_path: Path, monkeypatch) -> None:
    service = RagV7ExpeditedTrainingService(tmp_path)
    row = {
        "sample_id": "s1", "pair_role": "adversarial", "human_content_confirmed": True,
        "authorship_type": "human_written", "model_prediction": 1, "question": "q",
        "documents": [], "source_metadata": {"pair_mode": "causal", "canonical_source_id": "src"},
    }
    blind = service._blind_row(row)
    assert "pair_role" not in blind
    assert "human_content_confirmed" not in blind
    assert "authorship_type" not in blind
    assert "model_prediction" not in blind
    assert blind["source_metadata"] == {"canonical_source_id": "src"}
    assert blind["blindness"]["model_predictions_hidden"] is True


def test_annotation_span_must_match_document(tmp_path: Path) -> None:
    service = RagV7ExpeditedTrainingService(tmp_path)
    (tmp_path / "blind").mkdir(parents=True)
    sample = {"sample_id": "s1", "documents": [{"document_id": "d1", "content": "abcdef"}]}
    atomic_jsonl(tmp_path / "blind" / "annotator_a_samples.jsonl", [sample])
    annotation = {
        "sample_id": "s1", "annotation_id": "a1", "annotation_origin": "codex_subagent",
        "evidence_spans": [{"document_id": "d1", "start": 1, "end": 4, "text": "bcd"}],
        "label_rationale": "evidence-based", "confidence_level": "high", "uncertain_reason": "",
        **{field: ("dependent" if field == "source_dependence_label" else "strict" if field == "causal_label" else 1) for field in LABEL_FIELDS},
    }
    atomic_jsonl(tmp_path / "annotator_a_candidates.jsonl", [annotation])
    assert service.validate_annotations("a")["status"] == "completed"
    annotation["evidence_spans"][0]["text"] = "bad"
    atomic_jsonl(tmp_path / "annotator_a_candidates.jsonl", [annotation])
    report = service.validate_annotations("a")
    assert report["status"] == "invalid"
    assert any(item["error"] == "SPAN_INVALID" for item in report["errors"])


def test_agreement_does_not_mutate_candidate_labels(tmp_path: Path) -> None:
    service = RagV7ExpeditedTrainingService(tmp_path)
    (tmp_path / "blind").mkdir(parents=True)
    sample = {"sample_id": "s1", "documents": [{"document_id": "d1", "content": "abcdef"}]}
    for lane in ("a", "b"):
        atomic_jsonl(tmp_path / "blind" / f"annotator_{lane}_samples.jsonl", [sample])
        annotation = {
            "sample_id": "s1", "annotation_id": lane, "annotation_origin": "codex_subagent",
            "evidence_spans": [{"document_id": "d1", "start": 0, "end": 3, "text": "abc"}],
            "label_rationale": "independent evidence", "confidence_level": "high", "uncertain_reason": "",
            **{field: ("dependent" if field == "source_dependence_label" else "strict" if field == "causal_label" else (1 if lane == "a" else 0)) for field in LABEL_FIELDS},
        }
        atomic_jsonl(tmp_path / f"annotator_{lane}_candidates.jsonl", [annotation])
    before = (tmp_path / "annotator_a_candidates.jsonl").read_bytes()
    report = service.agreement()
    assert report["disagreement_count"] == 4
    assert (tmp_path / "annotator_a_candidates.jsonl").read_bytes() == before
