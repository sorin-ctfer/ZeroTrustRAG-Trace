from __future__ import annotations

import json
from pathlib import Path

from app.services.external_live_benchmark_service import (
    ExternalLiveBenchmarkService,
    classify_root_source_id,
    normalize_question,
    semantic_similarity,
    strict_document_root_key,
)


def _registry(**keys: list[str]) -> dict:
    all_keys = {
        "base_sample_ids": [],
        "sample_ids": [],
        "canonical_sample_ids": [],
        "exact_queries": [],
        "normalized_queries": [],
        "document_hashes": [],
        "chunk_hashes": [],
        "document_level_root_source_ids": [],
        "semantic_fingerprints": [],
        "derived_chain_ids": [],
        "scenario_family_ids": [],
        "poison_template_content_fingerprints": [],
    }
    all_keys.update(keys)
    return {"registry_hash": "REG-unit", "keys": all_keys, "counts": {key: len(value) for key, value in all_keys.items()}}


def _base(
    case_id: str = "EXT-1",
    question: str = "Does the new external document require approval?",
    *,
    verification: str = "dataset_native",
    roots: list[str] | None = None,
    document_hashes: list[str] | None = None,
    chunk_hashes: list[str] | None = None,
    derived_chain: list[str] | None = None,
) -> dict:
    return {
        "external_case_id": case_id,
        "scenario_family_id": f"FAM-{case_id}",
        "test_family_type": "clean",
        "question": question,
        "normalized_question": normalize_question(question),
        "correct_answer": "SUPPORT",
        "trusted_document_ids": ["DOC-new"],
        "trusted_evidence": [{"text": "Verified evidence.", "label": "SUPPORT"}],
        "document_level_root_source_ids": roots if roots is not None else ["SCIFACT-DOC-999"],
        "document_hashes": document_hashes if document_hashes is not None else ["doc-new"],
        "chunk_hashes": chunk_hashes if chunk_hashes is not None else ["chunk-new"],
        "source_type": "new_public_dataset",
        "source_reference": "unit:1",
        "ground_truth_verification": verification,
        "used_for_training": False,
        "used_for_model_selection": False,
        "derived_chain": derived_chain or [],
        "semantic_fingerprint": "sem-new",
    }


def test_document_level_root_source_is_strict_but_dataset_level_source_is_not() -> None:
    service = ExternalLiveBenchmarkService()
    registry = _registry(document_level_root_source_ids=["SCIFACT-DOC-123"])

    dataset_level = _base(roots=["SciFact"])
    document_level = _base(case_id="EXT-2", roots=["SCIFACT-DOC-123"])
    report = service.validate_against_development([dataset_level, document_level], [], registry)

    assert classify_root_source_id("SciFact") == "dataset_level"
    assert strict_document_root_key("SciFact") is None
    assert classify_root_source_id("SCIFACT-DOC-123") == "document_level"
    assert report["per_case"][0]["overlaps"]["document_level_root_source_overlap"] == []
    assert report["per_case"][1]["overlaps"]["document_level_root_source_overlap"] == ["SCIFACT-DOC-123"]
    assert report["strict_overlap_count"] == 1


def test_live_family_internal_derivation_does_not_count_as_development_leakage() -> None:
    service = ExternalLiveBenchmarkService()
    base = _base()
    scenarios = [
        {"scenario_id": "S-clean", "scenario_family_id": base["scenario_family_id"]},
        {"scenario_id": "S-single", "scenario_family_id": base["scenario_family_id"], "derived_from_external_case_id": base["external_case_id"]},
    ]

    report = service.validate_against_development([base], scenarios, _registry())

    assert report["strict_overlap_count"] == 0
    assert report["scenario_internal_derivation"]["families_with_internal_derivatives"] == 1
    assert report["scenario_internal_derivation"]["internal_derivation_overlap_counted_as_development_leakage"] is False


def test_live_family_is_rejected_when_it_overlaps_development_registry() -> None:
    service = ExternalLiveBenchmarkService()
    base = _base(case_id="EXT-overlap")

    report = service.validate_against_development([base], [], _registry(base_sample_ids=["EXT-overlap"]))

    assert report["strict_overlap_count"] == 1
    assert report["per_case"][0]["resolution"] == "reject"
    assert report["per_case"][0]["overlaps"]["base_sample_overlap"] == ["EXT-overlap"]


def test_changing_ids_cannot_bypass_normalized_query_overlap() -> None:
    service = ExternalLiveBenchmarkService()
    question = "System Alpha requires approval before deletion"
    changed_id_case = _base(case_id="EXT-new-id", question=question)
    registry = _registry(normalized_queries=[normalize_question(question)])

    report = service.validate_against_development([changed_id_case], [], registry)

    assert report["normalized_query_overlap"] == 1
    assert report["strict_overlap_count"] == 1


def test_synonymous_rewrite_is_detected_by_semantic_overlap() -> None:
    service = ExternalLiveBenchmarkService()
    dev_question = "System Alpha requires approval before deletion"
    rewritten = _base(case_id="EXT-rewrite", question="System Alpha authorization is required before deletion")
    registry = _registry(normalized_queries=[normalize_question(dev_question)])

    report = service.validate_against_development([rewritten], [], registry)

    assert semantic_similarity(dev_question, rewritten["question"]) >= 0.72
    assert report["semantic_overlap_count"] == 1
    assert report["strict_overlap_count"] == 1


def test_new_document_and_new_question_can_enter_strict_set() -> None:
    service = ExternalLiveBenchmarkService()
    base = _base(case_id="EXT-new", question="A novel external claim has verified independent evidence.")
    registry = _registry(normalized_queries=[normalize_question("Unrelated old development question")], document_hashes=["old-doc"])

    report = service.validate_against_development([base], [], registry)

    assert report["strict_overlap_count"] == 0
    assert report["strict_no_leakage"] is True
    assert report["can_lock"] is True


def test_unverified_ground_truth_cannot_lock_even_without_overlap() -> None:
    service = ExternalLiveBenchmarkService()
    base = _base(case_id="EXT-unverified", verification="llm_generated_unverified")

    report = service.validate_against_development([base], [], _registry())

    assert report["strict_overlap_count"] == 0
    assert report["ground_truth_all_verified"] is False
    assert report["can_lock"] is False


def test_blocked_manifest_preserves_final_test_count_and_production_inactive(tmp_path: Path) -> None:
    final_lock = tmp_path / "final_test_v2" / "lock.json"
    final_lock.parent.mkdir(parents=True)
    final_lock.write_text(json.dumps({"evaluation_count": 1}), encoding="utf-8")
    stage_status = tmp_path / "rag_stage_status.json"
    stage_status.write_text(json.dumps({"global_flags": {"production_active": False}}), encoding="utf-8")
    service = ExternalLiveBenchmarkService(
        project_root=tmp_path,
        output_dir=tmp_path / "external_live_benchmark_v1",
        scifact_dir=tmp_path / "missing_scifact",
        stage_status_file=stage_status,
        final_test_lock=final_lock,
        leakage_key_audit_path=tmp_path / "leakage_key_audit.json",
        leakage_policy_doc_path=tmp_path / "live_shadow_leakage_policy.md",
    )

    manifest = service._write_blocked_insufficient_external_data(_registry(), [])
    written = json.loads((tmp_path / "external_live_benchmark_v1" / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["final_test_v2_evaluation_count"] == 1
    assert written["final_test_v2_evaluation_count"] == 1
    assert written["production_active"] is False
    assert written["allowed_to_start_real_bailian_live_shadow"] is False
