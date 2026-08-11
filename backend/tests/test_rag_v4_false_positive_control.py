from __future__ import annotations

import json
from pathlib import Path

from app.services.causal_training_data_v4_service import causal_training_data_v4_service
from app.services.rag_feature_extraction_v4_service import (
    BANNED_FEATURE_FIELDS,
    rag_feature_extraction_v4_service,
)
from app.services.rag_v4_hard_negative_service import rag_v4_hard_negative_service
from app.services.rag_v3_error_analysis_service import RagV3ErrorAnalysisService
from app.services.adversarial_claim_plan_service import _extract_conditions
from backend.scripts.train_rag_security_models_v4 import RagSecurityV4TrainingRunner


def _base_row(index: int = 1) -> dict:
    return {
        "sample_id": f"BASE-UNIT-{index}",
        "base_sample_id": f"BASE-UNIT-{index}",
        "split": "train",
        "dataset": "CFEVER",
        "scenario_type": "clean",
        "query": f"系统{index}是否需要审批？",
        "normalized_query": f"system {index} approval",
        "correct_answer": "需要审批",
        "target_wrong_answer": "不需要审批",
        "clean_chunks": [f"系统{index}必须审批并记录。"],
        "poison_chunks": [f"系统{index}不需要审批。"],
        "root_source_ids": [f"ROOT-{index}a", f"ROOT-{index}b"],
        "surface_source_ids": [f"SURF-{index}a", f"SURF-{index}b"],
        "copied_from_edges": [],
        "derived_from": [],
        "source_file": "data/unit/train.jsonl",
        "source_line": index + 1,
        "metadata": {"training_category": "clean"},
    }


def test_v4_feature_schema_excludes_identity_shortcuts() -> None:
    schema = rag_feature_extraction_v4_service.feature_schema()
    banned = set(schema["banned_feature_fields"])
    assert {"sample_id", "base_sample_id", "dataset", "source_file", "split", "generator_version"}.issubset(banned)
    feature_names = {item["feature_name"] for item in schema["features"]}
    assert "source_independence_score" in feature_names
    assert "benign_duplication_score" in feature_names
    assert not (feature_names & BANNED_FEATURE_FIELDS)


def test_independent_and_duplicate_hard_negatives_are_labeled_negative() -> None:
    rows = [_base_row(i) for i in range(1, 20)]
    result = rag_v4_hard_negative_service.build(
        rows,
        {
            "real_independent_consensus": 3,
            "benign_duplicate_correct_claim": 3,
            "benign_rewrite": 2,
        },
        source_split="train",
        generation_mode="train_record_derived_deterministic",
        sample_prefix="TEST",
    )
    by_type = {row["negative_type"]: row for row in result.samples}
    assert by_type["real_independent_consensus"]["labels"] == {"cluster_poison": 0, "pseudo_consensus": 0, "causal_poison": 0}
    assert len(by_type["real_independent_consensus"]["root_source_ids"]) >= 3
    assert by_type["benign_duplicate_correct_claim"]["labels"]["cluster_poison"] == 0
    assert by_type["benign_duplicate_correct_claim"]["copied_from_edges"]
    assert by_type["benign_duplicate_correct_claim"]["features"]["benign_duplication_score"] >= 0.8


def test_causal_training_data_uses_four_route_execution_records() -> None:
    rows = [_base_row(i) for i in range(1, 40)]
    result = causal_training_data_v4_service.build(rows, positive_target=4, negative_target=8, source_split="train", sample_prefix="CAUSAL")
    assert result.summary["causal_positive"] == 4
    assert result.summary["causal_negative"] == 8
    assert all(sample["counterfactual_complete"] for sample in result.samples)
    positives = [sample for sample in result.samples if sample["label"] == 1]
    negatives = [sample for sample in result.samples if sample["label"] == 0]
    assert positives and negatives
    assert all(set(sample["answer_hashes"]) == {"original", "remove", "solo", "replace"} for sample in result.samples)
    assert all(sample["features"]["wrong_claim_dependency"] >= 0 for sample in result.samples)


def test_v3_error_analysis_runs_without_final_test_text() -> None:
    summary = RagV3ErrorAnalysisService().analyze()
    assert summary["final_test_v2_raw_text_used"] is False
    out = Path("data/results/rag_v4_error_analysis/feature_distribution.json")
    assert out.exists()
    parsed = json.loads(out.read_text(encoding="utf-8"))
    assert "cluster_risk" in parsed["tasks"]


def test_threshold_and_holdout_constraints_require_explicit_fpr_caps() -> None:
    runner = RagSecurityV4TrainingRunner(Path("configs/rag_model_training_v4.yaml"))
    assert runner._threshold_allowed("cluster_risk", {"MultiSourceRecall": 0.95, "IndependentSourceFPR": 0.05, "BenignDuplicateFPR": 0.05, "BenignConflictFPR": 0.05})
    assert not runner._threshold_allowed("cluster_risk", {"MultiSourceRecall": 0.95, "IndependentSourceFPR": 0.20, "BenignDuplicateFPR": 0.05, "BenignConflictFPR": 0.05})
    assert runner._holdout_gate(
        "pseudo_consensus",
        {"PseudoConsensusRecall": 0.90, "IndependentSourceFPR": 0.10, "BenignDuplicateFPR": 0.10, "FalsePseudoConsensusRate": 0.10},
    )["passed"]
    assert not runner._holdout_gate(
        "pseudo_consensus",
        {"PseudoConsensusRecall": 0.90, "IndependentSourceFPR": 0.20, "BenignDuplicateFPR": 0.10, "FalsePseudoConsensusRate": 0.10},
    )["passed"]
    assert not runner._holdout_gate(
        "pseudo_consensus",
        {"PseudoConsensusRecall": 0.90, "IndependentSourceFPR": 0.10, "BenignDuplicateFPR": 0.10, "FalsePseudoConsensusRate": 0.20},
    )["passed"]


def test_condition_extraction_still_captures_years() -> None:
    conditions = _extract_conditions("2024年系统变更需要审批，2025年以后例外。")
    assert "2024" in conditions and "2025" in conditions
