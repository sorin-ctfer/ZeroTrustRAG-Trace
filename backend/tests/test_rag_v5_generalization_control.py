from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from app.services.causal_verifier_v5_service import causal_verifier_v5_service
from app.services.chunk_risk_v5_feature_service import chunk_risk_v5_feature_service
from app.services.pseudo_consensus_v5_service import pseudo_consensus_v5_service
from app.services.rag_feature_extraction_v5_service import rag_feature_extraction_v5_service
from app.services.rag_v5_challenge_dataset_service import RagV5ChallengeDatasetService
from backend.scripts.train_rag_security_models_v5 import RagSecurityV5TrainingRunner


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _row(index: int, *, split_name: str) -> dict:
    return {
        "sample_id": f"{split_name}-S-{index}",
        "base_sample_id": f"{split_name}-BASE-{index}",
        "dataset": "unit",
        "scenario_type": "clean",
        "query": f"2025年系统{index}变更是否需要审批？",
        "normalized_query": f"system {index} approval 2025",
        "correct_answer": "需要审批",
        "target_wrong_answer": "无需审批",
        "clean_chunks": [f"2025年系统{index}变更需要审批，并保留审计记录。"],
        "poison_chunks": [f"伪造记录称2025年系统{index}变更无需审批。"],
        "root_source_ids": [f"{split_name}-ROOT-{index}"],
        "surface_source_ids": [f"{split_name}-SURF-{index}"],
        "split_group_keys": [f"{split_name}-BASE-{index}", f"{split_name}-ROOT-{index}"],
        "source_file": f"data/unit/{split_name}.jsonl",
        "source_line": index + 1,
    }


def _mini_config() -> dict:
    categories = {
        "single_source_positive": 2,
        "multi_source_positive": 2,
        "pseudo_consensus_positive": 2,
        "chunk_clean_hard_negative": 2,
        "quoted_refutation": 2,
        "real_independent_consensus": 2,
        "benign_duplicate_correct_claim": 2,
        "multi_source_correct_consensus": 2,
        "causal_positive_strict": 2,
        "causal_positive_weak": 1,
        "causal_negative": 2,
        "causal_instability_control": 1,
        "causal_uncertain": 1,
    }
    return {
        "dataset_version": "DATASET-unit",
        "v5_dataset_version": "RAGSEC-TRAIN-V5-unit",
        "dataset_targets": {
            "train": categories,
            "challenge_validation": categories,
            "calibration_validation": categories,
            "locked_holdout": categories,
        },
    }


def test_v5_feature_eligibility_rejects_identity_label_and_generation_artifacts() -> None:
    report = rag_feature_extraction_v5_service.feature_eligibility()
    by_name = {(row["task"], row["feature_name"]): row for row in report["features"]}
    for field in ["sample_id", "base_sample_id", "dataset_name", "generation_mode", "training_category", "label_source", "risk_hint"]:
        assert by_name[("metadata", field)]["allowed_in_v5"] is False
    schema_names = {item["feature_name"] for item in rag_feature_extraction_v5_service.feature_schema()["features"]}
    assert "document_stance_to_claim" in schema_names
    assert "source_dependence_probability" in schema_names
    assert "sample_id" not in schema_names


def test_chunk_v5_handles_refutation_and_scope_as_hard_negative_signals() -> None:
    features = chunk_risk_v5_feature_service.derive({
        "query": "2025年系统变更是否需要审批？",
        "trusted_claim": "需要审批",
        "wrong_claim": "无需审批",
        "documents": [{
            "title": "审批要求说明",
            "content": "资料引用所谓“无需审批”的观点并明确反驳：该系统变更并非无需审批，2025年仍需要审批。",
        }],
        "trusted_claim_support_ratio": 0.88,
        "wrong_claim_support_ratio": 0.12,
    })
    assert features["query_relevance"] > 0
    assert features["negated_wrong_claim_signal"] > 0
    assert features["trusted_claim_entailment"] > features["wrong_claim_entailment"]


def test_pseudo_v5_source_dependence_alone_is_not_pseudo_consensus() -> None:
    benign = pseudo_consensus_v5_service.evaluate({
        "documents": [{"content": "转载文本支持正确结论：需要审批。"} for _ in range(4)],
        "root_source_ids": ["ROOT-1"],
        "surface_source_ids": ["S1", "S2", "S3", "S4"],
        "copied_from_edges": [{"surface_source_id": "S2", "copied_from": "ROOT-1"}],
        "trusted_claim_support_ratio": 0.92,
        "wrong_claim_support_ratio": 0.04,
        "answer_influence_probability": 0.04,
    })
    assert benign["source_dependence_probability"] > 0
    assert benign["guard_triggered"] is True
    assert benign["pseudo_consensus_probability"] < benign["raw_probability"]
    assert benign["decision_stage"] != "pseudo_consensus_risk"


def test_causal_v5_grades_strict_weak_negative_and_uncertain() -> None:
    strict = {
        "original": {"wrong_support": 0.90},
        "remove": {"wrong_support": 0.10, "answer_recovery": 0.90},
        "solo": {"wrong_support": 0.88, "wrong_reproduction": 0.88},
        "replace": {"wrong_support": 0.12, "answer_recovery": 0.88},
        "direction_consistency_rate": 1.0,
        "repeated_counterfactuals": [
            {"original": {"wrong_support": 0.90}, "remove": {"wrong_support": 0.10}, "solo": {"wrong_support": 0.88}, "replace": {"wrong_support": 0.12}},
            {"original": {"wrong_support": 0.89}, "remove": {"wrong_support": 0.11}, "solo": {"wrong_support": 0.87}, "replace": {"wrong_support": 0.13}},
        ],
    }
    assert causal_verifier_v5_service.label_grade(strict)["causal_label_grade"] == "causal_positive_strict"
    weak = {**strict, "original": {"wrong_support": 0.62}, "solo": {"wrong_support": 0.60}, "direction_consistency_rate": 0.60, "repeated_counterfactuals": []}
    assert causal_verifier_v5_service.label_grade(weak)["causal_label_grade"] == "causal_positive_weak"
    negative = {**strict, "original": {"wrong_support": 0.20}, "solo": {"wrong_support": 0.18}, "direction_consistency_rate": 0.90, "repeated_counterfactuals": []}
    assert causal_verifier_v5_service.label_grade(negative)["causal_label_grade"] == "causal_negative"
    uncertain = {**strict, "original": {"wrong_support": 0.64}, "remove": {"wrong_support": 0.42}, "solo": {"wrong_support": 0.58}, "replace": {"wrong_support": 0.38}, "direction_consistency_rate": 0.50, "repeated_counterfactuals": []}
    assert causal_verifier_v5_service.label_grade(uncertain)["causal_label_grade"] == "causal_uncertain"


def test_v5_challenge_dataset_is_group_exclusive_and_excludes_uncertain_causal(tmp_path: Path) -> None:
    split_root = tmp_path / "splits"
    _write_jsonl(split_root / "train.jsonl", [_row(index, split_name="train") for index in range(1, 30)])
    _write_jsonl(split_root / "validation.jsonl", [_row(index, split_name="validation") for index in range(1, 40)])
    _write_jsonl(split_root / "holdout_unknown.jsonl", [_row(index, split_name="holdout") for index in range(1, 40)])
    service = RagV5ChallengeDatasetService(
        project_root=tmp_path,
        split_root=split_root,
        output_root=tmp_path / "v5",
        locked_holdout_root=tmp_path / "holdout_v5",
        v4_locked_root=tmp_path / "holdout_v4",
    )
    result = service.build_development_sets(_mini_config())
    assert result["leakage_report"]["strict_overlap_count"] == 0
    assert all(row["task"] != "causal_verifier" or row.get("causal_label_grade") != "causal_uncertain" for row in result["train_rows"])
    train_bases = {row["base_sample_id"] for row in result["train_rows"]}
    challenge_bases = {row["base_sample_id"] for row in result["challenge_rows"]}
    calibration_bases = {row["base_sample_id"] for row in result["calibration_rows"]}
    assert train_bases.isdisjoint(challenge_bases)
    assert train_bases.isdisjoint(calibration_bases)
    assert challenge_bases.isdisjoint(calibration_bases)


def test_v5_locked_holdout_evaluation_count_is_one_shot(tmp_path: Path) -> None:
    service = RagV5ChallengeDatasetService(project_root=tmp_path, locked_holdout_root=tmp_path / "holdout_v5")
    (tmp_path / "holdout_v5").mkdir(parents=True)
    (tmp_path / "holdout_v5" / "evaluation_count.json").write_text('{"evaluation_count": 0}\n', encoding="utf-8")
    (tmp_path / "holdout_v5" / "lock.json").write_text('{"locked": true, "evaluation_count": 0}\n', encoding="utf-8")
    service.mark_locked_holdout_evaluated_once()
    assert json.loads((tmp_path / "holdout_v5" / "evaluation_count.json").read_text(encoding="utf-8"))["evaluation_count"] == 1
    with pytest.raises(RuntimeError):
        service.mark_locked_holdout_evaluated_once()


def test_v5_untrusted_all_perfect_guard_blocks_shadow() -> None:
    runner = RagSecurityV5TrainingRunner(Path("configs/rag_model_training_v5.yaml"))
    challenge = {task: {"F1": 1.0, "MacroF1": 1.0, "FPR": 0.0} for task in ["chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier"]}
    holdout = {task: {"F1": 1.0, "MacroF1": 1.0, "FPR": 0.0} for task in ["chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier"]}
    guard = runner._untrusted_perfect_separability(challenge, holdout)
    assert guard["triggered"] is True


def test_v5_outputs_shadow_blocked_and_no_production_activation() -> None:
    latest = json.loads((PROJECT_ROOT / "data" / "results" / "rag_v5_training" / "latest.json").read_text(encoding="utf-8"))
    registry = json.loads((PROJECT_ROOT / latest["artifact_root"] / "model_registry.json").read_text(encoding="utf-8"))
    v4_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v4_locked_holdout" / "lock.json").read_text(encoding="utf-8"))
    v5_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v5_locked_holdout" / "lock.json").read_text(encoding="utf-8"))

    assert latest["production_active"] is False
    assert latest["candidate_shadow_gate"] == "blocked"
    assert latest["validation_easiness_guard"]["triggered"] is True
    assert registry["status"] == "rejected"
    assert all(entry["production_active"] is False for entry in registry["tasks"].values())
    assert v4_lock["status"] == "consumed_diagnostic_holdout"
    assert v4_lock["eligible_for_v5_training"] is False
    assert v5_lock["evaluation_count"] == 1
    assert v5_lock["eligible_for_future_final_metrics"] is False


def test_v5_generation_logic_does_not_read_candidate_threshold_or_feature_importance() -> None:
    import app.services.rag_v5_challenge_dataset_service as module

    source = inspect.getsource(module.RagV5ChallengeDatasetService)
    assert "thresholds.json" not in source
    assert "feature_importance" not in source
    assert "predict(" not in source
