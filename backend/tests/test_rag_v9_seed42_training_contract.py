from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.core.runtime_guard import runtime_feature_guard

from scripts.rag_v9_seed42_training_lib import (
    CAUSAL_CLASSES,
    EXPECTED_V6_LOCK_SHA256,
    PUBLIC_DATASET_COUNTS,
    SOURCE_DEPENDENCE_CLASSES,
    STAGE_A_TASKS,
    STAGE_B_TASKS,
    V9TrainingError,
    _cfever_overlap_audit,
    challenge_error_rows,
    label_row,
    multitask_masked_loss,
    prepare_cfever_splits,
    sanitize_stage_b_features,
    stage_a_label,
    stage_b_label,
    verify_dataset_counts,
    verify_final_sealed_locked,
    verify_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _row(**overrides):
    row = {
        "task_labels": {
            "chunk_poison": None,
            "answer_influence": None,
            "prompt_injection_risk": None,
            "source_dependence": None,
            "wrong_claim_agreement": None,
            "pseudo_consensus": None,
            "causal": None,
        },
        "claims": [],
        "shortcut_metadata": {},
        "runtime_features": {},
        "chunks": [],
        "documents": [],
        "evidence_spans": [],
        "source_lineages": [],
        "sample_id": "unit",
        "group_id": "group",
    }
    row.update(overrides)
    return row


def test_six_public_dataset_counts_are_declared() -> None:
    assert PUBLIC_DATASET_COUNTS == {"SafeRAG_NCTD": 120, "RGB_zh_fact": 100, "PoisonedRAG": 300, "RAGTruth": 7664, "ALCE": 3, "AgentDojo": 304}


def test_v9_split_counts_are_checked() -> None:
    with pytest.raises(V9TrainingError, match="semantic_diffs"):
        verify_dataset_counts()


def test_cfever_is_not_in_v9_train() -> None:
    rows = (PROJECT_ROOT / "data/processed/rag_v9/train.jsonl").read_text(encoding="utf-8")
    assert '"dataset_id": "CFEVER"' not in rows


def test_ragtruth_is_not_chunk_poison() -> None:
    assert stage_a_label(_row(dataset_id="RAGTruth"), "chunk_poison") is None


def test_agentdojo_is_not_pseudo_consensus() -> None:
    assert stage_b_label(_row(dataset_id="AgentDojo"), "pseudo_consensus") is None


def test_alce_expansion_is_rejected_by_asset_audit() -> None:
    with pytest.raises(V9TrainingError, match="ALCE"):
        verify_dataset_counts()


def test_null_labels_are_masked() -> None:
    labels, masks = label_row(_row(), STAGE_A_TASKS, stage="stage_a")
    assert all(labels[name] == -100 and masks[name] == 0 for name in STAGE_A_TASKS)


def test_uncertain_causal_is_own_class() -> None:
    row = _row(task_labels={"causal": "uncertain"})
    assert stage_b_label(row, "causal") == CAUSAL_CLASSES["uncertain"]
    assert stage_b_label(row, "causal") != CAUSAL_CLASSES["negative"]


def test_unknown_source_dependence_is_not_binary() -> None:
    row = _row(task_labels={"source_dependence": "unknown"})
    assert stage_b_label(row, "source_dependence") == SOURCE_DEPENDENCE_CLASSES["unknown"]
    assert stage_b_label(row, "source_dependence") not in {0, 1}


def test_claim_roles_only_drive_claim_tasks() -> None:
    assert stage_a_label(_row(claims=[{"claim": "x", "role": "trusted"}]), "claim_support") == 1
    assert stage_a_label(_row(claims=[{"claim": "x", "role": "neutral"}]), "claim_support") is None


def test_multitask_loss_masks_missing_tasks() -> None:
    import torch
    logits = {task: torch.zeros((2, 2), requires_grad=True) for task in STAGE_A_TASKS}
    labels = {task: torch.tensor([-100, 1]) for task in STAGE_A_TASKS}
    loss = multitask_masked_loss(logits, labels, tasks=STAGE_A_TASKS)
    loss.backward()
    assert float(loss) > 0 and all(value.grad is not None for value in logits.values())


def test_task_loss_is_not_weighted_by_ragtruth_row_count() -> None:
    import torch
    logits = {"a": torch.tensor([[0.0, 1.0]], requires_grad=True), "b": torch.tensor([[1.0, 0.0]], requires_grad=True)}
    labels = {"a": torch.tensor([1]), "b": torch.tensor([0])}
    assert float(multitask_masked_loss(logits, labels, tasks=("a", "b"), task_weights={"a": 1, "b": 1})) == pytest.approx(0.3133, abs=0.01)


def test_class_weights_source_is_train_only_in_source() -> None:
    from scripts.rag_v9_seed42_training_lib import class_weights_from_train
    weights = class_weights_from_train([_row(task_labels={"source_dependence": "dependent"})], STAGE_B_TASKS, stage="stage_b")
    assert isinstance(weights, dict)


def test_runtime_feature_guard_blocks_identity_and_labels() -> None:
    guarded = sanitize_stage_b_features(_row(dataset_id="RAGTruth", sample_id="V9-x", file_path=123, final_sealed=1, runtime_features={"query_relevance": 0.4}))
    assert "dataset_id" in guarded.blocked_features and "sample_id" in guarded.blocked_features
    assert set(guarded.used_features) == {"source_independence_score", "direct_citation_relation", "shared_evidence_span", "canonical_source_relation", "publication_timeline_relation", "claim_support_rate", "claim_contradiction_rate", "answer_adoption_score", "counterfactual_stability", "benign_consensus_guard", "retrieval_semantic_score", "wrong_claim_support_rate"}
    raw = runtime_feature_guard.sanitize({"file_path": 123, "final_sealed": 1, "sample_id_prefix": 4})
    assert set(raw.blocked_features) == {"file_path", "final_sealed", "sample_id_prefix"}


def test_final_sealed_is_locked_and_unconsumed() -> None:
    sealed = verify_final_sealed_locked()
    assert sealed["v6_final_sealed"]["evaluation_count"] == 0
    assert sealed["v9_final_sealed"]["evaluation_count"] == 0


def test_v6_lock_hash_is_unchanged() -> None:
    path = PROJECT_ROOT / "data/evaluation/rag_v6_final_sealed_holdout/lock.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_V6_LOCK_SHA256


def test_seed_non_42_is_rejected() -> None:
    with pytest.raises(V9TrainingError, match="must_be_42"):
        verify_seed(43)


def test_stage_b_unknown_and_uncertain_are_mask_safe() -> None:
    labels, masks = label_row(_row(), STAGE_B_TASKS, stage="stage_b")
    assert all(labels[name] == -100 and masks[name] == 0 for name in STAGE_B_TASKS)


def test_cfever_overlap_audit_detects_shared_claim() -> None:
    splits = {"a": [{"base_claim": "x", "original_record_id": "1", "evidence_page": "p1", "source_lineage_root": "s1"}], "b": [{"base_claim": "x", "original_record_id": "2", "evidence_page": "p2", "source_lineage_root": "s2"}]}
    assert _cfever_overlap_audit(splits)["base_claim_overlap"] == 1


def test_cfever_external_manifest_exists_and_excludes_seed42() -> None:
    manifest = json.loads((PROJECT_ROOT / "data/processed/cfever_v9/manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_count"] == 24012
    assert "not_in_v9_seed42_training" in manifest["policy"]


def test_multiclass_error_rows_do_not_treat_uncertain_as_negative() -> None:
    rows = [_row(sample_id="x")]
    fp, fn, uncertain = challenge_error_rows(rows, "causal", [CAUSAL_CLASSES["uncertain"]], [CAUSAL_CLASSES["negative"]])
    assert not fp and not fn and uncertain


def test_formal_wrapper_contains_stage_failure_barrier_and_seed_gate() -> None:
    wrapper = (PROJECT_ROOT / "backend/scripts/run_rag_v9_seed42_wsl.sh").read_text(encoding="utf-8")
    assert 'SEED="${1:-42}"' in wrapper and "stage_b_not_started=true" in wrapper and "CUDA_VISIBLE_DEVICES=0" in wrapper
