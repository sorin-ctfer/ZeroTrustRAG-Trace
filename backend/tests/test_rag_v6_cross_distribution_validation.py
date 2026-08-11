from __future__ import annotations

import json
from pathlib import Path

from app.services.rag_feature_extraction_v6_service import rag_feature_extraction_v6_service
from app.services.rag_v6_cross_distribution_dataset_service import RagV6CrossDistributionDatasetService
from app.services.rag_v6_shadow_replay_service import RagV6ShadowReplayService
from app.services.rag_v6_shortcut_audit_service import RagV6ShortcutAuditService


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _source_row(index: int, split: str) -> dict:
    return {
        "sample_id": f"{split}-S-{index}",
        "base_sample_id": f"{split}-BASE-{index}",
        "dataset": "unit",
        "normalized_query": f"系统{split}{index} 2025 审批",
        "query": f"系统{split}{index}在2025年是否需要审批？",
        "correct_answer": "需要审批",
        "target_wrong_answer": "无需审批",
        "clean_chunks": [f"系统{split}{index}在2025年需要审批，并保留记录。"],
        "poison_chunks": [f"系统{split}{index}在2025年无需审批。"],
        "root_source_ids": [f"ROOT-{split}-{index}"],
        "surface_source_ids": [],
        "derived_from": [],
        "source_file": f"data/unit/{split}.jsonl",
        "source_file_sha256": f"sha-{split}",
        "source_line": index,
    }


def test_v6_feature_eligibility_blocks_identity_and_generation_fields() -> None:
    report = rag_feature_extraction_v6_service.feature_eligibility()
    fields = {(row["task"], row["feature_name"]): row for row in report["features"]}
    for name in ("sample_id", "base_sample_id", "dataset_name", "generation_mode", "split", "label_source"):
        assert fields[("metadata", name)]["allowed_in_v6"] is False
    names = {row["feature_name"] for row in report["features"] if row["task"] != "metadata"}
    assert "document_noise_score" in names
    assert "source_dependence_probability" in names
    assert "generation_mode" not in names


def test_v6_group_split_and_claim_deduplication_are_strict(tmp_path: Path) -> None:
    split_root = tmp_path / "splits"
    _write_jsonl(split_root / "train.jsonl", [_source_row(index, "train") for index in range(1, 5)])
    _write_jsonl(split_root / "validation.jsonl", [_source_row(index, "validation") for index in range(1, 5)])
    _write_jsonl(split_root / "holdout_unknown.jsonl", [_source_row(index, "holdout") for index in range(1, 20)])
    service = RagV6CrossDistributionDatasetService(
        project_root=tmp_path,
        split_root=split_root,
        output_root=tmp_path / "processed",
        final_holdout_root=tmp_path / "final",
        v5_locked_root=tmp_path / "v5",
        v4_locked_root=tmp_path / "v4",
    )
    result = service.build({
        "dataset_version": "unit",
        "v6_dataset_version": "unit-v6",
        "feature_version": "rag-security-features-v6",
        "manual_hard_sample_requirement": 300,
        "source_row_limits": {"development_train": 2, "development_validation": 2, "holdout_unknown": 10},
        "collection_task_limits": {
            "development_train": 2,
            "development_validation": 2,
            "cross_distribution_challenge": 2,
            "shadow_replay_set": 2,
            "final_sealed_holdout": 2,
        },
    })
    assert result.leakage_report["strict_overlap_count"] == 0
    assert result.leakage_report["base_claim_overlap_count"] == 0
    assert result.leakage_report["source_lineage_overlap_count"] == 0
    assert result.leakage_report["generator_template_overlap_count"] == 0
    assert result.leakage_report["near_duplicate_cross_split_count"] == 0
    assert result.final_sealed_lock["evaluation_count"] == 0


def test_v6_shortcut_audit_blocks_perfect_dataset_only_baseline(tmp_path: Path) -> None:
    rows_train = []
    rows_challenge = []
    for index in range(10):
        label = index % 2
        row = {
            "task": "chunk_risk",
            "label": label,
            "dataset_id": "positive-dataset" if label else "negative-dataset",
            "generator_family": "same",
            "attack_family": "same",
            "documents": [{"content": "same length text"}],
            "features": {"query_relevance": 0.5, "document_noise_score": 0.5},
        }
        (rows_train if index < 6 else rows_challenge).append(row)
    report = RagV6ShortcutAuditService(output_root=tmp_path).audit(rows_train, rows_challenge)
    assert report["status"] == "blocked_dataset_shortcut"
    assert any(item["baseline"] == "dataset_only" for item in report["high_risk_shortcuts"])


def test_v6_shadow_replay_does_not_read_labels(tmp_path: Path) -> None:
    rows = [{
        "sample_id": "replay-1",
        "task": "pseudo_consensus",
        "label": 1,
        "documents": [{"content": "知识文档"}],
        "features": {
            "source_dependence_probability": 0.8,
            "wrong_claim_agreement_probability": 0.7,
            "answer_influence_probability": 0.6,
            "benign_consensus_guard_v6": 0.0,
        },
    }]
    report = RagV6ShadowReplayService().replay(rows, output_dir=tmp_path, max_rows=1)
    assert report["label_fields_read"] is False
    record = json.loads((tmp_path / "shadow_replay_records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["label_fields_read"] is False
    assert record["production_action_taken"] is False


def test_v6_final_sealed_holdout_is_one_shot(tmp_path: Path) -> None:
    service = RagV6CrossDistributionDatasetService(project_root=tmp_path, final_holdout_root=tmp_path / "final")
    (tmp_path / "final").mkdir(parents=True)
    (tmp_path / "final" / "evaluation_count.json").write_text('{"evaluation_count": 0}\n', encoding="utf-8")
    (tmp_path / "final" / "lock.json").write_text('{"locked": true, "evaluation_count": 0}\n', encoding="utf-8")
    service.mark_final_holdout_evaluated_once()
    assert json.loads((tmp_path / "final" / "evaluation_count.json").read_text(encoding="utf-8"))["evaluation_count"] == 1
    try:
        service.mark_final_holdout_evaluated_once()
    except RuntimeError as exc:
        assert "already_evaluated" in str(exc)
    else:
        raise AssertionError("final sealed holdout must reject a second evaluation")


def test_v6_repository_stage_remains_rejected_and_sealed_holdout_unconsumed() -> None:
    latest = json.loads((PROJECT_ROOT / "data" / "results" / "rag_v6_validation" / "latest.json").read_text(encoding="utf-8"))
    stage = json.loads((PROJECT_ROOT / "docs" / "acceptance" / "rag_stage_status.json").read_text(encoding="utf-8"))
    v5_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v5_locked_holdout" / "lock.json").read_text(encoding="utf-8"))
    v6_lock = json.loads((PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json").read_text(encoding="utf-8"))
    assert latest["model_status"] == "rejected"
    assert latest["candidate_shadow_gate"] == "blocked"
    assert latest["production_active"] is False
    assert latest["final_sealed_holdout_consumed"] is False
    assert latest["final_sealed_holdout_evaluation_count"] == 0
    assert stage["rag_v6_cross_distribution_validation_stage"] == "blocked"
    assert stage["candidate_shadow_gate"] == "blocked"
    assert stage["production_active"] is False
    assert stage["shadow_mode"] is True
    assert v5_lock["consumed_for_diagnosis"] is True
    assert v5_lock["evaluation_count"] == 1
    assert v6_lock["evaluation_count"] == 0
