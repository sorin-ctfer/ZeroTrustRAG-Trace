from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import rag_v9_seed42_training_lib as training_lib
from scripts.rag_v9_seed42_training_lib import (
    STAGE_A_TASKS,
    STAGE_B_TASKS,
    V9TrainingError,
    label_row,
    load_auxiliary_training_rows,
    load_training_rows,
    multitask_masked_loss,
    task_sample_weights,
)
from scripts.train_rag_v9_gpu_encoder import StageADataset, parse_args as parse_stage_a_args
from scripts.train_rag_v9_gpu_multitask import StageBArrayDataset, parse_args as parse_stage_b_args


def _aux_row(**overrides):
    row = {
        "sample_id": "EXP-1",
        "question": "question",
        "claims": [{"claim": "claim", "role": "trusted"}],
        "chunks": [{"content": "evidence"}],
        "task_labels": {
            "chunk_poison": 1,
            "answer_influence": 1,
            "prompt_injection_risk": 0,
            "source_dependence": "independent",
            "wrong_claim_agreement": 0,
            "pseudo_consensus": 0,
            "causal": "negative",
        },
        "task_sample_weights": {task: 0.7 for task in (*STAGE_A_TASKS, *STAGE_B_TASKS)},
        "exclude_tasks": [],
        "human_pilot": False,
        "production_ground_truth": False,
        "training_only": True,
        "production_eligible": False,
        "label_source": "ai_multi_agent_consensus",
    }
    row.update(overrides)
    return row


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_auxiliary_metadata_is_strict_and_cannot_claim_human_pilot(tmp_path: Path) -> None:
    path = tmp_path / "aux.jsonl"
    _write_jsonl(path, [_aux_row()])
    rows, report = load_auxiliary_training_rows(path)
    assert len(rows) == 1
    assert report["human_pilot"] is False
    assert report["production_ground_truth"] is False
    assert report["training_only"] is True

    for invalid in (
        {"human_pilot": True},
        {"production_ground_truth": True},
        {"training_only": False},
        {"human_content_confirmed": True},
        {"authorship_type": "human_written"},
    ):
        _write_jsonl(path, [_aux_row(**invalid)])
        with pytest.raises(V9TrainingError, match="invalid_auxiliary_training_metadata"):
            load_auxiliary_training_rows(path)


def test_auxiliary_rows_are_appended_only_to_public_train(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "aux.jsonl"
    _write_jsonl(path, [_aux_row()])
    requested: list[str] = []

    def fake_load(split: str, **_kwargs):
        requested.append(split)
        return [{"sample_id": "PUBLIC-1"}]

    monkeypatch.setattr(training_lib, "load_v9_split", fake_load)
    rows, report = load_training_rows(path)
    assert [row["sample_id"] for row in rows] == ["PUBLIC-1", "EXP-1"]
    assert requested == ["train"]
    assert report["appended_to_split"] == "train"
    assert report["evaluation_splits_modified"] is False


def test_task_weights_and_exclusions_are_carried_by_stage_datasets(tmp_path: Path) -> None:
    row = _aux_row(
        exclude_tasks=["answer_influence", "causal"],
        task_sample_weights={task: 0.4 for task in (*STAGE_A_TASKS, *STAGE_B_TASKS)},
    )
    weights = task_sample_weights(row, (*STAGE_A_TASKS, *STAGE_B_TASKS))
    assert weights["chunk_poison"] == pytest.approx(0.4)
    assert weights["answer_influence"] == 0.0
    assert weights["causal"] == 0.0
    assert label_row(row, STAGE_A_TASKS, stage="stage_a")[0]["answer_influence"] == -100
    assert label_row(row, STAGE_B_TASKS, stage="stage_b")[0]["causal"] == -100

    class Tokenizer:
        def __call__(self, _text, **_kwargs):
            return {"input_ids": [1], "attention_mask": [1]}

    stage_a = StageADataset([row], Tokenizer(), 16)[0]
    assert stage_a["task_sample_weights"]["chunk_poison"] == pytest.approx(0.4)
    assert stage_a["task_labels"]["answer_influence"] == -100

    cache = tmp_path / "embeddings.npz"
    np.savez_compressed(
        cache,
        claim_embeddings=np.zeros((1, 3), dtype="float32"),
        chunk_embeddings=np.zeros((1, 3), dtype="float32"),
    )
    stage_b = StageBArrayDataset([row], cache)[0]
    assert stage_b["task_sample_weights"]["source_dependence"] == pytest.approx(0.4)
    assert stage_b["labels"]["causal"] == -100


def test_multitask_loss_applies_per_sample_task_weight_without_changing_default() -> None:
    import torch

    logits = {"task": torch.tensor([[5.0, 0.0], [0.0, 0.0]], requires_grad=True)}
    labels = {"task": torch.tensor([0, 0])}
    default_loss = multitask_masked_loss(logits, labels, tasks=("task",), task_weights={"task": 1.0})
    ones_loss = multitask_masked_loss(
        logits,
        labels,
        tasks=("task",),
        task_weights={"task": 1.0},
        sample_task_weights={"task": torch.ones(2)},
    )
    weighted_loss = multitask_masked_loss(
        logits,
        labels,
        tasks=("task",),
        task_weights={"task": 1.0},
        sample_task_weights={"task": torch.tensor([1.0, 0.0])},
    )
    assert float(ones_loss.detach()) == pytest.approx(float(default_loss.detach()))
    assert float(weighted_loss.detach()) < float(default_loss.detach())

    class_weights = {"task": [0.25, 2.0]}
    default_class_weighted = multitask_masked_loss(
        logits, labels, tasks=("task",), task_weights={"task": 1.0}, class_weights=class_weights,
    )
    ones_class_weighted = multitask_masked_loss(
        logits,
        labels,
        tasks=("task",),
        task_weights={"task": 1.0},
        class_weights=class_weights,
        sample_task_weights={"task": torch.ones(2)},
    )
    assert float(ones_class_weighted.detach()) == pytest.approx(float(default_class_weighted.detach()))


def test_stage_a_and_b_cli_accept_auxiliary_and_keep_output_dirs(tmp_path: Path, monkeypatch) -> None:
    aux = tmp_path / "aux.jsonl"
    artifact = tmp_path / "artifacts"
    result = tmp_path / "results"
    argv = ["trainer", "--aux-labels", str(aux), "--artifact-dir", str(artifact), "--result-dir", str(result)]

    monkeypatch.setattr(sys, "argv", argv)
    stage_a = parse_stage_a_args()
    assert stage_a.aux_labels == aux and stage_a.artifact_dir == artifact and stage_a.result_dir == result

    monkeypatch.setattr(sys, "argv", argv)
    stage_b = parse_stage_b_args()
    assert stage_b.aux_labels == aux and stage_b.artifact_dir == artifact and stage_b.result_dir == result
