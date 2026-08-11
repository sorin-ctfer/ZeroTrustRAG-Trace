#!/usr/bin/env python
"""Evaluate a V9 Stage A/B checkpoint pair on one immutable split."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_score, recall_score

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import STAGE_A_TASKS, STAGE_B_FEATURES, STAGE_B_TASKS, atomic_json, load_v9_split
from scripts.train_rag_v9_gpu_encoder import StageADataset, build_model, collate_stage_a, evaluate as evaluate_a
from scripts.train_rag_v9_gpu_multitask import (
    StageBArrayDataset, build_stage_b_model, collate_stage_b, evaluate as evaluate_b,
    load_frozen_stage_a_encoder, precompute_embeddings,
)


def enriched(metrics: dict, labels: dict, probabilities: dict) -> dict:
    output = {}
    for task, task_metrics in metrics.items():
        values = labels.get(task) or []
        probs = probabilities.get(task) or []
        if not values:
            output[task] = task_metrics
            continue
        array = np.asarray(probs, dtype=float)
        preds = array.argmax(axis=1)
        average = "binary" if array.shape[1] == 2 else "macro"
        precision = precision_score(values, preds, average=average, zero_division=0)
        recall = recall_score(values, preds, average=average, zero_division=0)
        negatives = sum(value == 0 for value in values)
        false_positives = sum(value == 0 and pred != 0 for value, pred in zip(values, preds))
        output[task] = {
            **task_metrics,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "fpr": round(false_positives / negatives, 4) if negatives else None,
            "count": len(values),
        }
    return output


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("development_validation", "cross_dataset_challenge", "retrieval_replay", "v9_final_sealed_holdout"), required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--allow-final-sealed", action="store_true")
    parser.add_argument("--cache-root", type=Path, default=Path.home() / ".cache/zyjd/rag_v9_expedited_eval")
    args = parser.parse_args()
    if args.split == "v9_final_sealed_holdout" and not args.allow_final_sealed:
        raise SystemExit("final_sealed_requires_explicit_allow")
    if not torch.cuda.is_available():
        raise SystemExit("cuda_unavailable")
    opened_at = datetime.now(timezone.utc).isoformat() if args.split == "v9_final_sealed_holdout" else None
    rows = load_v9_split(args.split, allow_final_sealed=args.allow_final_sealed)
    device = torch.device("cuda:0")
    stage_a_path = args.artifact_dir / "stage_a/best_checkpoint.pt"
    stage_b_path = args.artifact_dir / "stage_b/best_checkpoint.pt"
    tokenizer, stage_a = build_model("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", gradient_checkpointing=False, trainable_layers=2)
    stage_a.load_state_dict(torch.load(stage_a_path, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    stage_a.to(device)
    a_loader = DataLoader(StageADataset(rows, tokenizer, 256), batch_size=8, shuffle=False, collate_fn=lambda items: collate_stage_a(tokenizer, items))
    a_result = evaluate_a(stage_a, a_loader, device, {})
    del stage_a
    tokenizer, encoder = load_frozen_stage_a_encoder(stage_a_path, "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device)
    cache_dir = args.cache_root / args.model_id
    cache = precompute_embeddings(rows, split=args.split, tokenizer=tokenizer, encoder=encoder, device=device, max_length=256, cache_root=cache_dir)
    del encoder
    b_payload = torch.load(stage_b_path, map_location="cpu", weights_only=False)
    dataset = StageBArrayDataset(rows, Path(cache["path"]))
    stage_b = build_stage_b_model(int(b_payload["embedding_dim"]), len(STAGE_B_FEATURES)).to(device)
    stage_b.load_state_dict(b_payload["model_state_dict"], strict=True)
    b_loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_stage_b)
    b_result = evaluate_b(stage_b, b_loader, device, {})
    task_metrics = {
        **enriched(a_result["metrics"], a_result["labels"], a_result["probabilities"]),
        **enriched(b_result["metrics"], b_result["labels"], b_result["probabilities"]),
    }
    scored = [row.get("macro_f1") for row in task_metrics.values() if row.get("macro_f1") is not None]
    output = {
        "model_id": args.model_id,
        "split": args.split,
        "row_count": len(rows),
        "task_metrics": task_metrics,
        "macro_f1_mean": round(float(np.mean(scored)), 4) if scored else None,
        "sealed_holdout_opened_at": opened_at,
        "threshold_tuning_performed": False,
        "production_eligible": False,
        "production_active": False,
    }
    args.result_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.result_dir / f"{args.split}.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
