#!/usr/bin/env python
"""Exercise CUDA tokenizer/encoder/backward/optimizer with 8 and 32 samples."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import STAGE_A_TASKS, atomic_json, load_training_rows, multitask_masked_loss
from scripts.train_rag_v9_gpu_encoder import StageADataset, build_model, collate_stage_a


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise SystemExit("cuda_unavailable")
    device = torch.device("cuda:0")
    tokenizer, model = build_model(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        gradient_checkpointing=True,
        trainable_layers=2,
    )
    model.to(device)
    rows, auxiliary = load_training_rows(PROJECT_ROOT / "data/annotations/rag_v7/expedited/ai_assisted_training_labels.jsonl")
    reports = []
    for count in (8, 32):
        torch.cuda.reset_peak_memory_stats(device)
        selected = rows[-count:]
        loader = DataLoader(StageADataset(selected, tokenizer, 192), batch_size=2, shuffle=False, collate_fn=lambda items: collate_stage_a(tokenizer, items))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5)
        started = time.perf_counter()
        optimizer_steps = 0
        for batch in loader:
            labels = {task: value.to(device) for task, value in batch.pop("labels").items()}
            batch.pop("masks", None)
            weights = {task: value.to(device) for task, value in batch.pop("task_sample_weights").items()}
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss = multitask_masked_loss(model(**inputs), labels, tasks=STAGE_A_TASKS, sample_task_weights=weights)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
        reports.append({
            "sample_count": count,
            "status": "passed",
            "optimizer_steps": optimizer_steps,
            "last_loss": round(float(loss.detach().cpu()), 6),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        })
    output = {
        "status": "passed",
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "bf16": torch.cuda.is_bf16_supported(),
        "tokenizer": "passed",
        "encoder_forward": "passed",
        "backward": "passed",
        "optimizer_step": "passed",
        "auxiliary": auxiliary,
        "runs": reports,
        "production_eligible": False,
    }
    path = PROJECT_ROOT / "data/results/rag_v9_expedited/gpu_smoke.json"
    atomic_json(path, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
