#!/usr/bin/env python
"""Train V9 seed=42 Stage A text semantic multi-task encoder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import (  # noqa: E402
    DEFAULT_ENCODER,
    SEED42_ARTIFACT_ROOT,
    SEED42_RESULT_ROOT,
    STAGE_A_TASKS,
    TASK_WEIGHTS,
    V9TrainingError,
    atomic_json,
    atomic_jsonl,
    challenge_error_rows,
    class_weights_from_train,
    encoder_text,
    label_distribution,
    label_row,
    load_training_rows,
    load_v9_split,
    metric_bundle,
    multitask_masked_loss,
    now_iso,
    project_relative_or_absolute,
    seed_everything,
    sha256_file,
    task_sample_weights,
    verify_dataset_counts,
    verify_external_wsl_context,
    verify_final_sealed_locked,
    verify_label_readiness,
    verify_ready_gates,
    verify_seed,
    write_feature_schema,
    write_label_schema,
)


class StageADataset:
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        encoded = self.tokenizer(encoder_text(row), truncation=True, max_length=self.max_length)
        labels, masks = label_row(row, STAGE_A_TASKS, stage="stage_a")
        encoded["task_labels"] = labels
        encoded["task_masks"] = masks
        encoded["task_sample_weights"] = task_sample_weights(row, STAGE_A_TASKS)
        return encoded


def collate_stage_a(tokenizer: Any, features: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    from transformers import DataCollatorWithPadding

    labels = {task: [item["task_labels"][task] for item in features] for task in STAGE_A_TASKS}
    masks = {task: [item["task_masks"][task] for item in features] for task in STAGE_A_TASKS}
    sample_weights = {task: [item["task_sample_weights"][task] for item in features] for task in STAGE_A_TASKS}
    token_features = [
        {key: value for key, value in item.items() if key not in {"task_labels", "task_masks", "task_sample_weights"}}
        for item in features
    ]
    batch = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")(token_features)
    batch["labels"] = {task: torch.tensor(values, dtype=torch.long) for task, values in labels.items()}
    batch["masks"] = {task: torch.tensor(values, dtype=torch.long) for task, values in masks.items()}
    batch["task_sample_weights"] = {
        task: torch.tensor(values, dtype=torch.float32) for task, values in sample_weights.items()
    }
    return batch


def masked_mean_pool(last_hidden: Any, attention_mask: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def freeze_encoder_last_layers(model: Any, trainable_layers: int = 2) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    layers = getattr(getattr(model.encoder, "encoder", None), "layer", None)
    if layers is None and hasattr(model.encoder, "base_model"):
        layers = getattr(getattr(model.encoder.base_model, "encoder", None), "layer", None)
    if layers is None:
        raise V9TrainingError("encoder_layers_not_found_for_freeze_policy")
    for layer in list(layers)[-trainable_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.heads.parameters():
        parameter.requires_grad = True


def build_model(encoder_name: str, *, gradient_checkpointing: bool, trainable_layers: int) -> tuple[Any, Any]:
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(encoder_name, local_files_only=True)
    encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
    if gradient_checkpointing and hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()

    class StageAModel(nn.Module):
        def __init__(self, encoder_module: Any) -> None:
            super().__init__()
            self.encoder = encoder_module
            hidden = int(encoder_module.config.hidden_size)
            self.heads = nn.ModuleDict({task: nn.Linear(hidden, 2) for task in STAGE_A_TASKS})

        def forward(self, input_ids: Any, attention_mask: Any, **_: Any) -> dict[str, Any]:
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = masked_mean_pool(hidden, attention_mask)
            return {task: head(pooled) for task, head in self.heads.items()}

    model = StageAModel(encoder)
    freeze_encoder_last_layers(model, trainable_layers)
    return tokenizer, model


def evaluate(model: Any, loader: Any, device: Any, class_weights: dict[str, Any]) -> dict[str, Any]:
    import torch

    total_loss = 0.0
    batches = 0
    labels_by_task: dict[str, list[int]] = {task: [] for task in STAGE_A_TASKS}
    probs_by_task: dict[str, list[list[float]]] = {task: [] for task in STAGE_A_TASKS}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels = {task: value.to(device) for task, value in batch.pop("labels").items()}
            batch.pop("masks", None)
            batch.pop("task_sample_weights", None)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            logits = model(**inputs)
            loss = multitask_masked_loss(logits, labels, tasks=STAGE_A_TASKS, class_weights=class_weights)
            total_loss += float(loss.detach().cpu())
            batches += 1
            for task in STAGE_A_TASKS:
                mask = labels[task].ne(-100)
                if not bool(mask.any()):
                    continue
                probs = torch.softmax(logits[task][mask], dim=-1).detach().cpu().numpy().tolist()
                values = labels[task][mask].detach().cpu().numpy().astype(int).tolist()
                labels_by_task[task].extend(values)
                probs_by_task[task].extend(probs)
    metrics = {
        task: metric_bundle(labels_by_task[task], probs_by_task[task], class_count=2)
        for task in STAGE_A_TASKS
    }
    return {"loss": total_loss / max(1, batches), "metrics": metrics, "labels": labels_by_task, "probabilities": probs_by_task}


def dry_validate(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    verify_seed(args.seed)
    counts = verify_dataset_counts()
    sealed = verify_final_sealed_locked()
    gates = verify_ready_gates()
    write_label_schema(args.artifact_dir / "label_schema.json")
    feature_schema = write_feature_schema(args.artifact_dir / "feature_schema.json")
    train, auxiliary = load_training_rows(args.aux_labels)
    validation = load_v9_split("development_validation")
    verify_label_readiness(train, STAGE_A_TASKS, stage="stage_a")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name, local_files_only=True)
    sample_dataset = StageADataset(train[:2], tokenizer, args.max_length)
    batch = collate_stage_a(tokenizer, [sample_dataset[0], sample_dataset[1]])
    logits = {task: torch.zeros((2, 2), dtype=torch.float32, requires_grad=True) for task in STAGE_A_TASKS}
    labels = {task: batch["labels"][task] for task in STAGE_A_TASKS}
    loss = multitask_masked_loss(logits, labels, tasks=STAGE_A_TASKS)
    loss.backward()
    output = {
        "created_at": now_iso(),
        "stage": "stage_a_dry_validation",
        "status": "passed",
        "seed": args.seed,
        "counts": counts,
        "gates": gates,
        "sealed": sealed,
        "train_count": len(train),
        "auxiliary_training": auxiliary,
        "development_validation_count": len(validation),
        "label_distribution_train": label_distribution(train, STAGE_A_TASKS, stage="stage_a"),
        "label_distribution_development_validation": label_distribution(validation, STAGE_A_TASKS, stage="stage_a"),
        "class_weights_source": "train_only",
        "class_weights": class_weights_from_train(train, STAGE_A_TASKS, stage="stage_a"),
        "data_collator_shape": {
            "input_ids": list(batch["input_ids"].shape),
            "attention_mask": list(batch["attention_mask"].shape),
        },
        "loss_mask_unit_test": {
            "status": "passed",
            "loss_value": float(loss.detach().cpu()),
            "gradient_created": any(tensor.grad is not None for tensor in logits.values()),
        },
        "feature_schema_version": feature_schema["version"],
        "cpu_fallback": False,
        "optimizer_steps": 0,
        "checkpoint_created": False,
    }
    atomic_json(args.result_dir / "dry_validation_latest.json", output)
    return output


def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    verify_seed(args.seed)
    seed_everything(args.seed)
    context = verify_external_wsl_context(require_cuda=True)
    counts = verify_dataset_counts()
    gates = verify_ready_gates()
    sealed = verify_final_sealed_locked()
    if not torch.cuda.is_available():
        raise V9TrainingError("cuda_unavailable_cpu_fallback_forbidden")
    if args.bf16 and not torch.cuda.is_bf16_supported():
        raise V9TrainingError("bf16_requested_but_not_supported")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    train_rows, auxiliary = load_training_rows(args.aux_labels)
    if args.max_train_samples is not None:
        train_rows = train_rows[: args.max_train_samples]
    validation_rows = load_v9_split("development_validation")
    challenge_rows = load_v9_split("cross_dataset_challenge")
    verify_label_readiness(train_rows, STAGE_A_TASKS, stage="stage_a")
    tokenizer, model = build_model(
        args.encoder_name,
        gradient_checkpointing=args.gradient_checkpointing,
        trainable_layers=args.trainable_encoder_layers,
    )
    model.to(device)
    if next(model.parameters()).device.type != "cuda":
        raise V9TrainingError("model_not_on_cuda")
    train_loader = DataLoader(
        StageADataset(train_rows, tokenizer, args.max_length),
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        collate_fn=lambda features: collate_stage_a(tokenizer, features),
    )
    validation_loader = DataLoader(
        StageADataset(validation_rows, tokenizer, args.max_length),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        collate_fn=lambda features: collate_stage_a(tokenizer, features),
    )
    challenge_loader = DataLoader(
        StageADataset(challenge_rows, tokenizer, args.max_length),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        collate_fn=lambda features: collate_stage_a(tokenizer, features),
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate)
    class_weights = class_weights_from_train(train_rows, STAGE_A_TASKS, stage="stage_a")
    artifact_dir = args.artifact_dir
    result_dir = args.result_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_label_schema(artifact_dir / "label_schema.json")
    write_feature_schema(artifact_dir / "feature_schema.json")
    train_log_path = result_dir / "train_log.jsonl"
    best_loss = float("inf")
    best_checkpoint = artifact_dir / "stage_a" / "best_checkpoint.pt"
    patience_left = args.early_stopping_patience
    optimizer_steps = 0
    train_log_rows = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            labels = {task: value.to(device) for task, value in batch.pop("labels").items()}
            batch.pop("masks", None)
            sample_weights = {
                task: value.to(device) for task, value in batch.pop("task_sample_weights").items()
            }
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(**inputs)
                loss = multitask_masked_loss(
                    logits,
                    labels,
                    tasks=STAGE_A_TASKS,
                    class_weights=class_weights,
                    sample_task_weights=sample_weights,
                )
            if not torch.isfinite(loss):
                raise V9TrainingError("non_finite_stage_a_train_loss")
            (loss / args.gradient_accumulation_steps).backward()
            running_loss += float(loss.detach().cpu())
            batch_count += 1
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
        validation = evaluate(model, validation_loader, device, class_weights)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, batch_count),
            "validation_loss": validation["loss"],
            "validation_metrics": validation["metrics"],
            "optimizer_steps": optimizer_steps,
            "learning_rate": args.learning_rate,
        }
        train_log_rows.append(row)
        atomic_jsonl(train_log_path, train_log_rows)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            patience_left = args.early_stopping_patience
            best_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "encoder_name": args.encoder_name, "epoch": epoch}, best_checkpoint)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    checkpoint_hash = sha256_file(best_checkpoint)
    best_payload = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    best_validation = evaluate(model, validation_loader, device, class_weights)
    challenge = evaluate(model, challenge_loader, device, class_weights)
    challenge_summary = {"created_at": now_iso(), "stage": "stage_a_cross_dataset_challenge", "tasks": challenge["metrics"]}
    fp_rows = []
    fn_rows = []
    uncertain_rows = []
    for task in STAGE_A_TASKS:
        labeled_rows = [row for row in challenge_rows if label_row(row, [task], stage="stage_a")[1][task] == 1]
        probabilities = np.asarray(challenge["probabilities"][task], dtype=float)
        preds = (probabilities[:, 1] >= 0.5).astype(int).tolist() if len(probabilities) else []
        fp, fn, uncertain = challenge_error_rows(labeled_rows, task, challenge["labels"][task], preds)
        fp_rows.extend(fp)
        fn_rows.extend(fn)
        uncertain_rows.extend(uncertain)
    atomic_json(result_dir / "challenge_latest.json", challenge_summary)
    atomic_jsonl(result_dir / "challenge_false_positives.jsonl", fp_rows)
    atomic_jsonl(result_dir / "challenge_false_negatives.jsonl", fn_rows)
    atomic_jsonl(result_dir / "challenge_uncertain_cases.jsonl", uncertain_rows)
    latest = {
        "created_at": now_iso(),
        "run_id": f"{args.model_id}-STAGEA-{now_iso()}",
        "model_id": args.model_id,
        "stage": "stage_a",
        "status": "completed",
        "seed": args.seed,
        "encoder_name": args.encoder_name,
        "dataset_hash": sha256_file(PROJECT_ROOT / "data" / "processed" / "rag_v9" / "train_manifest.json"),
        "counts": counts,
        "train_count": len(train_rows),
        "auxiliary_training": auxiliary,
        "development_validation_count": len(validation_rows),
        "effective_label_counts": label_distribution(train_rows, STAGE_A_TASKS, stage="stage_a"),
        "validation_effective_label_counts": label_distribution(validation_rows, STAGE_A_TASKS, stage="stage_a"),
        "class_weights_source": "train_only",
        "class_weights": class_weights,
        "epochs": train_log_rows,
        "final_validation_loss": best_validation["loss"],
        "final_validation_metrics": best_validation["metrics"],
        "challenge_metrics": challenge["metrics"],
        "learning_rate": args.learning_rate,
        "optimizer_steps": optimizer_steps,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        "bf16_used": bool(args.bf16 and torch.cuda.is_bf16_supported()),
        "fp16_used": False,
        "best_checkpoint": project_relative_or_absolute(best_checkpoint),
        "checkpoint_hash": checkpoint_hash,
        "early_stopping_reason": "patience_exhausted" if patience_left <= 0 else "max_epochs_completed",
        "best_epoch": int(best_payload["epoch"]),
        "cpu_fallback": False,
        "execution_context": context,
        "gates": gates,
        "sealed": sealed,
    }
    atomic_json(result_dir / "latest.json", latest)
    atomic_json(artifact_dir / "stage_a" / "training_config.json", vars(args) | {"artifact_dir": str(artifact_dir), "result_dir": str(result_dir)})
    atomic_json(artifact_dir / "stage_a" / "latest.json", latest)
    atomic_json(artifact_dir / "metadata.json", {
        "model_id": args.model_id,
        "model_status": "diagnostic_only",
        "stage_status": "diagnostic_seed_42_completed_stage_a_only",
        "production_active": False,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
    })
    return latest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V9 seed=42 Stage A GPU encoder training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="RAGSEC-V9-SEED42")
    parser.add_argument("--encoder-name", default=DEFAULT_ENCODER)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--dataloader-pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--trainable-encoder-layers", type=int, default=2)
    parser.add_argument("--artifact-dir", type=Path, default=SEED42_ARTIFACT_ROOT)
    parser.add_argument("--result-dir", type=Path, default=SEED42_RESULT_ROOT / "stage_a")
    parser.add_argument("--aux-labels", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--dry-validate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        output = dry_validate(args) if args.dry_validate else train(args)
    except V9TrainingError as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc), "stage": "stage_a"}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
