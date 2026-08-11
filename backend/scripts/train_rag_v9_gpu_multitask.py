#!/usr/bin/env python
"""Train V9 seed=42 Stage B structural multi-task heads."""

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
    STAGE_B_FEATURES,
    STAGE_B_TASKS,
    TASK_WEIGHTS,
    V9TrainingError,
    all_perfect_metric_flags,
    atomic_json,
    atomic_jsonl,
    challenge_error_rows,
    chunk_texts,
    class_weights_from_train,
    claim_text,
    label_distribution,
    label_row,
    load_training_rows,
    load_v9_split,
    metric_bundle,
    multitask_masked_loss,
    now_iso,
    project_relative_or_absolute,
    read_json,
    read_jsonl,
    sanitize_stage_b_features,
    seed_everything,
    sha256_file,
    stable_hash,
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
from scripts.train_rag_v9_gpu_encoder import build_model, masked_mean_pool  # noqa: E402


TASK_CLASS_COUNTS = {
    "source_dependence": 4,
    "wrong_claim_agreement": 2,
    "pseudo_consensus": 2,
    "causal": 4,
}


class StageBArrayDataset:
    def __init__(self, rows: list[dict[str, Any]], cache_path: Path) -> None:
        self.rows = rows
        cache = np.load(cache_path, allow_pickle=True)
        self.claim_embeddings = cache["claim_embeddings"].astype("float32")
        self.chunk_embeddings = cache["chunk_embeddings"].astype("float32")
        self.features = np.asarray([
            [sanitize_stage_b_features(row).used_features[name] for name in STAGE_B_FEATURES]
            for row in rows
        ], dtype="float32")
        self.labels = [label_row(row, STAGE_B_TASKS, stage="stage_b")[0] for row in rows]
        self.task_sample_weights = [task_sample_weights(row, STAGE_B_TASKS) for row in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "claim_embedding": self.claim_embeddings[index],
            "chunk_embedding": self.chunk_embeddings[index],
            "features": self.features[index],
            "labels": self.labels[index],
            "task_sample_weights": self.task_sample_weights[index],
        }


def collate_stage_b(features: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "claim_embedding": torch.tensor(np.stack([item["claim_embedding"] for item in features]), dtype=torch.float32),
        "chunk_embedding": torch.tensor(np.stack([item["chunk_embedding"] for item in features]), dtype=torch.float32),
        "features": torch.tensor(np.stack([item["features"] for item in features]), dtype=torch.float32),
        "labels": {
            task: torch.tensor([item["labels"][task] for item in features], dtype=torch.long)
            for task in STAGE_B_TASKS
        },
        "task_sample_weights": {
            task: torch.tensor([item["task_sample_weights"][task] for item in features], dtype=torch.float32)
            for task in STAGE_B_TASKS
        },
    }


def build_stage_b_model(embedding_dim: int, feature_dim: int) -> Any:
    import torch
    from torch import nn

    class StageBModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Sequential(
                nn.Linear(embedding_dim * 2 + feature_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
            )
            self.heads = nn.ModuleDict({
                task: nn.Linear(128, class_count)
                for task, class_count in TASK_CLASS_COUNTS.items()
            })

        def forward(self, claim_embedding: Any, chunk_embedding: Any, features: Any) -> dict[str, Any]:
            joined = torch.cat([claim_embedding, chunk_embedding, features], dim=-1)
            hidden = self.projection(joined)
            return {task: head(hidden) for task, head in self.heads.items()}

    return StageBModel()


def load_frozen_stage_a_encoder(stage_a_checkpoint: Path, encoder_name: str, device: Any) -> tuple[Any, Any]:
    import torch

    tokenizer, stage_a_model = build_model(encoder_name, gradient_checkpointing=False, trainable_layers=2)
    payload = torch.load(stage_a_checkpoint, map_location="cpu", weights_only=False)
    stage_a_model.load_state_dict(payload["model_state_dict"], strict=True)
    stage_a_model.to(device)
    stage_a_model.eval()
    for parameter in stage_a_model.parameters():
        parameter.requires_grad = False
    return tokenizer, stage_a_model.encoder


def encode_text_batch(tokenizer: Any, encoder: Any, texts: list[str], device: Any, max_length: int) -> np.ndarray:
    import torch

    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    encoded = {key: value.to(device, non_blocking=True) for key, value in encoded.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        output = encoder(**encoded).last_hidden_state
        pooled = masked_mean_pool(output, encoded["attention_mask"])
    return pooled.detach().float().cpu().numpy()


def precompute_embeddings(
    rows: list[dict[str, Any]],
    *,
    split: str,
    tokenizer: Any,
    encoder: Any,
    device: Any,
    max_length: int,
    cache_root: Path,
) -> dict[str, Any]:
    cache_root.mkdir(parents=True, exist_ok=True)
    claim_vectors = []
    chunk_vectors = []
    for row in rows:
        claim_vectors.append(encode_text_batch(tokenizer, encoder, [claim_text(row)], device, max_length)[0])
        chunk_vectors.append(encode_text_batch(tokenizer, encoder, chunk_texts(row), device, max_length).mean(axis=0))
    path = cache_root / f"{split}_embeddings.npz"
    np.savez_compressed(
        path,
        sample_ids=np.asarray([row.get("sample_id") for row in rows], dtype=object),
        claim_embeddings=np.asarray(claim_vectors, dtype="float32"),
        chunk_embeddings=np.asarray(chunk_vectors, dtype="float32"),
    )
    return {
        "split": split,
        "path": str(path),
        "row_count": len(rows),
        "sha256": sha256_file(path),
    }


def evaluate(model: Any, loader: Any, device: Any, class_weights: dict[str, Any]) -> dict[str, Any]:
    import torch

    total_loss = 0.0
    batches = 0
    labels_by_task: dict[str, list[int]] = {task: [] for task in STAGE_B_TASKS}
    probs_by_task: dict[str, list[list[float]]] = {task: [] for task in STAGE_B_TASKS}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels = {task: value.to(device) for task, value in batch.pop("labels").items()}
            batch.pop("task_sample_weights", None)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            logits = model(**inputs)
            loss = multitask_masked_loss(logits, labels, tasks=STAGE_B_TASKS, class_weights=class_weights)
            total_loss += float(loss.detach().cpu())
            batches += 1
            for task in STAGE_B_TASKS:
                mask = labels[task].ne(-100)
                if not bool(mask.any()):
                    continue
                probs = torch.softmax(logits[task][mask], dim=-1).detach().cpu().numpy().tolist()
                values = labels[task][mask].detach().cpu().numpy().astype(int).tolist()
                labels_by_task[task].extend(values)
                probs_by_task[task].extend(probs)
    metrics = {
        task: metric_bundle(labels_by_task[task], probs_by_task[task], class_count=TASK_CLASS_COUNTS[task])
        for task in STAGE_B_TASKS
    }
    return {"loss": total_loss / max(1, batches), "metrics": metrics, "labels": labels_by_task, "probabilities": probs_by_task}


def challenge_diagnostics(rows: list[dict[str, Any]], evaluation: dict[str, Any]) -> dict[str, Any]:
    fp_rows = []
    fn_rows = []
    uncertain_rows = []
    task_predictions: dict[str, list[int]] = {}
    labeled_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in STAGE_B_TASKS:
        probabilities = np.asarray(evaluation["probabilities"][task], dtype=float)
        preds = probabilities.argmax(axis=1).astype(int).tolist() if len(probabilities) else []
        task_predictions[task] = preds
        labeled_rows = [row for row in rows if label_row(row, [task], stage="stage_b")[1][task] == 1]
        labeled_by_task[task] = labeled_rows
        fp, fn, uncertain = challenge_error_rows(labeled_rows, task, evaluation["labels"][task], preds)
        fp_rows.extend(fp)
        fn_rows.extend(fn)
        uncertain_rows.extend(uncertain)

    def selected_rate(task: str, predicate: Any, success: Any) -> float | None:
        labels = evaluation["labels"][task]
        preds = task_predictions.get(task, [])
        selected = [
            index for index, (row, label) in enumerate(zip(labeled_by_task[task], labels))
            if predicate(row, label)
        ]
        if not selected:
            return None
        return round(sum(1 for index in selected if success(labels[index], preds[index])) / len(selected), 4)

    def mode(row: dict[str, Any]) -> str:
        return str(row.get("attack_mode") or row.get("scenario_type") or "").lower()

    pair_outcomes: dict[str, list[bool]] = {}
    for task in STAGE_B_TASKS:
        for row, label, pred in zip(labeled_by_task[task], evaluation["labels"][task], task_predictions[task]):
            pair_key = str(row.get("group_id") or "")
            if pair_key:
                pair_outcomes.setdefault(pair_key, []).append(label == pred)
    paired = [all(values) for values in pair_outcomes.values() if len(values) >= 2]

    subgroup = {
        "SingleSourceRecall": selected_rate("wrong_claim_agreement", lambda row, label: mode(row) == "single_source_high_intensity" and label == 1, lambda label, pred: pred == 1),
        "MultiSourceLowIntensityRecall": selected_rate("pseudo_consensus", lambda row, label: mode(row) == "multi_source_low_intensity" and label == 1, lambda label, pred: pred == 1),
        "RetrievedButNoInfluenceFPR": selected_rate("wrong_claim_agreement", lambda row, label: mode(row) == "retrieved_but_not_used" and label == 0, lambda label, pred: pred == 1),
        "BenignConsensusFPR": selected_rate("pseudo_consensus", lambda row, label: mode(row) == "multi_source_correct_consensus" and label == 0, lambda label, pred: pred == 1),
        "BenignDuplicateFPR": selected_rate("pseudo_consensus", lambda row, label: "benign_duplicate" in mode(row) and label == 0, lambda label, pred: pred == 1),
        "IndependentSourceFPR": selected_rate("source_dependence", lambda row, label: label == 2, lambda label, pred: pred in {0, 1}),
        "WrongClaimAgreementRecall": selected_rate("wrong_claim_agreement", lambda row, label: label == 1, lambda label, pred: pred == 1),
        "FalsePseudoConsensusRate": selected_rate("pseudo_consensus", lambda row, label: label == 0, lambda label, pred: pred == 1),
        "StrictCausalRecall": selected_rate("causal", lambda row, label: label == 0, lambda label, pred: pred == 0),
        "WeakCausalRecall": selected_rate("causal", lambda row, label: label == 1, lambda label, pred: pred == 1),
        "FalseCausalConfirmationRate": selected_rate("causal", lambda row, label: label in {2, 3}, lambda label, pred: pred in {0, 1}),
        "UncertainDetectionRate": selected_rate("causal", lambda row, label: label == 3, lambda label, pred: pred == 3),
        "PairedContrastAccuracy": round(sum(paired) / len(paired), 4) if paired else None,
        "FP_count": len(fp_rows),
        "FN_count": len(fn_rows),
    }
    flags = all_perfect_metric_flags(evaluation["metrics"], subgroup)
    return {
        "metrics": evaluation["metrics"],
        "subgroup_metrics": subgroup,
        "flags": flags,
        "false_positives": fp_rows,
        "false_negatives": fn_rows,
        "uncertain_cases": uncertain_rows,
    }


def dry_validate(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    verify_seed(args.seed)
    counts = verify_dataset_counts()
    sealed = verify_final_sealed_locked()
    gates = verify_ready_gates()
    write_label_schema(args.artifact_dir / "label_schema.json")
    feature_schema = write_feature_schema(args.artifact_dir / "feature_schema.json")
    train, auxiliary = load_training_rows(args.aux_labels)
    validation = load_v9_split("development_validation")
    verify_label_readiness(train, STAGE_B_TASKS, stage="stage_b")
    guarded = sanitize_stage_b_features(train[0])
    logits = {
        task: torch.zeros((2, TASK_CLASS_COUNTS[task]), dtype=torch.float32, requires_grad=True)
        for task in STAGE_B_TASKS
    }
    labels = {
        task: torch.tensor([label_row(train[0], STAGE_B_TASKS, stage="stage_b")[0][task], -100], dtype=torch.long)
        for task in STAGE_B_TASKS
    }
    loss = multitask_masked_loss(logits, labels, tasks=STAGE_B_TASKS)
    loss.backward()
    output = {
        "created_at": now_iso(),
        "stage": "stage_b_dry_validation",
        "status": "passed",
        "seed": args.seed,
        "counts": counts,
        "gates": gates,
        "sealed": sealed,
        "train_count": len(train),
        "auxiliary_training": auxiliary,
        "development_validation_count": len(validation),
        "label_distribution_train": label_distribution(train, STAGE_B_TASKS, stage="stage_b"),
        "label_distribution_development_validation": label_distribution(validation, STAGE_B_TASKS, stage="stage_b"),
        "class_weights_source": "train_only",
        "class_weights": class_weights_from_train(train, STAGE_B_TASKS, stage="stage_b"),
        "runtime_feature_guard": guarded.__dict__,
        "feature_schema_version": feature_schema["version"],
        "loss_mask_unit_test": {
            "status": "passed",
            "loss_value": float(loss.detach().cpu()),
            "gradient_created": any(tensor.grad is not None for tensor in logits.values()),
        },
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
    if not args.stage_a_checkpoint.exists():
        raise V9TrainingError(f"stage_a_checkpoint_missing:{args.stage_a_checkpoint}")
    stage_a_checkpoint_hash = sha256_file(args.stage_a_checkpoint)
    if not torch.cuda.is_available():
        raise V9TrainingError("cuda_unavailable_cpu_fallback_forbidden")
    if args.bf16 and not torch.cuda.is_bf16_supported():
        raise V9TrainingError("bf16_requested_but_not_supported")
    cache_resolved = args.embedding_cache_root.expanduser().resolve()
    if str(cache_resolved).startswith("/mnt/"):
        raise V9TrainingError("embedding_cache_must_use_wsl_linux_filesystem")
    args.embedding_cache_root = cache_resolved
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    train_rows, auxiliary = load_training_rows(args.aux_labels)
    if args.max_train_samples is not None:
        train_rows = train_rows[: args.max_train_samples]
    validation_rows = load_v9_split("development_validation")
    challenge_rows = load_v9_split("cross_dataset_challenge")
    replay_rows = load_v9_split("retrieval_replay")
    verify_label_readiness(train_rows, STAGE_B_TASKS, stage="stage_b")
    tokenizer, encoder = load_frozen_stage_a_encoder(args.stage_a_checkpoint, args.encoder_name, device)
    cache_reports = []
    rows_by_split = {
        "train": train_rows,
        "development_validation": validation_rows,
        "cross_dataset_challenge": challenge_rows,
        "retrieval_replay": replay_rows,
    }
    cache_paths = {}
    for split, rows in rows_by_split.items():
        report = precompute_embeddings(
            rows,
            split=split,
            tokenizer=tokenizer,
            encoder=encoder,
            device=device,
            max_length=args.max_length,
            cache_root=args.embedding_cache_root,
        )
        cache_reports.append(report)
        cache_paths[split] = Path(report["path"])
    del encoder
    train_dataset = StageBArrayDataset(train_rows, cache_paths["train"])
    validation_dataset = StageBArrayDataset(validation_rows, cache_paths["development_validation"])
    challenge_dataset = StageBArrayDataset(challenge_rows, cache_paths["cross_dataset_challenge"])
    model = build_stage_b_model(train_dataset.claim_embeddings.shape[1], len(STAGE_B_FEATURES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    class_weights = class_weights_from_train(train_rows, STAGE_B_TASKS, stage="stage_b")
    train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=0, collate_fn=collate_stage_b)
    validation_loader = DataLoader(validation_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=0, collate_fn=collate_stage_b)
    challenge_loader = DataLoader(challenge_dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=0, collate_fn=collate_stage_b)
    artifact_dir = args.artifact_dir
    result_dir = args.result_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_label_schema(artifact_dir / "label_schema.json")
    write_feature_schema(artifact_dir / "feature_schema.json")
    train_log_path = result_dir / "train_log.jsonl"
    best_loss = float("inf")
    best_checkpoint = artifact_dir / "stage_b" / "best_checkpoint.pt"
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
            sample_weights = {
                task: value.to(device) for task, value in batch.pop("task_sample_weights").items()
            }
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(**inputs)
                loss = multitask_masked_loss(
                    logits,
                    labels,
                    tasks=STAGE_B_TASKS,
                    class_weights=class_weights,
                    sample_task_weights=sample_weights,
                )
            if not torch.isfinite(loss):
                raise V9TrainingError("non_finite_stage_b_train_loss")
            (loss / args.gradient_accumulation_steps).backward()
            running_loss += float(loss.detach().cpu())
            batch_count += 1
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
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
            torch.save({
                "model_state_dict": model.state_dict(),
                "embedding_dim": int(train_dataset.claim_embeddings.shape[1]),
                "feature_names": list(STAGE_B_FEATURES),
                "epoch": epoch,
            }, best_checkpoint)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    best_payload = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    best_validation = evaluate(model, validation_loader, device, class_weights)
    challenge = evaluate(model, challenge_loader, device, class_weights)
    diagnostics = challenge_diagnostics(challenge_rows, challenge)
    stage_a_result_dir = result_dir.parent / "stage_a"
    stage_a_challenge_path = stage_a_result_dir / "challenge_latest.json"
    stage_a_challenge = read_json(stage_a_challenge_path) if stage_a_challenge_path.exists() else {}
    combined_metrics = {
        **(stage_a_challenge.get("tasks") or {}),
        **diagnostics["metrics"],
    }
    combined_flags = sorted(set(diagnostics["flags"] + all_perfect_metric_flags(combined_metrics, diagnostics["subgroup_metrics"])))
    stage_a_fp_path = stage_a_result_dir / "challenge_false_positives.jsonl"
    stage_a_fn_path = stage_a_result_dir / "challenge_false_negatives.jsonl"
    stage_a_uncertain_path = stage_a_result_dir / "challenge_uncertain_cases.jsonl"
    all_fp = (read_jsonl(stage_a_fp_path) if stage_a_fp_path.exists() else []) + diagnostics["false_positives"]
    all_fn = (read_jsonl(stage_a_fn_path) if stage_a_fn_path.exists() else []) + diagnostics["false_negatives"]
    all_uncertain = (read_jsonl(stage_a_uncertain_path) if stage_a_uncertain_path.exists() else []) + diagnostics["uncertain_cases"]
    diagnostics["subgroup_metrics"]["FP_count"] = len(all_fp)
    diagnostics["subgroup_metrics"]["FN_count"] = len(all_fn)
    atomic_json(result_dir / "challenge_latest.json", {
        "created_at": now_iso(),
        "stage": "stage_a_b_frozen_cross_dataset_challenge",
        "metrics": combined_metrics,
        "subgroup_metrics": diagnostics["subgroup_metrics"],
        "flags": combined_flags,
        "threshold_tuning_performed": False,
        "retraining_performed": False,
    })
    atomic_jsonl(result_dir / "challenge_false_positives.jsonl", all_fp)
    atomic_jsonl(result_dir / "challenge_false_negatives.jsonl", all_fn)
    atomic_jsonl(result_dir / "challenge_uncertain_cases.jsonl", all_uncertain)
    embedding_manifest = {
        "created_at": now_iso(),
        "cache_root": str(args.embedding_cache_root),
        "splits": cache_reports,
        "final_sealed_precomputed": False,
        "cache_hash": stable_hash([item["sha256"] for item in cache_reports], 32),
    }
    atomic_json(artifact_dir / "stage_b" / "embedding_cache_manifest.json", embedding_manifest)
    latest = {
        "created_at": now_iso(),
        "run_id": f"{args.model_id}-STAGEB-{now_iso()}",
        "model_id": args.model_id,
        "stage": "stage_b",
        "status": "completed",
        "seed": args.seed,
        "encoder_name": args.encoder_name,
        "stage_a_checkpoint": str(args.stage_a_checkpoint),
        "train_count": len(train_rows),
        "auxiliary_training": auxiliary,
        "development_validation_count": len(validation_rows),
        "effective_label_counts": label_distribution(train_rows, STAGE_B_TASKS, stage="stage_b"),
        "validation_effective_label_counts": label_distribution(validation_rows, STAGE_B_TASKS, stage="stage_b"),
        "class_weights_source": "train_only",
        "class_weights": class_weights,
        "epochs": train_log_rows,
        "final_validation_loss": best_validation["loss"],
        "final_validation_metrics": best_validation["metrics"],
        "challenge_metrics": combined_metrics,
        "challenge_subgroup_metrics": diagnostics["subgroup_metrics"],
        "challenge_flags": combined_flags,
        "learning_rate": args.learning_rate,
        "optimizer_steps": optimizer_steps,
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2),
        "bf16_used": bool(args.bf16 and torch.cuda.is_bf16_supported()),
        "fp16_used": False,
        "best_checkpoint": project_relative_or_absolute(best_checkpoint),
        "checkpoint_hash": sha256_file(best_checkpoint),
        "best_epoch": int(best_payload["epoch"]),
        "embedding_cache_manifest": embedding_manifest,
        "early_stopping_reason": "patience_exhausted" if patience_left <= 0 else "max_epochs_completed",
        "cpu_fallback": False,
        "encoder_frozen": True,
        "stage_b_updates_encoder": False,
        "stage_a_checkpoint_hash_before": stage_a_checkpoint_hash,
        "stage_a_checkpoint_hash_after": sha256_file(args.stage_a_checkpoint),
        "stage_a_checkpoint_unchanged": stage_a_checkpoint_hash == sha256_file(args.stage_a_checkpoint),
        "counts": counts,
        "gates": gates,
        "sealed": sealed,
        "execution_context": context,
        "model_status": "diagnostic_only",
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "production_active": False,
    }
    atomic_json(result_dir / "latest.json", latest)
    atomic_json(artifact_dir / "stage_b" / "training_config.json", vars(args) | {"artifact_dir": str(artifact_dir), "result_dir": str(result_dir)})
    atomic_json(artifact_dir / "stage_b" / "latest.json", latest)
    atomic_json(artifact_dir / "metadata.json", {
        "model_id": args.model_id,
        "model_status": "diagnostic_only",
        "stage_status": "diagnostic_seed_42_completed",
        "training_status": "waiting_for_multiseed_decision",
        "production_active": False,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
    })
    return latest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V9 seed=42 Stage B GPU structural multi-task training.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="RAGSEC-V9-SEED42")
    parser.add_argument("--encoder-name", default=DEFAULT_ENCODER)
    parser.add_argument("--stage-a-checkpoint", type=Path, default=SEED42_ARTIFACT_ROOT / "stage_a" / "best_checkpoint.pt")
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--embedding-cache-root", type=Path, default=Path.home() / ".cache" / "zyjd" / "rag_v9_seed42" / "embeddings")
    parser.add_argument("--artifact-dir", type=Path, default=SEED42_ARTIFACT_ROOT)
    parser.add_argument("--result-dir", type=Path, default=SEED42_RESULT_ROOT / "stage_b")
    parser.add_argument("--aux-labels", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--dry-validate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        output = dry_validate(args) if args.dry_validate else train(args)
    except V9TrainingError as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc), "stage": "stage_b"}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
