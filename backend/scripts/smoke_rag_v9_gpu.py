#!/usr/bin/env python
"""Run the gated V9 encoder and CUDA training smoke tests without CPU fallback."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import socket
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TASKS = (
    "chunk_poison",
    "source_dependence",
    "wrong_claim_agreement",
    "pseudo_consensus",
    "answer_influence",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def result_sha256(payload: dict[str, Any]) -> str:
    canonical = {key: value for key, value in payload.items() if key != "result_sha256"}
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def execution_metadata() -> dict[str, Any]:
    kernel = platform.release()
    expected_python = (Path(__file__).resolve().parents[1] / ".venv/bin/python").resolve()
    actual_python = Path(sys.executable).resolve()
    working_directory = Path.cwd().resolve()
    backend_root = Path(__file__).resolve().parents[1]
    wsl_detected = "microsoft" in kernel.lower() or "WSL_DISTRO_NAME" in os.environ
    dev_dxg_present = Path("/dev/dxg").exists()
    external_marker = os.environ.get("RAG_V9_WSL_GPU_SMOKE_EXTERNAL") == "1"
    external_context_valid = all((
        external_marker,
        wsl_detected,
        dev_dxg_present,
        actual_python == expected_python,
        working_directory == backend_root,
    ))
    if external_context_valid:
        execution_context = "wsl_native_user_terminal"
        executed_by = "external_local_execution"
    elif external_marker:
        execution_context = "invalid_external_execution_context"
        executed_by = "untrusted_execution"
    else:
        execution_context = "codex_sandbox_without_gpu_passthrough"
        executed_by = "codex_tool_execution"
    return {
        "execution_context": execution_context,
        "executed_by": executed_by,
        "python_executable": str(actual_python),
        "working_directory": str(working_directory),
        "hostname": socket.gethostname(),
        "kernel_version": kernel,
        "wsl_detected": wsl_detected,
        "dev_dxg_present": dev_dxg_present,
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None or Path("/usr/lib/wsl/lib/nvidia-smi").exists(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "eligible_for_gpu_gate_decision": external_context_valid,
    }


def row_text(row: dict[str, Any]) -> str:
    documents = "\n".join(str(doc.get("content") or "") for doc in (row.get("documents") or []))
    return f"Question: {row.get('question', '')}\nDocuments:\n{documents}"


def balanced_rows(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    eligible = [row for row in rows if row.get("task_labels", {}).get("chunk_poison") in (0, 1)]
    rng = random.Random(seed)
    by_label = {
        label: [row for row in eligible if int(row["task_labels"]["chunk_poison"]) == label]
        for label in (0, 1)
    }
    for values in by_label.values():
        rng.shuffle(values)
    selected = by_label[0][: count // 2] + by_label[1][: count - count // 2]
    if len(selected) != count:
        raise RuntimeError(f"insufficient_balanced_rows:{len(selected)}/{count}")
    rng.shuffle(selected)
    return selected


def task_distributions(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for task in TASKS:
        counts = Counter(str(row.get("task_labels", {}).get(task)) for row in rows)
        result[task] = dict(sorted(counts.items()))
    return result


class TokenizedRows(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        encoded = self.tokenizer(row_text(row), truncation=True, max_length=self.max_length)
        encoded["labels"] = int(row["task_labels"]["chunk_poison"])
        return encoded


class EncoderClassifier(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(int(encoder.config.hidden_size), 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


def freeze_encoder(model: EncoderClassifier, trainable_layers: int) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
    layers = getattr(getattr(model.encoder, "encoder", None), "layer", None)
    if layers is None:
        layers = getattr(getattr(getattr(model.encoder, "transformer", None), "layer", None), "__iter__", None)
        if layers is not None:
            layers = list(model.encoder.transformer.layer)
    if layers is not None:
        for layer in list(layers)[-trainable_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def evaluate(model: EncoderClassifier, loader: DataLoader, device: torch.device) -> float:
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            loss = criterion(model(**inputs), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("non_finite_validation_loss")
            losses.append(float(loss.detach()))
    return sum(losses) / len(losses)


def load_components(encoder_name: str, device: torch.device, trainable_layers: int) -> tuple[Any, EncoderClassifier]:
    tokenizer = AutoTokenizer.from_pretrained(encoder_name, local_files_only=True)
    encoder = AutoModel.from_pretrained(encoder_name, local_files_only=True)
    if hasattr(encoder, "gradient_checkpointing_enable"):
        encoder.gradient_checkpointing_enable()
    model = EncoderClassifier(encoder)
    freeze_encoder(model, trainable_layers)
    model.to(device)
    if next(model.parameters()).device.type != "cuda":
        raise RuntimeError("model_not_on_cuda")
    return tokenizer, model


def run_attempt(
    encoder_name: str,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    checkpoint_dir: Path,
    max_length: int,
    accumulation: int,
    trainable_layers: int,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    tokenizer, model = load_components(encoder_name, device, trainable_layers)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = DataLoader(
        TokenizedRows(train_rows, tokenizer, max_length), batch_size=1, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collator,
    )
    validation_loader = DataLoader(
        TokenizedRows(validation_rows, tokenizer, max_length), batch_size=2, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collator,
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    criterion = nn.CrossEntropyLoss()
    tracked_name, tracked_parameter = next((name, p) for name, p in model.named_parameters() if p.requires_grad)
    before = tracked_parameter.detach().cpu().clone()
    losses: list[float] = []
    optimizer_steps = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for step, batch in enumerate(train_loader, start=1):
        labels = batch.pop("labels").to(device)
        inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = criterion(model(**inputs), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("non_finite_train_loss")
        (loss / accumulation).backward()
        losses.append(float(loss.detach()))
        if step % accumulation == 0 or step == len(train_loader):
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
    parameters_changed = not torch.equal(before, dict(model.named_parameters())[tracked_name].detach().cpu())
    validation_loss = evaluate(model, validation_loader, device)
    trainable_state = {name: value.detach().cpu() for name, value in model.state_dict().items() if name == tracked_name or name.startswith("classifier.") or any(name.startswith(prefix) for prefix in ("encoder.encoder.layer.10.", "encoder.encoder.layer.11."))}
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(trainable_state, checkpoint_dir / "trainable_state.pt")
    atomic_json(checkpoint_dir / "checkpoint.json", {"encoder_name": encoder_name, "max_length": max_length})
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer, reloaded = load_components(encoder_name, device, trainable_layers)
    state = torch.load(checkpoint_dir / "trainable_state.pt", map_location="cpu", weights_only=True)
    reloaded.load_state_dict(state, strict=False)
    probe = tokenizer(row_text(validation_rows[0]), truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = reloaded(**{key: value.to(device) for key, value in probe.items()})
    if not torch.isfinite(logits).all():
        raise RuntimeError("non_finite_reloaded_inference")
    return {
        "max_length": max_length,
        "gradient_accumulation_steps": accumulation,
        "train_loss": sum(losses) / len(losses),
        "validation_loss": validation_loss,
        "optimizer_steps": optimizer_steps,
        "parameters_changed": parameters_changed,
        "changed_parameter": tracked_name,
        "checkpoint_saved": (checkpoint_dir / "trainable_state.pt").exists(),
        "checkpoint_reloaded": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the gated V9 CUDA encoder and training smoke tests.")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data/results/rag_v9_gpu_smoke_test/latest.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    output = Path(args.output)
    started_at = now_iso()
    context = execution_metadata()
    result: dict[str, Any] = {
        "created_at": started_at, "started_at": started_at, "completed_at": None,
        "encoder_name": args.encoder, "status": "not_executed",
        "train_samples": 0, "validation_samples": 0, "epoch": 1, "seed": 42,
        "task_distributions": {}, "train_loss": None, "validation_loss": None,
        "optimizer_steps": 0, "parameters_changed": False,
        "checkpoint_saved": False, "checkpoint_reloaded": False,
        "gpu_name": None, "peak_gpu_memory_mib": 0.0,
        "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()), "cuda_device_count": 0,
        "bf16_used": True, "fp16_used": False, "gradient_checkpointing": True,
        "freeze_encoder_layers": True, "num_workers": 2, "pin_memory": True,
        "oom_retry_count": 0, "cpu_fallback": False, "exit_code": None,
        "is_model_failure": False, "is_cuda_setup_failure": False,
        **context,
    }
    if not result["eligible_for_gpu_gate_decision"]:
        result.update({
            "status": "not_executed",
            "training_status": "waiting_for_local_wsl_gpu_execution",
            "failure_category": "execution_context_mismatch",
            "completed_at": now_iso(),
            "exit_code": 3,
        })
        result["duration_seconds"] = round(time.perf_counter() - started, 3)
        result["result_sha256"] = result_sha256(result)
        atomic_json(output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return 3
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda_unavailable")
        result["cuda_device_count"] = torch.cuda.device_count()
        result["gpu_name"] = torch.cuda.get_device_name(0)
        device = torch.device("cuda:0")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        tokenizer, encoder_probe = load_components(args.encoder, device, 2)
        probe = tokenizer(["这是中文安全审计问题。", "This is an English security audit question."], padding=True, return_tensors="pt")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            probe_hidden = encoder_probe.encoder(**{key: value.to(device) for key, value in probe.items()}).last_hidden_state
        if probe_hidden.device.type != "cuda":
            raise RuntimeError("embedding_not_on_cuda")
        result["encoder_gpu_test"] = {"status": "completed", "languages": ["zh", "en"], "embedding_device": str(probe_hidden.device), "embedding_shape": list(probe_hidden.shape)}
        del encoder_probe
        gc.collect()
        torch.cuda.empty_cache()
        audit = read_json(PROJECT_ROOT / "data/results/rag_v9_training/shortcut_audit.json")
        leakage = read_json(PROJECT_ROOT / "data/processed/rag_v9/leakage_report.json")
        if audit.get("status") != "passed" or leakage.get("strict_overlap_count") != 0:
            raise RuntimeError("blocked_dataset_shortcut")
        train_rows = balanced_rows(read_jsonl(PROJECT_ROOT / "data/processed/rag_v9/train.jsonl"), 128, 42)
        validation_rows = balanced_rows(read_jsonl(PROJECT_ROOT / "data/processed/rag_v9/development_validation.jsonl"), 64, 43)
        if {row["group_id"] for row in train_rows} & {row["group_id"] for row in validation_rows}:
            raise RuntimeError("group_overlap")
        result.update({
            "train_samples": len(train_rows), "validation_samples": len(validation_rows),
            "task_distributions": {"train": task_distributions(train_rows), "validation": task_distributions(validation_rows)},
        })
        attempts = [(256, 16, 2), (192, 24, 2), (160, 32, 1)]
        last_oom: Exception | None = None
        for attempt_index, (max_length, accumulation, trainable_layers) in enumerate(attempts):
            try:
                checkpoint_dir = PROJECT_ROOT / "model_artifacts/rag_security/v9_gpu_smoke/checkpoint"
                result.update(run_attempt(args.encoder, train_rows, validation_rows, checkpoint_dir, max_length, accumulation, trainable_layers))
                last_oom = None
                break
            except torch.cuda.OutOfMemoryError as exc:
                last_oom = exc
                result["oom_retry_count"] = attempt_index + 1
                gc.collect()
                torch.cuda.empty_cache()
        if last_oom is not None:
            raise RuntimeError("blocked_gpu_oom") from last_oom
        result.update({
            "status": "passed", "training_status": "gpu_smoke_passed",
            "gpu_name": torch.cuda.get_device_name(0),
            "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 2),
            "gpu_memory_allocated_mib": round(torch.cuda.memory_allocated(device) / 1024**2, 2),
            "model_cache_path": str(Path.home() / ".cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"),
        })
    except Exception as exc:
        result.update({
            "status": "failed", "training_status": str(exc), "error_type": type(exc).__name__, "error": str(exc),
            "failure_category": "gpu_smoke_execution_failure", "is_model_failure": True,
        })
    result["exit_code"] = 0 if result["status"] == "passed" else 2
    result["completed_at"] = now_iso()
    result["duration_seconds"] = round(time.perf_counter() - started, 3)
    result["result_sha256"] = result_sha256(result)
    atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
