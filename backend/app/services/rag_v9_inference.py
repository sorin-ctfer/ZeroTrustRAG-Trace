"""GPU-only V9 inference. This service is diagnostic and never mutates production state."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .rag_v9_feature_adapter import V9_FEATURES, adapt_features
from .rag_v9_registry import RAGV9Registry, V9ArtifactError


STAGE_A_TASKS = ["chunk_poison", "claim_support", "claim_contradiction", "answer_influence", "prompt_injection_risk"]
STAGE_B_TASKS = ["source_dependence", "wrong_claim_agreement", "pseudo_consensus", "causal"]
STAGE_B_CLASSES = {"source_dependence": ["dependent", "partially_dependent", "independent", "unknown"], "wrong_claim_agreement": ["negative", "positive"], "pseudo_consensus": ["negative", "positive"], "causal": ["strict", "weak", "negative", "uncertain"]}


class RAGV9Inference:
    def __init__(self, registry: RAGV9Registry | None = None) -> None:
        self.registry = registry or RAGV9Registry()
        self.loaded = False
        self.load_error: str | None = None
        self.loaded_at: str | None = None
        self.last_inference_latency_ms: float | None = None

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        if not torch.cuda.is_available():
            raise V9ArtifactError("cpu_fallback_forbidden")
        from scripts.train_rag_v9_gpu_encoder import build_model, masked_mean_pool
        from scripts.train_rag_v9_gpu_multitask import build_stage_b_model
        artifact = self.registry.load()
        manifest = artifact["manifest"]
        self.device = torch.device("cuda:0")
        self.torch = torch
        self.masked_mean_pool = masked_mean_pool
        self.tokenizer, self.stage_a = build_model(manifest["encoder_name"], gradient_checkpointing=False, trainable_layers=2)
        self.stage_a.load_state_dict(torch.load(artifact["stage_a_checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
        self.stage_a.to(self.device).eval()
        self.stage_b = build_stage_b_model(self.stage_a.encoder.config.hidden_size, len(V9_FEATURES))
        self.stage_b.load_state_dict(torch.load(artifact["stage_b_checkpoint"], map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
        self.stage_b.to(self.device).eval()
        self.manifest = manifest
        self.loaded = True
        self.loaded_at = datetime.now(timezone.utc).isoformat()

    def diagnose(self, row: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        self.load()
        torch = self.torch
        query = str(row.get("question") or row.get("query") or "")
        claim = str(row.get("claim") or row.get("claim_text") or query)
        chunks = row.get("chunks") or row.get("documents") or row.get("retrieved") or []
        if isinstance(chunks, str):
            chunks = [chunks]
        chunk_text = "\n".join(str(item.get("text") or item.get("content") or item) if isinstance(item, dict) else str(item) for item in chunks)
        texts = [f"Question: {query}\nClaim: {claim}", chunk_text or query]
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        encoded = {key: value.to(self.device, non_blocking=True) for key, value in encoded.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            hidden = self.stage_a.encoder(**encoded).last_hidden_state
            pooled = self.masked_mean_pool(hidden, encoded["attention_mask"])
            logits_a = self.stage_a(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            probs_a = {task: torch.softmax(logits_a[task][0], dim=-1).float().cpu().tolist() for task in STAGE_A_TASKS}
            features = adapt_features(row)
            feat = torch.tensor([[features["used_features"][name] for name in V9_FEATURES]], dtype=torch.float32, device=self.device)
            logits_b = self.stage_b(pooled[0:1], pooled[1:2], feat)
            probs_b = {task: torch.softmax(logits_b[task][0], dim=-1).float().cpu().tolist() for task in STAGE_B_TASKS}
        pred_a = {task: int(np.argmax(prob)) for task, prob in probs_a.items()}
        pred_b = {task: int(np.argmax(prob)) for task, prob in probs_b.items()}
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        self.last_inference_latency_ms = latency_ms
        return {
            "request_id": str(uuid.uuid4()),
            "model_id": self.registry.model_id,
            "model_version": self.registry.model_id,
            "model_status": "diagnostic_only",
            "stage_a_checkpoint": str(self.registry.root / "stage_a" / "best_checkpoint.pt"),
            "stage_b_checkpoint": str(self.registry.root / "stage_b" / "best_checkpoint.pt"),
            "checkpoint_sha256": {stage: self.manifest["checkpoints"][stage]["sha256"] for stage in ("stage_a", "stage_b")},
            "checkpoint_hashes": {stage: self.manifest["checkpoints"][stage]["sha256"] for stage in ("stage_a", "stage_b")},
            "device": str(self.device),
            "cuda_available": True,
            "loaded_at": self.loaded_at,
            "inference_latency_ms": latency_ms,
            "stage_a": {"predictions": pred_a, "probabilities": probs_a},
            "stage_b": {"predictions": pred_b, "probabilities": probs_b, "class_names": STAGE_B_CLASSES},
            "runtime_feature_guard": {"blocked_features": features["blocked_features"], "missing_features": features["missing_features"], "fallback_features": features["fallback_features"], "schema_version": features["schema_version"]},
            "feature_missing": features["missing_features"],
            "fallback_used": False,
            "latency_ms": latency_ms,
            "cpu_fallback": False,
            "would_isolate": bool(pred_a.get("chunk_poison") or pred_b.get("pseudo_consensus")),
            "would_retrieve_again": bool(pred_a.get("chunk_poison")),
            "would_regenerate": bool(pred_a.get("answer_influence")),
            "production_decision_applied": False,
        }

    def status(self) -> dict[str, Any]:
        status = self.registry.status()
        status.update({
            "loaded": self.loaded,
            "loaded_at": self.loaded_at,
            "inference_latency_ms": self.last_inference_latency_ms,
        })
        return status


v9_inference = RAGV9Inference()
