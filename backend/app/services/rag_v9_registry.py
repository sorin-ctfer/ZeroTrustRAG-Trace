"""Read-only registry and integrity checks for the V9 diagnostic artifact."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class V9ArtifactError(RuntimeError):
    pass


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
DEFAULT_MODEL_ID = "RAGSEC-V9-PUBLIC-AUX-SEED42"
ALLOWED_MODEL_IDS = {"RAGSEC-V9-SEED42", "RAGSEC-V9-PUBLIC-AUX-SEED42"}


def selected_model_id() -> str:
    model_id = os.environ.get("RAG_V9_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    if model_id not in ALLOWED_MODEL_IDS:
        raise V9ArtifactError(f"unsupported_model_id:{model_id}")
    return model_id


ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security" / selected_model_id()
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v9_seed42"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class RAGV9Registry:
    model_id = DEFAULT_MODEL_ID

    def __init__(self, root: Path | None = None, model_id: str | None = None) -> None:
        configured_id = model_id or selected_model_id()
        if configured_id not in ALLOWED_MODEL_IDS:
            raise V9ArtifactError(f"unsupported_model_id:{configured_id}")
        self.model_id = configured_id
        self.root = root or (PROJECT_ROOT / "model_artifacts" / "rag_security" / configured_id)

    def _load_manifest(self) -> dict[str, Any]:
        manifest_path = self.root / "model_manifest.json"
        if manifest_path.exists():
            return read_json(manifest_path)
        metadata_path = self.root / "metadata.json"
        if not metadata_path.exists():
            raise V9ArtifactError("missing_artifact:model_manifest.json")
        metadata = read_json(metadata_path)
        stage_a = read_json(self.root / "stage_a" / "latest.json")
        stage_b = read_json(self.root / "stage_b" / "latest.json")
        sealed = stage_b.get("sealed") or stage_a.get("sealed") or {}
        v6_sealed = sealed.get("v6_final_sealed", {})
        v9_sealed = sealed.get("v9_final_sealed", {})
        return {
            "model_id": metadata.get("model_id") or stage_b.get("model_id") or self.root.name,
            "seed": stage_b.get("seed") or stage_a.get("seed"),
            "encoder_name": stage_a.get("encoder_name"),
            "model_status": metadata.get("model_status") or stage_b.get("model_status"),
            "production_eligible": metadata.get("production_eligible", False),
            "production_active": metadata.get("production_active", stage_b.get("production_active", False)),
            "checkpoints": {
                "stage_a": {
                    "path": stage_a.get("best_checkpoint"),
                    "sha256": stage_a.get("checkpoint_hash"),
                },
                "stage_b": {
                    "path": stage_b.get("best_checkpoint"),
                    "sha256": stage_b.get("checkpoint_hash"),
                },
            },
            "label_schema_hash": sha256_file(self.root / "label_schema.json"),
            "feature_schema_hash": sha256_file(self.root / "feature_schema.json"),
            "sealed": {
                "v6_consumed": sealed.get("v6_consumed", v6_sealed.get("consumed", False)),
                "v9_consumed": sealed.get("v9_consumed", v9_sealed.get("consumed", False)),
                "v9_evaluation_count": sealed.get("v9_evaluation_count", v9_sealed.get("evaluation_count", 0)),
            },
            "source_manifest": "metadata.json",
        }

    def verify(self) -> dict[str, Any]:
        required = ["label_schema.json", "feature_schema.json"]
        for name in required:
            if not (self.root / name).exists():
                raise V9ArtifactError(f"missing_artifact:{name}")
        manifest = self._load_manifest()
        expected_model_id = self.model_id or manifest.get("model_id")
        if manifest.get("model_id") != expected_model_id or manifest.get("seed") != 42:
            raise V9ArtifactError("model_identity_mismatch")
        self.model_id = manifest["model_id"]
        if manifest.get("model_status") != "diagnostic_only" or manifest.get("production_eligible") is not False:
            raise V9ArtifactError("diagnostic_gate_mismatch")
        for stage in ("stage_a", "stage_b"):
            latest = read_json(self.root / stage / "latest.json")
            if latest.get("status") != "completed" or latest.get("seed") != 42 or latest.get("cpu_fallback") is not False:
                raise V9ArtifactError(f"{stage}_training_gate_mismatch")
            checkpoint = self.root / stage / "best_checkpoint.pt"
            if not checkpoint.exists():
                raise V9ArtifactError(f"missing_checkpoint:{stage}")
            expected = manifest.get("checkpoints", {}).get(stage, {}).get("sha256")
            if expected and sha256_file(checkpoint) != expected:
                raise V9ArtifactError(f"checkpoint_hash_mismatch:{stage}")
        for name, key in (("label_schema.json", "label_schema_hash"), ("feature_schema.json", "feature_schema_hash")):
            expected = manifest.get(key)
            if expected and sha256_file(self.root / name) != expected:
                raise V9ArtifactError(f"schema_hash_mismatch:{name}")
        sealed = manifest.get("sealed", {})
        if sealed.get("v6_consumed") or sealed.get("v9_consumed") or sealed.get("v9_evaluation_count", 0) != 0:
            raise V9ArtifactError("sealed_artifact_consumed")
        return manifest

    def load(self) -> dict[str, Any]:
        manifest = self.verify()
        return {
            "manifest": manifest,
            "label_schema": read_json(self.root / "label_schema.json"),
            "feature_schema": read_json(self.root / "feature_schema.json"),
            "stage_a_checkpoint": self.root / "stage_a" / "best_checkpoint.pt",
            "stage_b_checkpoint": self.root / "stage_b" / "best_checkpoint.pt",
        }

    def status(self) -> dict[str, Any]:
        try:
            manifest = self.verify()
            cuda_available = False
            device = "unavailable"
            try:
                import torch

                cuda_available = bool(torch.cuda.is_available())
                device = "cuda" if cuda_available else "cuda_unavailable"
            except Exception:
                cuda_available = False
                device = "torch_unavailable"
            return {
                "model_id": manifest.get("model_id"),
                "status": manifest.get("model_status"),
                "available": cuda_available,
                "diagnostic_available": cuda_available,
                "device": device,
                "cuda_available": cuda_available,
                "production_active": bool(manifest.get("production_active", False)),
                "production_eligible": bool(manifest.get("production_eligible", False)),
                "stage_a_checkpoint": str(self.root / "stage_a" / "best_checkpoint.pt"),
                "stage_b_checkpoint": str(self.root / "stage_b" / "best_checkpoint.pt"),
                "checkpoint_sha256": {
                    stage: manifest.get("checkpoints", {}).get(stage, {}).get("sha256")
                    for stage in ("stage_a", "stage_b")
                },
                "label_schema_hash": manifest.get("label_schema_hash"),
                "feature_schema_hash": manifest.get("feature_schema_hash"),
                "gate": "diagnostic_only",
                "error": None,
            }
        except Exception as exc:
            return {
                "model_id": self.model_id,
                "status": "unavailable",
                "available": False,
                "diagnostic_available": False,
                "device": "unavailable",
                "cuda_available": False,
                "production_active": False,
                "production_eligible": False,
                "gate": "diagnostic_only",
                "error": str(exc),
            }
