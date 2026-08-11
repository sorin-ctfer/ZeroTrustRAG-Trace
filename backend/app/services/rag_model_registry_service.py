"""Local model registry and shadow inference for RAG security models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .rag_feature_extraction_service import rag_feature_extraction_service
from .rag_security_training_service import _sha256

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security"
REGISTRY_FILE = ARTIFACT_ROOT / "model_registry.json"
HASH_FILE = ARTIFACT_ROOT / "artifact_hashes.json"


class RagModelRegistryService:
    def __init__(self, artifact_root: Path = ARTIFACT_ROOT) -> None:
        self.artifact_root = artifact_root
        self.registry_file = artifact_root / "model_registry.json"
        self.hash_file = artifact_root / "artifact_hashes.json"
        self._registry: dict[str, Any] = {}
        self._models: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> dict[str, Any]:
        self._registry = self._read_registry()
        self._models = {}
        for task, entry in self._registry.get("tasks", {}).items():
            if entry.get("status") not in {"candidate", "production_active"}:
                continue
            artifact_path = entry.get("artifact_path")
            if not artifact_path:
                continue
            try:
                self._models[task] = self._load_artifact(entry)
            except Exception as exc:
                entry["load_error"] = str(exc)
                entry["fallback"] = True
        return self.status()

    def _read_registry(self) -> dict[str, Any]:
        if not self.registry_file.exists():
            return {
                "schema_version": 1,
                "model_version": "none",
                "production_active": False,
                "shadow_mode": False,
                "tasks": {},
            }
        return json.loads(self.registry_file.read_text(encoding="utf-8"))

    def _hashes(self) -> dict[str, str]:
        if not self.hash_file.exists():
            return {}
        return json.loads(self.hash_file.read_text(encoding="utf-8"))

    def _load_artifact(self, entry: dict[str, Any]) -> dict[str, Any]:
        artifact_ref = Path(entry["artifact_path"])
        candidates = [artifact_ref] if artifact_ref.is_absolute() else [
            self.artifact_root / artifact_ref.name,
            self.artifact_root / artifact_ref,
            PROJECT_ROOT / artifact_ref,
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[-1])
        expected = entry.get("artifact_sha256") or self._hashes().get(path.name)
        if expected and _sha256(path) != expected:
            raise ValueError("artifact sha256 mismatch")
        artifact = joblib.load(path)
        task = artifact.get("task")
        expected_features = rag_feature_extraction_service.feature_names(task)
        if artifact.get("feature_names") != expected_features:
            raise ValueError("feature schema mismatch")
        if artifact.get("threshold") is None:
            raise ValueError("threshold missing")
        return artifact

    def list_models(self) -> list[dict[str, Any]]:
        registry = self._registry
        return [
            {**entry, "registry_model_version": registry.get("model_version")}
            for entry in registry.get("tasks", {}).values()
        ]

    def status(self) -> dict[str, Any]:
        return {
            "registry_present": self.registry_file.exists(),
            "model_version": self._registry.get("model_version", "none"),
            "dataset_version": self._registry.get("dataset_version"),
            "split_version": self._registry.get("split_version"),
            "production_active": bool(self._registry.get("production_active")),
            "shadow_mode": bool(self._registry.get("shadow_mode")),
            "loaded_tasks": sorted(self._models),
            "tasks": self._registry.get("tasks", {}),
        }

    def get_model_version(self, model_version: str) -> dict[str, Any] | None:
        if model_version == self._registry.get("model_version"):
            return self._registry
        for entry in self._registry.get("tasks", {}).values():
            if entry.get("model_version") == model_version:
                return entry
        return None

    def activate(self, model_version: str) -> dict[str, Any]:
        entry = self.get_model_version(model_version)
        if entry is None:
            raise ValueError("model version is not registered")
        if entry.get("status") in {"rejected", "blocked"}:
            raise ValueError("rejected or blocked model cannot be activated")
        if isinstance(entry.get("threshold"), dict) and entry["threshold"].get("value") is None:
            raise ValueError("threshold missing")
        gate = entry.get("release_gate") or {}
        if gate and not gate.get("passed"):
            raise ValueError("release gate not passed")
        raise ValueError("production activation is disabled in this stage; candidate models run in shadow mode only")

    def deactivate(self, model_version: str) -> dict[str, Any]:
        if self.get_model_version(model_version) is None:
            raise ValueError("model version is not registered")
        return self.status()

    def predict(self, task: str, features: dict[str, float]) -> dict[str, Any]:
        artifact = self._models.get(task)
        entry = self._registry.get("tasks", {}).get(task, {})
        if artifact is None:
            return {
                "task": task,
                "model_available": False,
                "rule_fallback_used": True,
                "fallback_reason": entry.get("blocked_reason") or entry.get("load_error") or "model_not_loaded",
                "model_status": entry.get("status", "blocked"),
            }
        names = artifact["feature_names"]
        vector = np.asarray([[float(features.get(name, 0.0) or 0.0) for name in names]], dtype=float)
        probability = float(artifact["model"].predict_proba(vector)[0, 1])
        threshold = float(artifact["threshold"])
        return {
            "task": task,
            "model_available": True,
            "model_version": artifact.get("model_version"),
            "model_status": entry.get("status", "candidate"),
            "feature_version": artifact.get("feature_version"),
            "threshold_version": (entry.get("threshold") or {}).get("threshold_version"),
            "prediction_probability": round(probability, 4),
            "threshold": threshold,
            "prediction": int(probability >= threshold),
            "shadow_mode": True,
            "rule_fallback_used": True,
            "fallback_reason": "shadow_mode_rule_controls_action",
        }


rag_model_registry_service = RagModelRegistryService()
