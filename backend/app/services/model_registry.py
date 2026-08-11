"""Runtime model registry facade."""

from __future__ import annotations

from typing import Any

from ..core.config import release_state
from .rag_model_registry_service import rag_model_registry_service
from .rag_trained_model_runtime_service import rag_trained_model_runtime_service


class ModelRegistry:
    def list_models(self) -> list[dict[str, Any]]:
        scanned = rag_trained_model_runtime_service.scan_models()
        legacy = rag_model_registry_service.list_models()
        merged: dict[str, dict[str, Any]] = {}
        for item in scanned + legacy:
            model_id = item.get("model_id") or item.get("model_version") or item.get("task") or "unknown"
            current = merged.get(model_id, {})
            merged[model_id] = {
                **current,
                **item,
                "production_active": False,
                "eligible_for_shadow": False,
                "diagnostic_only": item.get("status") in {"rejected", "diagnostic_only"} or item.get("diagnostic_available", False),
                "release_state": release_state(),
            }
        return sorted(merged.values(), key=lambda row: str(row.get("model_id", "")), reverse=True)

    def get(self, model_id: str) -> dict[str, Any] | None:
        return next((item for item in self.list_models() if item.get("model_id") == model_id or item.get("model_version") == model_id), None)

    def activate_diagnostic(self, model_id: str) -> dict[str, Any]:
        model = self.get(model_id)
        if model is None:
            raise ValueError("model not found")
        return {
            **model,
            "diagnostic_active": True,
            "production_active": False,
            "release_state": release_state(),
            "message": "仅激活诊断视图，不会进入 Shadow 或 Production。",
        }

    def deactivate(self, model_id: str) -> dict[str, Any]:
        model = self.get(model_id)
        if model is None:
            raise ValueError("model not found")
        return {**model, "diagnostic_active": False, "production_active": False}

    def metrics(self, model_id: str) -> dict[str, Any]:
        model = self.get(model_id) or {}
        return {
            "model_id": model_id,
            "status": model.get("status", "unknown"),
            "production_active": False,
            "eligible_for_shadow": False,
            "diagnostic_available": bool(model.get("diagnostic_available", False)),
            "tasks": model.get("tasks", []),
            "rejection_reason": model.get("rejection_reason", ""),
            "metrics_source": "historical_aggregate_or_runtime_diagnostic",
            "eligible_for_release_gate": False,
        }


model_registry = ModelRegistry()
