"""RAG security model registry endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..services.rag_model_registry_service import rag_model_registry_service

router = APIRouter(prefix="/api/rag-models", tags=["rag-models"])


def _response(data=None, error: str | None = None, status_code: int = 200, code: str | None = None):
    return JSONResponse(
        status_code=status_code,
        content={
            "success": error is None,
            "data": data if error is None else None,
            "error": {"code": code or "error", "message": error} if error else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@router.get("")
def list_rag_models():
    return _response(rag_model_registry_service.list_models())


@router.get("/status")
def rag_model_status():
    return _response(rag_model_registry_service.status())


@router.get("/{model_version}")
def get_rag_model(model_version: str):
    model = rag_model_registry_service.get_model_version(model_version)
    if model is None:
        return _response(error="model version is not registered", status_code=404, code="not_found")
    return _response(model)


@router.post("/{model_version}/activate")
def activate_rag_model(model_version: str):
    try:
        return _response(rag_model_registry_service.activate(model_version))
    except ValueError as exc:
        return _response(error=str(exc), status_code=400, code="activation_rejected")


@router.post("/{model_version}/deactivate")
def deactivate_rag_model(model_version: str):
    try:
        return _response(rag_model_registry_service.deactivate(model_version))
    except ValueError as exc:
        return _response(error=str(exc), status_code=404, code="not_found")


@router.post("/reload")
def reload_rag_models():
    return _response(rag_model_registry_service.reload())
