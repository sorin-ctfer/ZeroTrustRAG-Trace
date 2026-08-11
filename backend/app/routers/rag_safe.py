"""Safe RAG chat endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..services.bailian_llm_service import BailianConfigurationError
from ..services.safe_rag_service import safe_rag_service

router = APIRouter(prefix="/api/rag-safe", tags=["rag-safe"])


def _response(data=None, error: str | None = None, status_code: int = 200):
    return JSONResponse(
        status_code=status_code,
        content={
            "success": error is None,
            "data": data if error is None else None,
            "error": error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


class SafeChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    provider_mode: str = "auto"


@router.post("/chat")
def safe_chat(req: SafeChatRequest):
    try:
        return _response(safe_rag_service.chat(req.question, req.session_id, req.top_k, req.provider_mode))
    except BailianConfigurationError as exc:
        return _response(error=str(exc), status_code=503)
    except ValueError as exc:
        return _response(error=str(exc), status_code=400)
    except Exception as exc:
        return _response(error=f"Safe RAG operation failed: {exc}", status_code=502)
