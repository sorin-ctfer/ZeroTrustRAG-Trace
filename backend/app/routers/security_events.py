"""Security event audit endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from ..services.security_event_service import security_event_service

router = APIRouter(prefix="/api/security-events", tags=["security-events"])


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
def list_security_events(session_id: str | None = Query(default=None)):
    return _response(security_event_service.list_events(session_id))


@router.get("/{security_event_id}")
def get_security_event(security_event_id: str):
    event = security_event_service.get(security_event_id)
    if event is None:
        return _response(error="Security event does not exist", status_code=404, code="not_found")
    return _response(event)
