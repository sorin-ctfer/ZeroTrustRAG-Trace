"""Typed exceptions and API error payload helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4


class RagSecurityError(RuntimeError):
    """User-visible runtime error with a stable error code."""

    def __init__(self, code: str, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


def error_payload(code: str, message: str, detail: str = "") -> dict[str, str]:
    return {
        "code": code,
        "message": message,
        "detail": detail,
        "request_id": f"REQ-{uuid4().hex[:12]}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
