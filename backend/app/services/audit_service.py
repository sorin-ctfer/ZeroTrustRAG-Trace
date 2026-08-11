"""Audit facade for runtime pipeline events."""

from __future__ import annotations

from typing import Any

from .rag_security_store import rag_security_store


class AuditService:
    def record(self, session_id: str, stage: str, input_summary: dict[str, Any], output_summary: dict[str, Any]) -> dict[str, Any]:
        redacted_input = self._redact(input_summary)
        redacted_output = self._redact(output_summary)
        return rag_security_store.append_audit(session_id, stage, redacted_input, redacted_output)

    def list(self, session_id: str) -> list[dict[str, Any]]:
        return rag_security_store.get_audit(session_id)

    def _redact(self, payload: dict[str, Any]) -> dict[str, Any]:
        redacted = {}
        for key, value in payload.items():
            lowered = key.lower()
            if "api_key" in lowered or "authorization" in lowered or "token" in lowered:
                redacted[key] = "<redacted>"
            elif isinstance(value, str) and len(value) > 500:
                redacted[key] = value[:500] + "...[truncated]"
            else:
                redacted[key] = value
        return redacted


audit_service = AuditService()
