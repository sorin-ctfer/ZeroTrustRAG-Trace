"""Delete transaction endpoints for quarantined RAG poisoning evidence."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..services.delete_transaction_service import DeleteTransactionError, delete_transaction_service

router = APIRouter(prefix="/api/delete-transactions", tags=["delete-transactions"])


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


def _handle_error(exc: Exception):
    if isinstance(exc, DeleteTransactionError):
        return _response(error=str(exc), status_code=exc.status_code, code=exc.code)
    return _response(error=str(exc), status_code=500, code="internal_error")


class DeleteTransactionCreateRequest(BaseModel):
    security_event_id: str = Field(min_length=1)


@router.post("")
def create_delete_transaction(req: DeleteTransactionCreateRequest):
    try:
        return _response(delete_transaction_service.create_for_security_event(req.security_event_id))
    except Exception as exc:
        return _handle_error(exc)


@router.get("/{delete_transaction_id}")
def get_delete_transaction(delete_transaction_id: str):
    transaction = delete_transaction_service.get(delete_transaction_id)
    if transaction is None:
        return _response(error="Delete transaction does not exist", status_code=404, code="not_found")
    return _response(transaction)


@router.post("/{delete_transaction_id}/execute")
def execute_delete_transaction(delete_transaction_id: str):
    try:
        return _response(delete_transaction_service.execute(delete_transaction_id))
    except Exception as exc:
        return _handle_error(exc)


@router.post("/{delete_transaction_id}/verify")
def verify_delete_transaction(delete_transaction_id: str):
    try:
        return _response(delete_transaction_service.verify(delete_transaction_id))
    except Exception as exc:
        return _handle_error(exc)


@router.post("/{delete_transaction_id}/rollback")
def rollback_delete_transaction(delete_transaction_id: str):
    try:
        return _response(delete_transaction_service.rollback(delete_transaction_id))
    except Exception as exc:
        return _handle_error(exc)


@router.get("/{delete_transaction_id}/report")
def delete_transaction_report(delete_transaction_id: str):
    try:
        return _response(delete_transaction_service.report(delete_transaction_id))
    except Exception as exc:
        return _handle_error(exc)
