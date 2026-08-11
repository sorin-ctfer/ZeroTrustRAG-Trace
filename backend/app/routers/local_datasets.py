"""Local dataset governance API for audit, conversion and leakage-aware splits."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services.dataset_conversion_service import local_dataset_governance_service

router = APIRouter(prefix="/api/datasets/local", tags=["local-datasets"])


class LocalDatasetRunRequest(BaseModel):
    force: bool = False


def _ok(data: Any = None) -> dict[str, Any]:
    return {"success": True, "data": data, "error": None}


def _read_json(key: str) -> dict[str, Any]:
    data = local_dataset_governance_service.read_json(key)
    if not data:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": f"{key} has not been generated"})
    return data


@router.get("/files")
def local_files():
    rows = local_dataset_governance_service._read_jsonl(local_dataset_governance_service.paths()["file_audit"])
    if rows:
        return _ok(rows)
    files = [
        {
            "relative_path": path.relative_to(local_dataset_governance_service.data_root).as_posix(),
            "file_name": path.name,
            "format": path.suffix.lower().lstrip(".") or "unknown",
        }
        for path in local_dataset_governance_service.discover_files()
    ]
    return _ok(files)


@router.post("/audit")
def run_local_audit(_: LocalDatasetRunRequest | None = None):
    return _ok(local_dataset_governance_service.audit())


@router.get("/audit/{run_id}")
def get_local_audit(run_id: str):
    latest = _read_json("latest")
    if latest.get("run_id") != run_id:
        raise HTTPException(status_code=404, detail={"code": "run_not_found", "message": "audit run not found"})
    return _ok(latest)


@router.get("/manifest")
def local_manifest():
    manifest = _read_json("dataset_manifest")
    data_version = local_dataset_governance_service.read_json("data_version")
    return _ok({"manifest": manifest, "data_version": data_version})


@router.post("/convert")
def convert_local_datasets(_: LocalDatasetRunRequest | None = None):
    return _ok(local_dataset_governance_service.convert())


@router.get("/conversion-report")
def conversion_report():
    return _ok(_read_json("conversion_report"))


@router.post("/split")
def split_local_datasets(_: LocalDatasetRunRequest | None = None):
    return _ok(local_dataset_governance_service.convert())


@router.get("/split-manifest")
def split_manifest():
    return _ok(_read_json("split_manifest"))


@router.get("/leakage-report")
def leakage_report():
    return _ok(_read_json("leakage_report"))


@router.get("/cards/{dataset_name}")
def dataset_card(dataset_name: str):
    text = local_dataset_governance_service.card_text(dataset_name)
    if not text:
        raise HTTPException(status_code=404, detail={"code": "card_not_found", "message": "dataset card not found"})
    return _ok({"dataset_name": dataset_name, "markdown": text})
