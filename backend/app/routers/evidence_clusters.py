"""Persistent Claim, EvidenceCluster and SourceLineage audit endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from ..services.evidence_cluster_service import evidence_cluster_service
from ..services.source_lineage_service import source_lineage_service

router = APIRouter(tags=["evidence-clusters"])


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


@router.get("/api/evidence-clusters")
def list_evidence_clusters(
    session_id: str | None = Query(default=None),
    scenario_id: str | None = Query(default=None),
    attack_id: str | None = Query(default=None),
):
    return _response(evidence_cluster_service.list_clusters(
        session_id=session_id,
        scenario_id=scenario_id,
        attack_id=attack_id,
    ))


@router.get("/api/evidence-clusters/{cluster_id}")
def get_evidence_cluster(cluster_id: str):
    cluster = evidence_cluster_service.get_cluster(cluster_id)
    if cluster is None:
        return _response(error="EvidenceCluster does not exist", status_code=404, code="not_found")
    return _response(cluster)


@router.get("/api/evidence-clusters/{cluster_id}/lineage")
def get_evidence_cluster_lineage(cluster_id: str):
    cluster = evidence_cluster_service.get_cluster(cluster_id)
    if cluster is None:
        return _response(error="EvidenceCluster does not exist", status_code=404, code="not_found")
    return _response(evidence_cluster_service.lineages_for_cluster(cluster_id))


@router.get("/api/evidence-clusters/{cluster_id}/claims")
def get_evidence_cluster_claims(cluster_id: str):
    cluster = evidence_cluster_service.get_cluster(cluster_id)
    if cluster is None:
        return _response(error="EvidenceCluster does not exist", status_code=404, code="not_found")
    return _response(evidence_cluster_service.claims_for_cluster(cluster_id))


@router.get("/api/claims/{claim_id}")
def get_claim(claim_id: str):
    claim = evidence_cluster_service.get_claim(claim_id)
    if claim is None:
        return _response(error="Claim does not exist", status_code=404, code="not_found")
    return _response(claim)


@router.get("/api/source-lineages/{lineage_id}")
def get_source_lineage(lineage_id: str):
    lineage = source_lineage_service.get(lineage_id)
    if lineage is None:
        return _response(error="SourceLineage does not exist", status_code=404, code="not_found")
    return _response(lineage)


@router.post("/api/evidence-clusters/rebuild")
def rebuild_evidence_clusters():
    evidence_cluster_service.rebuild_all()
    return _response({
        "cluster_count": len(evidence_cluster_service.list_clusters()),
        "claim_count": len(evidence_cluster_service.claims),
        "lineage_count": len(source_lineage_service.list_lineages()),
    })


@router.post("/api/evidence-clusters/validate")
def validate_evidence_clusters():
    return _response(evidence_cluster_service.validate_index())
