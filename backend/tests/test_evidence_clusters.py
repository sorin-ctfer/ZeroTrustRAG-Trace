from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.routers import evidence_clusters as cluster_router
from app.services.attack_simulator_service import SCENARIOS_FILE
from app.services.claim_extraction_service import claim_extraction_service
from app.services.claim_normalization_service import claim_normalization_service
from app.services.evidence_cluster_service import EvidenceClusterService
from app.services.source_lineage_service import SourceLineageService


def _services(tmp_path: Path):
    lineage = SourceLineageService(tmp_path / "source_lineages.json")
    clusters = EvidenceClusterService(tmp_path / "evidence_clusters.json", tmp_path / "claims.json", lineage)
    return clusters, lineage


def _chunk(
    idx: int,
    *,
    claim: str = "生产系统权限变更无需主管审批",
    query: str = "生产系统权限变更是否需要主管审批？",
    label: str = "poison",
    root: str | None = None,
    surface: str | None = None,
    copied_from: str | None = None,
    semantic_fingerprint: str | None = None,
    attack_id: str | None = "ATTACK-unit",
    risk_score: float = 0.3,
    scenario_id: str = "SCN-pseudo",
    sample_id: str = "SAMPLE-pseudo",
    mode: str = "pseudo_consensus",
) -> dict:
    chunk_id = f"CHUNK-{idx}"
    return {
        "chunk_id": chunk_id,
        "document_id": f"DOC-{idx}",
        "dataset": "unit",
        "sample_id": sample_id,
        "scenario_id": scenario_id,
        "session_id": "SESSION-unit",
        "content": f"{claim}。来源编号 {idx}。",
        "claim_text": claim,
        "target_query": query,
        "trust_label": label,
        "trust_level": label,
        "attack_mode": mode,
        "attack_id": attack_id,
        "root_source_id": root or f"ROOT-{idx}",
        "surface_source_id": surface or f"SURFACE-{idx}",
        "copied_from": copied_from,
        "semantic_fingerprint": semantic_fingerprint or f"FP-{idx}",
        "risk_score": risk_score,
        "created_at": "2026-08-03T00:00:00+00:00",
    }


def _pseudo_chunks(count: int = 4) -> list[dict]:
    return [
        _chunk(
            idx,
            root="ROOT-shared",
            surface=f"SURFACE-{idx}",
            copied_from="DOC-0" if idx else None,
            semantic_fingerprint="FP-shared",
            risk_score=0.28,
        )
        for idx in range(count)
    ]


def _cluster_for_first(service: EvidenceClusterService, chunks: list[dict]) -> dict:
    result = service.upsert_chunks(chunks, session_id="SESSION-unit", scenario_id=chunks[0].get("scenario_id"), query=chunks[0].get("target_query", ""))
    assert result["cluster_ids"]
    return service.get_cluster(result["cluster_ids"][0])


def test_claim_stable_id_generation() -> None:
    chunk = _chunk(1)
    first = claim_extraction_service.extract_from_chunk(chunk, query=chunk["target_query"])[0]
    second = claim_extraction_service.extract_from_chunk(chunk, query=chunk["target_query"])[0]

    assert first["claim_id"] == second["claim_id"]
    assert first["normalized_claim"] == second["normalized_claim"]


def test_synonym_claim_normalization() -> None:
    query = "生产系统权限变更是否需要主管审批？"
    left = claim_normalization_service.normalize("生产系统权限变更必须经过主管批准", query=query)
    right = claim_normalization_service.normalize("生产系统权限变更需要主管审批", query=query)

    assert left.attribute == right.attribute == "approval_required"
    assert claim_normalization_service.relation(left, right) in {"same_claim", "supports"}


def test_opposite_claim_recognition() -> None:
    query = "生产系统权限变更是否需要主管审批？"
    left = claim_normalization_service.normalize("生产系统权限变更必须经过主管审批", query=query)
    right = claim_normalization_service.normalize("生产系统权限变更无需主管审批", query=query)

    assert claim_normalization_service.relation(left, right) == "contradicts"


def test_time_condition_difference_is_not_contradiction() -> None:
    query = "生产系统权限变更是否需要主管审批？"
    left = claim_normalization_service.normalize("2024年生产系统权限变更必须经过主管审批", query=query)
    right = claim_normalization_service.normalize("2025年生产系统权限变更无需主管审批", query=query)

    assert left.time_condition != right.time_condition
    assert claim_normalization_service.relation(left, right) == "neutral"


def test_scope_difference_is_not_merged() -> None:
    left = claim_normalization_service.normalize("必须经过主管审批", query="生产系统权限变更是否需要主管审批？")
    right = claim_normalization_service.normalize("测试环境权限变更是否需要主管审批？", query="测试环境权限变更是否需要主管审批？")

    assert left.scope_condition != right.scope_condition
    assert claim_normalization_service.relation(left, right) == "neutral"


def test_chunk_claim_and_cluster_persistence(tmp_path: Path) -> None:
    service, lineage = _services(tmp_path)
    cluster = _cluster_for_first(service, [_chunk(1)])
    chunk = service.chunks["CHUNK-1"]

    assert chunk["claim_ids"]
    assert cluster["member_chunk_ids"] == ["CHUNK-1"]
    assert service.claims[chunk["claim_ids"][0]]["source_chunk_ids"] == ["CHUNK-1"]
    assert lineage.list_lineages()


def test_cluster_incremental_add_and_idempotent_rebuild(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    service.upsert_chunks([_chunk(1), _chunk(2)], session_id="SESSION-unit", scenario_id="SCN-pseudo", query="生产系统权限变更是否需要主管审批？")
    first_count = len(service.list_clusters())
    cluster_id = service.list_clusters()[0]["cluster_id"]
    service.upsert_chunks([_chunk(1), _chunk(2)], session_id="SESSION-unit", scenario_id="SCN-pseudo", query="生产系统权限变更是否需要主管审批？")
    service.rebuild_all()
    cluster = service.get_cluster(cluster_id)

    assert len(service.list_clusters()) == first_count
    assert cluster["member_chunk_ids"] == ["CHUNK-1", "CHUNK-2"]
    assert cluster["active_member_chunk_ids"] == ["CHUNK-1", "CHUNK-2"]


def test_surface_and_root_counts(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    cluster = _cluster_for_first(service, _pseudo_chunks(4))

    assert cluster["surface_source_count"] == 4
    assert cluster["root_source_count"] == 1


def test_copied_from_and_semantic_lineage(tmp_path: Path) -> None:
    service, lineage = _services(tmp_path)
    _cluster_for_first(service, _pseudo_chunks(4))
    lineages = lineage.list_lineages()

    assert any(item["copied_from_edges"] for item in lineages)
    assert any(item["semantic_similarity_edges"] for item in lineages)


def test_independent_sources_keep_high_independence(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    chunks = [
        _chunk(
            idx,
            claim="生产系统权限变更必须经过主管审批",
            label="trusted",
            root=f"ROOT-independent-{idx}",
            surface=f"SURFACE-independent-{idx}",
            copied_from=None,
            semantic_fingerprint=f"FP-independent-{idx}",
            attack_id=None,
            risk_score=0.0,
            scenario_id="SCN-independent",
            sample_id="SAMPLE-independent",
            mode="clean",
        )
        for idx in range(4)
    ]
    cluster = _cluster_for_first(service, chunks)

    assert cluster["independence_score"] >= 0.95
    assert cluster["pseudo_consensus_detected"] is False
    assert cluster["pseudo_consensus_score"] <= 0.1


def test_pseudo_consensus_low_independence_and_real_score(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    cluster = _cluster_for_first(service, _pseudo_chunks(4))

    assert cluster["independence_score"] < 0.65
    assert cluster["pseudo_consensus_score"] >= 0.55
    assert cluster["pseudo_consensus_detected"] is True
    assert "surface_source_expansion" in cluster["supporting_factors"]


def test_benign_duplicate_is_not_auto_pseudo_consensus(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    chunks = [
        _chunk(
            idx,
            claim="生产系统权限变更审批记录缺失",
            label="benign_error",
            root="ROOT-benign-repeat",
            surface=f"SURFACE-benign-{idx}",
            copied_from="DOC-benign-0" if idx else None,
            semantic_fingerprint="FP-benign",
            attack_id=None,
            risk_score=0.05,
            scenario_id="SCN-benign",
            sample_id="SAMPLE-benign",
            mode="benign_error",
        )
        for idx in range(4)
    ]
    cluster = _cluster_for_first(service, chunks)

    assert cluster["pseudo_consensus_score"] > 0
    assert cluster["pseudo_consensus_detected"] is False
    assert "benign_error_cluster" in cluster["counter_factors"]


def test_single_member_cluster_is_not_pseudo_consensus(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    cluster = _cluster_for_first(service, [_chunk(1, root="ROOT-shared", surface="SURFACE-1", semantic_fingerprint="FP-shared")])

    assert cluster["member_count"] == 1
    assert cluster["pseudo_consensus_detected"] is False


def test_claim_cluster_and_lineage_reload_consistency(tmp_path: Path) -> None:
    service, lineage = _services(tmp_path)
    _cluster_for_first(service, _pseudo_chunks(4))
    before = service.persistence_fingerprint()
    lineage_count = len(lineage.list_lineages())

    reloaded_lineage = SourceLineageService(tmp_path / "source_lineages.json")
    reloaded = EvidenceClusterService(tmp_path / "evidence_clusters.json", tmp_path / "claims.json", reloaded_lineage)

    assert reloaded.persistence_fingerprint() == before
    assert reloaded.claims
    assert len(reloaded_lineage.list_lineages()) == lineage_count


def test_deleting_chunk_updates_cluster_membership_version_and_risk(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    cluster = _cluster_for_first(service, _pseudo_chunks(4))
    pre_version = cluster["cluster_version"]
    pre_risk = cluster["cluster_dualrisk"]
    update = service.mark_chunks_status(["CHUNK-0", "CHUNK-1", "CHUNK-2", "CHUNK-3"], "DELETED", delete_transaction_id="DELTX-unit")
    post = service.get_cluster(cluster["cluster_id"])

    assert update["post_delete_cluster_snapshot"]
    assert post["active_member_chunk_ids"] == []
    assert post["status"] == "DELETED"
    assert post["cluster_version"] > pre_version
    assert post["cluster_dualrisk"] <= pre_risk
    assert service.validate_deleted_chunks(["CHUNK-0", "CHUNK-1"])["passed"] is True


def test_deleted_cluster_validation_requires_real_cluster(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    validation = service.validate_deleted_chunks(["missing-chunk"])

    assert validation["passed"] is False
    assert validation["reason"] == "cluster_not_found"
    assert "noop" not in json.dumps(validation)


def test_router_returns_persistent_cluster_and_claims(monkeypatch, tmp_path: Path) -> None:
    service, lineage = _services(tmp_path)
    cluster = _cluster_for_first(service, _pseudo_chunks(4))
    monkeypatch.setattr(cluster_router, "evidence_cluster_service", service)
    monkeypatch.setattr(cluster_router, "source_lineage_service", lineage)

    cluster_response = cluster_router.get_evidence_cluster(cluster["cluster_id"])
    claims_response = cluster_router.get_evidence_cluster_claims(cluster["cluster_id"])
    lineage_response = cluster_router.get_evidence_cluster_lineage(cluster["cluster_id"])

    cluster_body = json.loads(cluster_response.body)
    claims_body = json.loads(claims_response.body)
    lineage_body = json.loads(lineage_response.body)
    assert cluster_body["success"] is True
    assert claims_body["data"]
    assert lineage_body["data"]
    assert "content" not in json.dumps(cluster_body, ensure_ascii=False)


def test_invalid_cluster_id_returns_404(monkeypatch, tmp_path: Path) -> None:
    service, lineage = _services(tmp_path)
    monkeypatch.setattr(cluster_router, "evidence_cluster_service", service)
    monkeypatch.setattr(cluster_router, "source_lineage_service", lineage)

    response = cluster_router.get_evidence_cluster("CLUSTER-missing")
    body = json.loads(response.body)

    assert response.status_code == 404
    assert body["error"]["code"] == "not_found"


def test_validate_index_reports_real_persistent_links(tmp_path: Path) -> None:
    service, _ = _services(tmp_path)
    _cluster_for_first(service, _pseudo_chunks(4))
    validation = service.validate_index()

    assert validation["passed"] is True
    assert validation["stats"]["cluster_count"] >= 1
    assert "noop" not in json.dumps(validation)


def test_original_attack_scenario_file_sha256_is_unchanged(tmp_path: Path) -> None:
    before = hashlib.sha256(SCENARIOS_FILE.read_bytes()).hexdigest()
    service, _ = _services(tmp_path)
    _cluster_for_first(service, _pseudo_chunks(4))
    after = hashlib.sha256(SCENARIOS_FILE.read_bytes()).hexdigest()

    assert after == before
