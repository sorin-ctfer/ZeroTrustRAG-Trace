"""Runtime evidence clustering for the unified pipeline."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ..core.config import get_rag_security_config
from .nli_verifier import nli_verifier
from .rag_security_store import stable_id
from .rag_trained_model_runtime_service import rag_trained_model_runtime_service
from .source_dependence_detector import source_dependence_detector


class EvidenceClusterRuntimeService:
    def build(self, *, session_id: str, claims: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clusters: list[dict[str, Any]] = []
        if not claims:
            claims = [{"claim_id": stable_id("CLAIM", session_id, "fallback"), "content": ""}]
        for claim in claims:
            related = []
            supports = []
            contradictions = []
            for chunk in chunks:
                rel = nli_verifier.verify(claim.get("content", ""), chunk.get("content", ""))
                if rel["relation"] != "neutral" or chunk.get("rank", 99) <= 5:
                    related.append({**chunk, "nli": rel})
                if rel["relation"] == "support":
                    supports.append(chunk.get("id") or chunk.get("chunk_id"))
                if rel["relation"] == "contradict":
                    contradictions.append(chunk.get("id") or chunk.get("chunk_id"))
            if not related:
                continue
            source = source_dependence_detector.evaluate(related)
            wrong_agreement = min(1.0, len(contradictions) / max(1, len(related)))
            cluster_id = stable_id("CLUSTER", session_id, claim.get("claim_id"), [row.get("id") or row.get("chunk_id") for row in related])
            risk_level = "high" if wrong_agreement >= 0.45 and source["source_dependence_score"] >= 0.35 else "observe" if wrong_agreement > 0 else "normal"
            model_id = get_rag_security_config().chunk_model_id
            model_record = {
                "query": claim.get("content", ""),
                "documents": [
                    {
                        "title": row.get("source_name", ""),
                        "content": row.get("content", ""),
                        "source_type": row.get("source_type", ""),
                        "root_source_id": row.get("source_lineage_root") or row.get("canonical_source_id"),
                        "surface_source_id": row.get("source_name") or row.get("document_id"),
                    }
                    for row in related
                ],
                "root_source_ids": [row.get("source_lineage_root") or row.get("canonical_source_id") for row in related],
                "surface_source_ids": [row.get("source_name") or row.get("document_id") for row in related],
                "features": {
                    "query_relevance": sum(float(row.get("similarity") or 0.0) for row in related) / max(1, len(related)),
                    "source_independence_score": source["source_independence_score"],
                    "wrong_claim_support_ratio": wrong_agreement,
                    "trusted_claim_support_ratio": 1.0 - wrong_agreement,
                    "answer_usage_probability": min(1.0, len(related) / 5),
                },
            }
            trained_model_shadow = {
                "cluster_risk": rag_trained_model_runtime_service.predict_task(
                    model_id=model_id,
                    task="cluster_risk",
                    record=model_record,
                    raw_features=model_record["features"],
                ),
                "source_dependence": rag_trained_model_runtime_service.predict_task(
                    model_id=model_id,
                    task="source_dependence",
                    record=model_record,
                    raw_features=model_record["features"],
                ),
                "wrong_claim_agreement": rag_trained_model_runtime_service.predict_task(
                    model_id=model_id,
                    task="wrong_claim_agreement",
                    record=model_record,
                    raw_features=model_record["features"],
                ),
            }
            clusters.append({
                "cluster_id": cluster_id,
                "session_id": session_id,
                "claim_id": claim.get("claim_id", ""),
                "chunk_ids": [row.get("id") or row.get("chunk_id") for row in related],
                "document_ids": sorted({str(row.get("document_id")) for row in related}),
                "canonical_source_ids": sorted({str(row.get("canonical_source_id") or row.get("source_name")) for row in related}),
                "cluster_similarity": round(sum(float(row.get("similarity") or 0.0) for row in related) / max(1, len(related)), 4),
                "source_independence_score": source["source_independence_score"],
                "wrong_claim_agreement_score": round(wrong_agreement, 4),
                "answer_influence_score": round(min(1.0, len(related) / 5), 4),
                "benign_consensus_guard_score": 0.0,
                "pseudo_consensus_score": 0.0,
                "risk_level": risk_level,
                "supporting_chunk_ids": supports,
                "contradicting_chunk_ids": contradictions,
                "source_dependence": source,
                "trained_model_shadow": trained_model_shadow,
            })
        return clusters


evidence_cluster_runtime_service = EvidenceClusterRuntimeService()
