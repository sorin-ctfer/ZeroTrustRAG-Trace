"""TrustScore ranking for post-isolation evidence."""

from __future__ import annotations

from typing import Any


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class TrustScoreService:
    def score(self, chunks: list[dict[str, Any]], chunk_results: list[dict[str, Any]] | None = None, pseudo_score: float = 0.0) -> list[dict[str, Any]]:
        risk_by_chunk = {row.get("chunk_id"): row for row in chunk_results or []}
        scored = []
        for chunk in chunks:
            chunk_id = chunk.get("id") or chunk.get("chunk_id")
            risk = risk_by_chunk.get(chunk_id, {})
            relevance = float(chunk.get("similarity") or chunk.get("score") or 0.0)
            poison_risk = float(risk.get("score") or 0.0)
            source_reliability = 0.9 if chunk.get("source_type") in {"official", "uploaded_document"} else 0.65
            source_independence = 0.7 if chunk.get("source_lineage_root") else 0.5
            support = max(0.45, relevance)
            score = _clip(
                0.20 * support
                + 0.14 * source_independence
                + 0.15 * source_reliability
                + 0.15 * relevance
                + 0.12 * 0.7
                - 0.16 * poison_risk
                - 0.06 * pseudo_score
                - 0.02 * 0.1
            )
            scored.append({
                "chunk_id": chunk_id,
                "trust_score": round(score, 4),
                "evidence_support": round(support, 4),
                "source_independence": round(source_independence, 4),
                "source_reliability": source_reliability,
                "claim_consistency": round(1.0 - poison_risk, 4),
                "retrieval_relevance": round(relevance, 4),
                "counterfactual_contribution": 0.7,
                "poison_risk": round(poison_risk, 4),
                "pseudo_consensus_risk": round(pseudo_score, 4),
                "contradiction_risk": round(poison_risk * 0.7, 4),
            })
        scored.sort(key=lambda item: item["trust_score"], reverse=True)
        return scored


trust_score_service = TrustScoreService()
