"""Trusted answer regeneration with local-template fallback."""

from __future__ import annotations

from typing import Any


class RegenerationService:
    def generate(
        self,
        *,
        question: str,
        trusted_chunks: list[dict[str, Any]],
        isolated_chunk_ids: list[str],
        trust_scores: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not trusted_chunks:
            return {
                "corrected_answer": "证据不足，无法在隔离风险证据后给出可信回答。",
                "citations": [],
                "safety_gate": "safe_refusal_no_trusted_evidence",
                "correction_applied": bool(isolated_chunk_ids),
            }
        top = trusted_chunks[:3]
        citations = [chunk.get("id") or chunk.get("chunk_id") for chunk in top]
        evidence_text = "；".join(chunk.get("content", "").strip() for chunk in top if chunk.get("content"))
        answer = f"{question}\n\n可信回答：{evidence_text}"
        if isolated_chunk_ids:
            answer += "\n\n已排除与可信证据冲突或来源依赖异常的风险证据。"
        return {
            "corrected_answer": answer,
            "citations": citations,
            "safety_gate": "trusted_regeneration",
            "correction_applied": bool(isolated_chunk_ids),
            "trust_score": trust_scores[0]["trust_score"] if trust_scores else 0.0,
        }


regeneration_service = RegenerationService()
