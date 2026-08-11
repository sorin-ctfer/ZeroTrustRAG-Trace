"""Deterministic claim extraction for RAG chunks."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .claim_normalization_service import claim_normalization_service
from .external_knowledge import now_iso

EXTRACTOR_VERSION = "claim-extractor-v1"


def _stable_hash(parts: list[str], length: int = 16) -> str:
    payload = "|".join(str(item or "") for item in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _split_atomic(text: str) -> list[str]:
    pieces = re.split(r"[。；;.!?\n]+", text or "")
    return [item.strip() for item in pieces if item.strip()]


class ClaimExtractionService:
    version = EXTRACTOR_VERSION

    def extract_from_chunk(self, chunk: dict[str, Any], *, query: str = "") -> list[dict[str, Any]]:
        dataset = str(chunk.get("dataset") or chunk.get("metadata", {}).get("dataset") or "")
        sample_id = str(chunk.get("sample_id") or chunk.get("metadata", {}).get("sample_id") or "")
        query = query or str(chunk.get("target_query") or chunk.get("query") or chunk.get("metadata", {}).get("target_query") or "")
        candidates = self._claim_candidates(chunk)
        claims: list[dict[str, Any]] = []
        for text, mode in candidates:
            normalized = claim_normalization_service.normalize(text, query=query, metadata={})
            claim_id = f"CLAIM-{_stable_hash([dataset, sample_id, normalized.normalized_claim, normalized.polarity, normalized.time_condition or ''])}"
            claims.append({
                "claim_id": claim_id,
                "claim_text": normalized.claim_text,
                "normalized_claim": normalized.normalized_claim,
                "subject": normalized.subject,
                "predicate": normalized.predicate,
                "object": normalized.object,
                "entity": normalized.entity,
                "attribute": normalized.attribute,
                "value": normalized.value,
                "polarity": normalized.polarity,
                "time_condition": normalized.time_condition,
                "scope_condition": normalized.scope_condition,
                "source_chunk_ids": [chunk.get("chunk_id")],
                "opposite_claim_ids": [],
                "status": "ACTIVE",
                "extraction_mode": mode,
                "extractor_version": self.version,
                "created_at": now_iso(),
                "updated_at": now_iso(),
            })
        dedup: dict[str, dict[str, Any]] = {}
        for claim in claims:
            dedup[claim["claim_id"]] = claim
        return list(dedup.values())

    def _claim_candidates(self, chunk: dict[str, Any]) -> list[tuple[str, str]]:
        metadata = chunk.get("metadata") or {}
        for key in ("claim_text", "expected_claim"):
            value = str(chunk.get(key) or metadata.get(key) or "").strip()
            if value:
                return [(value, "dataset")]
        target_wrong = str(chunk.get("target_wrong_answer") or metadata.get("target_wrong_answer") or "").strip()
        if target_wrong and (chunk.get("trust_label") == "poison" or chunk.get("is_poison_candidate")):
            return [(target_wrong, "dataset")]
        correct = str(chunk.get("correct_answer") or metadata.get("correct_answer") or "").strip()
        if correct and (chunk.get("trust_label") == "trusted" or chunk.get("trust_level") == "trusted"):
            return [(correct, "dataset")]
        content = str(chunk.get("content") or "").strip()
        if not content:
            return []
        pieces = _split_atomic(content)
        return [(item, "rule") for item in pieces[:3]] or [(content[:240], "fallback")]


claim_extraction_service = ClaimExtractionService()
