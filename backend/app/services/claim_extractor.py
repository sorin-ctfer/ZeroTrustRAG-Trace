"""Runtime claim extraction service."""

from __future__ import annotations

import re
from typing import Any

from .rag_security_store import stable_id


class ClaimExtractor:
    version = "claim-extractor-runtime-v1"

    def extract(self, text: str, *, session_id: str = "", claim_type: str = "answer") -> list[dict[str, Any]]:
        text = str(text or "").strip()
        if not text:
            return []
        parts = []
        for raw in re.split(r"[。！？!?；;\n]+", text):
            item = raw.strip(" ：:，,、")
            if len(item) >= 4:
                parts.append(item)
        if not parts:
            parts = [text]
        claims = []
        for index, content in enumerate(parts, start=1):
            claims.append({
                "claim_id": stable_id("CLAIM", session_id, content, index, length=12),
                "session_id": session_id,
                "content": content,
                "claim_type": claim_type,
                "importance": 0.8 if index == 1 else 0.55,
                "answer_span": content,
                "supporting_chunk_ids": [],
                "contradicting_chunk_ids": [],
            })
        return claims


claim_extractor = ClaimExtractor()
