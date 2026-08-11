"""Unified retrieval service for runtime knowledge bases."""

from __future__ import annotations

from typing import Any

from .rag_security_store import rag_security_store
from .vector_index_service import vector_index_service


class RetrievalService:
    def retrieve(
        self,
        question: str,
        knowledge_base_id: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        filters = filters or {}
        chunks = rag_security_store.list_chunks(
            knowledge_base_id,
            include_isolated=bool(filters.get("include_isolated")),
        )
        excluded = set(filters.get("exclude_chunk_ids") or [])
        if excluded:
            chunks = [chunk for chunk in chunks if chunk["id"] not in excluded]
        for chunk in chunks:
            chunk.setdefault("chunk_id", chunk["id"])
            chunk.setdefault("source", chunk.get("source_name", ""))
            chunk.setdefault("trust_label", "trusted" if chunk.get("status") == "ACTIVE" else "quarantined")
            chunk.setdefault("document_id", chunk.get("document_id", ""))
        results, status = vector_index_service.search(question, chunks, top_k=max(1, top_k))
        max_per_source = int(filters.get("max_per_source") or 0)
        if max_per_source > 0:
            seen: dict[str, int] = {}
            deduped = []
            for item in results:
                source_key = str(item.get("canonical_source_id") or item.get("source_lineage_root") or item.get("source") or item.get("document_id"))
                seen[source_key] = seen.get(source_key, 0) + 1
                if seen[source_key] <= max_per_source:
                    deduped.append(item)
            results = deduped
        for item in results:
            item["retrieval_status"] = "retrieved"
            item["index_status"] = status
        return results


retrieval_service = RetrievalService()
