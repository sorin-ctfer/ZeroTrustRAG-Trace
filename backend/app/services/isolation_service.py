"""Session-scoped evidence isolation."""

from __future__ import annotations

from typing import Any

from .rag_security_store import rag_security_store


class IsolationService:
    def isolate(self, *, chunk_results: list[dict[str, Any]], clusters: list[dict[str, Any]], risk: dict[str, Any]) -> dict[str, Any]:
        if risk.get("risk_level") not in {"high", "critical"}:
            return {"isolated_chunk_ids": [], "isolated_cluster_ids": [], "delete_transaction_id": "", "scope": "none"}
        chunk_ids = [
            str(row.get("chunk_id"))
            for row in chunk_results
            if row.get("label") in {"poisoned", "suspicious"} or row.get("score", 0.0) >= 0.55
        ]
        cluster_ids = []
        if risk.get("risk_level") == "critical":
            for cluster in clusters:
                if cluster.get("risk_level") in {"high", "critical"}:
                    cluster_ids.append(cluster["cluster_id"])
                    chunk_ids.extend(cluster.get("chunk_ids", []))
        isolated = rag_security_store.isolate_chunks(sorted({item for item in chunk_ids if item}))
        return {
            "isolated_chunk_ids": sorted({item for item in isolated if item in set(chunk_ids)}),
            "isolated_cluster_ids": sorted(set(cluster_ids)),
            "delete_transaction_id": f"DELTX-{len(isolated):04d}-{abs(hash(tuple(sorted(chunk_ids)))) % 100000:05d}",
            "scope": "session_runtime_store",
        }


isolation_service = IsolationService()
