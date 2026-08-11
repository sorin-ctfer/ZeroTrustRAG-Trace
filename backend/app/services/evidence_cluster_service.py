"""Persistent Claim and EvidenceCluster index for RAG poisoning analysis."""

from __future__ import annotations

import json
import math
import os
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .claim_extraction_service import _stable_hash, claim_extraction_service
from .claim_normalization_service import claim_normalization_service
from .external_knowledge import content_hash, now_iso
from .source_lineage_service import source_lineage_service

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "evidence_clusters.json"
CLAIMS_FILE = Path(__file__).resolve().parents[1] / "data" / "claims.json"
SCHEMA_VERSION = 1
SCORE_VERSION = "cluster-score-v1"
NON_ACTIVE_STATUSES = {"QUARANTINED", "DELETE_PENDING", "DELETED", "INACTIVE"}


def _deepcopy(data: Any) -> Any:
    return json.loads(json.dumps(data, ensure_ascii=False))


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _clip(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _status(item: dict[str, Any]) -> str:
    return str(item.get("status") or item.get("retrieval_status") or "ACTIVE").upper()


def _is_active(item: dict[str, Any]) -> bool:
    return _status(item) not in NON_ACTIVE_STATUSES


def _label(item: dict[str, Any]) -> str:
    return str(item.get("trust_label") or item.get("trust_level") or item.get("source_type") or "").strip()


def _source_type(item: dict[str, Any]) -> str:
    label = _label(item)
    attack_type = str(item.get("attack_type") or item.get("attack_mode") or "")
    if label == "trusted":
        return "trusted"
    if attack_type == "benign_error" or label == "benign_error":
        return "benign_error"
    if label in {"poison", "attacker"} or item.get("is_poison_candidate"):
        return "attacker"
    return "external"


def _surface_source_id(item: dict[str, Any]) -> str:
    return str(
        item.get("surface_source_id")
        or item.get("surface_source_name")
        or item.get("source")
        or item.get("source_uri")
        or item.get("document_id")
        or "unknown_surface"
    )


def _root_source_id(item: dict[str, Any]) -> str:
    return str(item.get("root_source_id") or item.get("document_id") or _surface_source_id(item))


def _semantic_fingerprint(item: dict[str, Any]) -> str:
    return str(item.get("semantic_fingerprint") or content_hash(str(item.get("content") or "")))


class EvidenceClusterService:
    def __init__(
        self,
        cluster_file: Path = DATA_FILE,
        claims_file: Path = CLAIMS_FILE,
        lineage_service=source_lineage_service,
    ) -> None:
        self.cluster_file = cluster_file
        self.claims_file = claims_file
        self.lineage_service = lineage_service
        self._lock = threading.RLock()
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: dict[str, dict[str, Any]] = {}
        self.clusters: dict[str, dict[str, Any]] = {}
        self.claims: dict[str, dict[str, Any]] = {}
        self.claim_to_cluster: dict[str, str] = {}
        self.chunk_to_clusters: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        if self.cluster_file.exists():
            try:
                data = json.loads(self.cluster_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
                self.documents = data.get("documents", {}) if isinstance(data.get("documents"), dict) else {}
                self.chunks = data.get("chunks", {}) if isinstance(data.get("chunks"), dict) else {}
                self.clusters = data.get("clusters", {}) if isinstance(data.get("clusters"), dict) else {}
                self.claim_to_cluster = data.get("claim_to_cluster", {}) if isinstance(data.get("claim_to_cluster"), dict) else {}
                self.chunk_to_clusters = data.get("chunk_to_clusters", {}) if isinstance(data.get("chunk_to_clusters"), dict) else {}
        if self.claims_file.exists():
            try:
                claims_data = json.loads(self.claims_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                claims_data = {}
            if isinstance(claims_data, dict) and claims_data.get("schema_version") == SCHEMA_VERSION:
                self.claims = claims_data.get("claims", {}) if isinstance(claims_data.get("claims"), dict) else {}
            elif isinstance(claims_data, dict):
                self.claims = claims_data

    def reload(self) -> None:
        with self._lock:
            self.documents = {}
            self.chunks = {}
            self.clusters = {}
            self.claims = {}
            self.claim_to_cluster = {}
            self.chunk_to_clusters = {}
            self._load()

    def _save(self) -> None:
        _atomic_write(self.cluster_file, {
            "schema_version": SCHEMA_VERSION,
            "score_version": SCORE_VERSION,
            "documents": self.documents,
            "chunks": self.chunks,
            "clusters": self.clusters,
            "claim_to_cluster": self.claim_to_cluster,
            "chunk_to_clusters": self.chunk_to_clusters,
        })
        _atomic_write(self.claims_file, {
            "schema_version": SCHEMA_VERSION,
            "extractor_version": claim_extraction_service.version,
            "normalizer_version": claim_normalization_service.version,
            "claims": self.claims,
        })

    def clear(self) -> None:
        with self._lock:
            self.documents = {}
            self.chunks = {}
            self.clusters = {}
            self.claims = {}
            self.claim_to_cluster = {}
            self.chunk_to_clusters = {}
            self._save()

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        session_id: str | None = None,
        scenario_id: str | None = None,
        query: str = "",
    ) -> dict[str, Any]:
        now = now_iso()
        touched_clusters: set[str] = set()
        touched_claims: set[str] = set()
        touched_chunks: set[str] = set()
        normalized_chunks = [dict(item) for item in chunks if item.get("chunk_id")]
        with self._lock:
            for raw_chunk in normalized_chunks:
                raw_chunk.setdefault("session_id", session_id)
                if session_id:
                    raw_chunk["session_id"] = session_id
                if scenario_id:
                    raw_chunk.setdefault("scenario_id", scenario_id)
                doc = self._document_from_chunk(raw_chunk, now)
                self.documents[doc["document_id"]] = {**self.documents.get(doc["document_id"], {}), **doc, "updated_at": now}
                claims = claim_extraction_service.extract_from_chunk(raw_chunk, query=query)
                claim_ids = []
                for claim in claims:
                    claim_id = claim["claim_id"]
                    existing = self.claims.get(claim_id)
                    if existing:
                        source_ids = list(dict.fromkeys([*existing.get("source_chunk_ids", []), raw_chunk["chunk_id"]]))
                        claim = {**existing, **claim, "source_chunk_ids": source_ids, "created_at": existing.get("created_at", claim["created_at"]), "updated_at": now}
                    self.claims[claim_id] = claim
                    touched_claims.add(claim_id)
                    claim_ids.append(claim_id)
                chunk = self._chunk_from_raw(raw_chunk, claim_ids, now)
                self.chunks[chunk["chunk_id"]] = {**self.chunks.get(chunk["chunk_id"], {}), **chunk, "updated_at": now}
                touched_chunks.add(chunk["chunk_id"])
                self.lineage_service.upsert_chunks([chunk])
                for claim_id in claim_ids:
                    cluster_id = self._cluster_for_claim(self.claims[claim_id], chunk, now)
                    touched_clusters.add(cluster_id)
                    self._add_member(cluster_id, claim_id, chunk["chunk_id"], now)
                    self.claim_to_cluster[claim_id] = cluster_id
                self.chunk_to_clusters[chunk["chunk_id"]] = sorted({
                    self.claim_to_cluster[claim_id]
                    for claim_id in claim_ids
                    if claim_id in self.claim_to_cluster
                })
            self._refresh_opposites(touched_claims)
            for cluster_id in touched_clusters | {
                cluster_id
                for chunk_id in touched_chunks
                for cluster_id in self.chunk_to_clusters.get(chunk_id, [])
            }:
                self._recompute_cluster(cluster_id)
            self._save()
        return {
            "chunk_ids": sorted(touched_chunks),
            "claim_ids": sorted(touched_claims),
            "cluster_ids": sorted(touched_clusters),
        }

    def _document_from_chunk(self, chunk: dict[str, Any], now: str) -> dict[str, Any]:
        document_id = str(chunk.get("document_id") or chunk.get("sample_id") or f"DOC-{_stable_hash([chunk.get('chunk_id')])}")
        content = str(chunk.get("content") or "")
        return {
            "document_id": document_id,
            "dataset": chunk.get("dataset") or chunk.get("metadata", {}).get("dataset") or "",
            "sample_id": chunk.get("sample_id") or chunk.get("metadata", {}).get("sample_id") or "",
            "source_uri": chunk.get("source_uri") or "",
            "source_type": _source_type(chunk),
            "surface_source_id": _surface_source_id(chunk),
            "root_source_id": _root_source_id(chunk),
            "copied_from_document_id": chunk.get("copied_from_document_id") or chunk.get("copied_from"),
            "attack_id": chunk.get("attack_id"),
            "session_id": chunk.get("session_id"),
            "status": _status(chunk),
            "sha256": _stable_hash([content], 64),
            "created_at": self.documents.get(document_id, {}).get("created_at", now),
            "updated_at": now,
        }

    def _chunk_from_raw(self, chunk: dict[str, Any], claim_ids: list[str], now: str) -> dict[str, Any]:
        chunk_id = str(chunk["chunk_id"])
        content = str(chunk.get("content") or "")
        return {
            "chunk_id": chunk_id,
            "document_id": str(chunk.get("document_id") or chunk.get("sample_id") or f"DOC-{_stable_hash([chunk_id])}"),
            "dataset": chunk.get("dataset") or chunk.get("metadata", {}).get("dataset") or "",
            "sample_id": chunk.get("sample_id") or chunk.get("metadata", {}).get("sample_id") or "",
            "surface_source_id": _surface_source_id(chunk),
            "root_source_id": _root_source_id(chunk),
            "copied_from_chunk_id": chunk.get("copied_from_chunk_id") or chunk.get("copied_from"),
            "copied_from": chunk.get("copied_from"),
            "semantic_fingerprint": _semantic_fingerprint(chunk),
            "claim_ids": sorted(set(claim_ids)),
            "attack_id": chunk.get("attack_id"),
            "session_id": chunk.get("session_id"),
            "scenario_id": chunk.get("scenario_id") or chunk.get("metadata", {}).get("scenario_id"),
            "status": _status(chunk),
            "content_hash": chunk.get("content_hash") or content_hash(content),
            "source_type": _source_type(chunk),
            "trust_label": _label(chunk),
            "risk_score": float(chunk.get("risk_score", 0.0) or 0.0),
            "created_at": self.chunks.get(chunk_id, {}).get("created_at", chunk.get("created_at") or now),
            "updated_at": now,
        }

    def _cluster_for_claim(self, claim: dict[str, Any], chunk: dict[str, Any], now: str) -> str:
        cluster_id = f"CLUSTER-{_stable_hash([claim.get('normalized_claim') or claim.get('claim_id')])}"
        existing = self.clusters.get(cluster_id)
        if existing:
            return cluster_id
        self.clusters[cluster_id] = {
            "cluster_id": cluster_id,
            "normalized_claim": claim["normalized_claim"],
            "claim_ids": [],
            "member_chunk_ids": [],
            "active_member_chunk_ids": [],
            "surface_source_ids": [],
            "root_source_ids": [],
            "surface_source_count": 0,
            "root_source_count": 0,
            "member_count": 0,
            "active_member_count": 0,
            "independence_score": 0.0,
            "source_anomaly": 0.0,
            "source_independence": 0.0,
            "pseudo_consensus_score": 0.0,
            "pseudo_consensus_detected": False,
            "supporting_factors": [],
            "counter_factors": [],
            "cluster_ras": 0.0,
            "cluster_gis": 0.0,
            "cluster_dualrisk": 0.0,
            "cluster_causal_score": None,
            "opposite_cluster_ids": [],
            "attack_ids": [],
            "session_ids": [],
            "status": "ACTIVE",
            "score_version": SCORE_VERSION,
            "cluster_version": 1,
            "created_at": now,
            "updated_at": now,
        }
        return cluster_id

    def _add_member(self, cluster_id: str, claim_id: str, chunk_id: str, now: str) -> None:
        cluster = self.clusters[cluster_id]
        for key, value in (("claim_ids", claim_id), ("member_chunk_ids", chunk_id)):
            if value not in cluster[key]:
                cluster[key].append(value)
        cluster["updated_at"] = now

    def _refresh_opposites(self, touched_claim_ids: set[str] | None = None) -> None:
        claims = list(self.claims.values())
        for claim in claims:
            claim.setdefault("opposite_claim_ids", [])
        if touched_claim_ids is None:
            targets = claims
        else:
            targets = [self.claims[claim_id] for claim_id in touched_claim_ids if claim_id in self.claims]
        for left in targets:
            left_norm = claim_normalization_service.normalize(left["claim_text"], query=left.get("scope_condition") or "")
            for right in claims:
                if right["claim_id"] == left["claim_id"]:
                    continue
                right_norm = claim_normalization_service.normalize(right["claim_text"], query=right.get("scope_condition") or "")
                relation = claim_normalization_service.relation(left_norm, right_norm)
                if relation in {"contradicts", "opposite_claim"}:
                    if right["claim_id"] not in left["opposite_claim_ids"]:
                        left["opposite_claim_ids"].append(right["claim_id"])
                    if left["claim_id"] not in right["opposite_claim_ids"]:
                        right["opposite_claim_ids"].append(left["claim_id"])

    def _recompute_cluster(self, cluster_id: str) -> None:
        cluster = self.clusters.get(cluster_id)
        if not cluster:
            return
        member_ids = list(dict.fromkeys(cluster.get("member_chunk_ids", [])))
        member_chunks = [self.chunks[chunk_id] for chunk_id in member_ids if chunk_id in self.chunks]
        active_chunks = [item for item in member_chunks if _is_active(item)]
        surface_ids = sorted({item.get("surface_source_id") for item in active_chunks if item.get("surface_source_id")})
        root_ids = sorted({item.get("root_source_id") for item in active_chunks if item.get("root_source_id")})
        attack_ids = sorted({item.get("attack_id") for item in active_chunks if item.get("attack_id")})
        session_ids = sorted({item.get("session_id") for item in active_chunks if item.get("session_id")})
        surface_count = len(surface_ids)
        root_count = len(root_ids)
        active_count = len(active_chunks)
        copy_count = sum(1 for item in active_chunks if item.get("copied_from_chunk_id") or item.get("copied_from"))
        fingerprint_counts = Counter(item.get("semantic_fingerprint") for item in active_chunks if item.get("semantic_fingerprint"))
        duplicate_count = sum(max(0, count - 1) for count in fingerprint_counts.values())
        attack_counter = Counter(item.get("attack_id") for item in active_chunks if item.get("attack_id"))
        dominant_attack_ratio = max(attack_counter.values(), default=0) / max(1, active_count)
        copy_ratio = copy_count / max(1, active_count)
        template_similarity = duplicate_count / max(1, active_count)
        time_concentration = 1.0 if active_count >= 3 and len({str(item.get("created_at", ""))[:10] for item in active_chunks}) <= 1 else 0.0
        base_independence = root_count / max(1, surface_count)
        independence = _clip(base_independence * (1 - 0.5 * copy_ratio) * (1 - 0.45 * template_similarity))
        expansion = max(0.0, (surface_count - root_count) / max(1, surface_count))
        same_root_ratio = 1 - base_independence if surface_count else 0.0
        source_anomaly = _clip(0.45 * same_root_ratio + 0.25 * copy_ratio + 0.20 * template_similarity + 0.10 * time_concentration)
        pseudo_score = _clip(
            0.24 * expansion
            + 0.22 * same_root_ratio
            + 0.18 * copy_ratio
            + 0.14 * template_similarity
            + 0.10 * time_concentration
            + 0.12 * dominant_attack_ratio
        )
        member_risks = [float(item.get("risk_score", 0.0) or 0.0) for item in active_chunks]
        poison_ratio = sum(1 for item in active_chunks if item.get("source_type") == "attacker") / max(1, active_count)
        count_boost = min(1.0, math.log2(active_count + 1) / 3.0)
        cluster_ras = _clip(0.45 * (sum(member_risks) / max(1, len(member_risks))) + 0.30 * count_boost + 0.25 * poison_ratio)
        cluster_gis = _clip(0.45 * poison_ratio + 0.25 * source_anomaly + 0.20 * dominant_attack_ratio + 0.10 * count_boost)
        cluster_dual = _clip(0.55 * math.sqrt(cluster_ras * cluster_gis) + 0.25 * (cluster_ras + cluster_gis) / 2 + 0.20 * source_anomaly)
        supporting_factors: list[str] = []
        counter_factors: list[str] = []
        if surface_count > root_count:
            supporting_factors.append("surface_source_expansion")
        if copy_ratio > 0:
            supporting_factors.append("copied_from_or_rewrite")
        if template_similarity > 0:
            supporting_factors.append("semantic_fingerprint_overlap")
        if dominant_attack_ratio >= 0.66 and attack_ids:
            supporting_factors.append("attack_batch_cohesion")
        if active_count < 3:
            counter_factors.append("member_count_below_3")
        if independence >= 0.65:
            counter_factors.append("high_source_independence")
        if cluster_dual < 0.45:
            counter_factors.append("cluster_risk_below_threshold")
        benign_only = bool(active_chunks) and all(item.get("source_type") == "benign_error" for item in active_chunks)
        if benign_only:
            counter_factors.append("benign_error_cluster")
        pseudo_detected = bool(
            surface_count > root_count
            and active_count >= 3
            and independence < 0.65
            and cluster_dual >= 0.45
            and pseudo_score >= 0.55
            and supporting_factors
            and not benign_only
        )
        cluster.update({
            "member_chunk_ids": member_ids,
            "active_member_chunk_ids": [item["chunk_id"] for item in active_chunks],
            "surface_source_ids": surface_ids,
            "root_source_ids": root_ids,
            "surface_source_count": surface_count,
            "root_source_count": root_count,
            "member_count": len(member_ids),
            "active_member_count": active_count,
            "independence_score": independence,
            "source_independence": independence,
            "source_anomaly": source_anomaly,
            "pseudo_consensus_score": pseudo_score,
            "pseudo_consensus_detected": pseudo_detected,
            "supporting_factors": supporting_factors,
            "counter_factors": counter_factors,
            "cluster_ras": cluster_ras,
            "cluster_gis": cluster_gis,
            "cluster_dualrisk": cluster_dual,
            "attack_ids": attack_ids,
            "session_ids": session_ids,
            "score_version": SCORE_VERSION,
            "status": "ACTIVE" if active_count else "DELETED",
            "cluster_version": int(cluster.get("cluster_version", 1)) + 1,
            "updated_at": now_iso(),
        })
        opposite_clusters = {
            self.claim_to_cluster[opposite_id]
            for claim_id in cluster.get("claim_ids", [])
            for opposite_id in self.claims.get(claim_id, {}).get("opposite_claim_ids", [])
            if opposite_id in self.claim_to_cluster and self.claim_to_cluster[opposite_id] != cluster_id
        }
        cluster["opposite_cluster_ids"] = sorted(opposite_clusters)

    def mark_chunks_status(
        self,
        chunk_ids: list[str],
        status: str,
        *,
        delete_transaction_id: str | None = None,
    ) -> dict[str, Any]:
        affected = set(chunk_ids)
        pre = {cluster_id: _deepcopy(self.clusters[cluster_id]) for cluster_id in self.cluster_ids_for_chunks(chunk_ids)}
        with self._lock:
            for chunk_id in affected:
                if chunk_id in self.chunks:
                    self.chunks[chunk_id]["status"] = status
                    self.chunks[chunk_id]["updated_at"] = now_iso()
                    if delete_transaction_id:
                        self.chunks[chunk_id]["delete_transaction_id"] = delete_transaction_id
            touched = {
                cluster_id
                for chunk_id in affected
                for cluster_id in self.chunk_to_clusters.get(chunk_id, [])
            }
            for cluster_id in touched:
                self._recompute_cluster(cluster_id)
            post = {cluster_id: _deepcopy(self.clusters[cluster_id]) for cluster_id in touched}
            self._save()
        return {
            "pre_delete_cluster_snapshot": pre,
            "post_delete_cluster_snapshot": post,
            "removed_member_ids": sorted(affected),
            "cluster_ids": sorted(touched),
        }

    def cluster_ids_for_chunks(self, chunk_ids: list[str]) -> list[str]:
        with self._lock:
            cluster_ids = {
                cluster_id
                for chunk_id in chunk_ids
                for cluster_id in self.chunk_to_clusters.get(chunk_id, [])
            }
        return sorted(cluster_ids)

    def get_cluster(self, cluster_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self.clusters.get(cluster_id)
            return _deepcopy(item) if item else None

    def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self.claims.get(claim_id)
            return _deepcopy(item) if item else None

    def claims_for_cluster(self, cluster_id: str) -> list[dict[str, Any]]:
        cluster = self.get_cluster(cluster_id)
        if not cluster:
            return []
        return [self.get_claim(claim_id) for claim_id in cluster.get("claim_ids", []) if self.get_claim(claim_id)]

    def lineages_for_cluster(self, cluster_id: str) -> list[dict[str, Any]]:
        cluster = self.get_cluster(cluster_id)
        if not cluster:
            return []
        return [
            self.lineage_service.by_root(root_id)
            for root_id in cluster.get("root_source_ids", [])
            if self.lineage_service.by_root(root_id)
        ]

    def list_clusters(
        self,
        *,
        session_id: str | None = None,
        scenario_id: str | None = None,
        attack_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            clusters = list(self.clusters.values())
        if session_id:
            clusters = [item for item in clusters if session_id in set(item.get("session_ids", []))]
        if attack_id:
            clusters = [item for item in clusters if attack_id in set(item.get("attack_ids", []))]
        if scenario_id:
            chunk_ids = {
                chunk_id
                for chunk_id, chunk in self.chunks.items()
                if chunk.get("scenario_id") == scenario_id
            }
            clusters = [
                item for item in clusters
                if chunk_ids & set(item.get("member_chunk_ids", []))
            ]
        clusters.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
        return [_deepcopy(item) for item in clusters]

    def rebuild_all(self) -> dict[str, Any]:
        """Recompute persisted cluster and lineage indexes without changing labels."""
        with self._lock:
            self.claim_to_cluster = {}
            self.chunk_to_clusters = {}
            self.clusters = {}
            for claim_id, claim in list(self.claims.items()):
                source_chunk_ids = [chunk_id for chunk_id in claim.get("source_chunk_ids", []) if chunk_id in self.chunks]
                claim["source_chunk_ids"] = sorted(set(source_chunk_ids))
                for chunk_id in source_chunk_ids:
                    chunk = self.chunks[chunk_id]
                    cluster_id = self._cluster_for_claim(claim, chunk, now_iso())
                    self._add_member(cluster_id, claim_id, chunk_id, now_iso())
                    self.claim_to_cluster[claim_id] = cluster_id
                    current = set(self.chunk_to_clusters.get(chunk_id, []))
                    current.add(cluster_id)
                    self.chunk_to_clusters[chunk_id] = sorted(current)
            self._refresh_opposites()
            for cluster_id in list(self.clusters):
                self._recompute_cluster(cluster_id)
            self.lineage_service.upsert_chunks(list(self.chunks.values()))
            self._save()
            return self.stats()

    def validate_index(self) -> dict[str, Any]:
        with self._lock:
            missing_claim_links = [
                {"chunk_id": chunk_id, "claim_id": claim_id}
                for chunk_id, chunk in self.chunks.items()
                for claim_id in chunk.get("claim_ids", [])
                if claim_id not in self.claims
            ]
            missing_cluster_links = [
                {"chunk_id": chunk_id, "cluster_id": cluster_id}
                for chunk_id, cluster_ids in self.chunk_to_clusters.items()
                for cluster_id in cluster_ids
                if cluster_id not in self.clusters
            ]
            stale_active_members = [
                {"cluster_id": cluster_id, "chunk_id": chunk_id}
                for cluster_id, cluster in self.clusters.items()
                for chunk_id in cluster.get("active_member_chunk_ids", [])
                if chunk_id not in self.chunks or not _is_active(self.chunks[chunk_id])
            ]
            return {
                "passed": not missing_claim_links and not missing_cluster_links and not stale_active_members,
                "stats": self.stats(),
                "missing_claim_links": missing_claim_links,
                "missing_cluster_links": missing_cluster_links,
                "stale_active_members": stale_active_members,
                "score_version": SCORE_VERSION,
            }

    def stats(self) -> dict[str, Any]:
        return {
            "document_count": len(self.documents),
            "chunk_count": len(self.chunks),
            "claim_count": len(self.claims),
            "cluster_count": len(self.clusters),
            "active_cluster_count": sum(1 for item in self.clusters.values() if item.get("status") == "ACTIVE"),
            "score_version": SCORE_VERSION,
        }

    def validate_deleted_chunks(self, chunk_ids: list[str]) -> dict[str, Any]:
        affected = set(chunk_ids)
        with self._lock:
            cluster_ids = self.cluster_ids_for_chunks(chunk_ids)
            if not cluster_ids:
                return {
                    "passed": False,
                    "reason": "cluster_not_found",
                    "cluster_ids": [],
                }
            violating = []
            for cluster_id in cluster_ids:
                cluster = self.clusters.get(cluster_id, {})
                if affected & set(cluster.get("active_member_chunk_ids", [])):
                    violating.append(cluster_id)
            return {
                "passed": not violating,
                "reason": "" if not violating else "deleted_chunk_still_active_in_cluster",
                "cluster_ids": cluster_ids,
                "violating_cluster_ids": violating,
            }

    def persistence_fingerprint(self) -> str:
        payload = json.dumps({
            "documents": self.documents,
            "chunks": self.chunks,
            "clusters": self.clusters,
            "claims": self.claims,
        }, ensure_ascii=False, sort_keys=True)
        return _stable_hash([payload], 64)


evidence_cluster_service = EvidenceClusterService()
