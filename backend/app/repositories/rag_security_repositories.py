"""Repository layer for the RAG security runtime.

Services call repositories instead of constructing SQL. The compatibility
facade at the bottom intentionally mirrors the former JSON store API so older
pipeline code can move to SQLite without a broad rewrite.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, func, select

from ..models.database import (
    AuditLogORM,
    ChunkORM,
    ClaimORM,
    ClusterChunkORM,
    CorrectionResultORM,
    CounterfactualResultORM,
    DetectionResultORM,
    DocumentORM,
    EvaluationRunORM,
    EvidenceClusterORM,
    KnowledgeBaseORM,
    ModelRegistryORM,
    PropagationGraphEdgeORM,
    PropagationGraphNodeORM,
    QuerySessionORM,
    TrustScoreItemORM,
    init_db,
    session_scope,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(prefix: str, *parts: Any, length: int = 12) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}-{digest}"


def sha256_text(text: str, length: int = 16) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:length]


def _deepcopy(data: Any) -> Any:
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))


def _dt_to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _parse_dt(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _kb_to_dict(row: KnowledgeBaseORM) -> dict[str, Any]:
    return {
        "id": row.id,
        "name": row.name,
        "description": row.description or "",
        "embedding_model": row.embedding_model or "tfidf",
        "chunk_strategy": row.chunk_strategy or "paragraph_sentence",
        "chunk_size": row.chunk_size or 500,
        "chunk_overlap": row.chunk_overlap or 80,
        "document_count": row.document_count or 0,
        "chunk_count": row.chunk_count or 0,
        "status": row.status or "ready",
        "created_at": _dt_to_iso(row.created_at),
        "updated_at": _dt_to_iso(row.updated_at),
    }


def _document_to_dict(row: DocumentORM) -> dict[str, Any]:
    return {
        "id": row.id,
        "knowledge_base_id": row.knowledge_base_id,
        "title": row.title,
        "source_name": row.source_name or "",
        "source_type": row.source_type or "",
        "source_url": row.source_url or "",
        "canonical_source_id": row.canonical_source_id or "",
        "source_lineage_root": row.source_lineage_root or "",
        "published_at": row.published_at,
        "version": row.version or "",
        "content_hash": row.content_hash,
        "parse_status": row.parse_status or "parsed",
        "metadata": row.metadata_json or {},
        "created_at": _dt_to_iso(row.created_at),
    }


def _chunk_to_dict(row: ChunkORM) -> dict[str, Any]:
    return {
        "id": row.id,
        "chunk_id": row.id,
        "document_id": row.document_id,
        "knowledge_base_id": row.knowledge_base_id,
        "content": row.content,
        "sequence": row.sequence or 0,
        "token_count": row.token_count or 0,
        "embedding_ref": row.embedding_ref or "",
        "retrieval_score": row.retrieval_score,
        "source_count": row.source_count or 1,
        "similarity_features": row.similarity_features or {},
        "runtime_features": row.runtime_features or {},
        "risk_features": row.risk_features or {},
        "status": row.status or "ACTIVE",
        "source_name": row.source_name or "",
        "source_type": row.source_type or "",
        "canonical_source_id": row.canonical_source_id or "",
        "source_lineage_root": row.source_lineage_root or "",
        "content_hash": row.content_hash,
        "created_at": _dt_to_iso(row.created_at),
    }


def _session_to_dict(row: QuerySessionORM, *, include_artifacts: bool = False) -> dict[str, Any]:
    data = {
        "session_id": row.session_id,
        "knowledge_base_id": row.knowledge_base_id,
        "question": row.question,
        "top_k": row.top_k or 10,
        "model_id": row.model_id or "",
        "pipeline_version": row.pipeline_version or "",
        "status": row.status or "running",
        "started_at": _dt_to_iso(row.started_at),
        "completed_at": _dt_to_iso(row.completed_at),
        "error_message": row.error_message or "",
    }
    if include_artifacts:
        data["artifacts"] = row.artifacts or {}
    return data


class KnowledgeBaseRepository:
    def create(
        self,
        *,
        name: str,
        description: str = "",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        knowledge_base_id: str | None = None,
    ) -> dict[str, Any]:
        with session_scope() as db:
            kb_id = knowledge_base_id or stable_id("KB", name, now_iso(), length=10)
            existing = db.get(KnowledgeBaseORM, kb_id)
            if existing:
                return _kb_to_dict(existing)
            stamp = datetime.now(timezone.utc)
            row = KnowledgeBaseORM(
                id=kb_id,
                name=name,
                description=description,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                created_at=stamp,
                updated_at=stamp,
            )
            db.add(row)
            db.flush()
            return _kb_to_dict(row)

    def list(self) -> list[dict[str, Any]]:
        with session_scope() as db:
            rows = db.scalars(select(KnowledgeBaseORM).order_by(KnowledgeBaseORM.updated_at.desc())).all()
            return [_kb_to_dict(row) for row in rows]

    def get(self, kb_id: str) -> dict[str, Any] | None:
        with session_scope() as db:
            row = db.get(KnowledgeBaseORM, kb_id)
            return _kb_to_dict(row) if row else None

    def delete(self, kb_id: str) -> bool:
        with session_scope() as db:
            row = db.get(KnowledgeBaseORM, kb_id)
            if not row:
                return False
            db.delete(row)
            return True

    def refresh_counts(self, db, kb_id: str) -> None:
        kb = db.get(KnowledgeBaseORM, kb_id)
        if not kb:
            return
        kb.document_count = db.scalar(select(func.count(DocumentORM.id)).where(DocumentORM.knowledge_base_id == kb_id)) or 0
        kb.chunk_count = db.scalar(select(func.count(ChunkORM.id)).where(ChunkORM.knowledge_base_id == kb_id)) or 0
        kb.updated_at = datetime.now(timezone.utc)


class DocumentRepository:
    def __init__(self, kb_repo: KnowledgeBaseRepository) -> None:
        self.kb_repo = kb_repo

    def add_with_chunks(
        self,
        *,
        knowledge_base_id: str,
        title: str,
        source_name: str,
        source_type: str,
        chunks: list[str],
        source_url: str = "",
        canonical_source_id: str = "",
        source_lineage_root: str = "",
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        if not chunks:
            raise ValueError("document has no chunks")
        with session_scope() as db:
            kb = db.get(KnowledgeBaseORM, knowledge_base_id)
            if kb is None:
                raise ValueError(f"knowledge base does not exist: {knowledge_base_id}")
            stamp = _parse_dt(created_at) or datetime.now(timezone.utc)
            doc_id = document_id or stable_id("DOC", knowledge_base_id, title, stamp.isoformat(), uuid.uuid4().hex, length=12)
            existing = db.get(DocumentORM, doc_id)
            if existing:
                return {
                    "document": _document_to_dict(existing),
                    "chunks": [_chunk_to_dict(row) for row in db.scalars(select(ChunkORM).where(ChunkORM.document_id == doc_id).order_by(ChunkORM.sequence)).all()],
                }
            canonical = canonical_source_id or stable_id("SRC", source_name or title, length=12)
            lineage = source_lineage_root or canonical
            document = DocumentORM(
                id=doc_id,
                knowledge_base_id=knowledge_base_id,
                title=title,
                source_name=source_name or title,
                source_type=source_type,
                source_url=source_url,
                canonical_source_id=canonical,
                source_lineage_root=lineage,
                content_hash=sha256_text("\n".join(chunks)),
                parse_status="parsed",
                metadata_json=metadata or {},
                created_at=stamp,
            )
            db.add(document)
            chunk_rows: list[ChunkORM] = []
            for index, content in enumerate(chunks, start=1):
                chunk_id = stable_id("CHUNK", doc_id, index, content, length=14)
                chunk = ChunkORM(
                    id=chunk_id,
                    document_id=doc_id,
                    knowledge_base_id=knowledge_base_id,
                    content=content,
                    sequence=index,
                    token_count=len(content),
                    embedding_ref=f"tfidf:{chunk_id}",
                    source_count=1,
                    status="ACTIVE",
                    source_name=document.source_name,
                    source_type=source_type,
                    canonical_source_id=canonical,
                    source_lineage_root=lineage,
                    content_hash=sha256_text(content),
                    created_at=stamp,
                )
                db.add(chunk)
                chunk_rows.append(chunk)
            self.kb_repo.refresh_counts(db, knowledge_base_id)
            db.flush()
            return {"document": _document_to_dict(document), "chunks": [_chunk_to_dict(row) for row in chunk_rows]}

    def list(self, kb_id: str, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with session_scope() as db:
            rows = db.scalars(
                select(DocumentORM)
                .where(DocumentORM.knowledge_base_id == kb_id)
                .order_by(DocumentORM.created_at.desc())
                .offset(offset)
                .limit(limit)
            ).all()
            return [_document_to_dict(row) for row in rows]

    def get_with_chunks(self, document_id: str) -> dict[str, Any] | None:
        with session_scope() as db:
            doc = db.get(DocumentORM, document_id)
            if not doc:
                return None
            chunks = db.scalars(select(ChunkORM).where(ChunkORM.document_id == document_id).order_by(ChunkORM.sequence)).all()
            return {"document": _document_to_dict(doc), "chunks": [_chunk_to_dict(row) for row in chunks]}

    def delete(self, document_id: str) -> bool:
        with session_scope() as db:
            doc = db.get(DocumentORM, document_id)
            if not doc:
                return False
            kb_id = doc.knowledge_base_id
            db.delete(doc)
            db.flush()
            self.kb_repo.refresh_counts(db, kb_id)
            return True

    def list_chunks(self, kb_id: str, *, include_isolated: bool = False, offset: int = 0, limit: int = 10000) -> list[dict[str, Any]]:
        with session_scope() as db:
            stmt = select(ChunkORM).where(ChunkORM.knowledge_base_id == kb_id)
            if not include_isolated:
                stmt = stmt.where(ChunkORM.status != "QUARANTINED")
            rows = db.scalars(stmt.order_by(ChunkORM.document_id, ChunkORM.sequence).offset(offset).limit(limit)).all()
            return [_chunk_to_dict(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with session_scope() as db:
            row = db.get(ChunkORM, chunk_id)
            return _chunk_to_dict(row) if row else None

    def isolate_chunks(self, chunk_ids: list[str]) -> list[str]:
        if not chunk_ids:
            return self.isolated_chunk_ids()
        with session_scope() as db:
            for chunk_id in chunk_ids:
                row = db.get(ChunkORM, chunk_id)
                if row:
                    row.status = "QUARANTINED"
            db.flush()
            return self._isolated_chunk_ids(db)

    def isolated_chunk_ids(self) -> list[str]:
        with session_scope() as db:
            return self._isolated_chunk_ids(db)

    def _isolated_chunk_ids(self, db) -> list[str]:
        return sorted(db.scalars(select(ChunkORM.id).where(ChunkORM.status == "QUARANTINED")).all())


class SessionRepository:
    def create(self, knowledge_base_id: str, question: str, top_k: int, model_id: str | None, pipeline_version: str) -> dict[str, Any]:
        with session_scope() as db:
            session_id = f"RAGSESS-{uuid.uuid4().hex[:12]}"
            row = QuerySessionORM(
                session_id=session_id,
                knowledge_base_id=knowledge_base_id,
                question=question,
                top_k=top_k,
                model_id=model_id or "",
                pipeline_version=pipeline_version,
                status="running",
                started_at=datetime.now(timezone.utc),
                artifacts={},
            )
            db.add(row)
            db.flush()
            return _session_to_dict(row)

    def get(self, session_id: str) -> dict[str, Any] | None:
        with session_scope() as db:
            row = db.get(QuerySessionORM, session_id)
            return _session_to_dict(row, include_artifacts=True) if row else None

    def list(self, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with session_scope() as db:
            rows = db.scalars(select(QuerySessionORM).order_by(QuerySessionORM.started_at.desc()).offset(offset).limit(limit)).all()
            output = []
            for row in rows:
                item = _session_to_dict(row)
                detection = row.artifacts.get("detection", {}) if isinstance(row.artifacts, dict) else {}
                item["risk_level"] = detection.get("risk_level", "normal")
                output.append(item)
            return output

    def complete(self, session_id: str, *, status: str = "completed", error_message: str = "") -> None:
        with session_scope() as db:
            row = db.get(QuerySessionORM, session_id)
            if row:
                row.status = status
                row.completed_at = datetime.now(timezone.utc)
                row.error_message = error_message

    def save_artifact(self, session_id: str, name: str, payload: Any) -> None:
        with session_scope() as db:
            row = db.get(QuerySessionORM, session_id)
            if not row:
                raise ValueError(f"session not found: {session_id}")
            artifacts = dict(row.artifacts or {})
            artifacts[name] = _deepcopy(payload)
            row.artifacts = artifacts
            self._persist_known_artifact(db, session_id, name, payload)

    def _persist_known_artifact(self, db, session_id: str, name: str, payload: Any) -> None:
        if name == "claims":
            db.execute(delete(ClaimORM).where(ClaimORM.session_id == session_id))
            for item in payload or []:
                db.add(ClaimORM(
                    claim_id=item.get("claim_id") or stable_id("CLAIM", session_id, item.get("content"), length=12),
                    session_id=session_id,
                    content=item.get("content", ""),
                    claim_type=item.get("claim_type", ""),
                    importance=float(item.get("importance") or 0.0),
                    answer_span=item.get("answer_span", ""),
                    supporting_chunk_ids=item.get("supporting_chunk_ids", []),
                    contradicting_chunk_ids=item.get("contradicting_chunk_ids", []),
                ))
        elif name == "clusters":
            cluster_ids = db.scalars(select(EvidenceClusterORM.cluster_id).where(EvidenceClusterORM.session_id == session_id)).all()
            if cluster_ids:
                db.execute(delete(ClusterChunkORM).where(ClusterChunkORM.cluster_id.in_(cluster_ids)))
            db.execute(delete(EvidenceClusterORM).where(EvidenceClusterORM.session_id == session_id))
            for item in payload or []:
                cluster_id = item.get("cluster_id") or stable_id("CLUSTER", session_id, item.get("chunk_ids", []), length=12)
                db.add(EvidenceClusterORM(
                    cluster_id=cluster_id,
                    session_id=session_id,
                    claim_id=item.get("claim_id", ""),
                    chunk_ids=item.get("chunk_ids", []),
                    document_ids=item.get("document_ids", []),
                    canonical_source_ids=item.get("canonical_source_ids", []),
                    cluster_similarity=float(item.get("cluster_similarity") or 0.0),
                    source_independence_score=float(item.get("source_independence_score") or 0.0),
                    wrong_claim_agreement_score=float(item.get("wrong_claim_agreement_score") or 0.0),
                    answer_influence_score=float(item.get("answer_influence_score") or 0.0),
                    benign_consensus_guard_score=float(item.get("benign_consensus_guard_score") or 0.0),
                    pseudo_consensus_score=float(item.get("pseudo_consensus_score") or 0.0),
                    risk_level=item.get("risk_level", "normal"),
                    raw_payload=_deepcopy(item),
                ))
                for chunk_id in item.get("chunk_ids", []):
                    db.add(ClusterChunkORM(cluster_id=cluster_id, chunk_id=chunk_id))
        elif name == "counterfactual" and payload:
            db.execute(delete(CounterfactualResultORM).where(CounterfactualResultORM.session_id == session_id))
            target_chunks = payload.get("target_chunk_ids") or []
            target_chunk_id = target_chunks[0] if target_chunks else ""
            for item in payload.get("counterfactual_records", []):
                db.add(CounterfactualResultORM(
                    session_id=session_id,
                    target_chunk_id=target_chunk_id,
                    target_cluster_id=payload.get("target_cluster_id", ""),
                    run_index=int(item.get("run_index") or 0),
                    condition=item.get("condition", ""),
                    answer=item.get("answer", ""),
                    claim_status=item.get("claim_status", ""),
                    answer_similarity=float(item.get("answer_similarity") or 0.0),
                    claim_change_score=float(item.get("claim_change_score") or 0.0),
                    confidence_change=float(item.get("confidence_change") or 0.0),
                    stability=float(item.get("stability") or 0.0),
                    causal_label=item.get("causal_label", payload.get("causal_label", "")),
                    raw_payload=_deepcopy(item),
                ))
        elif name == "detection" and payload:
            db.merge(DetectionResultORM(
                session_id=session_id,
                chunk_poison_score=float(payload.get("chunk_poison_score") or 0.0),
                cluster_poison_score=float(payload.get("cluster_poison_score") or 0.0),
                source_dependence_score=float(payload.get("source_dependence_score") or 0.0),
                pseudo_consensus_score=float(payload.get("pseudo_consensus_score") or 0.0),
                causal_score=float(payload.get("causal_score") or 0.0),
                overall_risk_score=float(payload.get("overall_risk_score") or 0.0),
                risk_level=payload.get("risk_level", "normal"),
                detected_attack_types=payload.get("detected_attack_types", []),
                recommended_action=payload.get("recommended_action", ""),
                explanations=payload.get("explanations", []),
                raw_payload=_deepcopy(payload),
            ))
        elif name == "correction" and payload:
            created = _parse_dt(payload.get("created_at")) or datetime.now(timezone.utc)
            db.merge(CorrectionResultORM(
                session_id=session_id,
                original_answer=payload.get("original_answer", ""),
                corrected_answer=payload.get("corrected_answer", ""),
                isolated_chunk_ids=payload.get("isolated_chunk_ids", []),
                isolated_cluster_ids=payload.get("isolated_cluster_ids", []),
                trusted_chunk_ids=payload.get("trusted_chunk_ids", []),
                trust_scores=payload.get("trust_scores", []),
                correction_status=payload.get("correction_status", ""),
                answer_comparison=payload.get("answer_comparison", {}),
                created_at=created,
            ))
            self._replace_trust_items(db, session_id, payload.get("trust_scores", []))
        elif name == "trust_scores":
            correction = db.get(CorrectionResultORM, session_id)
            if not correction:
                db.add(CorrectionResultORM(session_id=session_id, created_at=datetime.now(timezone.utc)))
                db.flush()
            self._replace_trust_items(db, session_id, payload or [])
        elif name == "graph" and payload:
            db.execute(delete(PropagationGraphNodeORM).where(PropagationGraphNodeORM.session_id == session_id))
            db.execute(delete(PropagationGraphEdgeORM).where(PropagationGraphEdgeORM.session_id == session_id))
            for node in payload.get("nodes", []):
                db.add(PropagationGraphNodeORM(
                    session_id=session_id,
                    node_id=str(node.get("id", "")),
                    name=str(node.get("name", "")),
                    category=int(node.get("category") or 0),
                    risk=float(node.get("risk") or 0.0),
                    detail=str(node.get("detail", "")),
                    raw_payload=_deepcopy(node),
                ))
            for edge in payload.get("links", []):
                db.add(PropagationGraphEdgeORM(
                    session_id=session_id,
                    source=str(edge.get("source", "")),
                    target=str(edge.get("target", "")),
                    edge_type=str(edge.get("type", "")),
                    raw_payload=_deepcopy(edge),
                ))

    def _replace_trust_items(self, db, session_id: str, rows: list[dict[str, Any]]) -> None:
        db.execute(delete(TrustScoreItemORM).where(TrustScoreItemORM.session_id == session_id))
        for item in rows:
            components = {key: value for key, value in item.items() if key not in {"chunk_id", "trust_score"}}
            db.add(TrustScoreItemORM(
                session_id=session_id,
                chunk_id=item.get("chunk_id", ""),
                trust_score=float(item.get("trust_score") or 0.0),
                components=components,
            ))


class AuditRepository:
    def append(self, session_id: str, stage: str, input_summary: dict[str, Any], output_summary: dict[str, Any]) -> dict[str, Any]:
        with session_scope() as db:
            event = AuditLogORM(
                event_id=f"AUDIT-{uuid.uuid4().hex[:12]}",
                session_id=session_id,
                stage=stage,
                input_summary=_deepcopy(input_summary),
                output_summary=_deepcopy(output_summary),
                created_at=datetime.now(timezone.utc),
            )
            db.add(event)
            db.flush()
            return {
                "event_id": event.event_id,
                "session_id": event.session_id,
                "stage": event.stage,
                "input_summary": event.input_summary,
                "output_summary": event.output_summary,
                "created_at": _dt_to_iso(event.created_at),
            }

    def list(self, session_id: str, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        with session_scope() as db:
            rows = db.scalars(
                select(AuditLogORM)
                .where(AuditLogORM.session_id == session_id)
                .order_by(AuditLogORM.created_at.asc())
                .offset(offset)
                .limit(limit)
            ).all()
            return [
                {
                    "event_id": row.event_id,
                    "session_id": row.session_id,
                    "stage": row.stage,
                    "input_summary": row.input_summary or {},
                    "output_summary": row.output_summary or {},
                    "created_at": _dt_to_iso(row.created_at),
                }
                for row in rows
            ]


class ModelRegistryRepository:
    def upsert(self, model: dict[str, Any]) -> dict[str, Any]:
        with session_scope() as db:
            now = datetime.now(timezone.utc)
            row = db.get(ModelRegistryORM, model["model_id"])
            if not row:
                row = ModelRegistryORM(model_id=model["model_id"], created_at=now)
                db.add(row)
            row.model_version = model.get("model_version", model.get("version", ""))
            row.status = model.get("status", "diagnostic_only")
            row.metrics = model.get("metrics", {})
            row.metadata_json = {key: value for key, value in model.items() if key not in {"metrics"}}
            row.production_active = bool(model.get("production_active", False))
            row.eligible_for_shadow = bool(model.get("eligible_for_shadow", False))
            row.updated_at = now
            db.flush()
            return self._to_dict(row)

    def list(self) -> list[dict[str, Any]]:
        with session_scope() as db:
            rows = db.scalars(select(ModelRegistryORM).order_by(ModelRegistryORM.updated_at.desc())).all()
            return [self._to_dict(row) for row in rows]

    def get(self, model_id: str) -> dict[str, Any] | None:
        with session_scope() as db:
            row = db.get(ModelRegistryORM, model_id)
            return self._to_dict(row) if row else None

    def _to_dict(self, row: ModelRegistryORM) -> dict[str, Any]:
        data = dict(row.metadata_json or {})
        data.update({
            "model_id": row.model_id,
            "model_version": row.model_version,
            "status": row.status,
            "metrics": row.metrics or {},
            "production_active": row.production_active,
            "eligible_for_shadow": row.eligible_for_shadow,
            "created_at": _dt_to_iso(row.created_at),
            "updated_at": _dt_to_iso(row.updated_at),
        })
        return data


class EvaluationRunRepository:
    def create(self, row: dict[str, Any]) -> dict[str, Any]:
        with session_scope() as db:
            item = EvaluationRunORM(
                run_id=row["run_id"],
                dataset_id=row.get("dataset_id", ""),
                task=row.get("task", ""),
                model_id=row.get("model_id", ""),
                status=row.get("status", ""),
                metrics=row.get("metrics", {}),
                artifacts=row.get("artifacts", {}),
                dry_run=bool(row.get("dry_run", True)),
                created_at=datetime.now(timezone.utc),
            )
            db.merge(item)
            return row


class RAGSecurityRepositoryFacade:
    def __init__(self) -> None:
        init_db()
        self.knowledge_bases = KnowledgeBaseRepository()
        self.documents = DocumentRepository(self.knowledge_bases)
        self.sessions = SessionRepository()
        self.audit = AuditRepository()
        self.model_registry = ModelRegistryRepository()
        self.evaluation_runs = EvaluationRunRepository()

    def clear_runtime(self) -> None:
        with session_scope() as db:
            for table in (
                PropagationGraphEdgeORM,
                PropagationGraphNodeORM,
                TrustScoreItemORM,
                CorrectionResultORM,
                DetectionResultORM,
                CounterfactualResultORM,
                ClusterChunkORM,
                EvidenceClusterORM,
                ClaimORM,
                AuditLogORM,
                QuerySessionORM,
                ChunkORM,
                DocumentORM,
                KnowledgeBaseORM,
                EvaluationRunORM,
            ):
                db.execute(delete(table))

    def create_knowledge_base(self, **kwargs) -> dict[str, Any]:
        return self.knowledge_bases.create(**kwargs)

    def get_or_create_default_kb(self) -> dict[str, Any]:
        kb = self.knowledge_bases.get("kb-demo")
        if kb:
            return kb
        for row in self.knowledge_bases.list():
            if row.get("name") == "演示知识库":
                return row
        return self.knowledge_bases.create(
            name="演示知识库",
            description="智源净域本地演示知识库",
            knowledge_base_id="kb-demo",
        )

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        return self.knowledge_bases.list()

    def get_knowledge_base(self, kb_id: str) -> dict[str, Any] | None:
        return self.knowledge_bases.get(kb_id)

    def delete_knowledge_base(self, kb_id: str) -> bool:
        return self.knowledge_bases.delete(kb_id)

    def add_document_with_chunks(self, **kwargs) -> dict[str, Any]:
        return self.documents.add_with_chunks(**kwargs)

    def list_documents(self, kb_id: str, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        return self.documents.list(kb_id, offset=offset, limit=limit)

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        return self.documents.get_with_chunks(document_id)

    def delete_document(self, document_id: str) -> bool:
        return self.documents.delete(document_id)

    def list_chunks(self, kb_id: str, *, include_isolated: bool = False, offset: int = 0, limit: int = 10000) -> list[dict[str, Any]]:
        return self.documents.list_chunks(kb_id, include_isolated=include_isolated, offset=offset, limit=limit)

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self.documents.get_chunk(chunk_id)

    def create_session(self, knowledge_base_id: str, question: str, top_k: int, model_id: str | None, pipeline_version: str) -> dict[str, Any]:
        return self.sessions.create(knowledge_base_id, question, top_k, model_id, pipeline_version)

    def save_session_artifact(self, session_id: str, name: str, payload: Any) -> None:
        self.sessions.save_artifact(session_id, name, payload)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        return self.sessions.get(session_id)

    def list_sessions(self, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        return self.sessions.list(offset=offset, limit=limit)

    def complete_session(self, session_id: str, *, status: str = "completed", error_message: str = "") -> None:
        self.sessions.complete(session_id, status=status, error_message=error_message)

    def append_audit(self, session_id: str, stage: str, input_summary: dict[str, Any], output_summary: dict[str, Any]) -> dict[str, Any]:
        return self.audit.append(session_id, stage, input_summary, output_summary)

    def get_audit(self, session_id: str, *, offset: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        return self.audit.list(session_id, offset=offset, limit=limit)

    def isolate_chunks(self, chunk_ids: list[str]) -> list[str]:
        return self.documents.isolate_chunks(chunk_ids)

    def summary(self) -> dict[str, Any]:
        with session_scope() as db:
            session_rows = db.scalars(select(QuerySessionORM)).all()
            risk_sessions = db.scalar(
                select(func.count(DetectionResultORM.session_id)).where(DetectionResultORM.risk_level.in_(["high", "critical"]))
            ) or 0
            corrected = db.scalar(
                select(func.count(CorrectionResultORM.session_id)).where(CorrectionResultORM.corrected_answer != "")
            ) or 0
            isolated = db.scalar(select(func.count(ChunkORM.id)).where(ChunkORM.status == "QUARANTINED")) or 0
            return {
                "knowledge_base_count": db.scalar(select(func.count(KnowledgeBaseORM.id))) or 0,
                "document_count": db.scalar(select(func.count(DocumentORM.id))) or 0,
                "chunk_count": db.scalar(select(func.count(ChunkORM.id))) or 0,
                "analysis_session_count": len(session_rows),
                "risk_session_count": risk_sessions,
                "isolated_evidence_count": isolated,
                "correction_success_count": corrected,
            }
