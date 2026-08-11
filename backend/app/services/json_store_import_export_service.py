"""Import/export bridge for the legacy JSON RAG security store."""

from __future__ import annotations

import json
import os
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from ..core.config import get_rag_security_config
from ..models.database import AuditLogORM, ChunkORM, DocumentORM, KnowledgeBaseORM, QuerySessionORM, init_db, session_scope
from ..repositories.rag_security_repositories import RAGSecurityRepositoryFacade, _deepcopy, _parse_dt, sha256_text, stable_id


class JsonStoreImportExportService:
    """One-shot migration and backup utility.

    This service is intentionally not used as the primary runtime store. It is
    only for legacy imports, demo exports, backups, and compatibility tests.
    """

    def __init__(self, repository: RAGSecurityRepositoryFacade | None = None) -> None:
        self.repository = repository or RAGSecurityRepositoryFacade()

    def import_legacy_json(self, source_path: str | Path | None = None) -> dict[str, Any]:
        init_db()
        path = Path(source_path) if source_path else get_rag_security_config().data_file
        if not path.exists():
            return {"status": "blocked_missing_json_store", "source_path": str(path)}
        raw = json.loads(path.read_text(encoding="utf-8"))
        before_hash = self._file_hash(path)
        counts = {
            "knowledge_bases": 0,
            "documents": 0,
            "chunks": 0,
            "query_sessions": 0,
            "audit_logs": 0,
            "artifacts": 0,
        }
        default_stamp = datetime.now(timezone.utc)
        with session_scope() as db:
            for kb_id, kb in (raw.get("knowledge_bases") or {}).items():
                if db.get(KnowledgeBaseORM, kb_id):
                    continue
                stamp = _parse_dt(kb.get("created_at")) or default_stamp
                db.add(KnowledgeBaseORM(
                    id=kb_id,
                    name=kb.get("name", kb_id),
                    description=kb.get("description", ""),
                    chunk_size=int(kb.get("chunk_size", 500)),
                    chunk_overlap=int(kb.get("chunk_overlap", 80)),
                    embedding_model=kb.get("embedding_model", "tfidf"),
                    chunk_strategy=kb.get("chunk_strategy", "paragraph_sentence"),
                    document_count=int(kb.get("document_count", 0)),
                    chunk_count=int(kb.get("chunk_count", 0)),
                    status=kb.get("status", "ready"),
                    created_at=stamp,
                    updated_at=_parse_dt(kb.get("updated_at")) or stamp,
                ))
                counts["knowledge_bases"] += 1
            for doc_id, doc in (raw.get("documents") or {}).items():
                if db.get(DocumentORM, doc_id):
                    continue
                chunk_rows = [
                    row
                    for row in sorted((raw.get("chunks") or {}).values(), key=lambda item: (item.get("document_id", ""), item.get("sequence", 0)))
                    if row.get("document_id") == doc_id
                ]
                if not chunk_rows:
                    continue
                canonical = doc.get("canonical_source_id", "") or stable_id("SRC", doc.get("source_name") or doc.get("title"), length=12)
                lineage = doc.get("source_lineage_root", "") or canonical
                created = _parse_dt(doc.get("created_at")) or default_stamp
                db.add(DocumentORM(
                    id=doc_id,
                    knowledge_base_id=doc.get("knowledge_base_id"),
                    title=doc.get("title", doc_id),
                    source_name=doc.get("source_name", doc.get("title", doc_id)),
                    source_type=doc.get("source_type", ""),
                    source_url=doc.get("source_url", ""),
                    canonical_source_id=canonical,
                    source_lineage_root=lineage,
                    content_hash=doc.get("content_hash") or sha256_text("\n".join(row.get("content", "") for row in chunk_rows)),
                    parse_status=doc.get("parse_status", "parsed"),
                    metadata_json=doc.get("metadata", {}),
                    created_at=created,
                ))
                counts["documents"] += 1
                for item in chunk_rows:
                    chunk_id = item.get("id") or item.get("chunk_id") or stable_id("CHUNK", doc_id, item.get("sequence"), item.get("content"), length=14)
                    if db.get(ChunkORM, chunk_id):
                        continue
                    db.add(ChunkORM(
                        id=chunk_id,
                        document_id=doc_id,
                        knowledge_base_id=doc.get("knowledge_base_id"),
                        content=item.get("content", ""),
                        sequence=int(item.get("sequence", 0)),
                        token_count=int(item.get("token_count", len(item.get("content", "")))),
                        embedding_ref=item.get("embedding_ref", f"tfidf:{chunk_id}"),
                        retrieval_score=item.get("retrieval_score"),
                        source_count=int(item.get("source_count", 1)),
                        similarity_features=item.get("similarity_features", {}),
                        runtime_features=item.get("runtime_features", {}),
                        risk_features=item.get("risk_features", {}),
                        status=item.get("status", "ACTIVE"),
                        source_name=item.get("source_name", doc.get("source_name", "")),
                        source_type=item.get("source_type", doc.get("source_type", "")),
                        canonical_source_id=item.get("canonical_source_id", canonical),
                        source_lineage_root=item.get("source_lineage_root", lineage),
                        content_hash=item.get("content_hash") or sha256_text(item.get("content", "")),
                        created_at=_parse_dt(item.get("created_at")) or created or default_stamp,
                    ))
                    counts["chunks"] += 1
            for session_id, session in (raw.get("sessions") or {}).items():
                if db.get(QuerySessionORM, session_id):
                    continue
                row = QuerySessionORM(
                    session_id=session_id,
                    knowledge_base_id=session.get("knowledge_base_id", ""),
                    question=session.get("question", ""),
                    top_k=int(session.get("top_k", 10)),
                    model_id=session.get("model_id", ""),
                    pipeline_version=session.get("pipeline_version", ""),
                    status=session.get("status", "completed"),
                    error_message=session.get("error_message", ""),
                    started_at=_parse_dt(session.get("started_at")) or default_stamp,
                    completed_at=_parse_dt(session.get("completed_at")),
                    artifacts=(raw.get("artifacts") or {}).get(session_id, {}),
                )
                db.add(row)
                counts["query_sessions"] += 1
                counts["artifacts"] += len(row.artifacts or {})
            for session_id, events in (raw.get("audit_logs") or {}).items():
                for event in events:
                    db.add(AuditLogORM(
                        event_id=event.get("event_id") or stable_id("AUDIT", session_id, event.get("stage"), event.get("created_at"), length=12),
                        session_id=session_id,
                        stage=event.get("stage", ""),
                        input_summary=event.get("input_summary", {}),
                        output_summary=event.get("output_summary", {}),
                        created_at=_parse_dt(event.get("created_at")) or default_stamp,
                    ))
                    counts["audit_logs"] += 1
        after_hash = self._file_hash(path)
        validation = self.validate_against_json(path)
        return {
            "status": "completed",
            "source_path": str(path),
            "source_hash_before": before_hash,
            "source_hash_after": after_hash,
            "source_hash_unchanged": before_hash == after_hash,
            "imported_counts": counts,
            "validation": validation,
        }

    def validate_against_json(self, source_path: str | Path | None = None) -> dict[str, Any]:
        path = Path(source_path) if source_path else get_rag_security_config().data_file
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        expected = {
            "knowledge_bases": len(raw.get("knowledge_bases") or {}),
            "documents": len(raw.get("documents") or {}),
            "chunks": len(raw.get("chunks") or {}),
        }
        with session_scope() as db:
            actual = {"knowledge_bases": 0, "documents": 0, "chunks": 0}
            actual["knowledge_bases"] = len(db.scalars(select(KnowledgeBaseORM.id)).all())
            actual["documents"] = len(db.scalars(select(DocumentORM.id)).all())
            actual["chunks"] = len(db.scalars(select(ChunkORM.id)).all())
        json_doc_hashes = sorted((row.get("content_hash") for row in (raw.get("documents") or {}).values() if row.get("content_hash")))
        with session_scope() as db:
            db_doc_hashes = sorted(db.scalars(select(DocumentORM.content_hash)).all())
        return {
            "expected_counts": expected,
            "actual_counts": actual,
            "count_match_or_superset": all(actual[key] >= expected[key] for key in expected),
            "document_hashes_preserved": all(item in db_doc_hashes for item in json_doc_hashes),
        }

    def export_json(self, output_path: str | Path) -> dict[str, Any]:
        path = Path(output_path)
        data = {
            "schema_version": 2,
            "knowledge_bases": {},
            "documents": {},
            "chunks": {},
            "sessions": {},
            "artifacts": {},
            "audit_logs": {},
            "isolated_chunk_ids": [],
        }
        with session_scope() as db:
            for row in db.scalars(select(KnowledgeBaseORM)).all():
                data["knowledge_bases"][row.id] = {
                    "id": row.id,
                    "name": row.name,
                    "description": row.description,
                    "embedding_model": row.embedding_model,
                    "chunk_strategy": row.chunk_strategy,
                    "chunk_size": row.chunk_size,
                    "chunk_overlap": row.chunk_overlap,
                    "document_count": row.document_count,
                    "chunk_count": row.chunk_count,
                    "status": row.status,
                    "created_at": str(row.created_at),
                    "updated_at": str(row.updated_at),
                }
            for row in db.scalars(select(DocumentORM)).all():
                data["documents"][row.id] = {
                    "id": row.id,
                    "knowledge_base_id": row.knowledge_base_id,
                    "title": row.title,
                    "source_name": row.source_name,
                    "source_type": row.source_type,
                    "source_url": row.source_url,
                    "canonical_source_id": row.canonical_source_id,
                    "source_lineage_root": row.source_lineage_root,
                    "content_hash": row.content_hash,
                    "parse_status": row.parse_status,
                    "metadata": row.metadata_json or {},
                    "created_at": str(row.created_at),
                }
            for row in db.scalars(select(ChunkORM)).all():
                data["chunks"][row.id] = {
                    "id": row.id,
                    "chunk_id": row.id,
                    "document_id": row.document_id,
                    "knowledge_base_id": row.knowledge_base_id,
                    "content": row.content,
                    "sequence": row.sequence,
                    "token_count": row.token_count,
                    "status": row.status,
                    "source_name": row.source_name,
                    "source_type": row.source_type,
                    "canonical_source_id": row.canonical_source_id,
                    "source_lineage_root": row.source_lineage_root,
                    "content_hash": row.content_hash,
                    "created_at": str(row.created_at),
                }
                if row.status == "QUARANTINED":
                    data["isolated_chunk_ids"].append(row.id)
            for row in db.scalars(select(QuerySessionORM)).all():
                data["sessions"][row.session_id] = {
                    "session_id": row.session_id,
                    "knowledge_base_id": row.knowledge_base_id,
                    "question": row.question,
                    "top_k": row.top_k,
                    "model_id": row.model_id,
                    "pipeline_version": row.pipeline_version,
                    "status": row.status,
                    "started_at": str(row.started_at),
                    "completed_at": str(row.completed_at) if row.completed_at else None,
                    "error_message": row.error_message,
                }
                data["artifacts"][row.session_id] = row.artifacts or {}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(_deepcopy(data), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
        return {"status": "completed", "output_path": str(path), "counts": {key: len(value) for key, value in data.items() if isinstance(value, dict)}}

    def _file_hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()


json_store_import_export_service = JsonStoreImportExportService()
