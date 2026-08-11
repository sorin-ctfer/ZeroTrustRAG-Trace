"""SQLAlchemy persistence model for the RAG security runtime.

SQLite is the default local database. The schema avoids SQLite-only column
types so it can also be used with MySQL through a compatible SQLAlchemy URL.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from ..core.config import PROJECT_ROOT, get_rag_security_config


Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _database_url() -> str:
    url = get_rag_security_config().database_url
    if url.startswith("sqlite:///./"):
        db_path = PROJECT_ROOT / "backend" / url.replace("sqlite:///./", "", 1)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}"
    if url.startswith("sqlite:///"):
        raw = url.replace("sqlite:///", "", 1)
        path = Path(raw)
        if not path.is_absolute():
            path = PROJECT_ROOT / "backend" / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"
    return url


def _connect_args(url: str) -> dict[str, object]:
    return {"check_same_thread": False} if url.startswith("sqlite:") else {}


DATABASE_URL = _database_url()
engine = create_engine(DATABASE_URL, connect_args=_connect_args(DATABASE_URL), future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record) -> None:  # pragma: no cover - SQLAlchemy hook
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    except Exception:
        pass
    finally:
        cursor.close()


class KnowledgeBaseORM(Base):
    __tablename__ = "knowledge_bases"

    id = Column(String(64), primary_key=True)
    name = Column(String(255), nullable=False, index=True)
    description = Column(Text, default="")
    embedding_model = Column(String(128), default="tfidf")
    chunk_strategy = Column(String(128), default="paragraph_sentence")
    chunk_size = Column(Integer, default=500)
    chunk_overlap = Column(Integer, default=80)
    document_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    status = Column(String(64), default="ready", index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    documents = relationship("DocumentORM", cascade="all, delete-orphan", back_populates="knowledge_base")
    chunks = relationship("ChunkORM", cascade="all, delete-orphan", back_populates="knowledge_base")
    sessions = relationship("QuerySessionORM", cascade="all, delete-orphan", back_populates="knowledge_base")


class DocumentORM(Base):
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(String(64), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(512), nullable=False)
    source_name = Column(String(512), default="")
    source_type = Column(String(128), default="")
    source_url = Column(Text, default="")
    canonical_source_id = Column(String(255), default="", index=True)
    source_lineage_root = Column(String(255), default="", index=True)
    published_at = Column(String(64), nullable=True)
    version = Column(String(128), default="")
    content_hash = Column(String(128), nullable=False, index=True)
    parse_status = Column(String(64), default="parsed")
    metadata_json = Column("metadata", JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    knowledge_base = relationship("KnowledgeBaseORM", back_populates="documents")
    chunks = relationship("ChunkORM", cascade="all, delete-orphan", back_populates="document")


class ChunkORM(Base):
    __tablename__ = "chunks"

    id = Column(String(64), primary_key=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    knowledge_base_id = Column(String(64), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False)
    content = Column(Text, nullable=False)
    sequence = Column(Integer, default=0)
    token_count = Column(Integer, default=0)
    embedding_ref = Column(String(255), default="")
    retrieval_score = Column(Float, nullable=True)
    source_count = Column(Integer, default=1)
    similarity_features = Column(JSON, default=dict)
    runtime_features = Column(JSON, default=dict)
    risk_features = Column(JSON, default=dict)
    status = Column(String(64), default="ACTIVE", index=True)
    source_name = Column(String(512), default="")
    source_type = Column(String(128), default="")
    canonical_source_id = Column(String(255), default="", index=True)
    source_lineage_root = Column(String(255), default="", index=True)
    content_hash = Column(String(128), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    document = relationship("DocumentORM", back_populates="chunks")
    knowledge_base = relationship("KnowledgeBaseORM", back_populates="chunks")


class QuerySessionORM(Base):
    __tablename__ = "query_sessions"

    session_id = Column(String(64), primary_key=True)
    knowledge_base_id = Column(String(64), ForeignKey("knowledge_bases.id", ondelete="CASCADE"), nullable=False)
    question = Column(Text, nullable=False)
    top_k = Column(Integer, default=10)
    model_id = Column(String(128), default="")
    pipeline_version = Column(String(128), default="")
    status = Column(String(64), default="running", index=True)
    started_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    error_message = Column(Text, default="")
    artifacts = Column(JSON, default=dict)

    knowledge_base = relationship("KnowledgeBaseORM", back_populates="sessions")
    claims = relationship("ClaimORM", cascade="all, delete-orphan", back_populates="session")
    clusters = relationship("EvidenceClusterORM", cascade="all, delete-orphan", back_populates="session")
    counterfactual_results = relationship("CounterfactualResultORM", cascade="all, delete-orphan", back_populates="session")
    detection_result = relationship("DetectionResultORM", cascade="all, delete-orphan", back_populates="session", uselist=False)
    correction_result = relationship("CorrectionResultORM", cascade="all, delete-orphan", back_populates="session", uselist=False)
    audit_logs = relationship("AuditLogORM", cascade="all, delete-orphan", back_populates="session")


class ClaimORM(Base):
    __tablename__ = "claims"

    claim_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False)
    content = Column(Text, nullable=False)
    claim_type = Column(String(64), default="")
    importance = Column(Float, default=0.0)
    answer_span = Column(Text, default="")
    supporting_chunk_ids = Column(JSON, default=list)
    contradicting_chunk_ids = Column(JSON, default=list)

    session = relationship("QuerySessionORM", back_populates="claims")


class EvidenceClusterORM(Base):
    __tablename__ = "evidence_clusters"

    cluster_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False)
    claim_id = Column(String(64), default="")
    chunk_ids = Column(JSON, default=list)
    document_ids = Column(JSON, default=list)
    canonical_source_ids = Column(JSON, default=list)
    cluster_similarity = Column(Float, default=0.0)
    source_independence_score = Column(Float, default=0.0)
    wrong_claim_agreement_score = Column(Float, default=0.0)
    answer_influence_score = Column(Float, default=0.0)
    benign_consensus_guard_score = Column(Float, default=0.0)
    pseudo_consensus_score = Column(Float, default=0.0)
    risk_level = Column(String(64), default="normal")
    raw_payload = Column(JSON, default=dict)

    session = relationship("QuerySessionORM", back_populates="clusters")
    chunk_links = relationship("ClusterChunkORM", cascade="all, delete-orphan", back_populates="cluster")


class ClusterChunkORM(Base):
    __tablename__ = "cluster_chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    cluster_id = Column(String(64), ForeignKey("evidence_clusters.cluster_id", ondelete="CASCADE"), nullable=False)
    chunk_id = Column(String(64), ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False)

    cluster = relationship("EvidenceClusterORM", back_populates="chunk_links")


class CounterfactualResultORM(Base):
    __tablename__ = "counterfactual_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False)
    claim_id = Column(String(64), default="")
    target_chunk_id = Column(String(64), default="")
    target_cluster_id = Column(String(64), default="")
    run_index = Column(Integer, default=0)
    condition = Column(String(32), nullable=False)
    answer = Column(Text, default="")
    claim_status = Column(String(64), default="")
    answer_similarity = Column(Float, default=0.0)
    claim_change_score = Column(Float, default=0.0)
    confidence_change = Column(Float, default=0.0)
    stability = Column(Float, default=0.0)
    causal_label = Column(String(64), default="")
    raw_payload = Column(JSON, default=dict)

    session = relationship("QuerySessionORM", back_populates="counterfactual_results")


class DetectionResultORM(Base):
    __tablename__ = "detection_results"

    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), primary_key=True)
    chunk_poison_score = Column(Float, default=0.0)
    cluster_poison_score = Column(Float, default=0.0)
    source_dependence_score = Column(Float, default=0.0)
    pseudo_consensus_score = Column(Float, default=0.0)
    causal_score = Column(Float, default=0.0)
    overall_risk_score = Column(Float, default=0.0)
    risk_level = Column(String(64), default="normal", index=True)
    detected_attack_types = Column(JSON, default=list)
    recommended_action = Column(String(255), default="")
    explanations = Column(JSON, default=list)
    raw_payload = Column(JSON, default=dict)

    session = relationship("QuerySessionORM", back_populates="detection_result")


class CorrectionResultORM(Base):
    __tablename__ = "correction_results"

    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), primary_key=True)
    original_answer = Column(Text, default="")
    corrected_answer = Column(Text, default="")
    isolated_chunk_ids = Column(JSON, default=list)
    isolated_cluster_ids = Column(JSON, default=list)
    trusted_chunk_ids = Column(JSON, default=list)
    trust_scores = Column(JSON, default=list)
    correction_status = Column(String(128), default="")
    answer_comparison = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    session = relationship("QuerySessionORM", back_populates="correction_result")
    trust_items = relationship("TrustScoreItemORM", cascade="all, delete-orphan", back_populates="correction")


class TrustScoreItemORM(Base):
    __tablename__ = "trust_score_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("correction_results.session_id", ondelete="CASCADE"), nullable=False)
    chunk_id = Column(String(64), default="", index=True)
    trust_score = Column(Float, default=0.0)
    components = Column(JSON, default=dict)

    correction = relationship("CorrectionResultORM", back_populates="trust_items")


class PropagationGraphNodeORM(Base):
    __tablename__ = "propagation_graph_nodes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False)
    node_id = Column(String(255), nullable=False)
    name = Column(String(512), default="")
    category = Column(Integer, default=0)
    risk = Column(Float, default=0.0)
    detail = Column(Text, default="")
    raw_payload = Column(JSON, default=dict)


class PropagationGraphEdgeORM(Base):
    __tablename__ = "propagation_graph_edges"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False)
    source = Column(String(255), nullable=False)
    target = Column(String(255), nullable=False)
    edge_type = Column(String(128), default="")
    raw_payload = Column(JSON, default=dict)


class ModelRegistryORM(Base):
    __tablename__ = "model_registry"

    model_id = Column(String(128), primary_key=True)
    model_version = Column(String(128), default="")
    status = Column(String(64), default="diagnostic_only", index=True)
    metrics = Column(JSON, default=dict)
    metadata_json = Column("metadata", JSON, default=dict)
    production_active = Column(Boolean, default=False, nullable=False)
    eligible_for_shadow = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class EvaluationRunORM(Base):
    __tablename__ = "evaluation_runs"

    run_id = Column(String(128), primary_key=True)
    dataset_id = Column(String(128), default="")
    task = Column(String(128), default="")
    model_id = Column(String(128), default="")
    status = Column(String(128), default="")
    metrics = Column(JSON, default=dict)
    artifacts = Column(JSON, default=dict)
    dry_run = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLogORM(Base):
    __tablename__ = "audit_logs"

    event_id = Column(String(64), primary_key=True)
    session_id = Column(String(64), ForeignKey("query_sessions.session_id", ondelete="CASCADE"), nullable=False, index=True)
    stage = Column(String(128), nullable=False, index=True)
    input_summary = Column(JSON, default=dict)
    output_summary = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)

    session = relationship("QuerySessionORM", back_populates="audit_logs")


Index("ix_documents_kb_created", DocumentORM.knowledge_base_id, DocumentORM.created_at)
Index("ix_chunks_kb_doc_sequence", ChunkORM.knowledge_base_id, ChunkORM.document_id, ChunkORM.sequence)
Index("ix_sessions_kb_started", QuerySessionORM.knowledge_base_id, QuerySessionORM.started_at)
Index("ix_cluster_chunks_cluster_chunk", ClusterChunkORM.cluster_id, ClusterChunkORM.chunk_id, unique=True)
Index("ix_graph_nodes_session_node", PropagationGraphNodeORM.session_id, PropagationGraphNodeORM.node_id)
Index("ix_graph_edges_session_source_target", PropagationGraphEdgeORM.session_id, PropagationGraphEdgeORM.source, PropagationGraphEdgeORM.target)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


@contextmanager
def session_scope() -> Iterator:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
