"""Unified runtime schemas for the RAG security system."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RiskLevel = Literal["normal", "observe", "high", "critical"]
SourceDependenceLabel = Literal["dependent", "partially_dependent", "independent", "unknown"]
CausalLabel = Literal["strict", "weak", "negative", "uncertain"]


class KnowledgeBase(BaseModel):
    id: str
    name: str
    description: str = ""
    embedding_model: str = "tfidf"
    chunk_strategy: str = "paragraph_sentence"
    chunk_size: int = 500
    chunk_overlap: int = 80
    document_count: int = 0
    chunk_count: int = 0
    status: str = "ready"
    created_at: str = ""
    updated_at: str = ""


class DocumentRecord(BaseModel):
    id: str
    knowledge_base_id: str
    title: str
    source_name: str = ""
    source_type: str = "uploaded_document"
    source_url: str = ""
    canonical_source_id: str = ""
    source_lineage_root: str = ""
    published_at: str | None = None
    version: str = ""
    content_hash: str = ""
    parse_status: str = "parsed"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""


class ChunkRecord(BaseModel):
    id: str
    document_id: str
    knowledge_base_id: str
    content: str
    sequence: int
    token_count: int = 0
    embedding_ref: str = ""
    retrieval_score: float | None = None
    source_count: int = 1
    similarity_features: dict[str, Any] = Field(default_factory=dict)
    runtime_features: dict[str, Any] = Field(default_factory=dict)
    risk_features: dict[str, Any] = Field(default_factory=dict)
    status: str = "ACTIVE"
    source_name: str = ""
    source_type: str = "uploaded_document"
    canonical_source_id: str = ""
    source_lineage_root: str = ""
    content_hash: str = ""
    created_at: str = ""


class QuerySession(BaseModel):
    session_id: str
    knowledge_base_id: str
    question: str
    top_k: int = 10
    model_id: str | None = None
    pipeline_version: str = ""
    status: str = "created"
    started_at: str = ""
    completed_at: str | None = None
    error_message: str = ""


class ClaimRecord(BaseModel):
    claim_id: str
    session_id: str
    content: str
    claim_type: str = "answer"
    importance: float = 0.5
    answer_span: str = ""
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    contradicting_chunk_ids: list[str] = Field(default_factory=list)


class EvidenceClusterRecord(BaseModel):
    cluster_id: str
    session_id: str
    claim_id: str
    chunk_ids: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    canonical_source_ids: list[str] = Field(default_factory=list)
    cluster_similarity: float = 0.0
    source_independence_score: float = 0.0
    wrong_claim_agreement_score: float = 0.0
    answer_influence_score: float = 0.0
    benign_consensus_guard_score: float = 0.0
    pseudo_consensus_score: float = 0.0
    risk_level: RiskLevel = "normal"


class CounterfactualResultRecord(BaseModel):
    session_id: str
    claim_id: str = ""
    target_chunk_id: str = ""
    target_cluster_id: str = ""
    run_index: int = 0
    condition: Literal["orig", "remove", "only", "replace"]
    answer: str
    claim_status: str = "neutral"
    answer_similarity: float = 0.0
    claim_change_score: float = 0.0
    confidence_change: float = 0.0
    stability: float = 0.0
    causal_label: CausalLabel = "uncertain"


class DetectionResultRecord(BaseModel):
    session_id: str
    chunk_poison_score: float = 0.0
    cluster_poison_score: float = 0.0
    source_dependence_score: float = 0.0
    pseudo_consensus_score: float = 0.0
    causal_score: float = 0.0
    overall_risk_score: float = 0.0
    risk_level: RiskLevel = "normal"
    detected_attack_types: list[str] = Field(default_factory=list)
    recommended_action: str = "allow"
    explanations: list[str] = Field(default_factory=list)


class CorrectionResultRecord(BaseModel):
    session_id: str
    original_answer: str = ""
    corrected_answer: str = ""
    isolated_chunk_ids: list[str] = Field(default_factory=list)
    isolated_cluster_ids: list[str] = Field(default_factory=list)
    trusted_chunk_ids: list[str] = Field(default_factory=list)
    trust_scores: list[dict[str, Any]] = Field(default_factory=list)
    correction_status: str = "not_required"
    answer_comparison: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""
