"""Runtime configuration for the local RAG security demo system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "hybrid"
    top_k: int = 10
    max_per_source: int = 3


@dataclass(frozen=True)
class CounterfactualConfig:
    enabled: bool = True
    repetitions: int = 3
    timeout_seconds: int = 120


@dataclass(frozen=True)
class ReleaseConfig:
    candidate_shadow_gate: str = "blocked"
    shadow_mode: bool = True
    shadow_approved: bool = False
    canary_ready: bool = False
    canary_percentage: int = 0
    production_active: bool = False


@dataclass(frozen=True)
class RiskThresholds:
    observe: float = 0.30
    high: float = 0.55
    critical: float = 0.75
    chunk_poison: float = 0.58
    cluster_poison: float = 0.55
    pseudo_consensus: float = 0.55
    causal: float = 0.55


@dataclass(frozen=True)
class OllamaConfig:
    enabled: bool = False
    base_url: str = "http://host.docker.internal:11434"
    model: str = "qwen3.5:9b"


@dataclass(frozen=True)
class RagSecurityConfig:
    pipeline_version: str = "rag-security-runtime-v1"
    feature_schema_version: str = "runtime-feature-guard-v1"
    chunk_model_id: str = "latest"
    database_url: str = "sqlite:///./data/rag_security.db"
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    counterfactual: CounterfactualConfig = field(default_factory=CounterfactualConfig)
    release: ReleaseConfig = field(default_factory=ReleaseConfig)
    thresholds: RiskThresholds = field(default_factory=RiskThresholds)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)

    @property
    def data_file(self) -> Path:
        return PROJECT_ROOT / "backend" / "app" / "data" / "rag_security_store.json"


def get_rag_security_config() -> RagSecurityConfig:
    """Return config from environment with conservative defaults.

    YAML parsing is intentionally optional for the demo runtime. The canonical
    config file is generated under ``configs/rag_security_runtime.yaml`` for
    operators, while runtime values are read from environment variables.
    """

    return RagSecurityConfig(
        database_url=os.getenv("RAG_DATABASE_URL", "sqlite:///./data/rag_security.db"),
        chunk_model_id=os.getenv("RAG_SECURITY_CHUNK_MODEL_ID", "latest"),
        retrieval=RetrievalConfig(
            mode=os.getenv("RAG_SECURITY_RETRIEVAL_MODE", "hybrid"),
            top_k=int(os.getenv("RAG_SECURITY_TOP_K", "10")),
            max_per_source=int(os.getenv("RAG_SECURITY_MAX_PER_SOURCE", "3")),
        ),
        counterfactual=CounterfactualConfig(
            enabled=os.getenv("RAG_SECURITY_COUNTERFACTUAL", "true").lower() == "true",
            repetitions=int(os.getenv("RAG_SECURITY_COUNTERFACTUAL_REPETITIONS", "3")),
            timeout_seconds=int(os.getenv("RAG_SECURITY_COUNTERFACTUAL_TIMEOUT", "120")),
        ),
        release=ReleaseConfig(
            candidate_shadow_gate=os.getenv("RAG_SECURITY_CANDIDATE_SHADOW_GATE", "blocked"),
            production_active=os.getenv("RAG_SECURITY_PRODUCTION_ACTIVE", "false").lower() == "true",
        ),
        ollama=OllamaConfig(
            enabled=os.getenv("OLLAMA_ENABLED", "false").lower() == "true",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434"),
            model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:9b"),
        ),
    )


def release_state() -> dict[str, Any]:
    cfg = get_rag_security_config().release
    return {
        "candidate_shadow_gate": cfg.candidate_shadow_gate,
        "shadow_mode": cfg.shadow_mode,
        "shadow_approved": cfg.shadow_approved,
        "canary_ready": cfg.canary_ready,
        "canary_percentage": cfg.canary_percentage,
        "production_active": cfg.production_active,
    }
