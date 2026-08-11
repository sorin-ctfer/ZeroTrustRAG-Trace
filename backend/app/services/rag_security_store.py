"""Compatibility facade for RAG security persistence.

The runtime now persists to SQLAlchemy-backed SQLite/MySQL-compatible tables.
This module preserves the old public API used by services and tests while
delegating all writes to repositories.
"""

from __future__ import annotations

from ..repositories.rag_security_repositories import (
    RAGSecurityRepositoryFacade,
    now_iso,
    sha256_text,
    stable_id,
)


rag_security_store = RAGSecurityRepositoryFacade()
