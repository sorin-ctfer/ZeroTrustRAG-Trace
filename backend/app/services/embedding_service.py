"""Embedding abstraction with TF-IDF fallback."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingService:
    def embed_texts(self, texts: list[str]) -> dict[str, Any]:
        if not texts:
            return {"mode": "empty", "vectors": []}
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        matrix = vectorizer.fit_transform(texts)
        return {
            "mode": "tfidf_fallback",
            "vectors": matrix,
            "vectorizer": vectorizer,
            "fallback_reason": "sentence-transformers not required for local demo",
        }


embedding_service = EmbeddingService()
