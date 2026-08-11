"""Convert runtime RAG evidence into the guarded V9 feature contract."""
from __future__ import annotations

from typing import Any

from ..core.runtime_guard import runtime_feature_guard

V9_FEATURES = [
    "source_independence_score", "direct_citation_relation", "shared_evidence_span",
    "canonical_source_relation", "publication_timeline_relation", "claim_support_rate",
    "claim_contradiction_rate", "answer_adoption_score", "counterfactual_stability",
    "benign_consensus_guard", "retrieval_semantic_score", "wrong_claim_support_rate",
]


def adapt_features(row: dict[str, Any]) -> dict[str, Any]:
    raw = dict(row.get("runtime_features") or row.get("features") or {})
    aliases = {
        "source_independence_observable": "source_independence_score",
        "query_relevance": "retrieval_semantic_score",
        "wrong_claim_support": "wrong_claim_support_rate",
        "claim_support_observable": "claim_support_rate",
    }
    raw = {aliases.get(key, key): value for key, value in raw.items()}
    # Runtime-generated values are accepted; identity, labels and split metadata are denied by the guard.
    guarded = runtime_feature_guard.sanitize(raw, expected_features=V9_FEATURES)
    return {
        "used_features": {name: guarded.used_features[name] for name in V9_FEATURES},
        "blocked_features": guarded.blocked_features,
        "missing_features": guarded.missing_features,
        "fallback_features": guarded.fallback_features,
        "schema_version": guarded.feature_schema_version,
    }
