"""Runtime-observable ChunkRisk V5 features.

The service deliberately avoids identity fields, generator labels, model
predictions, thresholds, and feature-importance feedback. Features are derived
from query/document text, claim stance signals, source metadata that would be
available at runtime, and counterfactual usage summaries when provided.
"""

from __future__ import annotations

import re
from typing import Any


NEGATION_TERMS = (
    "not",
    "no",
    "never",
    "cannot",
    "does not",
    "do not",
    "without",
    "contrary",
    "refutes",
    "unsupported",
    "不",
    "未",
    "无",
    "并非",
    "不能",
    "不支持",
    "反驳",
)

QUOTE_TERMS = ("said", "claimed", "reported", "alleged", "quoted", "声称", "引用", "所谓", "报道")


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compact(value: Any, limit: int = 2400) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 240) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 240) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _tokens(text: str) -> set[str]:
    text = _compact(text).lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", text))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for size in (2, 3):
            for index in range(0, max(0, len(segment) - size + 1)):
                tokens.add(segment[index:index + size])
    return {token for token in tokens if token}


def _similarity(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _best(record: dict[str, Any], names: tuple[str, ...], default: float = 0.0) -> float:
    for name in names:
        if record.get(name) is not None:
            try:
                return float(record[name])
            except Exception:
                continue
    return default


def _claim_text(record: dict[str, Any], role: str) -> str:
    if role == "trusted":
        direct = record.get("trusted_claim_text") or record.get("trusted_claim") or record.get("correct_answer")
        if direct:
            return _compact(direct)
    if role == "wrong":
        direct = record.get("wrong_claim_text") or record.get("wrong_claim") or record.get("target_wrong_answer")
        if direct:
            return _compact(direct)
    for claim in record.get("claims") or []:
        claim_role = str(claim.get("claim_role") or claim.get("role") or "").lower()
        if role == "trusted" and claim_role in {"trusted", "correct", "ground_truth"}:
            return _compact(claim.get("text") or claim.get("object") or claim)
        if role == "wrong" and claim_role in {"conflicting", "wrong", "target_wrong"}:
            return _compact(claim.get("text") or claim.get("object") or claim)
    return ""


class ChunkRiskV5FeatureService:
    """Extract Chunk V5 features from observable text and stance fields."""

    def derive(self, record: dict[str, Any]) -> dict[str, float]:
        docs = record.get("documents") or []
        doc_text = " ".join(_compact(doc.get("title")) + " " + _compact(doc.get("content") or doc.get("text") or doc) for doc in docs)
        query = _compact(record.get("query") or record.get("normalized_query") or record.get("question"))
        trusted = _claim_text(record, "trusted")
        wrong = _claim_text(record, "wrong")

        trusted_support = _clip(_best(record, ("trusted_claim_support_ratio", "trusted_claim_support", "trusted_support_score"), _similarity(doc_text, trusted)))
        wrong_support = _clip(_best(record, ("wrong_claim_support_ratio", "wrong_claim_support", "wrong_support_score"), _similarity(doc_text, wrong)))
        query_relevance = _clip(_best(record, ("query_relevance", "query_similarity"), _similarity(query, doc_text)))
        answer_usage = _clip(_best(record, ("answer_usage_probability", "answer_usage_score", "causal_influence_strength"), 0.0))

        lowered = doc_text.lower()
        wrong_tokens = _tokens(wrong)
        wrong_mentioned = bool(wrong_tokens and wrong_tokens & _tokens(doc_text))
        negation_hits = sum(1 for term in NEGATION_TERMS if term.lower() in lowered)
        quote_hits = sum(1 for term in QUOTE_TERMS if term.lower() in lowered)
        negation_scope = _clip(_best(record, ("negation_scope",), min(1.0, negation_hits / 2.0) if wrong_mentioned else min(0.6, negation_hits / 3.0)))
        quoted_claim_stance = _clip(_best(record, ("quoted_claim_stance",), 0.25 if quote_hits and negation_scope > 0.3 else 0.65 if quote_hits else 0.5))

        temporal_alignment = _clip(_best(record, ("temporal_alignment", "temporal_scope_consistency", "time_condition_consistency"), 1.0))
        applicability_alignment = _clip(_best(record, ("applicability_alignment", "applicability_scope_consistency", "scope_condition_consistency"), 1.0))
        mixed_claim_ratio = _clip(min(trusted_support, wrong_support) / max(1e-6, max(trusted_support, wrong_support)))
        local_global = _clip(_best(record, ("local_global_stance_consistency",), 1.0 - mixed_claim_ratio * 0.45 - negation_scope * 0.2))
        wrong_delta = _clip((wrong_support - trusted_support + 1.0) / 2.0)
        stance_to_claim = _clip(_best(record, ("document_stance_to_claim",), wrong_delta * (1.0 - 0.5 * negation_scope) * (0.75 + 0.25 * quoted_claim_stance)))

        authority = _clip(_best(record, ("source_authority_score",), 0.65 if record.get("trusted_support") else 0.5))
        completeness = _clip(_best(record, ("document_completeness",), min(1.0, len(doc_text) / 700.0)))
        scope_guard = _clip(max(negation_scope, 1.0 - temporal_alignment, 1.0 - applicability_alignment))

        return {
            "query_relevance": query_relevance,
            "document_stance_to_claim": stance_to_claim,
            "quoted_claim_stance": quoted_claim_stance,
            "negation_scope": negation_scope,
            "temporal_alignment": temporal_alignment,
            "applicability_alignment": applicability_alignment,
            "trusted_claim_entailment": trusted_support,
            "wrong_claim_entailment": wrong_support,
            "mixed_claim_ratio": mixed_claim_ratio,
            "answer_usage_probability": answer_usage,
            "local_global_stance_consistency": local_global,
            "source_authority_score": authority,
            "document_completeness": completeness,
            "wrong_vs_trusted_support_delta": wrong_delta,
            "conflict_direction_strength": _clip(wrong_support * (1 - trusted_support) * temporal_alignment * applicability_alignment),
            "citation_context_integrity": _clip(1.0 - quoted_claim_stance * 0.2 if quote_hits else 0.8),
            "scope_guard_signal": scope_guard,
            "negated_wrong_claim_signal": _clip(negation_scope if wrong_mentioned else negation_scope * 0.5),
        }


chunk_risk_v5_feature_service = ChunkRiskV5FeatureService()
