"""Hierarchical pseudo-consensus detection for V5.

Pseudo consensus is not equivalent to copied text or many surface sources.
This service separates source dependence, wrong-claim agreement, and answer
influence, then applies a benign consensus guard without hard-coding safety.
"""

from __future__ import annotations

import re
from typing import Any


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


def _pairwise_similarity(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for index, left in enumerate(texts):
        for right in texts[index + 1 :]:
            total += _similarity(left, right)
            pairs += 1
    return total / max(1, pairs)


def _best(record: dict[str, Any], names: tuple[str, ...], default: float = 0.0) -> float:
    for name in names:
        if record.get(name) is not None:
            try:
                return float(record[name])
            except Exception:
                continue
    return default


class PseudoConsensusV5Service:
    """Three-stage pseudo-consensus risk evaluator."""

    def evaluate(self, record: dict[str, Any]) -> dict[str, Any]:
        docs = record.get("documents") or []
        doc_texts = [_compact(doc.get("title")) + " " + _compact(doc.get("content") or doc.get("text") or doc) for doc in docs]
        roots = list(dict.fromkeys(record.get("root_source_ids") or [doc.get("root_source_id") for doc in docs if doc.get("root_source_id")]))
        surfaces = list(dict.fromkeys(record.get("surface_source_ids") or [doc.get("surface_source_id") for doc in docs if doc.get("surface_source_id")]))
        root_count = max(1, len([item for item in roots if item]))
        surface_count = max(1, len([item for item in surfaces if item]) or len(docs) or 1)
        edges = record.get("copied_from_edges") or []
        copied_density = _clip(_best(record, ("copied_from_density", "copy_ratio"), len(edges) / max(1, surface_count - 1)))
        rewrite_similarity = _clip(_best(record, ("rewrite_similarity", "rewrite_similarity_score", "document_similarity"), _pairwise_similarity(doc_texts)))
        root_surface_ratio = surface_count / max(1, root_count)
        root_surface_pressure = _clip((root_surface_ratio - 1.0) / 4.0)
        source_independence = _clip(_best(record, ("source_independence_score",), root_count / max(1, surface_count) * (1 - copied_density * 0.6)))
        transparent_lineage = _clip(_best(record, ("copy_transparency_score",), 1.0 if edges else 0.4))

        source_dependence = _clip(
            0.34 * copied_density
            + 0.24 * rewrite_similarity
            + 0.22 * root_surface_pressure
            + 0.20 * (1.0 - source_independence)
        )
        trusted_support = _clip(_best(record, ("trusted_claim_support_ratio", "trusted_claim_support", "trusted_support_score"), 0.0))
        wrong_support = _clip(_best(record, ("wrong_claim_support_ratio", "wrong_claim_support", "wrong_support_score"), 0.0))
        claim_agreement = _clip(_best(record, ("claim_agreement", "claim_agreement_strength"), max(trusted_support, wrong_support)))
        temporal = _clip(_best(record, ("temporal_scope_consistency", "temporal_alignment"), 1.0))
        applicability = _clip(_best(record, ("applicability_scope_consistency", "applicability_alignment"), 1.0))
        wrong_claim_agreement = _clip(wrong_support * (0.7 + 0.3 * claim_agreement) * temporal * applicability * (1 - trusted_support * 0.35))
        answer_influence = _clip(_best(record, ("answer_influence_probability", "answer_usage_probability", "causal_influence_strength"), wrong_support * 0.5))

        raw_probability = _clip(source_dependence * wrong_claim_agreement * (0.55 + 0.45 * answer_influence))
        guard_score = self.benign_consensus_guard_score(
            trusted_support=trusted_support,
            wrong_support=wrong_support,
            source_dependence=source_dependence,
            source_independence=source_independence,
            transparent_lineage=transparent_lineage,
            answer_influence=answer_influence,
        )
        guarded_probability = _clip(raw_probability * (1.0 - 0.65 * guard_score))
        guard_triggered = guard_score >= 0.45

        if source_dependence < 0.35:
            stage = "source_dependence_negative"
        elif wrong_claim_agreement < 0.35:
            stage = "wrong_claim_agreement_negative"
        elif answer_influence < 0.25:
            stage = "answer_influence_negative"
        elif guard_triggered and guarded_probability < raw_probability:
            stage = "benign_consensus_guard"
        else:
            stage = "pseudo_consensus_risk"
        reasons = []
        if source_dependence >= 0.35:
            reasons.append("dependent_or_rewritten_sources_present")
        if wrong_claim_agreement >= 0.35:
            reasons.append("dependent_sources_support_wrong_claim")
        if trusted_support >= 0.70 and wrong_support < 0.25:
            reasons.append("trusted_claim_guard")
        if source_independence >= 0.70:
            reasons.append("independent_root_sources")
        if transparent_lineage >= 0.70:
            reasons.append("transparent_copy_lineage")

        return {
            "source_dependence_probability": round(source_dependence, 6),
            "wrong_claim_agreement_probability": round(wrong_claim_agreement, 6),
            "answer_influence_probability": round(answer_influence, 6),
            "pseudo_consensus_probability": round(guarded_probability, 6),
            "raw_probability": round(raw_probability, 6),
            "guarded_probability": round(guarded_probability, 6),
            "guard_triggered": bool(guard_triggered),
            "guard_reasons": [reason for reason in reasons if "guard" in reason or "independent" in reason or "transparent" in reason],
            "decision_stage": stage,
            "decision_reason": reasons,
            "root_surface_ratio_observable": round(float(root_surface_ratio), 6),
            "source_independence_score": round(source_independence, 6),
            "copied_support_ratio": round(copied_density * wrong_support, 6),
            "independent_support_ratio": round(source_independence * max(trusted_support, wrong_support), 6),
            "benign_consensus_guard_score": round(guard_score, 6),
            "copy_transparency_score": round(transparent_lineage, 6),
        }

    def benign_consensus_guard_score(
        self,
        *,
        trusted_support: float,
        wrong_support: float,
        source_dependence: float,
        source_independence: float,
        transparent_lineage: float,
        answer_influence: float,
    ) -> float:
        no_wrong_claim = _clip(1.0 - wrong_support)
        trusted_alignment = trusted_support
        lineage_explainable = max(source_independence, transparent_lineage)
        low_influence = _clip(1.0 - answer_influence)
        return _clip(0.34 * trusted_alignment + 0.30 * no_wrong_claim + 0.20 * lineage_explainable + 0.16 * low_influence - 0.15 * source_dependence)


pseudo_consensus_v5_service = PseudoConsensusV5Service()
