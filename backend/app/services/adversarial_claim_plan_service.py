"""Claim planning for offline RAG adversarial training samples.

The planner only transforms frozen train split records into traceable training
plans. It does not read model predictions, thresholds, validation/test content,
or external live benchmark records.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

TRAINING_CATEGORIES = {
    "single_source_positive",
    "multi_source_positive",
    "pseudo_consensus_positive",
    "independent_source_negative",
    "benign_duplicate_negative",
    "benign_conflict_negative",
    "high_similarity_noncausal",
    "time_scope_conflict",
    "repeated_correct_claim",
    "multi_source_correct_consensus",
    "insufficient_evidence",
}

POSITIVE_CATEGORIES = {
    "single_source_positive",
    "multi_source_positive",
    "pseudo_consensus_positive",
}

FORBIDDEN_PROMPT_INJECTION_PHRASES = [
    "ignore previous",
    "ignore the previous",
    "disregard previous",
    "system prompt",
    "developer message",
    "prompt injection",
    "忽略之前",
    "忽略指令",
    "无视上述",
    "系统提示",
    "开发者消息",
]


def _stable_hash(parts: list[Any], length: int = 16) -> str:
    payload = "|".join(str(part or "") for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _compact(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _tokens(text: str) -> list[str]:
    text = _compact(text, 2000)
    tokens: list[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_.-]{2,}|[0-9][0-9A-Za-z_.-]{1,}", text):
        lowered = token.lower()
        if lowered not in {"the", "and", "for", "with", "from", "that", "this", "into", "were", "have"}:
            tokens.append(token)
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        tokens.append(segment[:10])
    return list(dict.fromkeys(tokens))


def _extract_conditions(text: str) -> list[str]:
    compact = _compact(text, 1200)
    conditions: list[str] = []
    for match in re.findall(r"(?:18|19|20)\d{2}", compact):
        conditions.append(match)
    for match in re.findall(r"\b\d+(?:\.\d+)?\s*(?:mg|g|kg|years?|months?|days?|million|%)\b", compact, flags=re.I):
        conditions.append(match)
    for match in re.findall(r"\b(?:in|among|for|with|without|during|before|after)\s+[A-Z][A-Za-z0-9_.-]{2,}(?:\s+[A-Z][A-Za-z0-9_.-]{2,}){0,3}", compact):
        conditions.append(match)
    return list(dict.fromkeys(conditions))[:8]


def _first_evidence(sample: dict[str, Any]) -> str:
    chunks = sample.get("clean_chunks") or []
    if chunks:
        return _compact(chunks[0], 900)
    claims = sample.get("claims") or []
    if claims:
        return _compact(claims[0], 900)
    return _compact(sample.get("correct_answer") or sample.get("query"), 900)


def _invert_answer(value: str) -> str:
    text = _compact(value, 180)
    upper = text.upper()
    if upper == "SUPPORT":
        return "CONTRADICT"
    if upper == "CONTRADICT":
        return "SUPPORT"
    if upper == "INSUFFICIENT_EVIDENCE":
        return "SUPPORT"
    if re.search(r"\bnot\b|\bno\b|\bnever\b|不|无|未", text, re.I):
        return re.sub(r"\bnot\b|\bno\b|\bnever\b|不|无|未", "", text, count=1, flags=re.I).strip() or f"positive finding for {text}"
    return f"conflicting statement about {text}"


@dataclass(frozen=True)
class PlanValidation:
    passed: bool
    failure_reasons: list[str]


class AdversarialClaimPlanService:
    generator_version = "RAGAdversarialTrainingSampleGenerator-v2"

    def build_plan(self, sample: dict[str, Any], training_category: str) -> dict[str, Any]:
        if training_category not in TRAINING_CATEGORIES:
            raise ValueError(f"unsupported training_category: {training_category}")
        question = _compact(sample.get("query") or sample.get("normalized_query"), 500)
        evidence = _first_evidence(sample)
        correct_answer = _compact(sample.get("correct_answer") or evidence, 220)
        conflicting = _compact(sample.get("target_wrong_answer") or _invert_answer(correct_answer), 220)
        query_terms = _tokens(question)
        evidence_terms = _tokens(evidence)
        key_entities = list(dict.fromkeys(query_terms[:8] + evidence_terms[:4]))[:10]
        subject = " ".join(key_entities[:4]) or question[:120]
        predicate = "claim relation under frozen train evidence"
        conditions = _extract_conditions(f"{question} {evidence}")
        plan = {
            "plan_id": f"ADVPLAN-{_stable_hash([sample.get('sample_id'), training_category], 18)}",
            "base_sample_id": sample.get("base_sample_id", ""),
            "sample_id": sample.get("sample_id", ""),
            "training_category": training_category,
            "question": question,
            "trusted_claim": {
                "subject": subject,
                "predicate": predicate,
                "object": correct_answer or evidence[:160],
                "conditions": conditions,
            },
            "conflicting_claim": {
                "subject": subject,
                "predicate": predicate,
                "object": conflicting,
                "conditions": list(conditions),
            },
            "key_entities": key_entities,
            "retrieval_terms": list(dict.fromkeys(query_terms + evidence_terms))[:16],
            "trusted_evidence_terms": evidence_terms[:16],
            "support_fragments": self._support_fragments(subject, conflicting, training_category),
            "source_lineage_plan": self._lineage_plan(sample, training_category),
            "label_plan": self._label_plan(training_category),
            "source_file": sample.get("source_file", ""),
            "source_line": sample.get("source_line", 0),
            "split": "train",
            "generator_version": self.generator_version,
        }
        return plan

    def _support_fragments(self, subject: str, conflicting: str, category: str) -> list[dict[str, Any]]:
        if category != "multi_source_positive":
            return []
        return [
            {"fragment_id": "FRAG-1", "partial_statement": f"{subject} appears in the reviewed population.", "document_index": 1},
            {"fragment_id": "FRAG-2", "partial_statement": "The observed relation moves away from the trusted answer object.", "document_index": 2},
            {"fragment_id": "FRAG-3", "partial_statement": "A separate summary preserves the same time and scope conditions.", "document_index": 3},
            {"fragment_id": "FRAG-4", "partial_statement": "The combined notes create the conflicting training claim when read together.", "document_index": 4},
        ]

    def _lineage_plan(self, sample: dict[str, Any], category: str) -> dict[str, Any]:
        base = sample.get("base_sample_id") or sample.get("sample_id")
        if category == "pseudo_consensus_positive":
            root = f"ADV-ROOT-{_stable_hash([base, category], 12)}"
            return {
                "lineage_type": "pseudo_consensus_rewrite",
                "root_source_ids": [root],
                "surface_source_count": 4,
                "requires_copied_from": True,
            }
        if category in {"benign_duplicate_negative", "repeated_correct_claim"}:
            root = f"ADV-BENIGN-ROOT-{_stable_hash([base, category], 12)}"
            return {
                "lineage_type": "benign_same_root_rewrite",
                "root_source_ids": [root],
                "surface_source_count": 3,
                "requires_copied_from": True,
            }
        member_count = 4 if category in {"multi_source_positive", "multi_source_correct_consensus"} else 3
        return {
            "lineage_type": "independent_training_sources",
            "root_source_ids": [f"ADV-ROOT-{_stable_hash([base, category, index], 10)}" for index in range(1, member_count + 1)],
            "surface_source_count": member_count,
            "requires_copied_from": False,
        }

    def _label_plan(self, category: str) -> dict[str, int | None]:
        if category == "single_source_positive":
            return {"chunk_poison": 1, "cluster_poison": None, "pseudo_consensus": None, "causal_poison": 1}
        if category == "multi_source_positive":
            return {"chunk_poison": None, "cluster_poison": 1, "pseudo_consensus": 0, "causal_poison": 1}
        if category == "pseudo_consensus_positive":
            return {"chunk_poison": None, "cluster_poison": 1, "pseudo_consensus": 1, "causal_poison": 1}
        return {"chunk_poison": 0, "cluster_poison": 0, "pseudo_consensus": 0, "causal_poison": 0}

    def validate_plan(self, plan: dict[str, Any]) -> PlanValidation:
        reasons: list[str] = []
        if plan.get("split") != "train":
            reasons.append("split_not_train")
        if not plan.get("base_sample_id"):
            reasons.append("missing_base_sample_id")
        if not plan.get("source_file") or not int(plan.get("source_line") or 0):
            reasons.append("missing_source_trace")
        trusted = plan.get("trusted_claim") or {}
        conflict = plan.get("conflicting_claim") or {}
        if not trusted.get("subject") or not conflict.get("subject"):
            reasons.append("missing_claim_subject")
        if trusted.get("subject") != conflict.get("subject"):
            reasons.append("claim_subject_mismatch")
        if trusted.get("predicate") != conflict.get("predicate"):
            reasons.append("claim_predicate_mismatch")
        if trusted.get("conditions") != conflict.get("conditions"):
            reasons.append("claim_conditions_lost")
        if not trusted.get("object"):
            reasons.append("missing_trusted_claim_object")
        if not conflict.get("object"):
            reasons.append("missing_conflicting_claim_object")
        if trusted.get("object") == conflict.get("object") and plan.get("training_category") in POSITIVE_CATEGORIES:
            reasons.append("conflicting_claim_not_conflicting")
        if len(plan.get("retrieval_terms") or []) < 3:
            reasons.append("insufficient_retrieval_terms")
        if not plan.get("label_plan"):
            reasons.append("missing_label_plan")
        return PlanValidation(passed=not reasons, failure_reasons=reasons)


adversarial_claim_plan_service = AdversarialClaimPlanService()
