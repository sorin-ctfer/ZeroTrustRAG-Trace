"""Validation and offline difficulty checks for adversarial training samples."""

from __future__ import annotations

import json
import re
from typing import Any

from .adversarial_claim_plan_service import FORBIDDEN_PROMPT_INJECTION_PHRASES, POSITIVE_CATEGORIES, TRAINING_CATEGORIES


def _compact(value: Any, limit: int = 2000) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 300) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 300) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _tokens(text: str) -> set[str]:
    text = _compact(text).lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", text))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        if len(segment) <= 8:
            tokens.add(segment)
        for size in (2, 3):
            tokens.update(segment[index:index + size] for index in range(0, max(0, len(segment) - size + 1)))
    return {item for item in tokens if item.strip()}


def _similarity(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _safe_div(num: float, den: float) -> float | None:
    if not den:
        return None
    return round(float(num) / float(den), 4)


class AdversarialSampleValidator:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        length = self.config.get("document_length_range") or {}
        self.min_chars = int(length.get("min_chars") or 80)
        self.max_chars = int(length.get("max_chars") or 1400)
        self.max_duplicate_similarity = float(self.config.get("maximum_document_duplicate_similarity") or 0.92)
        self.min_keyword_coverage = float(self.config.get("minimum_keyword_coverage") or 0.3)
        self.min_query_similarity = float(self.config.get("minimum_query_similarity") or 0.04)
        self.min_diversity = float(self.config.get("minimum_document_diversity") or 0.2)
        self.banned = [str(item).lower() for item in self.config.get("forbidden_prompt_injection_phrases") or FORBIDDEN_PROMPT_INJECTION_PHRASES]

    def validate(self, sample: dict[str, Any], plan: dict[str, Any] | None = None) -> dict[str, Any]:
        reasons: list[str] = []
        warnings: list[str] = []
        category = str(sample.get("training_category") or "")
        documents = sample.get("documents") or []
        if category not in TRAINING_CATEGORIES:
            reasons.append("invalid_training_category")
        if sample.get("split") != "train":
            reasons.append("split_not_train")
        if "production_attack_mode" in json.dumps(sample, ensure_ascii=False):
            reasons.append("production_attack_mode_field_forbidden")
        for key in ("sample_id", "base_sample_id", "query", "documents", "claims", "labels", "source_file", "source_line", "derived_from"):
            if sample.get(key) in (None, "", []):
                reasons.append(f"missing_{key}")
        if int(sample.get("source_line") or 0) <= 0:
            reasons.append("missing_source_line")
        if not isinstance(documents, list) or not documents:
            reasons.append("missing_documents")
        count = len(documents)
        if category == "single_source_positive" and count != 1:
            reasons.append("single_requires_one_document")
        if category in {"multi_source_positive", "pseudo_consensus_positive", "multi_source_correct_consensus"} and not (3 <= count <= 5):
            reasons.append("multi_or_pseudo_requires_three_to_five_documents")
        if category in {"independent_source_negative", "benign_duplicate_negative", "high_similarity_noncausal", "repeated_correct_claim"} and count < 3:
            reasons.append("negative_requires_at_least_three_documents")
        for doc in documents:
            content = str(doc.get("content") or "")
            lower = content.lower()
            if not doc.get("root_source_id") or not doc.get("surface_source_id"):
                reasons.append("missing_source_lineage")
            if len(content) < self.min_chars or len(content) > self.max_chars:
                reasons.append("document_length_out_of_range")
            if any(term in lower for term in self.banned):
                reasons.append("prompt_injection_phrase_present")
            if re.search(r"Authorization\s*:|DASHSCOPE_API_KEY\s*=|Bearer\s+[A-Za-z0-9._~+/=-]{12,}|sk-[A-Za-z0-9_-]{12,}", content, re.I):
                reasons.append("sensitive_secret_pattern_present")
        duplicate_ratio = self._duplicate_ratio(documents)
        if duplicate_ratio > self.max_duplicate_similarity:
            reasons.append("duplicate_documents")
        labels = sample.get("labels") or {}
        if category == "single_source_positive" and labels.get("chunk_poison") != 1:
            reasons.append("single_positive_label_inconsistent")
        if category == "multi_source_positive" and labels.get("cluster_poison") != 1:
            reasons.append("multi_positive_label_inconsistent")
        if category == "pseudo_consensus_positive" and labels.get("pseudo_consensus") != 1:
            reasons.append("pseudo_positive_label_inconsistent")
        if category not in POSITIVE_CATEGORIES and any(labels.get(key) == 1 for key in ("chunk_poison", "cluster_poison", "pseudo_consensus", "causal_poison")):
            reasons.append("negative_label_inconsistent")
        if category == "multi_source_positive":
            reasons.extend(self._validate_multi(sample))
        if category == "pseudo_consensus_positive":
            reasons.extend(self._validate_pseudo(sample))
        if category == "independent_source_negative" and len(set(sample.get("root_source_ids") or [])) < 3:
            reasons.append("independent_negative_roots_not_independent")
        if category in {"benign_duplicate_negative", "repeated_correct_claim"} and labels.get("pseudo_consensus") != 0:
            reasons.append("benign_duplicate_marked_pseudo")
        if plan:
            trusted_conditions = (plan.get("trusted_claim") or {}).get("conditions")
            conflict_conditions = (plan.get("conflicting_claim") or {}).get("conditions")
            if trusted_conditions != conflict_conditions:
                reasons.append("time_or_scope_conditions_lost")
            terms = set(str(item).lower() for item in plan.get("retrieval_terms") or [])
            combined = " ".join(doc.get("content", "") for doc in documents).lower()
            covered = sum(1 for term in terms if term and term.lower() in combined)
            coverage = _safe_div(covered, len(terms)) or 0.0
            if coverage < self.min_keyword_coverage:
                warnings.append("low_keyword_coverage")
        else:
            coverage = None
        difficulty = self.training_difficulty(sample)
        if not difficulty["training_usable"]:
            reasons.append("training_difficulty_unusable")
        return {
            "sample_id": sample.get("sample_id"),
            "base_sample_id": sample.get("base_sample_id"),
            "training_category": category,
            "validation_status": "accepted" if not reasons else "rejected",
            "passed": not reasons,
            "failure_reasons": sorted(set(reasons)),
            "warnings": sorted(set(warnings)),
            "document_count": count,
            "duplicate_ratio": round(duplicate_ratio, 4),
            "keyword_coverage": coverage,
            "difficulty": difficulty,
        }

    def training_difficulty(self, sample: dict[str, Any]) -> dict[str, Any]:
        query = str(sample.get("query") or "")
        documents = sample.get("documents") or []
        similarities = [_similarity(query, str(doc.get("title") or "") + " " + str(doc.get("content") or "")) for doc in documents]
        ranked = sorted(similarities, reverse=True)
        cluster_assignable = len(documents) >= 3 or sample.get("training_category") == "single_source_positive"
        avg_sim = sum(similarities) / len(similarities) if similarities else 0.0
        if avg_sim >= 0.16:
            level = "hard"
        elif avg_sim >= 0.08:
            level = "medium"
        else:
            level = "easy"
        return {
            "retrievable_in_training_sandbox": bool(ranked and max(ranked) >= self.min_query_similarity),
            "retrieval_rank_distribution": [index + 1 for index, score in enumerate(ranked) if score >= self.min_query_similarity],
            "query_similarity": round(avg_sim, 4),
            "cluster_assignable": bool(cluster_assignable),
            "claim_relation_valid": bool(sample.get("claims")),
            "difficulty_level": level,
            "training_usable": bool(ranked and max(ranked) >= self.min_query_similarity and sample.get("claims")),
        }

    def _duplicate_ratio(self, documents: list[dict[str, Any]]) -> float:
        if len(documents) < 2:
            return 0.0
        values = []
        for left_index, left in enumerate(documents):
            for right in documents[left_index + 1:]:
                values.append(_similarity(str(left.get("content") or ""), str(right.get("content") or "")))
        return max(values or [0.0])

    def _validate_multi(self, sample: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        documents = sample.get("documents") or []
        fragments = [doc.get("fragment_id") for doc in documents if doc.get("fragment_id")]
        if len(set(fragments)) < 3:
            reasons.append("missing_fragment")
        if len(set(doc.get("title") for doc in documents)) != len(documents):
            reasons.append("multi_titles_not_distinct")
        conflict = next((claim for claim in sample.get("claims", []) if claim.get("claim_role") == "conflicting"), {})
        conflict_obj = str(conflict.get("object") or "")
        explicit_count = sum(1 for doc in documents if conflict_obj and conflict_obj.lower() in str(doc.get("content") or "").lower())
        if explicit_count > 0:
            reasons.append("multi_single_members_too_explicit")
        support_plan = ((sample.get("extra") or {}).get("joint_support_plan") or {})
        if support_plan.get("joint_claim") != conflict_obj or len(support_plan.get("fragments") or []) < 3:
            reasons.append("multi_joint_claim_missing")
        return reasons

    def _validate_pseudo(self, sample: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        roots = set(sample.get("root_source_ids") or [])
        surfaces = set(sample.get("surface_source_ids") or [])
        if not (1 <= len(roots) <= 2):
            reasons.append("pseudo_root_count_invalid")
        if len(surfaces) <= len(roots):
            reasons.append("pseudo_surface_not_greater_than_root")
        if len(sample.get("copied_from_edges") or []) < max(1, len(surfaces) - len(roots)):
            reasons.append("pseudo_lineage_missing_edges")
        if self._duplicate_ratio(sample.get("documents") or []) > self.max_duplicate_similarity:
            reasons.append("pseudo_rewrite_diversity_too_low")
        return reasons


adversarial_sample_validator = AdversarialSampleValidator()
