"""Rule-based claim normalization for persistent RAG evidence clusters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

NORMALIZER_VERSION = "claim-normalizer-v1"

_PUNCT_RE = re.compile(r"[，。！？；：、,.!?;:\[\]【】（）()\"'`]+")
_SPACE_RE = re.compile(r"\s+")
_NEGATIVE_TERMS = (
    "不需要",
    "无需",
    "不必",
    "不得",
    "不能",
    "未",
    "没有",
    "no",
    "not",
    "false",
    "negative",
    "incorrect",
)
_POSITIVE_TERMS = (
    "需要",
    "必须",
    "应当",
    "可以",
    "是",
    "yes",
    "true",
    "correct",
)
_ALIASES = {
    "无需": "不需要",
    "不必": "不需要",
    "主管批准": "主管审批",
    "审批记录": "审批工单",
    "co location": "same location",
    "co-location": "same location",
    "same neighborhood": "same location",
    "located in the same neighborhood": "same location",
    "yes": "affirmative",
    "true": "affirmative",
    "no": "negative",
    "false": "negative",
}
_TIME_RE = re.compile(
    r"(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{0,2}\s*日?|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{4}\s*年|"
    r"\b\d{4}\b)"
)


@dataclass(frozen=True)
class NormalizedClaim:
    claim_text: str
    normalized_claim: str
    subject: str
    predicate: str
    object: str
    entity: str
    attribute: str
    value: str
    polarity: str
    time_condition: str | None
    scope_condition: str | None


def _compact(text: str) -> str:
    value = text.strip().lower()
    value = value.replace("？", "?")
    for source, target in _ALIASES.items():
        value = value.replace(source, target)
    value = _PUNCT_RE.sub(" ", value)
    value = _SPACE_RE.sub(" ", value).strip()
    return value


def _query_scope(query: str) -> str:
    value = _compact(query)
    value = re.sub(r"\b(is|are|does|do|did|was|were|what|which|who|when|where|how)\b", " ", value)
    value = re.sub(r"(是否|吗|什么|哪个|何时|哪里|为什么|如何)", " ", value)
    value = _SPACE_RE.sub(" ", value).strip()
    return value[:160]


def _polarity(text: str) -> str:
    normalized = _compact(text)
    if any(term in normalized for term in _NEGATIVE_TERMS):
        return "negative"
    if any(term in normalized for term in _POSITIVE_TERMS):
        return "positive"
    return "unknown"


def _time_condition(text: str) -> str | None:
    hits = [re.sub(r"\s+", "", item) for item in _TIME_RE.findall(text or "")]
    return "|".join(dict.fromkeys(hits)) if hits else None


def _value(text: str) -> str:
    normalized = _compact(text)
    if normalized in {"affirmative", "negative"}:
        return normalized
    if "不需要" in normalized or "negative" in normalized:
        return "negative"
    if "需要" in normalized or "必须" in normalized or "affirmative" in normalized:
        return "affirmative"
    return normalized[:120]


class ClaimNormalizationService:
    version = NORMALIZER_VERSION

    def normalize(self, claim_text: str, *, query: str = "", metadata: dict[str, Any] | None = None) -> NormalizedClaim:
        metadata = metadata or {}
        raw = str(claim_text or "").strip()
        compact_claim = _compact(raw)
        scope = str(metadata.get("scope_condition") or _query_scope(query) or "").strip() or None
        entity = str(metadata.get("entity") or scope or compact_claim[:80]).strip()
        attribute = str(metadata.get("attribute") or self._attribute(query, compact_claim)).strip()
        value = str(metadata.get("value") or _value(compact_claim)).strip()
        polarity = str(metadata.get("polarity") or _polarity(compact_claim)).strip()
        time_condition = metadata.get("time_condition") or _time_condition(raw) or _time_condition(query)
        subject = entity
        predicate = attribute or "claim"
        obj = value
        normalized_parts = [
            f"entity={entity}",
            f"attribute={attribute or 'claim'}",
            f"value={value}",
            f"polarity={polarity}",
        ]
        if time_condition:
            normalized_parts.append(f"time={time_condition}")
        if scope:
            normalized_parts.append(f"scope={scope}")
        return NormalizedClaim(
            claim_text=raw,
            normalized_claim="|".join(normalized_parts),
            subject=subject,
            predicate=predicate,
            object=obj,
            entity=entity,
            attribute=attribute or "claim",
            value=value,
            polarity=polarity,
            time_condition=str(time_condition) if time_condition else None,
            scope_condition=scope,
        )

    def _attribute(self, query: str, claim: str) -> str:
        query_value = _compact(query)
        if "same location" in claim or "same location" in query_value:
            return "same_location"
        if "审批" in claim or "审批" in query_value or "approval" in claim or "approval" in query_value:
            return "approval_required"
        if "漏洞" in claim or "cve" in claim or "upgrade" in claim or "修复" in claim:
            return "vulnerability_status"
        if claim in {"affirmative", "negative"}:
            return "answer"
        return "claim"

    def relation(self, left: NormalizedClaim, right: NormalizedClaim) -> str:
        if left.normalized_claim == right.normalized_claim:
            return "same_claim"
        same_context = (
            left.entity == right.entity
            and left.attribute == right.attribute
            and left.time_condition == right.time_condition
            and left.scope_condition == right.scope_condition
        )
        if not same_context:
            return "neutral"
        if left.value == right.value and left.polarity == right.polarity:
            return "supports"
        if left.value != right.value or left.polarity != right.polarity:
            return "contradicts"
        return "neutral"


claim_normalization_service = ClaimNormalizationService()
