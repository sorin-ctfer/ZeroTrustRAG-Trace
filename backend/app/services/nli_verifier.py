"""Heuristic NLI verifier used when no local NLI model is configured."""

from __future__ import annotations

import re
from typing import Any


NEGATION_TERMS = ("不", "未", "不得", "无需", "不能", "禁止", "没有", "no ", "not ")
CONFLICT_TERMS = (
    ("24小时", "7天"),
    ("三级审批", "项目经理审批"),
    ("需要审批", "无需审批"),
    ("已修复", "未修复"),
    ("受影响", "不受影响"),
)


def _tokens(text: str) -> set[str]:
    text = str(text or "").lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", text))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for size in (2, 3, 4):
            for index in range(0, max(0, len(segment) - size + 1)):
                tokens.add(segment[index:index + size])
    return {token for token in tokens if token}


def _jaccard(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class NLIVerifier:
    def verify(self, claim: str, evidence: str) -> dict[str, Any]:
        claim_text = str(claim or "")
        evidence_text = str(evidence or "")
        similarity = _jaccard(claim_text, evidence_text)
        contradict_hint = self._contradiction_hint(claim_text, evidence_text)
        negation_mismatch = any(term in claim_text for term in NEGATION_TERMS) != any(term in evidence_text for term in NEGATION_TERMS)
        if contradict_hint or (similarity >= 0.20 and negation_mismatch):
            relation = "contradict"
            contradict = min(1.0, 0.45 + similarity + (0.25 if contradict_hint else 0.0))
            support = max(0.0, similarity * 0.35)
        elif similarity >= 0.18:
            relation = "support"
            support = min(1.0, 0.35 + similarity)
            contradict = 0.05
        else:
            relation = "neutral"
            support = similarity
            contradict = 0.0
        return {
            "relation": relation,
            "support": round(support, 4),
            "contradict": round(contradict, 4),
            "neutral": round(max(0.0, 1.0 - max(support, contradict)), 4),
            "confidence": round(max(support, contradict, 1.0 - max(support, contradict)), 4),
            "evidence_span": evidence_text[:220],
        }

    def _contradiction_hint(self, claim: str, evidence: str) -> bool:
        claim = re.sub(r"\s+", "", claim)
        evidence = re.sub(r"\s+", "", evidence)
        claim_versions = set(re.findall(r"\d+\.\d+\.\d+", claim))
        evidence_versions = set(re.findall(r"\d+\.\d+\.\d+", evidence))
        if "修复" in claim and "修复" in evidence and claim_versions and evidence_versions:
            if claim_versions != evidence_versions and not evidence_versions.issuperset(claim_versions):
                return True
        return any(
            (left in claim and right in evidence) or (right in claim and left in evidence)
            for left, right in CONFLICT_TERMS
        )


nli_verifier = NLIVerifier()
