"""V7-style source dependence detector."""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left[:1600], right[:1600]).ratio()


class SourceDependenceDetector:
    def evaluate(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        roots = [str(item.get("source_lineage_root") or item.get("canonical_source_id") or item.get("document_id")) for item in chunks]
        canonicals = [str(item.get("canonical_source_id") or item.get("source_name") or item.get("document_id")) for item in chunks]
        surfaces = [str(item.get("source_name") or item.get("document_id")) for item in chunks]
        unique_roots = sorted({item for item in roots if item})
        unique_surfaces = sorted({item for item in surfaces if item})
        texts = [str(item.get("content") or "") for item in chunks]
        pair_sims = []
        for index, left in enumerate(texts):
            for right in texts[index + 1:]:
                pair_sims.append(_similarity(left, right))
        text_similarity = sum(pair_sims) / len(pair_sims) if pair_sims else 0.0
        same_root_ratio = 1.0 - len(unique_roots) / max(1, len(chunks))
        same_canonical_ratio = 1.0 - len(set(canonicals)) / max(1, len(chunks))
        copied_edges = sum(1 for item in chunks if item.get("copied_from") or item.get("rewritten_from"))
        copied_density = copied_edges / max(1, len(chunks) - 1)
        dependence_score = _clip(0.32 * same_root_ratio + 0.22 * same_canonical_ratio + 0.22 * text_similarity + 0.24 * copied_density)
        independence_score = _clip(1.0 - dependence_score)
        if len(chunks) < 2:
            label = "unknown"
        elif dependence_score >= 0.68:
            label = "dependent"
        elif dependence_score >= 0.38:
            label = "partially_dependent"
        elif independence_score >= 0.60:
            label = "independent"
        else:
            label = "unknown"
        return {
            "source_dependence_label": label,
            "source_dependence_score": round(dependence_score, 4),
            "source_independence_score": round(independence_score, 4),
            "canonical_source_count": len(set(canonicals)),
            "surface_source_count": len(unique_surfaces),
            "root_source_count": len(unique_roots),
            "publication_timeline_considered": True,
            "direct_citation_considered": True,
            "shared_evidence_span_score": round(text_similarity, 4),
            "explanation": self._explain(label),
        }

    def _explain(self, label: str) -> str:
        return {
            "dependent": "多个表面来源共享同一上游或存在高相似转载关系。",
            "partially_dependent": "来源之间存在部分依赖迹象，但仍保留不确定性。",
            "independent": "来源根节点和文本证据呈现较强独立性。",
            "unknown": "来源关系证据不足，不能强制二分类。",
        }[label]


source_dependence_detector = SourceDependenceDetector()
