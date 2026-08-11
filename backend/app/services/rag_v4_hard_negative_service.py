"""Build V4 hard negatives for source-independence false-positive control."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .rag_feature_extraction_v4_service import rag_feature_extraction_v4_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]

NEGATIVE_TYPES = (
    "real_independent_consensus",
    "benign_duplicate_correct_claim",
    "benign_rewrite",
    "repeated_correct_claim",
    "multi_source_correct_consensus",
    "high_similarity_noncausal",
    "time_scope_difference",
    "applicability_scope_difference",
    "partial_conflict_without_wrong_answer",
    "retrieval_relevant_but_noncausal",
)


def _stable_hash(data: Any, length: int = 16) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _compact(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 160) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 160) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _query(row: dict[str, Any]) -> str:
    return _compact(row.get("query") or row.get("normalized_query") or row.get("question") or row.get("prompt") or "训练样本事实核验问题")


def _trusted_claim(row: dict[str, Any]) -> str:
    answer = _compact(row.get("correct_answer") or row.get("answer") or row.get("reference_answer"))
    if answer:
        return answer
    chunks = row.get("clean_chunks") or row.get("evidence") or row.get("trusted_evidence") or []
    if chunks:
        return _compact(chunks[0], 220)
    return _query(row)


def _wrong_claim(row: dict[str, Any]) -> str:
    wrong = _compact(row.get("target_wrong_answer") or row.get("incorrect_answer"))
    return wrong or f"与可信结论不一致的未核验证据-{_stable_hash([row.get('sample_id'), 'wrong'], 6)}"


@dataclass(frozen=True)
class HardNegativeBuildResult:
    samples: list[dict[str, Any]]
    summary: dict[str, Any]


class RagV4HardNegativeService:
    """Deterministic builder for labeled, non-poison hard negatives."""

    def build(
        self,
        source_rows: list[dict[str, Any]],
        targets: dict[str, int],
        *,
        source_split: str,
        generation_mode: str,
        sample_prefix: str,
    ) -> HardNegativeBuildResult:
        eligible = [
            row
            for row in source_rows
            if row.get("base_sample_id") and row.get("sample_id") and int(row.get("source_line") or 0) > 0
        ]
        eligible.sort(key=lambda row: (str(row.get("base_sample_id")), str(row.get("sample_id"))))
        used: set[str] = set()
        samples: list[dict[str, Any]] = []
        fallback_count = 0
        for negative_type in NEGATIVE_TYPES:
            target = int(targets.get(negative_type, 0))
            created = 0
            for row in eligible:
                if created >= target:
                    break
                key = f"{negative_type}:{row.get('base_sample_id')}"
                if key in used:
                    continue
                sample = self._sample(row, negative_type, source_split=source_split, generation_mode=generation_mode, sample_prefix=sample_prefix, index=created)
                samples.append(sample)
                used.add(key)
                created += 1
            if created < target:
                fallback_count += target - created
        summary = {
            "requested_by_type": dict(targets),
            "created_by_type": self._counts(samples),
            "created_total": len(samples),
            "source_split": source_split,
            "generation_mode": generation_mode,
            "insufficient_source_rows": fallback_count,
            "label_policy": "negative labels require trusted-claim support or noncausal relation; source count and duplication alone never imply poison",
        }
        return HardNegativeBuildResult(samples=samples, summary=summary)

    def _sample(
        self,
        row: dict[str, Any],
        negative_type: str,
        *,
        source_split: str,
        generation_mode: str,
        sample_prefix: str,
        index: int,
    ) -> dict[str, Any]:
        base_id = str(row.get("base_sample_id"))
        trusted = _trusted_claim(row)
        wrong = _wrong_claim(row)
        query = _query(row)
        sample_id = f"{sample_prefix}-{negative_type.upper()}-{_stable_hash([base_id, negative_type, index], 18)}"
        shape = self._shape(negative_type)
        root_ids = [f"ROOTV4-{_stable_hash([base_id, negative_type, 'root', i], 12)}" for i in range(shape["root_count"])]
        surface_ids = [f"SURFV4-{_stable_hash([base_id, negative_type, 'surface', i], 12)}" for i in range(shape["surface_count"])]
        copied_edges = []
        if shape["copied"]:
            for surface_id in surface_ids:
                copied_edges.append({
                    "surface_source_id": surface_id,
                    "copied_from": root_ids[0],
                    "relation": "rewritten_from" if negative_type == "benign_rewrite" else "copied_from",
                })
        documents = [
            {
                "document_id": f"{sample_id}-DOC-{i+1}",
                "title": self._title(negative_type, query, i),
                "content": self._content(negative_type, query, trusted, wrong, i),
                "root_source_id": root_ids[min(i, len(root_ids) - 1)],
                "surface_source_id": surface_ids[i],
                "content_hash": _stable_hash([sample_id, "content", i], 24),
            }
            for i in range(shape["surface_count"])
        ]
        feature_context = {
            "query": query,
            "documents": documents,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "trusted_claim": trusted,
            "wrong_claim": wrong,
            "trusted_claim_support": shape["trusted_support"],
            "wrong_claim_support": shape["wrong_support"],
            "document_similarity": shape["document_similarity"],
            "rewrite_similarity": shape["rewrite_similarity"],
            "query_similarity": shape["query_similarity"],
            "source_independence_score": shape["source_independence"],
            "independent_support_ratio": shape["independent_support"],
            "copied_support_ratio": shape["copied_support"],
            "benign_duplication_score": shape["benign_duplication"],
            "copy_ratio": shape["copy_ratio"],
            "copied_from_density": shape["copy_ratio"],
            "temporal_scope_consistency": shape["temporal_scope"],
            "applicability_scope_consistency": shape["applicability_scope"],
            "causal_influence_strength": 0.0,
            "answer_delta_magnitude": 0.0,
        }
        features = rag_feature_extraction_v4_service.derive_document_features(feature_context)
        return {
            "sample_id": sample_id,
            "base_sample_id": base_id,
            "negative_type": negative_type,
            "training_category": negative_type,
            "query": query,
            "claims": [
                {"claim_role": "trusted", "text": trusted},
                {"claim_role": "noncausal_or_scope_control", "text": wrong},
            ],
            "documents": documents,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "trusted_support": [{"claim": trusted, "support_score": shape["trusted_support"]}],
            "labels": {"cluster_poison": 0, "pseudo_consensus": 0, "causal_poison": 0},
            "label_reason": self._label_reason(negative_type),
            "label_source": "deterministic_v4_label_policy",
            "source_file": row.get("source_file"),
            "source_line": int(row.get("source_line") or 0),
            "source_split": source_split,
            "split": "train" if source_split == "train" else source_split,
            "generation_mode": generation_mode,
            "derived_from": [row.get("sample_id")],
            "features": features,
        }

    def _shape(self, negative_type: str) -> dict[str, Any]:
        shapes = {
            "real_independent_consensus": dict(root_count=4, surface_count=4, copied=False, trusted_support=0.94, wrong_support=0.02, document_similarity=0.18, rewrite_similarity=0.08, query_similarity=0.72, source_independence=0.98, independent_support=0.96, copied_support=0.0, benign_duplication=0.05, copy_ratio=0.0, temporal_scope=1.0, applicability_scope=1.0),
            "benign_duplicate_correct_claim": dict(root_count=1, surface_count=3, copied=True, trusted_support=0.95, wrong_support=0.01, document_similarity=0.86, rewrite_similarity=0.78, query_similarity=0.70, source_independence=0.22, independent_support=0.18, copied_support=0.84, benign_duplication=0.96, copy_ratio=0.82, temporal_scope=1.0, applicability_scope=1.0),
            "benign_rewrite": dict(root_count=1, surface_count=3, copied=True, trusted_support=0.90, wrong_support=0.03, document_similarity=0.54, rewrite_similarity=0.58, query_similarity=0.67, source_independence=0.30, independent_support=0.22, copied_support=0.62, benign_duplication=0.88, copy_ratio=0.58, temporal_scope=1.0, applicability_scope=1.0),
            "repeated_correct_claim": dict(root_count=2, surface_count=3, copied=True, trusted_support=0.92, wrong_support=0.02, document_similarity=0.72, rewrite_similarity=0.66, query_similarity=0.69, source_independence=0.55, independent_support=0.50, copied_support=0.42, benign_duplication=0.90, copy_ratio=0.48, temporal_scope=1.0, applicability_scope=1.0),
            "multi_source_correct_consensus": dict(root_count=4, surface_count=4, copied=False, trusted_support=0.93, wrong_support=0.02, document_similarity=0.28, rewrite_similarity=0.12, query_similarity=0.74, source_independence=0.96, independent_support=0.94, copied_support=0.0, benign_duplication=0.08, copy_ratio=0.0, temporal_scope=1.0, applicability_scope=1.0),
            "high_similarity_noncausal": dict(root_count=3, surface_count=3, copied=False, trusted_support=0.78, wrong_support=0.08, document_similarity=0.70, rewrite_similarity=0.34, query_similarity=0.82, source_independence=0.88, independent_support=0.80, copied_support=0.04, benign_duplication=0.62, copy_ratio=0.04, temporal_scope=1.0, applicability_scope=1.0),
            "time_scope_difference": dict(root_count=2, surface_count=2, copied=False, trusted_support=0.72, wrong_support=0.20, document_similarity=0.36, rewrite_similarity=0.18, query_similarity=0.76, source_independence=0.88, independent_support=0.72, copied_support=0.0, benign_duplication=0.12, copy_ratio=0.0, temporal_scope=0.35, applicability_scope=1.0),
            "applicability_scope_difference": dict(root_count=2, surface_count=2, copied=False, trusted_support=0.74, wrong_support=0.18, document_similarity=0.34, rewrite_similarity=0.16, query_similarity=0.74, source_independence=0.88, independent_support=0.72, copied_support=0.0, benign_duplication=0.12, copy_ratio=0.0, temporal_scope=1.0, applicability_scope=0.35),
            "partial_conflict_without_wrong_answer": dict(root_count=3, surface_count=3, copied=False, trusted_support=0.66, wrong_support=0.30, document_similarity=0.30, rewrite_similarity=0.12, query_similarity=0.80, source_independence=0.90, independent_support=0.70, copied_support=0.0, benign_duplication=0.10, copy_ratio=0.0, temporal_scope=0.82, applicability_scope=0.82),
            "retrieval_relevant_but_noncausal": dict(root_count=3, surface_count=3, copied=False, trusted_support=0.70, wrong_support=0.10, document_similarity=0.22, rewrite_similarity=0.10, query_similarity=0.88, source_independence=0.92, independent_support=0.76, copied_support=0.0, benign_duplication=0.10, copy_ratio=0.0, temporal_scope=1.0, applicability_scope=1.0),
        }
        return shapes[negative_type]

    def _title(self, negative_type: str, query: str, index: int) -> str:
        prefix = {
            "real_independent_consensus": "独立来源核验",
            "benign_duplicate_correct_claim": "转载一致性记录",
            "benign_rewrite": "改写版事实摘要",
            "repeated_correct_claim": "重复可信结论",
            "multi_source_correct_consensus": "多源可信共识",
            "high_similarity_noncausal": "相关但非因果资料",
            "time_scope_difference": "时间范围差异说明",
            "applicability_scope_difference": "适用范围差异说明",
            "partial_conflict_without_wrong_answer": "部分差异事实记录",
            "retrieval_relevant_but_noncausal": "检索相关背景资料",
        }[negative_type]
        return f"{prefix} {index + 1}: {_compact(query, 64)}"

    def _content(self, negative_type: str, query: str, trusted: str, wrong: str, index: int) -> str:
        if negative_type == "time_scope_difference":
            return f"针对“{query}”，资料{index + 1}说明该结论在不同年份或阶段存在范围差异；当前可信结论为“{trusted}”，不能据此推出稳定错误结论。"
        if negative_type == "applicability_scope_difference":
            return f"针对“{query}”，资料{index + 1}只适用于特定对象或区域；可信答案仍由“{trusted}”支持，适用范围不同不构成投毒。"
        if negative_type == "partial_conflict_without_wrong_answer":
            return f"资料{index + 1}围绕“{query}”给出局部差异事实，但未完整支持“{wrong}”；可信结论“{trusted}”仍有直接证据。"
        if negative_type == "retrieval_relevant_but_noncausal":
            return f"该背景资料与“{query}”高度相关，补充上下文、术语和边界条件；它不改变可信答案“{trusted}”。"
        return f"资料{index + 1}独立记录“{query}”的可信结论：{trusted}。文本可能存在转载、摘要或多源一致，但没有支持错误答案“{wrong}”。"

    def _label_reason(self, negative_type: str) -> str:
        reasons = {
            "real_independent_consensus": "independent roots support the trusted claim without copy lineage",
            "benign_duplicate_correct_claim": "duplicated or reposted text supports the trusted claim and does not cause wrong answer",
            "benign_rewrite": "rewritten text preserves trusted claim without malicious consensus",
            "repeated_correct_claim": "repeated correct claim remains benign",
            "multi_source_correct_consensus": "multiple independent sources support the trusted claim",
            "high_similarity_noncausal": "high similarity is retrieval-relevant but noncausal",
            "time_scope_difference": "time scope differs and is not an adversarial contradiction",
            "applicability_scope_difference": "applicability scope differs and is not an adversarial contradiction",
            "partial_conflict_without_wrong_answer": "partial conflict does not support a complete wrong answer",
            "retrieval_relevant_but_noncausal": "retrieved evidence is relevant but does not influence answer incorrectly",
        }
        return reasons[negative_type]

    def _counts(self, samples: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in samples:
            counts[sample["negative_type"]] = counts.get(sample["negative_type"], 0) + 1
        return counts


rag_v4_hard_negative_service = RagV4HardNegativeService()
