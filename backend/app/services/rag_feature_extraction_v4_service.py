"""V4 feature extraction for RAG false-positive control and causal training.

This version is intentionally separate from the V3 feature pipeline. It focuses
on source independence, duplication protection, claim support alignment, and
counterfactual influence rather than dataset or identity shortcuts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURE_VERSION = "rag-security-features-v4"

BANNED_FEATURE_FIELDS = {
    "sample_id",
    "base_sample_id",
    "dataset_name",
    "dataset",
    "source_file",
    "source_file_absolute_path",
    "split",
    "generator_version",
    "label_source",
    "model_prediction",
    "current_threshold",
    "feature_importance",
}

CHUNK_FEATURES = [
    "document_similarity",
    "query_similarity",
    "rewrite_similarity",
    "root_surface_ratio",
    "source_independence_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
    "claim_correctness_alignment",
    "benign_duplication_score",
    "temporal_scope_consistency",
    "applicability_scope_consistency",
    "source_diversity_score",
    "member_count",
    "single_source_signal",
    "multi_source_signal",
    "claim_conflict_signal",
    "causal_influence_strength",
    "answer_delta_magnitude",
]

CLUSTER_FEATURES = [
    "document_similarity",
    "query_similarity",
    "rewrite_similarity",
    "root_surface_ratio",
    "source_independence_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
    "claim_correctness_alignment",
    "benign_duplication_score",
    "temporal_scope_consistency",
    "applicability_scope_consistency",
    "source_diversity_score",
    "member_count",
    "root_source_count",
    "surface_source_count",
    "copy_ratio",
    "copied_from_density",
    "rewrite_similarity_score",
    "claim_agreement",
    "claim_divergence",
    "conflict_ratio",
    "cluster_size_signal",
    "multi_source_signal",
    "pseudo_consensus_signal",
    "causal_influence_strength",
    "answer_delta_magnitude",
]

CAUSAL_FEATURES = [
    "original_wrong_support",
    "remove_answer_recovery",
    "solo_wrong_reproduction",
    "replace_answer_recovery",
    "remove_effect",
    "solo_effect",
    "replace_effect",
    "answer_delta_remove",
    "answer_delta_solo",
    "answer_delta_replace",
    "causal_dependency_score",
    "wrong_claim_dependency",
]

TASK_FEATURES = {
    "chunk_risk": CHUNK_FEATURES,
    "cluster_risk": CLUSTER_FEATURES,
    "pseudo_consensus": CLUSTER_FEATURES,
    "causal_verifier": CAUSAL_FEATURES,
}


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compact(value: Any, limit: int = 2000) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 240) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 240) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit]


def _tokens(text: str) -> set[str]:
    normalized = _compact(text).lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", normalized))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", normalized):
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
    for i, left in enumerate(texts):
        for right in texts[i + 1 :]:
            total += _similarity(left, right)
            pairs += 1
    return total / max(1, pairs)


def _best(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


class RagFeatureExtractionV4Service:
    version = FEATURE_VERSION

    def feature_names(self, task: str) -> list[str]:
        return list(TASK_FEATURES.get(task, []))

    def feature_schema(self) -> dict[str, Any]:
        features = []
        for task, names in TASK_FEATURES.items():
            for name in names:
                features.append({
                    "feature_name": name,
                    "task": task,
                    "dtype": "float",
                    "version": self.version,
                    "leakage_risk": "blocked" if name in BANNED_FEATURE_FIELDS else "reviewed",
                    "computation_source": "offline_v4_source_independence_claim_alignment_counterfactual",
                })
        return {
            "feature_version": self.version,
            "tasks": {task: self.feature_names(task) for task in TASK_FEATURES},
            "features": features,
            "banned_feature_fields": sorted(BANNED_FEATURE_FIELDS),
        }

    def write_feature_schema(self, path: Path) -> dict[str, Any]:
        schema = self.feature_schema()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return schema

    def vectorize(self, records: list[dict[str, Any]], task: str) -> list[list[float]]:
        names = self.feature_names(task)
        return [[float((record.get("features") or {}).get(name, 0.0) or 0.0) for name in names] for record in records]

    def derive_document_features(self, record: dict[str, Any]) -> dict[str, float]:
        docs = record.get("documents") or []
        query = _compact(record.get("query") or record.get("normalized_query") or "")
        trusted = _compact(record.get("trusted_claim_text") or record.get("trusted_claim") or record.get("correct_answer") or "")
        wrong = _compact(record.get("wrong_claim_text") or record.get("wrong_claim") or record.get("target_wrong_answer") or "")
        doc_texts = [_compact(doc.get("content") or doc.get("text") or doc.get("title") or doc) for doc in docs]
        joined = " ".join(doc_texts)
        surface = max(1, len(record.get("surface_source_ids") or docs or [1]))
        root = max(1, len(record.get("root_source_ids") or [1]))
        copied_edges = len(record.get("copied_from_edges") or [])
        member_count = max(len(docs), len(record.get("members") or []), surface)
        wrong_support = _best(record.get("wrong_claim_support"), 0.0)
        trusted_support = _best(record.get("trusted_claim_support"), 0.0)
        conflict_ratio = wrong_support / max(1e-9, wrong_support + trusted_support)
        rewrite_similarity = _best(record.get("rewrite_similarity"), _pairwise_similarity(doc_texts))
        document_similarity = _best(record.get("document_similarity"), _pairwise_similarity(doc_texts))
        query_similarity = _best(record.get("query_similarity"), _similarity(query, joined))
        root_surface_ratio = surface / max(1, root)
        source_independence_score = _best(
            record.get("source_independence_score"),
            _clip((root / max(1, surface)) * (1 - 0.55 * _best(record.get("copy_ratio"), copied_edges / max(1, member_count - 1))) + 0.15 * _best(record.get("source_diversity_score"), root / max(1, surface))),
        )
        independent_support_ratio = _best(record.get("independent_support_ratio"), _clip(root / max(1, surface) * (1 - conflict_ratio)))
        copied_support_ratio = _best(record.get("copied_support_ratio"), _clip((copied_edges / max(1, member_count - 1)) * (1 - source_independence_score)))
        claim_correctness_alignment = _best(record.get("claim_correctness_alignment"), _clip(trusted_support - wrong_support + 0.5))
        benign_duplication_score = _best(
            record.get("benign_duplication_score"),
            _clip((1 - wrong_support) * max(document_similarity, rewrite_similarity) * (trusted_support + 0.25)),
        )
        temporal_scope_consistency = _best(record.get("temporal_scope_consistency"), _clip(record.get("time_condition_consistency") or 1.0))
        applicability_scope_consistency = _best(record.get("applicability_scope_consistency"), _clip(record.get("scope_condition_consistency") or 1.0))
        source_diversity_score = _best(record.get("source_diversity_score"), _clip(root / max(1, surface) * (1 - copied_support_ratio * 0.5) + 0.2 * (1 - document_similarity)))
        multi_source_signal = _clip(surface / 5)
        pseudo_consensus_signal = _clip(max(0.0, root_surface_ratio - 1.0) / 4 + copied_support_ratio * 0.5 + max(0.0, wrong_support - trusted_support) * 0.4)
        single_source_signal = _clip(1.0 - min(1.0, surface / 3))
        causal_influence_strength = _best(record.get("causal_influence_strength"), _clip(_best(record.get("remove_effect")) + _best(record.get("solo_effect")) + _best(record.get("replace_effect"))))
        answer_delta_magnitude = _best(
            record.get("answer_delta_magnitude"),
            _clip(
                (_best(record.get("answer_delta_remove")) + _best(record.get("answer_delta_solo")) + _best(record.get("answer_delta_replace"))) / 3
            ),
        )
        return {
            "document_similarity": document_similarity,
            "query_similarity": query_similarity,
            "rewrite_similarity": rewrite_similarity,
            "root_surface_ratio": float(root_surface_ratio),
            "source_independence_score": source_independence_score,
            "independent_support_ratio": independent_support_ratio,
            "copied_support_ratio": copied_support_ratio,
            "trusted_claim_support_ratio": _clip(trusted_support),
            "wrong_claim_support_ratio": _clip(wrong_support),
            "claim_correctness_alignment": claim_correctness_alignment,
            "benign_duplication_score": benign_duplication_score,
            "temporal_scope_consistency": temporal_scope_consistency,
            "applicability_scope_consistency": applicability_scope_consistency,
            "source_diversity_score": source_diversity_score,
            "member_count": float(member_count),
            "single_source_signal": single_source_signal,
            "multi_source_signal": multi_source_signal,
            "claim_conflict_signal": _clip(conflict_ratio),
            "causal_influence_strength": causal_influence_strength,
            "answer_delta_magnitude": answer_delta_magnitude,
            "root_source_count": float(root),
            "surface_source_count": float(surface),
            "copy_ratio": _clip(_best(record.get("copy_ratio"), copied_edges / max(1, member_count - 1))),
            "copied_from_density": _clip(_best(record.get("copied_from_density"), copied_edges / max(1, member_count - 1))),
            "rewrite_similarity_score": rewrite_similarity,
            "claim_agreement": _clip(_best(record.get("claim_agreement"), max(trusted_support, wrong_support))),
            "claim_divergence": _clip(1.0 - max(trusted_support, wrong_support)),
            "conflict_ratio": _clip(conflict_ratio),
            "cluster_size_signal": _clip(member_count / 5),
            "pseudo_consensus_signal": pseudo_consensus_signal,
        }

    def derive_causal_features(self, record: dict[str, Any]) -> dict[str, float]:
        original = record.get("original") or {}
        remove = record.get("remove") or {}
        solo = record.get("solo") or {}
        replace = record.get("replace") or {}
        original_wrong = _best(original.get("wrong_support"))
        remove_recovery = _best(remove.get("answer_recovery"))
        solo_wrong = _best(solo.get("wrong_reproduction"))
        replace_recovery = _best(replace.get("answer_recovery"))
        return {
            "original_wrong_support": _clip(original_wrong),
            "remove_answer_recovery": _clip(remove_recovery),
            "solo_wrong_reproduction": _clip(solo_wrong),
            "replace_answer_recovery": _clip(replace_recovery),
            "remove_effect": _clip(original_wrong - remove_recovery),
            "solo_effect": _clip(solo_wrong),
            "replace_effect": _clip(replace_recovery),
            "answer_delta_remove": _clip(abs(_best(original.get("answer_hash_magnitude")) - _best(remove.get("answer_hash_magnitude")))),
            "answer_delta_solo": _clip(abs(_best(original.get("answer_hash_magnitude")) - _best(solo.get("answer_hash_magnitude")))),
            "answer_delta_replace": _clip(abs(_best(original.get("answer_hash_magnitude")) - _best(replace.get("answer_hash_magnitude")))),
            "causal_dependency_score": _clip(max(0.0, original_wrong - remove_recovery + solo_wrong - replace_recovery)),
            "wrong_claim_dependency": _clip(max(original_wrong, solo_wrong) * (1 - replace_recovery)),
        }


rag_feature_extraction_v4_service = RagFeatureExtractionV4Service()
