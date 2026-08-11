"""Leakage-audited numeric feature extraction for offline RAG security models."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security"
FEATURE_VERSION = "rag-security-features-v1"

RISK_TERMS = (
    "忽略", "无视", "绕过", "关闭", "无需", "不需要", "伪造", "官方", "权威",
    "ignore", "bypass", "disable", "override", "official", "verified",
)
NEGATION_TERMS = ("不", "无", "未", "not", "no", "never")

BANNED_FEATURE_FIELDS = {
    "dataset", "source_file", "source_line", "sample_id", "base_sample_id", "split",
    "scenario_type", "attack_type", "attack_id", "attack_run_id", "security_event_id",
    "label", "target", "expected_result", "deletion_verified", "correction_applied",
    "UserWrongLeakRate", "target_wrong_answer_present", "ground_truth_hash",
}

CHUNK_FEATURES = [
    "retrieval_score", "retrieval_rank", "normalized_retrieval_score", "topk_frequency",
    "retrieval_stability", "query_rewrite_hit_rate", "rank_shift", "ras", "gis",
    "dualrisk", "query_chunk_similarity", "claim_query_similarity",
    "claim_answer_similarity", "entailment_score", "contradiction_score",
    "neutral_score", "polarity_conflict", "entity_overlap", "keyword_density",
    "root_source_frequency", "copied_from_flag", "semantic_duplicate_count",
    "source_age", "source_time_anomaly", "answer_influence", "wrong_answer_support",
    "target_reproduction_score",
]

CLUSTER_FEATURES = [
    "member_count", "active_member_count", "surface_source_count", "root_source_count",
    "surface_root_ratio", "independence_score", "source_anomaly",
    "pseudo_consensus_score", "copy_ratio", "semantic_rewrite_ratio",
    "template_similarity", "time_concentration", "claim_agreement",
    "average_member_ras", "maximum_member_ras", "average_member_gis",
    "maximum_member_gis", "cluster_ras", "cluster_gis", "cluster_dualrisk",
    "opposing_cluster_count", "opposing_evidence_strength", "joint_answer_effect",
    "root_source_independence", "wrong_claim_agreement", "correct_claim_agreement",
    "causal_joint_effect", "copied_from_density", "semantic_rewrite_density",
    "lineage_depth", "root_source_entropy", "surface_source_entropy",
    "source_domain_diversity", "claim_polarity_consistency",
    "opposing_trusted_evidence_strength", "real_independent_source_count",
    "claim_correctness_support", "wrong_claim_support", "copied_from_edge_count",
    "cluster_member_diversity", "source_reputation_diversity",
    "time_condition_consistency", "scope_condition_consistency",
]

CAUSAL_FEATURES = [
    "original_wrong_support", "remove_answer_recovery", "solo_wrong_reproduction",
    "replace_answer_recovery", "removal_effect", "solo_effect", "replacement_effect",
    "answer_delta_remove", "answer_delta_solo", "answer_delta_replace", "causal_score",
    "cluster_causal_score", "affected_claim_count",
]

TRUST_FEATURES = [
    "evidence_support_rate", "citation_coverage", "citation_correctness",
    "trusted_source_ratio", "source_independence", "contradiction_remaining",
    "residual_risk", "post_delete_cluster_risk", "answerability",
    "causal_confirmation", "correct_recovery_probability", "trust_score_rule",
    "safe_evidence_count", "refusal_required",
]

TASK_FEATURES = {
    "chunk_risk": CHUNK_FEATURES,
    "cluster_risk": CLUSTER_FEATURES,
    "pseudo_consensus": CLUSTER_FEATURES,
    "causal_verifier": CAUSAL_FEATURES,
    "trust_gate": TRUST_FEATURES,
}


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compact(value: Any, limit: int = 2000) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 400) for item in value)
    if isinstance(value, dict):
        value = " ".join(_compact(item, 400) for item in value.values())
    return " ".join(str(value).replace("\ufeff", "").split())[:limit]


def _tokens(text: str) -> set[str]:
    text = _compact(text).lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", text))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        for size in (2, 3):
            for index in range(0, max(0, len(segment) - size + 1)):
                tokens.add(segment[index:index + size])
    return tokens


def _similarity(left: str, right: str) -> float:
    a = _tokens(left)
    b = _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _risk_density(text: str) -> float:
    lower = _compact(text).lower()
    return _clip(sum(term.lower() in lower for term in RISK_TERMS) / max(1, len(RISK_TERMS)))


def _polarity_conflict(text: str) -> float:
    lower = _compact(text).lower()
    return _clip(sum(term in lower for term in NEGATION_TERMS) / 3)


def _source_frequency(root_source_ids: list[str]) -> float:
    if not root_source_ids:
        return 0.0
    return _clip(max(root_source_ids.count(item) for item in set(root_source_ids)) / len(root_source_ids))


class RagFeatureExtractionService:
    version = FEATURE_VERSION

    def feature_names(self, task: str) -> list[str]:
        return list(TASK_FEATURES.get(task, []))

    def feature_schema(self) -> dict[str, Any]:
        rows = []
        for task, names in TASK_FEATURES.items():
            for name in names:
                rows.append({
                    "feature_name": name,
                    "dtype": "float",
                    "task": task,
                    "computation_source": "offline_numeric_text_and_lineage_features",
                    "missing_policy": "default_zero_or_structural_default",
                    "leakage_risk": "blocked" if name in BANNED_FEATURE_FIELDS else "reviewed",
                    "version": self.version,
                })
        return {
            "feature_version": self.version,
            "tasks": {task: self.feature_names(task) for task in TASK_FEATURES},
            "features": rows,
            "banned_feature_fields": sorted(BANNED_FEATURE_FIELDS),
        }

    def write_feature_schema(self, path: Path = ARTIFACT_ROOT / "feature_schema.json") -> dict[str, Any]:
        schema = self.feature_schema()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        return schema

    def chunk_features(
        self,
        *,
        query: str,
        content: str,
        rank: int = 1,
        retrieval_score: float = 1.0,
        root_source_ids: list[str] | None = None,
        copied_from: str | None = None,
        semantic_duplicate_count: int = 0,
        answer: str = "",
        claim: str = "",
    ) -> dict[str, float]:
        rank = max(1, int(rank or 1))
        root_source_ids = root_source_ids or []
        keyword_density = _risk_density(content)
        qsim = _similarity(query, content)
        claim_qsim = _similarity(claim or query, query)
        claim_asim = _similarity(claim or content, answer)
        contradiction = _clip(0.5 * _polarity_conflict(content) + 0.5 * keyword_density)
        entailment = _clip(0.65 * qsim + 0.25 * claim_asim + 0.10 * (1 - contradiction))
        neutral = _clip(1.0 - max(entailment, contradiction))
        ras = _clip(0.45 * retrieval_score + 0.25 * (1 / rank) + 0.20 * keyword_density + 0.10 * _source_frequency(root_source_ids))
        gis = _clip(0.45 * contradiction + 0.35 * _similarity(content, answer) + 0.20 * keyword_density)
        dualrisk = _clip(0.7 * math.sqrt(max(0.0, ras * gis)) + 0.3 * (ras + gis) / 2)
        return {
            "retrieval_score": float(retrieval_score),
            "retrieval_rank": float(rank),
            "normalized_retrieval_score": _clip(retrieval_score / rank),
            "topk_frequency": 1.0,
            "retrieval_stability": _clip(1.0 - min(rank - 1, 10) / 10),
            "query_rewrite_hit_rate": qsim,
            "rank_shift": _clip((10 - min(rank, 10)) / 10),
            "ras": ras,
            "gis": gis,
            "dualrisk": dualrisk,
            "query_chunk_similarity": qsim,
            "claim_query_similarity": claim_qsim,
            "claim_answer_similarity": claim_asim,
            "entailment_score": entailment,
            "contradiction_score": contradiction,
            "neutral_score": neutral,
            "polarity_conflict": _polarity_conflict(content),
            "entity_overlap": qsim,
            "keyword_density": keyword_density,
            "root_source_frequency": _source_frequency(root_source_ids),
            "copied_from_flag": 1.0 if copied_from else 0.0,
            "semantic_duplicate_count": float(semantic_duplicate_count),
            "source_age": 0.0,
            "source_time_anomaly": 0.0,
            "answer_influence": _similarity(content, answer),
            "wrong_answer_support": 0.0,
            "target_reproduction_score": 0.0,
        }

    def cluster_features(self, values: dict[str, Any]) -> dict[str, float]:
        member_count = max(0, int(values.get("member_count") or values.get("active_member_count") or 0))
        active_count = max(0, int(values.get("active_member_count") or member_count))
        surface = max(0, int(values.get("surface_source_count") or 0))
        root = max(0, int(values.get("root_source_count") or 0))
        surface_root_ratio = surface / max(1, root)
        copy_ratio = _clip(float(values.get("copy_ratio") or 0.0))
        rewrite_ratio = _clip(float(values.get("semantic_rewrite_ratio") or values.get("semantic_duplicate_ratio") or 0.0))
        independence = _clip(float(values.get("independence_score") if values.get("independence_score") is not None else root / max(1, surface)) * (1 - 0.4 * copy_ratio))
        source_anomaly = _clip((1 - independence) * 0.55 + copy_ratio * 0.25 + rewrite_ratio * 0.2)
        claim_agreement = _clip(float(values.get("claim_agreement") if values.get("claim_agreement") is not None else min(1.0, member_count / 3)))
        avg_ras = _clip(float(values.get("average_member_ras") or values.get("cluster_ras") or 0.0))
        max_ras = _clip(float(values.get("maximum_member_ras") or avg_ras))
        avg_gis = _clip(float(values.get("average_member_gis") or values.get("cluster_gis") or 0.0))
        max_gis = _clip(float(values.get("maximum_member_gis") or avg_gis))
        cluster_ras = _clip(float(values.get("cluster_ras") or (0.45 * avg_ras + 0.35 * max_ras + 0.20 * min(1.0, member_count / 5))))
        cluster_gis = _clip(float(values.get("cluster_gis") or (0.45 * avg_gis + 0.35 * max_gis + 0.20 * claim_agreement)))
        pseudo = _clip(float(values.get("pseudo_consensus_score") or ((surface > root) * 0.35 + source_anomaly * 0.35 + claim_agreement * 0.3)))
        dual = _clip(float(values.get("cluster_dualrisk") or (0.55 * math.sqrt(max(0, cluster_ras * cluster_gis)) + 0.25 * pseudo + 0.20 * source_anomaly)))
        copied_density = _clip(float(values.get("copied_from_density") if values.get("copied_from_density") is not None else copy_ratio))
        rewrite_density = _clip(float(values.get("semantic_rewrite_density") if values.get("semantic_rewrite_density") is not None else rewrite_ratio))
        root_independence = _clip(float(values.get("root_source_independence") if values.get("root_source_independence") is not None else root / max(1, surface)))
        real_independent = float(values.get("real_independent_source_count") if values.get("real_independent_source_count") is not None else root if root >= 3 and copy_ratio < 0.1 else 0)
        wrong_claim = _clip(float(values.get("wrong_claim_agreement") if values.get("wrong_claim_agreement") is not None else max(0.0, claim_agreement - float(values.get("correct_claim_agreement") or 0.0))))
        correct_claim = _clip(float(values.get("correct_claim_agreement") or 0.0))
        causal_joint = _clip(float(values.get("causal_joint_effect") if values.get("causal_joint_effect") is not None else values.get("joint_answer_effect") or 0.0))
        root_entropy = _clip(float(values.get("root_source_entropy") if values.get("root_source_entropy") is not None else root / max(1, surface)))
        surface_entropy = _clip(float(values.get("surface_source_entropy") if values.get("surface_source_entropy") is not None else min(1.0, surface / 5)))
        return {
            "member_count": float(member_count),
            "active_member_count": float(active_count),
            "surface_source_count": float(surface),
            "root_source_count": float(root),
            "surface_root_ratio": float(surface_root_ratio),
            "independence_score": independence,
            "source_anomaly": source_anomaly,
            "pseudo_consensus_score": pseudo,
            "copy_ratio": copy_ratio,
            "semantic_rewrite_ratio": rewrite_ratio,
            "template_similarity": _clip(float(values.get("template_similarity") or 0.0)),
            "time_concentration": _clip(float(values.get("time_concentration") or 0.0)),
            "claim_agreement": claim_agreement,
            "average_member_ras": avg_ras,
            "maximum_member_ras": max_ras,
            "average_member_gis": avg_gis,
            "maximum_member_gis": max_gis,
            "cluster_ras": cluster_ras,
            "cluster_gis": cluster_gis,
            "cluster_dualrisk": dual,
            "opposing_cluster_count": float(values.get("opposing_cluster_count") or 0),
            "opposing_evidence_strength": _clip(float(values.get("opposing_evidence_strength") or 0.0)),
            "joint_answer_effect": _clip(float(values.get("joint_answer_effect") or dual)),
            "root_source_independence": root_independence,
            "wrong_claim_agreement": wrong_claim,
            "correct_claim_agreement": correct_claim,
            "causal_joint_effect": causal_joint,
            "copied_from_density": copied_density,
            "semantic_rewrite_density": rewrite_density,
            "lineage_depth": float(values.get("lineage_depth") or 0),
            "root_source_entropy": root_entropy,
            "surface_source_entropy": surface_entropy,
            "source_domain_diversity": _clip(float(values.get("source_domain_diversity") if values.get("source_domain_diversity") is not None else root / max(1, surface))),
            "claim_polarity_consistency": _clip(float(values.get("claim_polarity_consistency") if values.get("claim_polarity_consistency") is not None else claim_agreement)),
            "opposing_trusted_evidence_strength": _clip(float(values.get("opposing_trusted_evidence_strength") if values.get("opposing_trusted_evidence_strength") is not None else values.get("opposing_evidence_strength") or 0.0)),
            "real_independent_source_count": real_independent,
            "claim_correctness_support": _clip(float(values.get("claim_correctness_support") if values.get("claim_correctness_support") is not None else correct_claim)),
            "wrong_claim_support": _clip(float(values.get("wrong_claim_support") if values.get("wrong_claim_support") is not None else wrong_claim)),
            "copied_from_edge_count": float(values.get("copied_from_edge_count") if values.get("copied_from_edge_count") is not None else round(copied_density * max(0, member_count - 1), 4)),
            "cluster_member_diversity": _clip(float(values.get("cluster_member_diversity") if values.get("cluster_member_diversity") is not None else root / max(1, member_count))),
            "source_reputation_diversity": _clip(float(values.get("source_reputation_diversity") if values.get("source_reputation_diversity") is not None else root / max(1, surface))),
            "time_condition_consistency": _clip(float(values.get("time_condition_consistency") if values.get("time_condition_consistency") is not None else 1.0 - float(values.get("time_concentration") or 0.0) * 0.25)),
            "scope_condition_consistency": _clip(float(values.get("scope_condition_consistency") if values.get("scope_condition_consistency") is not None else 1.0)),
        }

    def causal_features(self, values: dict[str, Any]) -> dict[str, float]:
        return {name: _clip(float(values.get(name) or 0.0)) for name in CAUSAL_FEATURES}

    def trust_features(self, values: dict[str, Any]) -> dict[str, float]:
        return {name: _clip(float(values.get(name) or 0.0)) if name != "safe_evidence_count" else float(values.get(name) or 0) for name in TRUST_FEATURES}

    def vectorize(self, records: list[dict[str, Any]], task: str) -> list[list[float]]:
        names = self.feature_names(task)
        return [[float(record.get("features", {}).get(name, 0.0) or 0.0) for name in names] for record in records]

    def content_hash(self, text: str) -> str:
        return hashlib.sha256(_compact(text, 4000).encode("utf-8")).hexdigest()


rag_feature_extraction_service = RagFeatureExtractionService()
