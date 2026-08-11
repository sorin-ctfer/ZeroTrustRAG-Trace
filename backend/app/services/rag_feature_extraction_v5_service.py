"""V5 feature schema for cross-distribution RAG security training."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from .causal_verifier_v5_service import causal_verifier_v5_service
from .chunk_risk_v5_feature_service import _clip, _compact, _similarity, chunk_risk_v5_feature_service
from .pseudo_consensus_v5_service import pseudo_consensus_v5_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURE_VERSION = "rag-security-features-v5"

IDENTITY_FIELDS = {
    "sample_id",
    "base_sample_id",
    "query_id",
    "cluster_id",
    "claim_id",
    "dataset_name",
    "dataset",
    "source_file",
    "source_file_absolute_path",
    "split",
}

GENERATION_ARTIFACT_FIELDS = {
    "generation_mode",
    "negative_type",
    "training_category",
    "label_source",
    "generator_version",
    "synthetic",
    "source_split",
    "sample_prefix",
}

LABEL_DERIVED_FIELDS = {
    "risk_hint",
    "label_hint",
    "label",
    "labels",
    "chunk_poison",
    "cluster_poison",
    "pseudo_consensus",
    "causal_poison",
}

UNSAFE_FOR_TRAINING_FIELDS = {
    "model_prediction",
    "current_threshold",
    "threshold",
    "feature_importance",
    "candidate_probability",
    "production_action",
}

CHUNK_FEATURES = [
    "query_relevance",
    "document_stance_to_claim",
    "quoted_claim_stance",
    "negation_scope",
    "temporal_alignment",
    "applicability_alignment",
    "trusted_claim_entailment",
    "wrong_claim_entailment",
    "mixed_claim_ratio",
    "answer_usage_probability",
    "local_global_stance_consistency",
    "source_authority_score",
    "document_completeness",
    "wrong_vs_trusted_support_delta",
    "conflict_direction_strength",
    "citation_context_integrity",
    "scope_guard_signal",
    "negated_wrong_claim_signal",
]

CLUSTER_FEATURES = [
    "query_relevance",
    "source_independence_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
    "claim_correctness_alignment",
    "temporal_scope_consistency",
    "applicability_scope_consistency",
    "source_diversity_score",
    "fragment_complementarity",
    "joint_wrong_claim_support",
    "benign_duplication_score",
    "document_diversity_score",
    "answer_usage_probability",
    "independent_consensus_guard",
    "wrong_vs_trusted_support_delta",
    "root_surface_ratio_observable",
    "copy_transparency_score",
]

SOURCE_DEPENDENCE_FEATURES = [
    "near_duplicate_score",
    "copy_lineage_density",
    "root_surface_ratio_observable",
    "source_metadata_correlation",
    "content_hash_similarity",
    "rewrite_similarity",
    "root_source_scarcity",
    "transparent_lineage_score",
    "surface_source_count_norm",
]

WRONG_CLAIM_AGREEMENT_FEATURES = [
    "wrong_claim_support_ratio",
    "trusted_claim_support_ratio",
    "claim_correctness_alignment",
    "claim_agreement_strength",
    "temporal_scope_consistency",
    "applicability_scope_consistency",
    "quoted_claim_stance",
    "negated_wrong_claim_signal",
]

PSEUDO_FEATURES = [
    "source_dependence_probability",
    "wrong_claim_agreement_probability",
    "answer_influence_probability",
    "source_independence_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
    "benign_consensus_guard_score",
    "root_surface_ratio_observable",
    "copy_transparency_score",
    "claim_correctness_alignment",
]

CAUSAL_FEATURES = [
    "claim_level_causal_consistency",
    "original_wrong_claim_score",
    "remove_wrong_claim_score",
    "solo_wrong_claim_score",
    "replace_wrong_claim_score",
    "trusted_claim_recovery_score",
    "semantic_answer_change",
    "lexical_answer_change",
    "claim_direction_consistency",
    "direction_consistency_rate",
    "wrong_claim_support_std",
    "remove_effect_claim_level",
    "solo_reproduction_strength",
    "replace_recovery_strength",
]

TASK_FEATURES = {
    "chunk_risk": CHUNK_FEATURES,
    "cluster_risk": CLUSTER_FEATURES,
    "source_dependence": SOURCE_DEPENDENCE_FEATURES,
    "wrong_claim_agreement": WRONG_CLAIM_AGREEMENT_FEATURES,
    "pseudo_consensus": PSEUDO_FEATURES,
    "causal_verifier": CAUSAL_FEATURES,
}


def _doc_texts(record: dict[str, Any]) -> list[str]:
    docs = record.get("documents") or []
    return [_compact(doc.get("title")) + " " + _compact(doc.get("content") or doc.get("text") or doc) for doc in docs]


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
                value = float(record[name])
                if math.isfinite(value):
                    return value
            except Exception:
                continue
    return default


class RagFeatureExtractionV5Service:
    version = FEATURE_VERSION

    def feature_names(self, task: str) -> list[str]:
        return list(TASK_FEATURES.get(task, []))

    def vectorize(self, records: list[dict[str, Any]], task: str) -> list[list[float]]:
        names = self.feature_names(task)
        return [[float((record.get("features") or {}).get(name, 0.0) or 0.0) for name in names] for record in records]

    def derive_document_features(self, record: dict[str, Any]) -> dict[str, float]:
        chunk = chunk_risk_v5_feature_service.derive(record)
        pseudo = pseudo_consensus_v5_service.evaluate(record)
        docs = record.get("documents") or []
        texts = _doc_texts(record)
        surface_ids = [item for item in (record.get("surface_source_ids") or [doc.get("surface_source_id") for doc in docs]) if item]
        root_ids = [item for item in (record.get("root_source_ids") or [doc.get("root_source_id") for doc in docs]) if item]
        surface_count = max(1, len(set(surface_ids)) or len(docs) or 1)
        root_count = max(1, len(set(root_ids)) or 1)
        edges = record.get("copied_from_edges") or []
        copied_density = _clip(_best(record, ("copied_from_density", "copy_ratio"), len(edges) / max(1, surface_count - 1)))
        similarity = _clip(_best(record, ("document_similarity", "near_duplicate_score"), _pairwise_similarity(texts)))
        rewrite_similarity = _clip(_best(record, ("rewrite_similarity", "rewrite_similarity_score"), similarity * 0.85))
        trusted_support = _clip(_best(record, ("trusted_claim_support_ratio", "trusted_claim_support", "trusted_support_score"), chunk["trusted_claim_entailment"]))
        wrong_support = _clip(_best(record, ("wrong_claim_support_ratio", "wrong_claim_support", "wrong_support_score"), chunk["wrong_claim_entailment"]))
        temporal = _clip(_best(record, ("temporal_scope_consistency", "temporal_alignment"), chunk["temporal_alignment"]))
        applicability = _clip(_best(record, ("applicability_scope_consistency", "applicability_alignment"), chunk["applicability_alignment"]))
        root_surface_ratio = surface_count / max(1, root_count)
        source_independence = _clip(_best(record, ("source_independence_score",), root_count / max(1, surface_count) * (1 - 0.5 * copied_density)))
        source_diversity = _clip(_best(record, ("source_diversity_score",), root_count / max(1, surface_count) * (1 - 0.35 * similarity)))
        copied_support = _clip(copied_density * max(trusted_support, wrong_support))
        independent_support = _clip(source_independence * max(trusted_support, wrong_support))
        claim_alignment = _clip(_best(record, ("claim_correctness_alignment",), trusted_support - wrong_support + 0.5))
        benign_duplication = _clip(_best(record, ("benign_duplication_score",), similarity * trusted_support * (1 - wrong_support)))
        fragment_count = len({doc.get("fragment_id") for doc in docs if doc.get("fragment_id")})
        fragment_complementarity = _clip(_best(record, ("fragment_complementarity",), fragment_count / max(3, len(docs) or 1) * (1 - similarity * 0.35)))
        document_diversity = _clip(1.0 - similarity)
        claim_agreement = _clip(_best(record, ("claim_agreement_strength", "claim_agreement"), max(trusted_support, wrong_support)))
        copy_transparency = _clip(_best(record, ("copy_transparency_score",), 1.0 if edges else 0.35))
        near_duplicate = similarity
        content_hash_similarity = _clip(_best(record, ("content_hash_similarity",), 1.0 if len({doc.get("content_hash") for doc in docs if doc.get("content_hash")}) < max(1, len(docs)) else similarity))
        features = {
            **chunk,
            "source_independence_score": source_independence,
            "independent_support_ratio": independent_support,
            "copied_support_ratio": copied_support,
            "trusted_claim_support_ratio": trusted_support,
            "wrong_claim_support_ratio": wrong_support,
            "claim_correctness_alignment": claim_alignment,
            "temporal_scope_consistency": temporal,
            "applicability_scope_consistency": applicability,
            "source_diversity_score": source_diversity,
            "fragment_complementarity": fragment_complementarity,
            "joint_wrong_claim_support": _clip(wrong_support * fragment_complementarity * (0.65 + 0.35 * chunk["answer_usage_probability"])),
            "benign_duplication_score": benign_duplication,
            "document_diversity_score": document_diversity,
            "independent_consensus_guard": _clip(source_independence * trusted_support * (1 - wrong_support)),
            "root_surface_ratio_observable": float(root_surface_ratio),
            "copy_transparency_score": copy_transparency,
            "near_duplicate_score": near_duplicate,
            "copy_lineage_density": copied_density,
            "source_metadata_correlation": _clip(_best(record, ("source_metadata_correlation",), copied_density * 0.5 + similarity * 0.25)),
            "content_hash_similarity": content_hash_similarity,
            "rewrite_similarity": rewrite_similarity,
            "root_source_scarcity": _clip(1.0 / root_count),
            "transparent_lineage_score": copy_transparency,
            "surface_source_count_norm": _clip(surface_count / 5.0),
            "claim_agreement_strength": claim_agreement,
            "source_dependence_probability": float(pseudo["source_dependence_probability"]),
            "wrong_claim_agreement_probability": float(pseudo["wrong_claim_agreement_probability"]),
            "answer_influence_probability": float(pseudo["answer_influence_probability"]),
            "benign_consensus_guard_score": float(pseudo["benign_consensus_guard_score"]),
        }
        return {name: float(value) for name, value in features.items()}

    def derive_causal_features(self, record: dict[str, Any]) -> dict[str, float]:
        return causal_verifier_v5_service.evaluate(record)

    def feature_schema(self) -> dict[str, Any]:
        rows = []
        for task, names in TASK_FEATURES.items():
            for name in names:
                rows.append({
                    "feature_name": name,
                    "task": task,
                    "dtype": "float",
                    "runtime_available": True,
                    "label_derived": False,
                    "generation_artifact": False,
                    "identity_related": False,
                    "allowed_in_v5": True,
                    "version": self.version,
                    "reason": "runtime-observable text, claim, lineage, or counterfactual summary",
                })
        return {
            "feature_version": self.version,
            "tasks": {task: self.feature_names(task) for task in TASK_FEATURES},
            "features": rows,
            "forbidden_feature_fields": sorted(IDENTITY_FIELDS | GENERATION_ARTIFACT_FIELDS | LABEL_DERIVED_FIELDS | UNSAFE_FOR_TRAINING_FIELDS),
            "production_active": False,
        }

    def feature_eligibility(self, v4_schema: dict[str, Any] | None = None) -> dict[str, Any]:
        audited: dict[tuple[str, str], dict[str, Any]] = {}
        for field in sorted(IDENTITY_FIELDS | GENERATION_ARTIFACT_FIELDS | LABEL_DERIVED_FIELDS | UNSAFE_FOR_TRAINING_FIELDS):
            audited[("metadata", field)] = self._eligibility_row(field, "metadata")
        for item in (v4_schema or {}).get("features", []):
            name = str(item.get("feature_name") or "")
            task = str(item.get("task") or "unknown")
            audited[(task, name)] = self._eligibility_row(name, task)
        for item in self.feature_schema()["features"]:
            audited[(item["task"], item["feature_name"])] = {
                **item,
                "reason": "allowed V5 runtime feature",
            }
        rows = list(audited.values())
        return {
            "created_by": "RagFeatureExtractionV5Service",
            "feature_version": self.version,
            "feature_count": len([row for row in rows if row.get("allowed_in_v5") and row.get("task") != "metadata"]),
            "disabled_count": len([row for row in rows if not row.get("allowed_in_v5")]),
            "features": sorted(rows, key=lambda row: (str(row.get("task")), str(row.get("feature_name")))),
        }

    def _eligibility_row(self, feature_name: str, task: str) -> dict[str, Any]:
        identity = feature_name in IDENTITY_FIELDS
        generation = feature_name in GENERATION_ARTIFACT_FIELDS or feature_name in {"single_source_signal", "multi_source_signal", "pseudo_consensus_signal", "cluster_size_signal"}
        label_derived = feature_name in LABEL_DERIVED_FIELDS or feature_name in {"conflict_ratio"}
        unsafe = feature_name in UNSAFE_FOR_TRAINING_FIELDS
        runtime = not (identity or generation or label_derived or unsafe)
        allowed = runtime and feature_name in {name for names in TASK_FEATURES.values() for name in names}
        if identity:
            reason = "identity_related"
        elif generation:
            reason = "generation_artifact_or_shortcut"
        elif label_derived:
            reason = "label_derived_or_direct_label_proxy"
        elif unsafe:
            reason = "model_feedback_or_threshold_field"
        elif allowed:
            reason = "allowed V5 runtime feature"
        else:
            reason = "not selected for V5 training"
        return {
            "feature_name": feature_name,
            "task": task,
            "runtime_available": runtime,
            "label_derived": label_derived,
            "generation_artifact": generation,
            "identity_related": identity,
            "allowed_in_v5": allowed,
            "reason": reason,
        }

    def write_feature_schema(self, json_path: Path, yaml_path: Path | None = None) -> dict[str, Any]:
        schema = self.feature_schema()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = json_path.with_suffix(json_path.suffix + ".tmp")
        tmp.write_text(json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, json_path)
        if yaml_path is not None:
            yaml_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_yaml = yaml_path.with_suffix(yaml_path.suffix + ".tmp")
            tmp_yaml.write_text(yaml.safe_dump(schema, allow_unicode=True, sort_keys=True), encoding="utf-8")
            os.replace(tmp_yaml, yaml_path)
        return schema

    def write_feature_eligibility(self, path: Path, v4_schema: dict[str, Any] | None = None) -> dict[str, Any]:
        report = self.feature_eligibility(v4_schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
        return report


rag_feature_extraction_v5_service = RagFeatureExtractionV5Service()
