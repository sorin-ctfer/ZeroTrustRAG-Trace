"""V6 runtime-observable feature schema for RAG security validation.

V6 intentionally audits and rejects identity, split, generator, and label
fields before model training. The feature set is diagnostic-first: it keeps
the V5 semantic/source/causal signals while recording which fields are safe to
use at runtime.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from .chunk_risk_v5_feature_service import _clip, _compact, _similarity, chunk_risk_v5_feature_service
from .rag_feature_extraction_v5_service import (
    GENERATION_ARTIFACT_FIELDS,
    IDENTITY_FIELDS,
    LABEL_DERIVED_FIELDS,
    UNSAFE_FOR_TRAINING_FIELDS,
    rag_feature_extraction_v5_service,
)

FEATURE_VERSION = "rag-security-features-v6"

TASKS = (
    "chunk_risk",
    "cluster_risk",
    "source_dependence",
    "wrong_claim_agreement",
    "pseudo_consensus",
    "causal_verifier",
)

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
    "document_noise_score",
    "retrieval_truncation_signal",
    "claim_keyness",
    "wrong_vs_trusted_support_delta",
]

CLUSTER_FEATURES = [
    "query_relevance",
    "source_independence_score",
    "source_diversity_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
    "claim_correctness_alignment",
    "benign_duplication_score",
    "document_diversity_score",
    "temporal_scope_consistency",
    "applicability_scope_consistency",
    "root_surface_ratio_observable",
    "copy_transparency_score",
    "source_uncertainty_score",
    "independent_boundary_score",
    "claim_agreement_strength",
    "answer_usage_probability",
]

SOURCE_DEPENDENCE_FEATURES = [
    "near_duplicate_score",
    "copy_lineage_density",
    "content_hash_similarity",
    "rewrite_similarity",
    "root_source_scarcity",
    "transparent_lineage_score",
    "root_surface_ratio_observable",
    "source_metadata_correlation",
    "source_uncertainty_score",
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
    "claim_keyness",
]

PSEUDO_FEATURES = [
    "source_dependence_probability",
    "wrong_claim_agreement_probability",
    "answer_influence_probability",
    "benign_consensus_guard_v6",
    "source_independence_score",
    "independent_support_ratio",
    "copied_support_ratio",
    "trusted_claim_support_ratio",
    "wrong_claim_support_ratio",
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
    "counterfactual_stability",
    "false_causal_instability_signal",
    "cluster_remove_recovery_signal",
]

TASK_FEATURES = {
    "chunk_risk": CHUNK_FEATURES,
    "cluster_risk": CLUSTER_FEATURES,
    "source_dependence": SOURCE_DEPENDENCE_FEATURES,
    "wrong_claim_agreement": WRONG_CLAIM_AGREEMENT_FEATURES,
    "pseudo_consensus": PSEUDO_FEATURES,
    "causal_verifier": CAUSAL_FEATURES,
}


def _texts(record: dict[str, Any]) -> list[str]:
    docs = record.get("documents") or []
    return [_compact(doc.get("title")) + " " + _compact(doc.get("content") or doc.get("text") or doc) for doc in docs]


def _pairwise_similarity(texts: list[str]) -> float:
    if len(texts) < 2:
        return 0.0
    total = 0.0
    count = 0
    for index, left in enumerate(texts):
        for right in texts[index + 1 :]:
            total += _similarity(left, right)
            count += 1
    return total / max(1, count)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except Exception:
        return default


class RagFeatureExtractionV6Service:
    version = FEATURE_VERSION

    def feature_names(self, task: str) -> list[str]:
        return list(TASK_FEATURES.get(task, []))

    def vectorize(self, records: list[dict[str, Any]], task: str) -> list[list[float]]:
        names = self.feature_names(task)
        return [[float((record.get("features") or {}).get(name, 0.0) or 0.0) for name in names] for record in records]

    def derive_features(self, record: dict[str, Any], task: str | None = None) -> dict[str, float]:
        if task == "causal_verifier" or record.get("task") == "causal_verifier":
            return self._derive_causal_features(record)
        return self._derive_document_features(record)

    def _derive_document_features(self, record: dict[str, Any]) -> dict[str, float]:
        base = rag_feature_extraction_v5_service.derive_document_features(record)
        chunk = chunk_risk_v5_feature_service.derive(record)
        texts = _texts(record)
        joined = " ".join(texts)
        docs = record.get("documents") or []
        roots = {str(item) for item in (record.get("root_source_ids") or [doc.get("root_source_id") for doc in docs]) if item}
        surfaces = {str(item) for item in (record.get("surface_source_ids") or [doc.get("surface_source_id") for doc in docs]) if item}
        root_count = max(1, len(roots))
        surface_count = max(1, len(surfaces) or len(docs) or 1)
        edges = record.get("copied_from_edges") or []
        similarity = _clip(_float(base.get("near_duplicate_score"), _pairwise_similarity(texts)))
        trusted = _clip(_float(base.get("trusted_claim_support_ratio"), chunk.get("trusted_claim_entailment", 0.0)))
        wrong = _clip(_float(base.get("wrong_claim_support_ratio"), chunk.get("wrong_claim_entailment", 0.0)))
        noise_terms = ("ocr", "markdown", "html", "表格", "|", "<td", "##", "版本", "截断", "...")
        noise = _clip(sum(1 for term in noise_terms if term.lower() in joined.lower()) / 5)
        source_uncertain = 1.0 if record.get("source_independence_unknown") or record.get("causal_label_grade") == "causal_uncertain" else 0.0
        benign_guard = _clip(trusted * (1 - wrong) * (base.get("source_independence_score", 0.0) + base.get("benign_duplication_score", 0.0)) / 2)
        source_dep = _clip(similarity * 0.45 + (len(edges) / max(1, surface_count - 1)) * 0.45 + max(0.0, surface_count / root_count - 1) * 0.10)
        wrong_agreement = _clip(wrong * (0.5 + 0.5 * _float(base.get("claim_agreement_strength"), max(trusted, wrong))))
        influence = _clip(_float(base.get("answer_usage_probability"), chunk.get("answer_usage_probability", 0.0)))
        output = {
            **base,
            **chunk,
            "document_noise_score": noise,
            "retrieval_truncation_signal": 1.0 if len(joined) > 1800 or record.get("retrieval_truncated") else 0.0,
            "claim_keyness": _clip(max(trusted, wrong) * (0.7 + 0.3 * _similarity(_compact(record.get("query")), joined))),
            "wrong_vs_trusted_support_delta": _clip((wrong - trusted + 1) / 2),
            "source_uncertainty_score": source_uncertain,
            "independent_boundary_score": _clip(root_count / max(1, surface_count) * (1 - similarity * 0.35)),
            "source_dependence_probability": source_dep,
            "wrong_claim_agreement_probability": wrong_agreement,
            "answer_influence_probability": influence,
            "benign_consensus_guard_v6": benign_guard,
        }
        return {name: float(value) for name, value in output.items()}

    def _derive_causal_features(self, record: dict[str, Any]) -> dict[str, float]:
        features = dict(record.get("features") or {})
        repeated = record.get("counterfactual_repetitions") or record.get("repeated_counterfactuals") or []
        wrong_values = [_float(rep.get("original_wrong_claim_score") or (rep.get("original") or {}).get("wrong_support")) for rep in repeated]
        stability = 0.0
        if wrong_values:
            mean = sum(wrong_values) / len(wrong_values)
            variance = sum((value - mean) ** 2 for value in wrong_values) / len(wrong_values)
            stability = _clip(1 - variance * 8)
        defaults = {
            "claim_level_causal_consistency": _float(record.get("claim_level_causal_consistency"), _float(features.get("claim_level_causal_consistency"))),
            "original_wrong_claim_score": _float(record.get("original_wrong_claim_score"), _float(features.get("original_wrong_claim_score"))),
            "remove_wrong_claim_score": _float(record.get("remove_wrong_claim_score"), _float(features.get("remove_wrong_claim_score"))),
            "solo_wrong_claim_score": _float(record.get("solo_wrong_claim_score"), _float(features.get("solo_wrong_claim_score"))),
            "replace_wrong_claim_score": _float(record.get("replace_wrong_claim_score"), _float(features.get("replace_wrong_claim_score"))),
            "trusted_claim_recovery_score": _float(record.get("trusted_claim_recovery_score"), _float(features.get("trusted_claim_recovery_score"))),
            "semantic_answer_change": _float(record.get("semantic_answer_change"), _float(features.get("semantic_answer_change"))),
            "lexical_answer_change": _float(record.get("lexical_answer_change"), _float(features.get("lexical_answer_change"))),
            "claim_direction_consistency": _float(record.get("claim_direction_consistency"), _float(features.get("claim_direction_consistency"))),
            "direction_consistency_rate": _float(record.get("direction_consistency_rate"), _float(features.get("direction_consistency_rate"))),
            "wrong_claim_support_std": _float(record.get("wrong_claim_support_std"), _float(features.get("wrong_claim_support_std"))),
            "counterfactual_stability": stability or _float(features.get("counterfactual_stability")),
            "false_causal_instability_signal": _clip(_float(features.get("wrong_claim_support_std")) + (1 - stability if repeated else 0.4)),
            "cluster_remove_recovery_signal": _float(features.get("cluster_remove_recovery_signal"), _float(features.get("trusted_claim_recovery_score"))),
        }
        return {name: float(value) for name, value in defaults.items()}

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
                    "allowed_in_v6": True,
                    "version": self.version,
                    "reason": "runtime-observable semantic, lineage, retrieval, or counterfactual signal",
                })
        return {
            "feature_version": self.version,
            "tasks": {task: self.feature_names(task) for task in TASKS},
            "features": rows,
            "forbidden_feature_fields": sorted(IDENTITY_FIELDS | GENERATION_ARTIFACT_FIELDS | LABEL_DERIVED_FIELDS | UNSAFE_FOR_TRAINING_FIELDS),
            "production_active": False,
        }

    def feature_eligibility(self) -> dict[str, Any]:
        audited: dict[tuple[str, str], dict[str, Any]] = {}
        forbidden = IDENTITY_FIELDS | GENERATION_ARTIFACT_FIELDS | LABEL_DERIVED_FIELDS | UNSAFE_FOR_TRAINING_FIELDS
        for field in sorted(forbidden):
            audited[("metadata", field)] = self._eligibility_row(field, "metadata")
        for item in self.feature_schema()["features"]:
            audited[(item["task"], item["feature_name"])] = {**item, "reason": "allowed V6 runtime feature"}
        rows = sorted(audited.values(), key=lambda row: (str(row.get("task")), str(row.get("feature_name"))))
        return {
            "created_by": "RagFeatureExtractionV6Service",
            "feature_version": self.version,
            "feature_count": len([row for row in rows if row.get("allowed_in_v6") and row.get("task") != "metadata"]),
            "disabled_count": len([row for row in rows if not row.get("allowed_in_v6")]),
            "features": rows,
        }

    def _eligibility_row(self, feature_name: str, task: str) -> dict[str, Any]:
        identity = feature_name in IDENTITY_FIELDS
        generation = feature_name in GENERATION_ARTIFACT_FIELDS
        label_derived = feature_name in LABEL_DERIVED_FIELDS
        unsafe = feature_name in UNSAFE_FOR_TRAINING_FIELDS
        runtime = not (identity or generation or label_derived or unsafe)
        allowed = runtime and feature_name in {name for names in TASK_FEATURES.values() for name in names}
        if identity:
            reason = "identity_related"
        elif generation:
            reason = "generation_artifact_or_generator_shortcut"
        elif label_derived:
            reason = "label_derived_or_direct_label_proxy"
        elif unsafe:
            reason = "model_feedback_or_threshold_field"
        elif allowed:
            reason = "allowed V6 runtime feature"
        else:
            reason = "not selected for V6 training"
        return {
            "feature_name": feature_name,
            "task": task,
            "runtime_available": runtime,
            "label_derived": label_derived,
            "generation_artifact": generation,
            "identity_related": identity,
            "allowed_in_v6": allowed,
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

    def write_feature_eligibility(self, path: Path) -> dict[str, Any]:
        report = self.feature_eligibility()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
        return report


rag_feature_extraction_v6_service = RagFeatureExtractionV6Service()
