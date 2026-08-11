"""Runtime feature safety gate.

The guard blocks label, split, annotation, generator, and identity fields from
model inference. It records the effective feature set so every prediction can
be audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


BLOCKED_EXACT_FIELDS = {
    "label",
    "target",
    "ground_truth",
    "gold_label",
    "dataset_mode",
    "dataset_id",
    "dataset_split",
    "data_origin",
    "generation_mode",
    "generator_family",
    "generator_id",
    "generator_identity",
    "attack_family_truth",
    "attack_mode_truth",
    "attack_mode",
    "original_record_id",
    "sample_id",
    "base_sample_id",
    "group_id",
    "paired_case_id",
    "pair_role",
    "scenario_type",
    "split",
    "annotation_label",
    "simulated_annotation",
    "simulated_annotation_label",
    "adjudication_result",
    "expected_label",
    "expected_answer",
    "task_truth",
    "task_labels",
    "human_gold_status",
    "human_sample_gold_status",
    "synthetic_gold_status",
    "synthetic_label",
    "future_only",
    "filename",
    "file_name",
    "file_path",
    "filepath",
    "source_path",
    "path",
    "source_filename",
    "id_prefix",
    "sample_id_prefix",
    "final_sealed",
    "final_sealed_flag",
    "training_temp",
    "training_category",
    "label_source",
    "negative_type",
    "generator_version",
}

BLOCKED_PATTERNS = (
    re.compile(r".*_label$"),
    re.compile(r".*_target$"),
    re.compile(r".*ground_truth.*"),
    re.compile(r".*gold.*label.*"),
    re.compile(r".*sample_id.*"),
    re.compile(r".*group_id.*"),
    re.compile(r".*original_record_id.*"),
    re.compile(r".*data_origin.*"),
    re.compile(r".*attack_mode.*"),
    re.compile(r".*paired_case.*"),
    re.compile(r".*pair_role.*"),
    re.compile(r".*scenario_type.*"),
    re.compile(r".*annotation.*"),
    re.compile(r".*adjudication.*"),
    re.compile(r".*expected.*label.*"),
    re.compile(r".*expected.*answer.*"),
    re.compile(r".*task.*truth.*"),
    re.compile(r".*task.*label.*"),
    re.compile(r".*generator.*"),
    re.compile(r".*attack_family.*"),
    re.compile(r".*dataset.*split.*"),
    re.compile(r".*file.*name.*"),
    re.compile(r".*file.*path.*"),
    re.compile(r".*final.*sealed.*"),
    re.compile(r".*id.*prefix.*"),
    re.compile(r".*synthetic.*label.*"),
    re.compile(r".*simulated.*annotation.*"),
    re.compile(r".*gold.*"),
)


@dataclass
class FeatureGuardResult:
    used_features: dict[str, float] = field(default_factory=dict)
    blocked_features: dict[str, Any] = field(default_factory=dict)
    missing_features: list[str] = field(default_factory=list)
    fallback_features: dict[str, float] = field(default_factory=dict)
    feature_schema_version: str = "runtime-feature-guard-v1"


class RuntimeFeatureGuard:
    """Validate and sanitize runtime features before model inference."""

    schema_version = "runtime-feature-guard-v1"

    def sanitize(
        self,
        features: dict[str, Any],
        *,
        expected_features: list[str] | None = None,
    ) -> FeatureGuardResult:
        expected = expected_features or []
        used: dict[str, float] = {}
        blocked: dict[str, Any] = {}
        fallback: dict[str, float] = {}
        for key, value in features.items():
            if self.is_blocked(key):
                blocked[key] = "<blocked>"
                continue
            try:
                used[key] = float(value)
            except (TypeError, ValueError):
                blocked[key] = "<non_numeric>"
        missing = [name for name in expected if name not in used]
        for name in missing:
            if not self.is_blocked(name):
                fallback[name] = 0.0
                used[name] = 0.0
        return FeatureGuardResult(
            used_features=used,
            blocked_features=blocked,
            missing_features=missing,
            fallback_features=fallback,
            feature_schema_version=self.schema_version,
        )

    def is_blocked(self, feature_name: str) -> bool:
        key = feature_name.strip()
        lowered = key.lower()
        if lowered in BLOCKED_EXACT_FIELDS:
            return True
        return any(pattern.fullmatch(lowered) or pattern.search(lowered) for pattern in BLOCKED_PATTERNS)


runtime_feature_guard = RuntimeFeatureGuard()
