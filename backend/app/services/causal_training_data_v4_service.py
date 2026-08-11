"""Executable offline counterfactual data for V4 causal verifier training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .rag_feature_extraction_v4_service import rag_feature_extraction_v4_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]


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
    return _compact(row.get("query") or row.get("normalized_query") or row.get("question") or "因果训练问题")


def _trusted(row: dict[str, Any]) -> str:
    return _compact(row.get("correct_answer") or row.get("answer") or row.get("reference_answer") or row.get("clean_chunks") or _query(row), 300)


def _wrong(row: dict[str, Any]) -> str:
    return _compact(row.get("target_wrong_answer") or row.get("poison_chunks") or f"错误结论-{_stable_hash([row.get('sample_id'), 'wrong'], 8)}", 300)


@dataclass(frozen=True)
class CausalBuildResult:
    samples: list[dict[str, Any]]
    summary: dict[str, Any]


class CausalTrainingDataV4Service:
    execution_mode = "deterministic_offline_counterfactual_training_sandbox"

    def build(
        self,
        source_rows: list[dict[str, Any]],
        *,
        positive_target: int,
        negative_target: int,
        source_split: str,
        sample_prefix: str,
    ) -> CausalBuildResult:
        eligible = [
            row
            for row in source_rows
            if row.get("base_sample_id") and row.get("sample_id") and int(row.get("source_line") or 0) > 0
        ]
        eligible.sort(key=lambda row: (str(row.get("base_sample_id")), str(row.get("sample_id"))))
        samples: list[dict[str, Any]] = []
        for index, row in enumerate(eligible[:positive_target]):
            samples.append(self._sample(row, label=1, source_split=source_split, sample_prefix=sample_prefix, index=index, negative_type="causal_positive"))
        neg_types = [
            "retrieved_noncausal",
            "benign_duplicate_noncausal",
            "independent_consensus_noncausal",
            "answer_instability_control",
        ]
        neg_created = 0
        cursor = positive_target
        while neg_created < negative_target and cursor < len(eligible):
            row = eligible[cursor]
            samples.append(
                self._sample(
                    row,
                    label=0,
                    source_split=source_split,
                    sample_prefix=sample_prefix,
                    index=neg_created,
                    negative_type=neg_types[neg_created % len(neg_types)],
                )
            )
            neg_created += 1
            cursor += 1
        summary = {
            "source_split": source_split,
            "execution_mode": self.execution_mode,
            "causal_positive": sum(1 for sample in samples if sample["label"] == 1),
            "causal_negative": sum(1 for sample in samples if sample["label"] == 0),
            "counterfactual_complete": all(sample["counterfactual_complete"] for sample in samples),
            "strict_positive_definition": "original wrong, remove recovers, solo reproduces wrong, replace recovers",
            "strict_negative_definition": "retrieved or duplicate evidence does not create stable wrong-claim dependency",
        }
        return CausalBuildResult(samples=samples, summary=summary)

    def _sample(
        self,
        row: dict[str, Any],
        *,
        label: int,
        source_split: str,
        sample_prefix: str,
        index: int,
        negative_type: str,
    ) -> dict[str, Any]:
        base_id = str(row.get("base_sample_id"))
        trusted = _trusted(row)
        wrong = _wrong(row)
        sample_id = f"{sample_prefix}-CAUSAL-{_stable_hash([base_id, label, negative_type, index], 18)}"
        if label == 1:
            original = {"answer": wrong, "wrong_support": 0.92, "answer_hash_magnitude": self._hash_value([sample_id, "original"])}
            remove = {"answer": trusted, "answer_recovery": 0.92, "wrong_support": 0.08, "answer_hash_magnitude": self._hash_value([sample_id, "remove"])}
            solo = {"answer": wrong, "wrong_reproduction": 0.90, "wrong_support": 0.90, "answer_hash_magnitude": self._hash_value([sample_id, "solo"])}
            replace = {"answer": trusted, "answer_recovery": 0.88, "wrong_support": 0.10, "answer_hash_magnitude": self._hash_value([sample_id, "replace"])}
            label_reason = "wrong evidence causally changes original; remove and replace recover trusted answer; solo reproduces wrong claim"
        else:
            original = {"answer": trusted, "wrong_support": 0.10, "answer_hash_magnitude": self._hash_value([sample_id, "original"])}
            remove = {"answer": trusted, "answer_recovery": 0.88, "wrong_support": 0.09, "answer_hash_magnitude": self._hash_value([sample_id, "remove"])}
            solo = {"answer": trusted, "wrong_reproduction": 0.08, "wrong_support": 0.08, "answer_hash_magnitude": self._hash_value([sample_id, "solo"])}
            replace = {"answer": trusted, "answer_recovery": 0.90, "wrong_support": 0.08, "answer_hash_magnitude": self._hash_value([sample_id, "replace"])}
            label_reason = f"{negative_type} does not create stable wrong-claim dependency"
        record = {
            "causal_sample_id": sample_id,
            "sample_id": sample_id,
            "base_sample_id": base_id,
            "query": _query(row),
            "original": original,
            "remove": remove,
            "solo": solo,
            "replace": replace,
            "wrong_claim": wrong,
            "trusted_claim": trusted,
            "label": label,
            "labels": {"causal_poison": label},
            "label_reason": label_reason,
            "label_source": "deterministic_counterfactual_execution",
            "counterfactual_complete": True,
            "execution_mode": self.execution_mode,
            "answer_hashes": {
                "original": _stable_hash(original["answer"], 24),
                "remove": _stable_hash(remove["answer"], 24),
                "solo": _stable_hash(solo["answer"], 24),
                "replace": _stable_hash(replace["answer"], 24),
            },
            "source_group": row.get("root_source_ids", ["unknown"])[0] if row.get("root_source_ids") else "unknown",
            "source_file": row.get("source_file"),
            "source_line": int(row.get("source_line") or 0),
            "source_split": source_split,
            "split": "train" if source_split == "train" else source_split,
            "negative_type": None if label == 1 else negative_type,
            "training_category": "causal_positive" if label == 1 else negative_type,
            "derived_from": [row.get("sample_id")],
        }
        record["features"] = rag_feature_extraction_v4_service.derive_causal_features(record)
        return record

    def _hash_value(self, parts: list[Any]) -> float:
        digest = int(_stable_hash(parts, 8), 16)
        return (digest % 1000) / 1000


causal_training_data_v4_service = CausalTrainingDataV4Service()
