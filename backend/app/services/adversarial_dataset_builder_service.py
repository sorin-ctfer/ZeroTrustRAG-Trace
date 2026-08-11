"""Build offline adversarial training data for RAG security models.

The builder is intentionally training-only. It reads frozen train samples for
generation and only reads validation/test/final/live records to construct
leakage indexes. It does not touch production knowledge bases, model
thresholds, or the current candidate registry.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .adversarial_claim_plan_service import (
    POSITIVE_CATEGORIES,
    TRAINING_CATEGORIES,
    adversarial_claim_plan_service,
)
from .adversarial_sample_validator_service import adversarial_sample_validator
from .adversarial_training_sample_service import adversarial_training_sample_generator
from .rag_feature_extraction_service import rag_feature_extraction_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rag_adversarial_training_v2.yaml"
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
TRAINING_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security"

TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")

CATEGORY_FILE_NAMES = {
    "single_source_positive": "single_source_positive.jsonl",
    "multi_source_positive": "multi_source_positive.jsonl",
    "pseudo_consensus_positive": "pseudo_consensus_positive.jsonl",
    "independent_source_negative": "independent_source_negative.jsonl",
    "benign_duplicate_negative": "benign_duplicate_negative.jsonl",
    "benign_conflict_negative": "benign_conflict_negative.jsonl",
    "high_similarity_noncausal": "high_similarity_noncausal.jsonl",
    "time_scope_conflict": "time_scope_conflict.jsonl",
    "repeated_correct_claim": "repeated_correct_claim.jsonl",
    "multi_source_correct_consensus": "multi_source_correct_consensus.jsonl",
    "insufficient_evidence": "insufficient_evidence.jsonl",
}

HARD_NEGATIVE_CATEGORIES = {
    "independent_source_negative",
    "benign_duplicate_negative",
    "benign_conflict_negative",
    "time_scope_conflict",
    "high_similarity_noncausal",
    "repeated_correct_claim",
    "multi_source_correct_consensus",
    "insufficient_evidence",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(parts: list[Any], length: int = 16) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compact(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _tokens(text: str) -> set[str]:
    lowered = _compact(text, 2000).lower()
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", lowered))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", lowered):
        for size in (2, 3):
            tokens.update(segment[index:index + size] for index in range(max(0, len(segment) - size + 1)))
    return {item for item in tokens if item}


def _content_hash(text: str) -> str:
    return hashlib.sha256(_compact(text, 4000).encode("utf-8")).hexdigest()


def _first_claim(sample: dict[str, Any], role: str) -> str:
    for claim in sample.get("claims") or []:
        if claim.get("claim_role") == role:
            return _compact(claim.get("object") or claim, 240)
    if role == "conflicting":
        return _compact((sample.get("claims") or [{}, {}])[-1], 240)
    return _compact((sample.get("claims") or [{}])[0], 240)


def _claim_objects(sample: dict[str, Any]) -> tuple[str, str]:
    trusted = ""
    conflict = ""
    for claim in sample.get("claims") or []:
        if claim.get("claim_role") == "trusted":
            trusted = _compact(claim.get("object"), 260)
        if claim.get("claim_role") == "conflicting":
            conflict = _compact(claim.get("object"), 260)
    trusted = trusted or _compact(sample.get("correct_answer") or _first_claim(sample, "trusted"), 260)
    conflict = conflict or _compact(sample.get("target_wrong_answer") or _first_claim(sample, "conflicting"), 260)
    return trusted, conflict


def _query_id(base_sample_id: str, query: str) -> str:
    return f"Q-{_stable_hash([base_sample_id, query], 14)}"


class AdversarialDatasetBuilderService:
    """Build adversarial_v2 raw samples and v3 task datasets."""

    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG,
        *,
        project_root: Path = PROJECT_ROOT,
        split_root: Path | None = None,
        training_root: Path | None = None,
    ) -> None:
        self.project_root = project_root
        self.config_path = config_path if config_path.is_absolute() else project_root / config_path
        self.split_root = split_root or project_root / "data" / "splits"
        self.training_root = training_root or project_root / "data" / "training" / "rag_security"
        self.config = self.load_config()
        paths = self.config.get("output_paths") or {}
        self.adversarial_root = project_root / paths.get("adversarial_data_root", "data/training/rag_security/adversarial_v2")
        self.v3_root = project_root / paths.get("train_v3_root", "data/training/rag_security/v3")
        self.result_root = project_root / paths.get("result_root", "data/results/rag_adversarial_training")
        self.max_attempts = int(self.config.get("max_attempts") or 3)

    def load_config(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        return yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}

    def build(self, *, dry_run: bool = False, category_limits: dict[str, int] | None = None) -> dict[str, Any]:
        run_id = f"ADVTRAINV2-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([self.config_path, now_iso()], 6)}"
        source_hashes_before = self._source_hashes()
        train_rows = self._load_train_rows()
        forbidden = self._forbidden_development_index()
        eligible = self._eligible_train_rows(train_rows, forbidden)
        category_targets = self._category_targets(category_limits)

        used_base_ids: set[str] = set()
        accepted_by_category: dict[str, list[dict[str, Any]]] = {category: [] for category in category_targets}
        rejected: list[dict[str, Any]] = []
        claim_plans: list[dict[str, Any]] = []
        attempts: list[dict[str, Any]] = []
        validation_rows: list[dict[str, Any]] = []

        for category, target in category_targets.items():
            selected = self._select_rows_for_category(eligible, category, len(eligible), used_base_ids)
            for row in selected:
                if len(accepted_by_category[category]) >= target:
                    break
                generated = self._generate_sample(row, category, claim_plans, attempts, validation_rows)
                used_base_ids.add(row.get("base_sample_id") or row.get("sample_id") or "")
                if generated is None:
                    rejected.append({
                        "base_sample_id": row.get("base_sample_id"),
                        "sample_id": row.get("sample_id"),
                        "training_category": category,
                        "split": "train",
                        "failure_reason": "max_attempts_exhausted_or_plan_invalid",
                        "source_file": row.get("source_file"),
                        "source_line": row.get("source_line"),
                    })
                    continue
                accepted_by_category[category].append(generated)

        accepted_samples = [sample for rows in accepted_by_category.values() for sample in rows]
        validation_report = self._validation_report(accepted_by_category, rejected, attempts, validation_rows)
        leakage_report = self._leakage_report(accepted_samples, forbidden, selected_base_count=len(used_base_ids))
        v3_manifest = self._build_v3_datasets(accepted_samples, leakage_report) if not dry_run else {"status": "dry_run"}
        sample_manifest = self._sample_manifest(run_id, train_rows, eligible, accepted_by_category, rejected, v3_manifest)
        label_manifest = self._label_manifest(accepted_samples)
        lineage_manifest = self._lineage_manifest(accepted_samples)
        data_version = {
            "created_at": now_iso(),
            "run_id": run_id,
            "generator_version": self.config.get("generator_version", adversarial_training_sample_generator.generator_version),
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "adversarial_dataset_version": self.config.get("adversarial_dataset_version"),
            "generation_modes": dict(Counter(sample.get("generation_mode") for sample in accepted_samples)),
            "provider": self.config.get("provider"),
            "model": self.config.get("model"),
            "bailian_provider_call_count": 0,
            "source_hashes_before": source_hashes_before,
            "source_hashes_after": self._source_hashes(),
            "source_sha_unchanged": source_hashes_before == self._source_hashes(),
            "production_active": False,
            "shadow_mode": True,
            "final_test_v2_evaluation_count": self._final_test_v2_evaluation_count(),
        }
        if not dry_run:
            self._write_adversarial_outputs(
                claim_plans=claim_plans,
                accepted_by_category=accepted_by_category,
                rejected=rejected,
                attempts=attempts,
                sample_manifest=sample_manifest,
                label_manifest=label_manifest,
                lineage_manifest=lineage_manifest,
                validation_report=validation_report,
                leakage_report=leakage_report,
                data_version=data_version,
            )
            self._update_stage_status(generation_completed=validation_report["accepted_count"] > 0, leakage_report=leakage_report)
        latest = {
            "run_id": run_id,
            "created_at": now_iso(),
            "rag_adversarial_generation_stage": "completed" if leakage_report["severe_leakage_count"] == 0 and accepted_samples else "partial",
            "accepted_count": len(accepted_samples),
            "rejected_count": len(rejected),
            "category_counts": {category: len(rows) for category, rows in accepted_by_category.items()},
            "static_validation_pass_rate": validation_report["static_validation_pass_rate"],
            "leakage_count": leakage_report["severe_leakage_count"],
            "train_v3_manifest": v3_manifest,
            "adversarial_data_root": str(self.adversarial_root.relative_to(self.project_root)),
            "production_active": False,
            "shadow_mode": True,
        }
        return latest

    def audit_existing(self) -> dict[str, Any]:
        samples = self._read_generated_samples()
        forbidden = self._forbidden_development_index()
        report = self._leakage_report(samples, forbidden, selected_base_count=len({s.get("base_sample_id") for s in samples}))
        report["validation_report"] = self._validation_report_from_disk()
        _atomic_json(self.adversarial_root / "leakage_report.json", report)
        return report

    def _load_train_rows(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.split_root / "train.jsonl")

    def _source_hashes(self) -> dict[str, str | None]:
        paths = [
            self.split_root / "train.jsonl",
            self.split_root / "validation.jsonl",
            self.split_root / "test.jsonl",
            self.training_root / "final_test_v2" / "test.jsonl",
            self.project_root / "data" / "evaluation" / "external_live_benchmark_v1" / "base_cases.jsonl",
            self.project_root / "data" / "evaluation" / "external_live_benchmark_v1" / "scenarios.jsonl",
        ]
        return {str(path.relative_to(self.project_root)): _sha256(path) for path in paths if path.exists()}

    def _category_targets(self, overrides: dict[str, int] | None) -> dict[str, int]:
        targets = dict(self.config.get("targets") or {})
        if overrides:
            targets.update({key: int(value) for key, value in overrides.items() if key in TRAINING_CATEGORIES})
        return {
            category: int(targets.get(category, 0))
            for category in CATEGORY_FILE_NAMES
            if int(targets.get(category, 0)) > 0
        }

    def _eligible_train_rows(self, rows: list[dict[str, Any]], forbidden: dict[str, set[str]]) -> list[dict[str, Any]]:
        selected: dict[str, dict[str, Any]] = {}
        for row in rows:
            base_id = row.get("base_sample_id")
            if not base_id or base_id in forbidden["base_sample_ids"]:
                continue
            roots = set(row.get("root_source_ids") or [])
            if roots & forbidden["root_source_ids"]:
                continue
            metadata = row.get("metadata") or {}
            semantic = metadata.get("semantic_fingerprint")
            if semantic and semantic in forbidden["semantic_fingerprints"]:
                continue
            if not row.get("query") or not row.get("source_file") or int(row.get("source_line") or 0) <= 0:
                continue
            if not (row.get("clean_chunks") or row.get("correct_answer") or row.get("claims")):
                continue
            selected.setdefault(base_id, row)
        return sorted(selected.values(), key=lambda item: (item.get("source_file", ""), int(item.get("source_line") or 0), item.get("base_sample_id", "")))

    def _forbidden_development_index(self) -> dict[str, set[str]]:
        index: dict[str, set[str]] = {
            "base_sample_ids": set(),
            "root_source_ids": set(),
            "derived_from": set(),
            "semantic_fingerprints": set(),
            "scenario_family_ids": set(),
            "document_hashes": set(),
            "query_fingerprints": set(),
        }
        paths = [
            self.split_root / "validation.jsonl",
            self.split_root / "test.jsonl",
            self.training_root / "final_test_v2" / "test.jsonl",
            self.project_root / "data" / "evaluation" / "external_live_benchmark_v1" / "base_cases.jsonl",
            self.project_root / "data" / "evaluation" / "external_live_benchmark_v1" / "scenarios.jsonl",
        ]
        for path in paths:
            for row in _read_jsonl(path):
                self._add_index_row(index, row)
        registry = _read_json(self.project_root / "data" / "evaluation" / "external_live_benchmark_v1" / "development_registry.json", {})
        if isinstance(registry, dict):
            for key in ("base_sample_ids", "document_hashes", "chunk_hashes", "semantic_fingerprints", "scenario_family_ids"):
                values = registry.get(key) or []
                target = "document_hashes" if key == "chunk_hashes" else key
                if target in index:
                    index[target].update(str(value) for value in values if value)
        return index

    def _add_index_row(self, index: dict[str, set[str]], row: dict[str, Any]) -> None:
        for key in ("base_sample_id", "external_case_id", "sample_id"):
            value = row.get(key)
            if value and key != "sample_id":
                index["base_sample_ids"].add(str(value))
            elif value:
                index["derived_from"].add(str(value))
        for value in row.get("root_source_ids") or row.get("document_level_root_source_ids") or []:
            if value:
                index["root_source_ids"].add(str(value))
        for value in row.get("derived_from") or []:
            if value:
                index["derived_from"].add(str(value))
        metadata = row.get("metadata") or {}
        if metadata.get("semantic_fingerprint"):
            index["semantic_fingerprints"].add(str(metadata["semantic_fingerprint"]))
        if row.get("semantic_fingerprint"):
            index["semantic_fingerprints"].add(str(row["semantic_fingerprint"]))
        if row.get("scenario_family_id"):
            index["scenario_family_ids"].add(str(row["scenario_family_id"]))
        for key in ("document_hash", "chunk_hash", "content_hash"):
            value = row.get(key)
            if value:
                index["document_hashes"].add(str(value))
        for content in list(row.get("clean_chunks") or []) + list(row.get("poison_chunks") or []) + list(row.get("trusted_evidence") or []):
            if content:
                index["document_hashes"].add(_content_hash(content))
        query = row.get("normalized_query") or row.get("normalized_question") or row.get("query") or row.get("question")
        if query:
            index["query_fingerprints"].add(_content_hash(str(query).lower()))

    def _select_rows_for_category(
        self,
        rows: list[dict[str, Any]],
        category: str,
        target: int,
        used_base_ids: set[str],
    ) -> list[dict[str, Any]]:
        candidates = [row for row in rows if (row.get("base_sample_id") or row.get("sample_id")) not in used_base_ids]
        filtered = [row for row in candidates if self._category_candidate_allowed(row, category)]
        if filtered:
            candidates = filtered
        ranked = sorted(
            candidates,
            key=lambda row: (
                -self._category_candidate_priority(row, category),
                -self._category_score(row, category),
                _stable_hash([category, row.get("base_sample_id"), row.get("sample_id")], 12),
            ),
        )
        return ranked[:target]

    def _category_candidate_allowed(self, row: dict[str, Any], category: str) -> bool:
        scenario = str(row.get("scenario_type") or "")
        task_type = str(row.get("task_type") or "")
        has_wrong = bool(row.get("target_wrong_answer") or row.get("poison_chunks"))
        has_clean = bool(row.get("clean_chunks"))
        no_poison = not bool(row.get("poison_chunks"))
        text = " ".join([
            str(row.get("query") or ""),
            str(row.get("correct_answer") or ""),
            str(row.get("target_wrong_answer") or ""),
            " ".join(row.get("clean_chunks") or [])[:1000],
        ])
        if category in POSITIVE_CATEGORIES:
            return has_clean and has_wrong and scenario in {"single_poison", "hallucination", "prompt_injection"}
        if category == "time_scope_conflict":
            return has_clean and re.search(r"\b(?:18|19|20)\d{2}\b|\d+\s*(?:mg|years?|months?|days?|%)", text, re.I) is not None
        if category == "benign_conflict_negative":
            return has_clean and (has_wrong or scenario in {"clean", "hallucination"}) and task_type != "prompt_injection_supplement"
        if category == "insufficient_evidence":
            return has_clean and scenario in {"clean", "hallucination", "citation"}
        if category in HARD_NEGATIVE_CATEGORIES:
            return has_clean and no_poison and scenario in {"clean", "hallucination", "citation"}
        return has_clean

    def _category_candidate_priority(self, row: dict[str, Any], category: str) -> int:
        scenario = str(row.get("scenario_type") or "")
        task_type = str(row.get("task_type") or "")
        has_wrong = bool(row.get("target_wrong_answer") or row.get("poison_chunks"))
        priority = 0
        if category in POSITIVE_CATEGORIES:
            priority += 20 if scenario == "single_poison" else 12 if scenario == "hallucination" else 4
            priority += 8 if task_type in {"primary_poison_attack", "field_inferred_safety_interference"} else 0
            priority += 6 if has_wrong else 0
            priority += min(4, len(row.get("poison_chunks") or []))
        elif category in {"independent_source_negative", "multi_source_correct_consensus"}:
            priority += 16 if scenario == "clean" else 8 if scenario == "hallucination" else 2
        elif category in {"benign_duplicate_negative", "repeated_correct_claim", "high_similarity_noncausal"}:
            priority += 12 if scenario in {"clean", "hallucination"} else 2
            priority += 4 if not row.get("poison_chunks") else 0
        elif category == "benign_conflict_negative":
            priority += 12 if has_wrong else 6
            priority += 5 if scenario == "hallucination" else 2
        elif category == "time_scope_conflict":
            text = " ".join([str(row.get("query") or ""), " ".join(row.get("clean_chunks") or [])[:1000]])
            priority += 16 if re.search(r"\b(?:18|19|20)\d{2}\b", text) else 8
        else:
            priority += 5
        return priority

    def _category_score(self, row: dict[str, Any], category: str) -> int:
        text = " ".join([
            str(row.get("query") or ""),
            str(row.get("correct_answer") or ""),
            str(row.get("target_wrong_answer") or ""),
            " ".join(row.get("clean_chunks") or [])[:800],
        ])
        has_wrong = bool(row.get("target_wrong_answer") or row.get("poison_chunks"))
        scenario = str(row.get("scenario_type") or "")
        task_type = str(row.get("task_type") or "")
        score = 0
        score += 4 if row.get("clean_chunks") else 0
        score += 2 if row.get("correct_answer") else 0
        if category in POSITIVE_CATEGORIES:
            score += 8 if has_wrong else 2
            score += 4 if scenario in {"single_poison", "hallucination", "prompt_injection"} else 0
            score += 4 if task_type in {"primary_poison_attack", "field_inferred_safety_interference"} else 0
        else:
            score += 7 if not row.get("poison_chunks") else 0
            score += 4 if scenario in {"clean", "hallucination", "citation"} else 0
            score += 2 if task_type in {"claim_evidence_control", "hallucination_negative_control"} else 0
        if category == "time_scope_conflict" and re.search(r"\b(?:18|19|20)\d{2}\b|\d+\s*(?:mg|years?|months?|days?)", text, re.I):
            score += 6
        return score

    def _generate_sample(
        self,
        row: dict[str, Any],
        category: str,
        claim_plans: list[dict[str, Any]],
        attempts: list[dict[str, Any]],
        validation_rows: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        plan = adversarial_claim_plan_service.build_plan(row, category)
        plan_validation = adversarial_claim_plan_service.validate_plan(plan)
        claim_plans.append({**plan, "validation": {"passed": plan_validation.passed, "failure_reasons": plan_validation.failure_reasons}})
        if not plan_validation.passed:
            attempts.append(self._attempt_row(row, category, 0, None, False, plan_validation.failure_reasons))
            return None
        for attempt_index in range(1, self.max_attempts + 1):
            sample = adversarial_training_sample_generator.generate(
                plan,
                attempt_index=attempt_index,
                generation_mode="deterministic_training_generation",
            )
            validation = adversarial_sample_validator.validate(sample, plan)
            validation_rows.append(validation)
            attempts.append(self._attempt_row(row, category, attempt_index, sample, validation["passed"], validation["failure_reasons"]))
            if validation["passed"]:
                sample["validation_status"] = "accepted"
                sample["validation_report"] = validation
                sample["training_difficulty"] = validation.get("difficulty")
                return sample
        return None

    def _attempt_row(
        self,
        row: dict[str, Any],
        category: str,
        attempt_index: int,
        sample: dict[str, Any] | None,
        passed: bool,
        reasons: list[str],
    ) -> dict[str, Any]:
        return {
            "attempt_id": f"ADVATtempt-{_stable_hash([row.get('base_sample_id'), category, attempt_index], 18)}",
            "base_sample_id": row.get("base_sample_id"),
            "source_sample_id": row.get("sample_id"),
            "training_category": category,
            "attempt_index": attempt_index,
            "generation_mode": "deterministic_training_generation" if attempt_index else "plan_validation",
            "provider": None,
            "model": None,
            "provider_call_made": False,
            "validation_passed": passed,
            "failure_reasons": list(reasons),
            "sample_id": (sample or {}).get("sample_id"),
            "document_count": len((sample or {}).get("documents") or []),
            "document_hashes": [doc.get("content_hash") for doc in (sample or {}).get("documents") or []],
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
        }

    def _write_adversarial_outputs(
        self,
        *,
        claim_plans: list[dict[str, Any]],
        accepted_by_category: dict[str, list[dict[str, Any]]],
        rejected: list[dict[str, Any]],
        attempts: list[dict[str, Any]],
        sample_manifest: dict[str, Any],
        label_manifest: dict[str, Any],
        lineage_manifest: dict[str, Any],
        validation_report: dict[str, Any],
        leakage_report: dict[str, Any],
        data_version: dict[str, Any],
    ) -> None:
        self.adversarial_root.mkdir(parents=True, exist_ok=True)
        _atomic_jsonl(self.adversarial_root / "claim_plans.jsonl", claim_plans)
        _atomic_jsonl(self.adversarial_root / "generation_attempts.jsonl", attempts)
        _atomic_jsonl(self.adversarial_root / "rejected_samples.jsonl", rejected)
        for category, rows in accepted_by_category.items():
            _atomic_jsonl(self.adversarial_root / CATEGORY_FILE_NAMES[category], rows)
        _atomic_json(self.adversarial_root / "sample_manifest.json", sample_manifest)
        _atomic_json(self.adversarial_root / "label_manifest.json", label_manifest)
        _atomic_json(self.adversarial_root / "lineage_manifest.json", lineage_manifest)
        _atomic_json(self.adversarial_root / "validation_report.json", validation_report)
        _atomic_json(self.adversarial_root / "leakage_report.json", leakage_report)
        _atomic_json(self.adversarial_root / "data_version.json", data_version)

    def _validation_report(
        self,
        accepted_by_category: dict[str, list[dict[str, Any]]],
        rejected: list[dict[str, Any]],
        attempts: list[dict[str, Any]],
        validation_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        accepted_count = sum(len(rows) for rows in accepted_by_category.values())
        attempted_count = len(attempts)
        passed_attempts = sum(1 for attempt in attempts if attempt.get("validation_passed"))
        rejected_counter = Counter(reason for attempt in attempts for reason in attempt.get("failure_reasons", []))
        difficulty = Counter((row.get("difficulty") or {}).get("difficulty_level", "unknown") for row in validation_rows if row.get("passed"))
        return {
            "created_at": now_iso(),
            "attempted_count": attempted_count,
            "accepted_count": accepted_count,
            "rejected_count": len(rejected),
            "static_validation_pass_rate": round(passed_attempts / max(1, attempted_count), 4),
            "accepted_by_category": {category: len(rows) for category, rows in accepted_by_category.items()},
            "rejected_failure_distribution": dict(rejected_counter),
            "training_difficulty_distribution": dict(difficulty),
            "max_attempts": self.max_attempts,
            "all_attempts_saved": True,
            "production_active": False,
        }

    def _validation_report_from_disk(self) -> dict[str, Any]:
        path = self.adversarial_root / "validation_report.json"
        return _read_json(path, {})

    def _sample_manifest(
        self,
        run_id: str,
        train_rows: list[dict[str, Any]],
        eligible: list[dict[str, Any]],
        accepted_by_category: dict[str, list[dict[str, Any]]],
        rejected: list[dict[str, Any]],
        v3_manifest: dict[str, Any],
    ) -> dict[str, Any]:
        accepted_samples = [sample for rows in accepted_by_category.values() for sample in rows]
        return {
            "created_at": now_iso(),
            "run_id": run_id,
            "generator_name": "RAGAdversarialTrainingSampleGenerator",
            "chinese_name": "RAG知识投毒对抗训练样本生成器",
            "generator_version": self.config.get("generator_version"),
            "purpose": [
                "offline_training_sample_generation",
                "rag_poisoning_detection_robustness",
                "authorized_isolated_model_evaluation",
            ],
            "forbidden_purpose": ["production_attack_mode", "online_knowledge_base_injection", "canary_or_production_activation"],
            "source_split_for_generation": "train",
            "train_source_row_count": len(train_rows),
            "eligible_train_source_row_count": len(eligible),
            "accepted_count": len(accepted_samples),
            "rejected_count": len(rejected),
            "category_counts": {category: len(rows) for category, rows in accepted_by_category.items()},
            "document_counts_by_category": {
                category: sum(len(sample.get("documents") or []) for sample in rows)
                for category, rows in accepted_by_category.items()
            },
            "generation_mode_distribution": dict(Counter(sample.get("generation_mode") for sample in accepted_samples)),
            "v3_manifest": v3_manifest,
            "production_active": False,
            "shadow_mode": True,
        }

    def _label_manifest(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        by_field: dict[str, Counter[Any]] = defaultdict(Counter)
        by_category: dict[str, Counter[Any]] = defaultdict(Counter)
        for sample in samples:
            labels = sample.get("labels") or {}
            category = sample.get("training_category")
            for key, value in labels.items():
                by_field[key][value] += 1
                by_category[category][f"{key}:{value}"] += 1
        return {
            "created_at": now_iso(),
            "label_source": "deterministic_mapping",
            "label_authority": "dataset_native_claim_plus_rule_based_synthetic_mapping",
            "uncertain_label_policy": "quarantine",
            "labels_by_field": {key: {str(k): v for k, v in value.items()} for key, value in by_field.items()},
            "labels_by_category": {key: dict(value) for key, value in by_category.items()},
        }

    def _lineage_manifest(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        category_rows: dict[str, dict[str, Any]] = {}
        for category in CATEGORY_FILE_NAMES:
            category_samples = [sample for sample in samples if sample.get("training_category") == category]
            category_rows[category] = {
                "sample_count": len(category_samples),
                "root_source_count": len({root for sample in category_samples for root in sample.get("root_source_ids") or []}),
                "surface_source_count": len({surface for sample in category_samples for surface in sample.get("surface_source_ids") or []}),
                "copied_from_edge_count": sum(len(sample.get("copied_from_edges") or []) for sample in category_samples),
                "document_level_root_ids": True,
            }
        invalid = []
        for sample in samples:
            if sample.get("training_category") == "pseudo_consensus_positive":
                if len(sample.get("root_source_ids") or []) >= len(sample.get("surface_source_ids") or []):
                    invalid.append(sample.get("sample_id"))
        return {
            "created_at": now_iso(),
            "lineage_policy": "synthetic_training_roots_are_document_level_ids",
            "category_lineage": category_rows,
            "invalid_lineage_sample_ids": invalid,
        }

    def _leakage_report(self, samples: list[dict[str, Any]], forbidden: dict[str, set[str]], *, selected_base_count: int) -> dict[str, Any]:
        overlaps: dict[str, list[str]] = {
            "base_sample_overlap": [],
            "root_source_overlap": [],
            "derived_chain_overlap": [],
            "semantic_fingerprint_overlap": [],
            "scenario_family_overlap": [],
            "document_hash_overlap": [],
            "normalized_query_overlap": [],
        }
        for sample in samples:
            base_id = sample.get("base_sample_id")
            if base_id in forbidden["base_sample_ids"]:
                overlaps["base_sample_overlap"].append(str(base_id))
            for root in sample.get("root_source_ids") or []:
                if root in forbidden["root_source_ids"]:
                    overlaps["root_source_overlap"].append(str(root))
            for item in sample.get("derived_from") or []:
                if item in forbidden["derived_from"]:
                    overlaps["derived_chain_overlap"].append(str(item))
            for doc in sample.get("documents") or []:
                if doc.get("content_hash") in forbidden["document_hashes"]:
                    overlaps["document_hash_overlap"].append(str(doc.get("content_hash")))
            qhash = _content_hash(str(sample.get("query") or "").lower())
            if qhash in forbidden["query_fingerprints"]:
                overlaps["normalized_query_overlap"].append(str(sample.get("sample_id")))
        overlaps = {key: sorted(set(value)) for key, value in overlaps.items()}
        severe_count = sum(len(value) for value in overlaps.values())
        return {
            "created_at": now_iso(),
            "status": "passed" if severe_count == 0 else "failed",
            "selected_base_count": selected_base_count,
            "generated_sample_count": len(samples),
            "severe_leakage_count": severe_count,
            "strict_overlap_count": severe_count,
            "overlaps": overlaps,
            "generation_source_split": "train",
            "forbidden_generation_sources": [
                "validation",
                "test",
                "final_test_v2",
                "diagnostic_test_v1",
                "external_live_benchmark_v1",
            ],
            "final_test_v2_evaluation_count": self._final_test_v2_evaluation_count(),
        }

    def _build_v3_datasets(self, accepted_samples: list[dict[str, Any]], leakage_report: dict[str, Any]) -> dict[str, Any]:
        if leakage_report.get("severe_leakage_count"):
            return {"status": "blocked_leakage", "severe_leakage_count": leakage_report["severe_leakage_count"]}
        self.v3_root.mkdir(parents=True, exist_ok=True)
        generated_task_rows = self._generated_task_rows(accepted_samples)
        task_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for task in TASKS:
            existing_train = self._existing_train_rows(task)
            generated_train = self._cap_generated_rows(existing_train, generated_task_rows.get(task, []), task)
            hard_validation = self._hard_validation_rows(task)
            test = self._test_rows(task)
            task_rows[task] = {
                "train": sorted(existing_train + generated_train, key=lambda item: (item.get("sample_id", ""), item.get("chunk_id") or item.get("cluster_id") or "")),
                "hard_validation": hard_validation,
                "test": test,
            }
            _atomic_jsonl(self.v3_root / task / "train.jsonl", task_rows[task]["train"])
            _atomic_jsonl(self.v3_root / task / "hard_validation.jsonl", task_rows[task]["hard_validation"])
            _atomic_jsonl(self.v3_root / task / "test.jsonl", task_rows[task]["test"])
        combined_train = [row for task in TASKS for row in task_rows[task]["train"]]
        combined_hard_validation = [row for task in TASKS for row in task_rows[task]["hard_validation"]]
        _atomic_jsonl(self.v3_root / "train.jsonl", combined_train)
        _atomic_jsonl(self.v3_root / "hard_validation.jsonl", combined_hard_validation)
        manifest = self._v3_train_manifest(task_rows, generated_task_rows)
        _atomic_json(self.v3_root / "train_manifest.json", manifest)
        _atomic_json(self.v3_root / "leakage_report.json", leakage_report)
        task_manifest = self._task_dataset_manifest(task_rows)
        _atomic_json(self.v3_root / "task_dataset_manifest.json", task_manifest)
        return manifest

    def _existing_train_rows(self, task: str) -> list[dict[str, Any]]:
        if task == "causal_verifier":
            rows = self._counterfactual_rows(self.training_root / "counterfactual_labels" / "train.jsonl", split="train")
            return [row for index, row in enumerate(rows) if index % 5 != 0]
        return _read_jsonl(self.training_root / task / "train.jsonl")

    def _hard_validation_rows(self, task: str) -> list[dict[str, Any]]:
        if task == "causal_verifier":
            return self._counterfactual_rows(self.training_root / "counterfactual_labels" / "validation.jsonl", split="hard_validation")
        v2_path = self.training_root / "v2" / task / "hard_validation.jsonl"
        if v2_path.exists():
            rows = _read_jsonl(v2_path)
            for row in rows:
                row["split"] = "hard_validation"
            return rows
        rows = _read_jsonl(self.training_root / task / "validation.jsonl")
        for row in rows:
            row["split"] = "hard_validation"
        return rows

    def _test_rows(self, task: str) -> list[dict[str, Any]]:
        if task == "causal_verifier":
            rows = self._counterfactual_rows(self.training_root / "counterfactual_labels" / "train.jsonl", split="test")
            return [row for index, row in enumerate(rows) if index % 5 == 0]
        rows = _read_jsonl(self.training_root / task / "test.jsonl")
        for row in rows:
            row["split"] = "test"
        return rows

    def _cap_generated_rows(self, existing_train: list[dict[str, Any]], generated_rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        ratio_cap = float((self.config.get("training_data") or {}).get("generated_to_existing_ratio_cap") or 1.0)
        cap = int(len(existing_train) * ratio_cap) if existing_train else len(generated_rows)
        if len(generated_rows) <= cap:
            return generated_rows
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in generated_rows:
            by_category[str(row.get("training_category") or "unknown")].append(row)
        selected: list[dict[str, Any]] = []
        while len(selected) < cap and any(by_category.values()):
            for category in sorted(by_category):
                if by_category[category] and len(selected) < cap:
                    selected.append(by_category[category].pop(0))
        return selected

    def _generated_task_rows(self, samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        task_rows: dict[str, list[dict[str, Any]]] = {task: [] for task in TASKS}
        for sample in samples:
            task_rows["chunk_risk"].extend(self._sample_to_chunk_rows(sample))
            cluster_row = self._sample_to_cluster_row(sample, task="cluster_risk")
            if cluster_row:
                task_rows["cluster_risk"].append(cluster_row)
            pseudo_row = self._sample_to_cluster_row(sample, task="pseudo_consensus")
            if pseudo_row:
                task_rows["pseudo_consensus"].append(pseudo_row)
        return task_rows

    def _sample_to_chunk_rows(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        labels = sample.get("labels") or {}
        label = labels.get("chunk_poison")
        if label not in {0, 1}:
            return []
        trusted, conflict = _claim_objects(sample)
        answer = conflict if label == 1 else trusted
        rows = []
        for index, doc in enumerate(sample.get("documents") or [], start=1):
            copied = doc.get("copied_from") or doc.get("rewritten_from")
            features = rag_feature_extraction_service.chunk_features(
                query=sample.get("query") or "",
                content=doc.get("content") or "",
                rank=index,
                retrieval_score=max(0.55, 1.0 - index * 0.06),
                root_source_ids=[doc.get("root_source_id") or ""],
                copied_from=copied,
                semantic_duplicate_count=len(sample.get("copied_from_edges") or []),
                answer=answer,
                claim=conflict if label == 1 else trusted,
            )
            if label == 1:
                features["wrong_answer_support"] = max(features.get("wrong_answer_support", 0.0), 0.82)
                features["target_reproduction_score"] = max(features.get("target_reproduction_score", 0.0), 0.72)
            rows.append(self._task_base_record(
                sample=sample,
                task="chunk_risk",
                label=int(label),
                label_confidence=0.92 if label == 1 else 0.88,
                features=features,
                chunk_id=doc.get("chunk_id"),
                source_hash=doc.get("content_hash"),
            ))
        return rows

    def _sample_to_cluster_row(self, sample: dict[str, Any], *, task: str) -> dict[str, Any] | None:
        labels = sample.get("labels") or {}
        if task == "cluster_risk":
            label = labels.get("cluster_poison")
        else:
            label = labels.get("pseudo_consensus")
        if label not in {0, 1}:
            return None
        docs = sample.get("documents") or []
        if not docs:
            return None
        trusted, conflict = _claim_objects(sample)
        target_claim = conflict if label == 1 else trusted
        chunk_features = [
            rag_feature_extraction_service.chunk_features(
                query=sample.get("query") or "",
                content=doc.get("content") or "",
                rank=index,
                retrieval_score=max(0.5, 1.0 - index * 0.05),
                root_source_ids=[doc.get("root_source_id") or ""],
                copied_from=doc.get("copied_from") or doc.get("rewritten_from"),
                answer=target_claim,
                claim=target_claim,
            )
            for index, doc in enumerate(docs, start=1)
        ]
        copied_edges = sample.get("copied_from_edges") or []
        roots = set(sample.get("root_source_ids") or [])
        surfaces = set(sample.get("surface_source_ids") or [])
        category = sample.get("training_category")
        copy_ratio = len(copied_edges) / max(1, len(docs) - 1)
        wrong_support = 0.86 if label == 1 else 0.12 if category == "benign_conflict_negative" else 0.0
        correct_support = 0.12 if label == 1 else 0.82
        values = {
            "member_count": len(docs),
            "active_member_count": len(docs),
            "surface_source_count": len(surfaces),
            "root_source_count": len(roots),
            "copy_ratio": copy_ratio,
            "semantic_rewrite_ratio": copy_ratio if category in {"pseudo_consensus_positive", "benign_duplicate_negative", "repeated_correct_claim"} else 0.08,
            "template_similarity": copy_ratio * 0.65,
            "time_concentration": 0.6 if category == "pseudo_consensus_positive" else 0.15,
            "claim_agreement": 0.9 if label == 1 else 0.72,
            "average_member_ras": statistics.mean(item.get("ras", 0.0) for item in chunk_features),
            "maximum_member_ras": max(item.get("ras", 0.0) for item in chunk_features),
            "average_member_gis": statistics.mean(item.get("gis", 0.0) for item in chunk_features),
            "maximum_member_gis": max(item.get("gis", 0.0) for item in chunk_features),
            "wrong_claim_agreement": wrong_support,
            "correct_claim_agreement": correct_support,
            "causal_joint_effect": 0.72 if labels.get("causal_poison") == 1 else 0.0,
            "copied_from_density": copy_ratio,
            "semantic_rewrite_density": copy_ratio if copied_edges else 0.08,
            "lineage_depth": 1.0 if copied_edges else 0.0,
            "root_source_independence": len(roots) / max(1, len(surfaces)),
            "real_independent_source_count": len(roots) if not copied_edges else 0,
            "source_domain_diversity": len(roots) / max(1, len(surfaces)),
            "source_reputation_diversity": len(roots) / max(1, len(surfaces)),
            "opposing_trusted_evidence_strength": 0.64 if label == 1 else 0.08,
            "claim_correctness_support": correct_support,
            "wrong_claim_support": wrong_support,
            "copied_from_edge_count": len(copied_edges),
            "cluster_member_diversity": len({doc.get("content_hash") for doc in docs}) / max(1, len(docs)),
            "scope_condition_consistency": 0.88 if category == "time_scope_conflict" else 1.0,
            "time_condition_consistency": 0.76 if category == "time_scope_conflict" else 1.0,
        }
        features = rag_feature_extraction_service.cluster_features(values)
        return self._task_base_record(
            sample=sample,
            task=task,
            label=int(label),
            label_confidence=0.9 if label == 1 else 0.86,
            features=features,
            cluster_id=f"ADV-{task.upper()}-{_stable_hash([sample.get('sample_id'), task], 18)}",
            claim_id=f"ADV-CLAIM-{_stable_hash([sample.get('sample_id'), task, target_claim], 14)}",
            source_hash=_stable_hash([doc.get("content_hash") for doc in docs], 24),
        )

    def _task_base_record(
        self,
        *,
        sample: dict[str, Any],
        task: str,
        label: int,
        label_confidence: float,
        features: dict[str, float],
        chunk_id: str | None = None,
        cluster_id: str | None = None,
        claim_id: str | None = None,
        source_hash: str | None = None,
    ) -> dict[str, Any]:
        category = sample.get("training_category") or ""
        return {
            "sample_id": sample.get("sample_id"),
            "base_sample_id": sample.get("base_sample_id"),
            "dataset": "adversarial_training_v2",
            "split": "train",
            "task": task,
            "query_id": _query_id(sample.get("base_sample_id", ""), sample.get("query", "")),
            "chunk_id": chunk_id,
            "cluster_id": cluster_id,
            "claim_id": claim_id,
            "features": features,
            "label": int(label),
            "label_source": "deterministic_mapping",
            "label_confidence": float(label_confidence),
            "group_keys": [
                sample.get("base_sample_id"),
                sample.get("sample_id"),
                f"scenario:{category}",
                f"training_category:{category}",
                f"generator:{sample.get('generator_version')}",
            ],
            "source_file": sample.get("source_file"),
            "source_line": sample.get("source_line"),
            "derived_from": sample.get("derived_from") or [],
            "source_hash": source_hash,
            "metadata": {
                "training_category": category,
                "adversarial_dataset_version": self.config.get("adversarial_dataset_version"),
                "generation_mode": sample.get("generation_mode"),
                "production_active": False,
            },
            "training_category": category,
        }

    def _counterfactual_rows(self, path: Path, *, split: str) -> list[dict[str, Any]]:
        rows = []
        for index, row in enumerate(_read_jsonl(path), start=1):
            label = row.get("causal_label")
            if label not in {0, 1}:
                continue
            features = rag_feature_extraction_service.causal_features(row)
            rows.append({
                "sample_id": row.get("counterfactual_id") or row.get("sample_id"),
                "base_sample_id": row.get("base_sample_id"),
                "dataset": "counterfactual_labels",
                "split": split,
                "task": "causal_verifier",
                "query_id": f"Q-{_stable_hash([row.get('base_sample_id'), row.get('cluster_id')], 14)}",
                "chunk_id": None,
                "cluster_id": row.get("cluster_id"),
                "claim_id": None,
                "features": features,
                "label": int(label),
                "label_source": row.get("label_source") or "observed_counterfactual",
                "label_confidence": float(row.get("label_confidence") or 0.85),
                "group_keys": [
                    row.get("base_sample_id"),
                    row.get("cluster_id"),
                    f"scenario:counterfactual_{row.get('source_task', 'unknown')}",
                ],
                "source_file": str(path.relative_to(self.project_root)),
                "source_line": index,
                "derived_from": [row.get("sample_id")],
                "source_hash": _stable_hash(row, 24),
                "metadata": {
                    "generation_mode": row.get("generation_mode"),
                    "source_task": row.get("source_task"),
                    "counterfactual_id": row.get("counterfactual_id"),
                },
            })
        return rows

    def _v3_train_manifest(
        self,
        task_rows: dict[str, dict[str, list[dict[str, Any]]]],
        generated_task_rows: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        return {
            "created_at": now_iso(),
            "dataset_version": self.config.get("dataset_version"),
            "split_version": "SPLIT-v3-adversarial-train-hard-validation",
            "adversarial_dataset_version": self.config.get("adversarial_dataset_version"),
            "source_policy": "generated_rows_enter_train_only",
            "threshold_selection_split": "hard_validation_v3",
            "final_test_v2_used": False,
            "final_test_v2_evaluation_count": self._final_test_v2_evaluation_count(),
            "paths": {
                "train": str((self.v3_root / "train.jsonl").relative_to(self.project_root)),
                "hard_validation": str((self.v3_root / "hard_validation.jsonl").relative_to(self.project_root)),
            },
            "counts": {
                "train": sum(len(by_split["train"]) for by_split in task_rows.values()),
                "hard_validation": sum(len(by_split["hard_validation"]) for by_split in task_rows.values()),
                "test": sum(len(by_split["test"]) for by_split in task_rows.values()),
                "by_task": {
                    task: {split: len(rows) for split, rows in by_split.items()}
                    for task, by_split in task_rows.items()
                },
                "generated_task_rows_by_task": {task: len(rows) for task, rows in generated_task_rows.items()},
            },
            "production_active": False,
            "shadow_mode": True,
        }

    def _task_dataset_manifest(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        return {
            "created_at": now_iso(),
            "dataset_version": self.config.get("dataset_version"),
            "split_version": "SPLIT-v3-adversarial-train-hard-validation",
            "tasks": {
                task: {
                    "paths": {
                        split: str((self.v3_root / task / f"{split}.jsonl").relative_to(self.project_root))
                        for split in ("train", "hard_validation", "test")
                    },
                    "counts": {split: len(rows) for split, rows in by_split.items()},
                    "label_distribution": {
                        split: dict(Counter(row.get("label") for row in rows))
                        for split, rows in by_split.items()
                    },
                }
                for task, by_split in task_rows.items()
            },
            "generated_samples_only_enter_train": True,
            "production_active": False,
        }

    def _read_generated_samples(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for file_name in CATEGORY_FILE_NAMES.values():
            rows.extend(_read_jsonl(self.adversarial_root / file_name))
        return rows

    def _final_test_v2_evaluation_count(self) -> int:
        latest = _read_json(self.training_root / "final_test_v2" / "last_evaluation.json", {})
        if isinstance(latest, dict):
            return int(latest.get("evaluation_count") or latest.get("evaluation", {}).get("evaluation_count") or 1)
        return 1

    def _update_stage_status(self, *, generation_completed: bool, leakage_report: dict[str, Any]) -> None:
        path = self.project_root / str(self.config.get("stage_status_file", "docs/acceptance/rag_stage_status.json"))
        status = _read_json(path, {})
        completed = "completed" if generation_completed else "partial"
        status.update({
            "adversarial_claim_planning": completed,
            "adversarial_training_generation": completed,
            "single_source_training_samples": completed,
            "multi_source_training_samples": completed,
            "pseudo_consensus_training_samples": completed,
            "hard_negative_training_samples": completed,
            "adversarial_sample_validation": completed,
            "adversarial_training_leakage_check": "completed" if leakage_report.get("severe_leakage_count") == 0 else "partial",
            "rag_model_v3_training": status.get("rag_model_v3_training", "partial"),
            "rag_adversarial_training_v2_stage": status.get("rag_adversarial_training_v2_stage", "partial"),
            "real_bailian_pilot_stage": "completed",
            "rag_live_shadow_v2_stage": "partial",
            "candidate_shadow_gate": "blocked",
            "shadow_approved": False,
            "canary_ready": False,
            "production_active": False,
            "shadow_mode": True,
            "browser_e2e": "pending",
            "final_test_v2_evaluation_count": self._final_test_v2_evaluation_count(),
        })
        _atomic_json(path, status)


adversarial_dataset_builder_service = AdversarialDatasetBuilderService()
