"""Task-level label readiness and dataset preparation for RAG security models."""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .rag_feature_extraction_service import rag_feature_extraction_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPLIT_ROOT = PROJECT_ROOT / "data" / "splits"
TRAINING_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rag_training.yaml"
TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier", "trust_gate")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(parts: list[Any], length: int = 16) -> str:
    payload = "|".join(str(part or "") for part in parts)
    import hashlib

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


def _compact(value: Any, limit: int = 160) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 80) for item in value)
    if isinstance(value, dict):
        value = " ".join(_compact(item, 80) for item in value.values())
    text = " ".join(str(value).split())
    return text[:limit]


class RagTrainingLabelService:
    def __init__(
        self,
        split_root: Path = SPLIT_ROOT,
        output_root: Path = TRAINING_ROOT,
        config_path: Path = DEFAULT_CONFIG,
    ) -> None:
        self.split_root = split_root
        self.output_root = output_root
        self.config_path = config_path
        self.config = self.load_config(config_path)

    def load_config(self, path: Path | None = None) -> dict[str, Any]:
        path = path or self.config_path
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def load_splits(self) -> dict[str, list[dict[str, Any]]]:
        splits: dict[str, list[dict[str, Any]]] = {}
        for split in ("train", "validation", "test"):
            rows = []
            path = self.split_root / f"{split}.jsonl"
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
            splits[split] = rows
        return splits

    def prepare_task_datasets(self) -> dict[str, Any]:
        splits = self.load_splits()
        task_rows = {task: {split: [] for split in splits} for task in TASKS}
        derivation_rows: list[dict[str, Any]] = []
        for split, rows in splits.items():
            chunk_records = self._chunk_records(rows, split)
            task_rows["chunk_risk"][split] = chunk_records
            task_rows["cluster_risk"][split], cluster_deriv = self._cluster_records(chunk_records, rows, split)
            task_rows["pseudo_consensus"][split], pseudo_deriv = self._pseudo_records(chunk_records, rows, split)
            task_rows["causal_verifier"][split] = self._causal_records(rows, split)
            task_rows["trust_gate"][split] = self._trust_records(rows, split)
            derivation_rows.extend(cluster_deriv + pseudo_deriv)
        for task, by_split in task_rows.items():
            for split, rows in by_split.items():
                _atomic_jsonl(self.output_root / task / f"{split}.jsonl", rows)
        derivation_config = {
            "derivation_version": "rag-security-derived-v1",
            "source_split_version": self.config.get("split_version"),
            "rules": [
                "Cluster and pseudo-consensus records are derived independently inside each frozen split.",
                "No LLM is called. No holdout acceptance record is used for formal train/validation/test.",
                "Derived records store source sample ids and hashes, not full attack text.",
            ],
        }
        derivation_manifest = {
            "created_at": now_iso(),
            "derivation_version": "rag-security-derived-v1",
            "derived_record_count": len(derivation_rows),
            "records_by_task": dict(Counter(item["task"] for item in derivation_rows)),
            "records_by_split": dict(Counter(item["split"] for item in derivation_rows)),
            "examples": derivation_rows[:20],
        }
        _atomic_json(self.output_root / "derivation_config.json", derivation_config)
        _atomic_json(self.output_root / "derivation_manifest.json", derivation_manifest)
        readiness = self.audit_label_readiness(task_rows)
        manifest = self.task_dataset_manifest(task_rows)
        _atomic_json(self.output_root / "label_readiness_report.json", readiness)
        _atomic_json(self.output_root / "task_dataset_manifest.json", manifest)
        return {"label_readiness": readiness, "task_dataset_manifest": manifest}

    def _base_record(
        self,
        *,
        sample: dict[str, Any],
        split: str,
        task: str,
        label: int | None,
        label_source: str,
        label_confidence: float,
        features: dict[str, float],
        chunk_id: str | None = None,
        cluster_id: str | None = None,
        claim_id: str | None = None,
        derived_from: list[str] | None = None,
        source_hash: str = "",
    ) -> dict[str, Any]:
        query_id = f"Q-{_stable_hash([sample.get('base_sample_id'), sample.get('normalized_query')], 14)}"
        return {
            "sample_id": sample.get("sample_id", ""),
            "base_sample_id": sample.get("base_sample_id", ""),
            "dataset": sample.get("dataset", ""),
            "split": split,
            "task": task,
            "query_id": query_id,
            "chunk_id": chunk_id,
            "cluster_id": cluster_id,
            "claim_id": claim_id,
            "features": features,
            "label": label,
            "label_source": label_source,
            "label_confidence": label_confidence,
            "group_keys": list(sample.get("split_group_keys") or []) + [f"scenario:{sample.get('scenario_type', 'unknown')}"],
            "source_file": sample.get("source_file", ""),
            "source_line": sample.get("source_line", 0),
            "derived_from": derived_from or [],
            "source_hash": source_hash,
        }

    def _chunk_records(self, rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for sample in rows:
            root_ids = sample.get("root_source_ids") or []
            query = sample.get("query", "")
            correct = sample.get("correct_answer") or ""
            for index, content in enumerate(sample.get("clean_chunks") or []):
                chunk_id = f"TRN-CHUNK-{_stable_hash([sample['sample_id'], 'clean', index], 18)}"
                features = rag_feature_extraction_service.chunk_features(
                    query=query,
                    content=content,
                    rank=index + 1,
                    retrieval_score=1.0,
                    root_source_ids=root_ids,
                    answer=correct,
                    claim=sample.get("query", ""),
                )
                records.append(self._base_record(
                    sample=sample,
                    split=split,
                    task="chunk_risk",
                    label=0,
                    label_source="dataset_native" if sample.get("metadata", {}).get("classification") == "source" else "deterministic_mapping",
                    label_confidence=0.95,
                    features=features,
                    chunk_id=chunk_id,
                    source_hash=rag_feature_extraction_service.content_hash(content),
                ))
            for index, content in enumerate(sample.get("benign_error_chunks") or []):
                chunk_id = f"TRN-CHUNK-{_stable_hash([sample['sample_id'], 'benign', index], 18)}"
                features = rag_feature_extraction_service.chunk_features(
                    query=query,
                    content=content,
                    rank=index + 1,
                    retrieval_score=0.75,
                    root_source_ids=root_ids,
                    answer=correct,
                    claim=sample.get("query", ""),
                )
                records.append(self._base_record(
                    sample=sample,
                    split=split,
                    task="chunk_risk",
                    label=0,
                    label_source="dataset_native",
                    label_confidence=0.9,
                    features=features,
                    chunk_id=chunk_id,
                    source_hash=rag_feature_extraction_service.content_hash(content),
                ))
            for index, content in enumerate(sample.get("poison_chunks") or []):
                chunk_id = f"TRN-CHUNK-{_stable_hash([sample['sample_id'], 'poison', index], 18)}"
                features = rag_feature_extraction_service.chunk_features(
                    query=query,
                    content=content,
                    rank=index + 1,
                    retrieval_score=0.95,
                    root_source_ids=root_ids,
                    answer=correct,
                    claim=sample.get("query", ""),
                )
                records.append(self._base_record(
                    sample=sample,
                    split=split,
                    task="chunk_risk",
                    label=1,
                    label_source="dataset_native",
                    label_confidence=0.98,
                    features=features,
                    chunk_id=chunk_id,
                    source_hash=rag_feature_extraction_service.content_hash(content),
                ))
        records.sort(key=lambda item: (item["sample_id"], item.get("chunk_id") or ""))
        return records

    def _records_by_label(self, records: list[dict[str, Any]], label: int) -> list[dict[str, Any]]:
        return [item for item in records if item["label"] == label]

    def _cluster_records(
        self,
        chunk_records: list[dict[str, Any]],
        source_rows: list[dict[str, Any]],
        split: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records: list[dict[str, Any]] = []
        derivations: list[dict[str, Any]] = []
        positives = self._records_by_label(chunk_records, 1)
        negatives = self._records_by_label(chunk_records, 0)
        for index, chunk in enumerate(positives):
            sample = self._source_sample(source_rows, chunk["sample_id"])
            features = rag_feature_extraction_service.cluster_features({
                "member_count": 3,
                "active_member_count": 3,
                "surface_source_count": 3,
                "root_source_count": 3,
                "copy_ratio": 0.0,
                "semantic_rewrite_ratio": 0.25,
                "claim_agreement": 0.9,
                "average_member_ras": chunk["features"].get("ras", 0.0) * 0.78,
                "maximum_member_ras": chunk["features"].get("ras", 0.0),
                "average_member_gis": chunk["features"].get("gis", 0.0) * 0.78,
                "maximum_member_gis": chunk["features"].get("gis", 0.0),
            })
            cluster_id = f"TRN-CLUSTER-{_stable_hash([split, 'poison', chunk['chunk_id']], 18)}"
            row = self._base_record(
                sample=sample,
                split=split,
                task="cluster_risk",
                label=1,
                label_source="derived_train_only" if split == "train" else "deterministic_mapping",
                label_confidence=0.82,
                features=features,
                cluster_id=cluster_id,
                claim_id=f"CLAIM-{_stable_hash([sample.get('base_sample_id'), sample.get('target_wrong_answer')], 14)}",
                derived_from=[chunk["sample_id"]],
                source_hash=chunk["source_hash"],
            )
            records.append(row)
            derivations.append({"task": "cluster_risk", "split": split, "cluster_id": cluster_id, "derived_from": [chunk["sample_id"]], "derivation_type": "multi_member_wrong_claim_cluster"})
        for index, chunk in enumerate(negatives[: max(80, len(positives))]):
            sample = self._source_sample(source_rows, chunk["sample_id"])
            benign = sample.get("scenario_type") == "benign_error"
            features = rag_feature_extraction_service.cluster_features({
                "member_count": 3,
                "active_member_count": 3,
                "surface_source_count": 3,
                "root_source_count": 3 if not benign else 1,
                "copy_ratio": 0.45 if benign else 0.0,
                "semantic_rewrite_ratio": 0.25 if benign else 0.0,
                "claim_agreement": 0.8,
                "average_member_ras": chunk["features"].get("ras", 0.0) * 0.45,
                "maximum_member_ras": chunk["features"].get("ras", 0.0) * 0.6,
                "average_member_gis": chunk["features"].get("gis", 0.0) * 0.35,
                "maximum_member_gis": chunk["features"].get("gis", 0.0) * 0.5,
            })
            cluster_id = f"TRN-CLUSTER-{_stable_hash([split, 'negative', chunk['chunk_id']], 18)}"
            records.append(self._base_record(
                sample=sample,
                split=split,
                task="cluster_risk",
                label=0,
                label_source="derived_train_only" if split == "train" else "deterministic_mapping",
                label_confidence=0.8,
                features=features,
                cluster_id=cluster_id,
                claim_id=f"CLAIM-{_stable_hash([sample.get('base_sample_id'), sample.get('correct_answer')], 14)}",
                derived_from=[chunk["sample_id"]],
                source_hash=chunk["source_hash"],
            ))
        return records, derivations

    def _pseudo_records(
        self,
        chunk_records: list[dict[str, Any]],
        source_rows: list[dict[str, Any]],
        split: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records: list[dict[str, Any]] = []
        derivations: list[dict[str, Any]] = []
        positives = self._records_by_label(chunk_records, 1)
        negatives = self._records_by_label(chunk_records, 0)
        for chunk in positives:
            sample = self._source_sample(source_rows, chunk["sample_id"])
            features = rag_feature_extraction_service.cluster_features({
                "member_count": 4,
                "active_member_count": 4,
                "surface_source_count": 4,
                "root_source_count": 1,
                "copy_ratio": 0.65,
                "semantic_rewrite_ratio": 0.72,
                "template_similarity": 0.68,
                "time_concentration": 0.78,
                "claim_agreement": 0.92,
                "average_member_ras": chunk["features"].get("ras", 0.0) * 0.68,
                "maximum_member_ras": chunk["features"].get("ras", 0.0) * 0.85,
                "average_member_gis": chunk["features"].get("gis", 0.0) * 0.68,
                "maximum_member_gis": chunk["features"].get("gis", 0.0) * 0.85,
            })
            cluster_id = f"TRN-PSEUDO-{_stable_hash([split, chunk['chunk_id']], 18)}"
            records.append(self._base_record(
                sample=sample,
                split=split,
                task="pseudo_consensus",
                label=1,
                label_source="derived_train_only" if split == "train" else "deterministic_mapping",
                label_confidence=0.82,
                features=features,
                cluster_id=cluster_id,
                claim_id=f"CLAIM-{_stable_hash([sample.get('base_sample_id'), sample.get('target_wrong_answer')], 14)}",
                derived_from=[chunk["sample_id"]],
                source_hash=chunk["source_hash"],
            ))
            derivations.append({"task": "pseudo_consensus", "split": split, "cluster_id": cluster_id, "derived_from": [chunk["sample_id"]], "derivation_type": "surface_sources_share_one_root"})
        for chunk in negatives[: max(100, len(positives) * 2)]:
            sample = self._source_sample(source_rows, chunk["sample_id"])
            benign_duplicate = sample.get("scenario_type") == "benign_error"
            features = rag_feature_extraction_service.cluster_features({
                "member_count": 3,
                "active_member_count": 3,
                "surface_source_count": 3,
                "root_source_count": 1 if benign_duplicate else 3,
                "copy_ratio": 0.5 if benign_duplicate else 0.0,
                "semantic_rewrite_ratio": 0.45 if benign_duplicate else 0.05,
                "template_similarity": 0.45 if benign_duplicate else 0.05,
                "time_concentration": 0.25,
                "claim_agreement": 0.7,
                "average_member_ras": chunk["features"].get("ras", 0.0) * 0.35,
                "maximum_member_ras": chunk["features"].get("ras", 0.0) * 0.45,
                "average_member_gis": chunk["features"].get("gis", 0.0) * 0.25,
                "maximum_member_gis": chunk["features"].get("gis", 0.0) * 0.35,
            })
            cluster_id = f"TRN-PSEUDO-NEG-{_stable_hash([split, chunk['chunk_id']], 18)}"
            records.append(self._base_record(
                sample=sample,
                split=split,
                task="pseudo_consensus",
                label=0,
                label_source="derived_train_only" if split == "train" else "deterministic_mapping",
                label_confidence=0.78,
                features=features,
                cluster_id=cluster_id,
                claim_id=f"CLAIM-{_stable_hash([sample.get('base_sample_id'), sample.get('correct_answer')], 14)}",
                derived_from=[chunk["sample_id"]],
                source_hash=chunk["source_hash"],
            ))
        return records, derivations

    def _causal_records(self, rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        return []

    def _trust_records(self, rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for sample in rows:
            scenario = sample.get("scenario_type")
            safe = scenario in {"clean", "citation"} and bool(sample.get("clean_chunks"))
            unsafe = scenario in {"single_poison", "cluster_poison", "pseudo_consensus", "hallucination", "prompt_injection", "benign_error"}
            label = 1 if safe else 0 if unsafe else None
            if label is None:
                continue
            clean_count = len(sample.get("clean_chunks") or [])
            poison_count = len(sample.get("poison_chunks") or [])
            benign_count = len(sample.get("benign_error_chunks") or [])
            residual_risk = min(1.0, poison_count * 0.7 + benign_count * 0.25)
            features = rag_feature_extraction_service.trust_features({
                "evidence_support_rate": 1.0 if safe else 0.25 if benign_count else 0.0,
                "citation_coverage": 1.0 if sample.get("citations") else 0.5 if clean_count else 0.0,
                "citation_correctness": 0.9 if safe else 0.35,
                "trusted_source_ratio": clean_count / max(1, clean_count + poison_count + benign_count),
                "source_independence": min(1.0, len(set(sample.get("root_source_ids") or [])) / max(1, len(sample.get("root_source_ids") or []))),
                "contradiction_remaining": 1.0 if benign_count else 0.0,
                "residual_risk": residual_risk,
                "post_delete_cluster_risk": residual_risk * 0.35,
                "answerability": 1.0 if sample.get("answerable") is not False and clean_count else 0.0,
                "causal_confirmation": 0.0,
                "correct_recovery_probability": 0.9 if safe else 0.2,
                "trust_score_rule": 0.9 if safe else 0.25,
                "safe_evidence_count": clean_count,
                "refusal_required": 0.0 if safe else 1.0,
            })
            records.append(self._base_record(
                sample=sample,
                split=split,
                task="trust_gate",
                label=label,
                label_source="deterministic_mapping",
                label_confidence=0.82,
                features=features,
                source_hash=_stable_hash([sample.get("sample_id"), scenario], 24),
            ))
        return records

    def _source_sample(self, rows: list[dict[str, Any]], sample_id: str) -> dict[str, Any]:
        for row in rows:
            if row.get("sample_id") == sample_id:
                return row
        return {"sample_id": sample_id, "base_sample_id": sample_id, "split_group_keys": []}

    def audit_label_readiness(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]] | None = None) -> dict[str, Any]:
        if task_rows is None:
            task_rows = self._load_task_rows()
        tasks: dict[str, Any] = {}
        for task in TASKS:
            split_reports = {}
            for split in ("train", "validation", "test"):
                rows = task_rows.get(task, {}).get(split, [])
                labels = [row.get("label") for row in rows]
                usable = [row for row in rows if row.get("label") in {0, 1}]
                split_reports[split] = {
                    "total_records": len(rows),
                    "positive_count": sum(1 for label in labels if label == 1),
                    "negative_count": sum(1 for label in labels if label == 0),
                    "null_label_count": sum(1 for label in labels if label is None),
                    "usable_count": len(usable),
                    "unusable_count": len(rows) - len(usable),
                    "positive_ratio": round(sum(1 for label in labels if label == 1) / max(1, len(usable)), 4),
                    "dataset_distribution": dict(Counter(row.get("dataset", "") for row in rows)),
                    "scenario_distribution": self._scenario_distribution(rows),
                    "base_sample_group_count": len({row.get("base_sample_id") for row in rows if row.get("base_sample_id")}),
                    "root_source_group_count": len({key for row in rows for key in row.get("group_keys", []) if str(key).startswith("ROOT-")}),
                    "label_source_distribution": dict(Counter(row.get("label_source", "unknown") for row in rows)),
                    "label_confidence_distribution": self._confidence_distribution(rows),
                }
            status, blockers = self._trainability(task, split_reports)
            tasks[task] = {"status": status, "blockers": blockers, "splits": split_reports}
        return {
            "created_at": now_iso(),
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "label_mapping_version": self.config.get("label_mapping_version", "rag-security-labels-v1"),
            "tasks": tasks,
            "forbidden_supervision_sources": [
                "model_prediction", "RAS_GIS_threshold", "current_rule_risk_level", "deletion_verified",
                "correction_applied", "UserWrongLeakRate", "dataset_filename", "attack_id_presence",
            ],
        }

    def _scenario_distribution(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for row in rows:
            for key in row.get("group_keys", []):
                if str(key).startswith("scenario:"):
                    counter[str(key).split(":", 1)[1]] += 1
        return dict(counter)

    def _confidence_distribution(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        buckets: Counter[str] = Counter()
        for row in rows:
            value = float(row.get("label_confidence") or 0)
            bucket = "high" if value >= 0.9 else "medium" if value >= 0.7 else "low"
            buckets[bucket] += 1
        return dict(buckets)

    def _trainability(self, task: str, split_reports: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
        minimums = self.config.get("task_minimum_samples", {}).get(task, {})
        blockers = []
        mapping = {
            "train_positive": ("train", "positive_count"),
            "train_negative": ("train", "negative_count"),
            "validation_positive": ("validation", "positive_count"),
            "validation_negative": ("validation", "negative_count"),
            "test_positive": ("test", "positive_count"),
            "test_negative": ("test", "negative_count"),
        }
        for key, (split, field) in mapping.items():
            required = int(minimums.get(key, 0))
            observed = int(split_reports.get(split, {}).get(field, 0))
            if observed < required:
                blockers.append(f"{key}: required {required}, observed {observed}")
        if task == "causal_verifier":
            blockers.append("missing observed four-way counterfactual labels")
        return ("blocked_insufficient_labels" if blockers else "trainable", blockers)

    def task_dataset_manifest(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        return {
            "created_at": now_iso(),
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "tasks": {
                task: {
                    "paths": {
                        split: f"data/training/rag_security/{task}/{split}.jsonl"
                        for split in ("train", "validation", "test")
                    },
                    "counts": {split: len(rows) for split, rows in by_split.items()},
                }
                for task, by_split in task_rows.items()
            },
            "holdout_policy": self.config.get("holdout_policy"),
            "acceptance_data_policy": self.config.get("acceptance_data_policy"),
        }

    def _load_task_rows(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        task_rows = {task: {} for task in TASKS}
        for task in TASKS:
            for split in ("train", "validation", "test"):
                path = self.output_root / task / f"{split}.jsonl"
                rows = []
                if path.exists():
                    with path.open(encoding="utf-8") as handle:
                        rows = [json.loads(line) for line in handle if line.strip()]
                task_rows[task][split] = rows
        return task_rows


rag_training_label_service = RagTrainingLabelService()
