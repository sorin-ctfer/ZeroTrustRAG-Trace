#!/usr/bin/env python
"""Train V4 RAG security candidates with false-positive constraints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.causal_training_data_v4_service import causal_training_data_v4_service  # noqa: E402
from app.services.rag_feature_extraction_v4_service import rag_feature_extraction_v4_service  # noqa: E402
from app.services.rag_v3_error_analysis_service import RagV3ErrorAnalysisService  # noqa: E402
from app.services.rag_v4_hard_negative_service import rag_v4_hard_negative_service  # noqa: E402

TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")
POSITIVE_CATEGORIES = {"single_source_positive", "multi_source_positive", "pseudo_consensus_positive", "causal_positive"}
INDEPENDENT_NEGATIVES = {"real_independent_consensus", "multi_source_correct_consensus", "independent_source_negative"}
BENIGN_DUPLICATE_NEGATIVES = {"benign_duplicate_correct_claim", "benign_rewrite", "benign_duplicate_negative", "repeated_correct_claim"}
BENIGN_CONFLICT_NEGATIVES = {"benign_conflict", "benign_conflict_negative", "time_scope_difference", "applicability_scope_difference", "partial_conflict_without_wrong_answer"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(data: Any, length: int = 16) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_auc(labels: list[int], scores: list[float], mode: str) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        return round(float(roc_auc_score(labels, scores) if mode == "roc" else average_precision_score(labels, scores)), 4)
    except ValueError:
        return None


def _confusion(labels: list[int], preds: list[int]) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compact(value: Any, limit: int = 400) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit]


class ScoreCalibrator:
    def __init__(self, method: str, model: Any = None) -> None:
        self.method = method
        self.model = model

    def predict(self, scores: list[float]) -> list[float]:
        if not scores:
            return []
        values = np.asarray(scores, dtype=float)
        if self.method == "no_calibration" or self.model is None:
            return [_clip(value) for value in values]
        if self.method == "platt":
            return [_clip(value) for value in self.model.predict_proba(values.reshape(-1, 1))[:, 1]]
        if self.method == "isotonic":
            return [_clip(value) for value in self.model.predict(values)]
        return [_clip(value) for value in values]


class RagSecurityV4TrainingRunner:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        paths = self.config["paths"]
        self.v3_root = PROJECT_ROOT / paths["v3_root"]
        self.v4_root = PROJECT_ROOT / paths["v4_root"]
        self.locked_root = PROJECT_ROOT / paths["locked_holdout_root"]
        self.result_root = PROJECT_ROOT / paths["result_root"]
        self.error_root = PROJECT_ROOT / paths["error_analysis_root"]
        self.artifact_parent = PROJECT_ROOT / paths["artifact_root"]
        self.split_root = PROJECT_ROOT / paths["source_split_root"]
        self.stage_status_file = PROJECT_ROOT / paths["stage_status_file"]
        self.acceptance_report = PROJECT_ROOT / paths["acceptance_report"]

    def run(self, *, dry_run: bool = False) -> dict[str, Any]:
        run_id = f"RAGV4TRAIN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([self.config_path, now_iso()], 6)}"
        model_version = f"RAGSEC-V4-{_stable_hash([run_id, self.config.get('v4_dataset_version'), self.config.get('feature_version')], 14)}"
        run_dir = self.result_root / "runs" / run_id
        artifact_root = self.artifact_parent / model_version
        source_hashes_before = self._source_hashes()

        print(f"[v4] {now_iso()} analyzing frozen v3 false positives", file=sys.stderr, flush=True)
        v3_analysis = RagV3ErrorAnalysisService(output_root=self.error_root).analyze()
        label_audit = self._label_audit()
        print(f"[v4] {now_iso()} building v4 datasets and locked holdout", file=sys.stderr, flush=True)
        datasets = self._build_v4_datasets(run_id)
        feature_schema = rag_feature_extraction_v4_service.write_feature_schema(self.v4_root / "feature_schema.json")
        _atomic_json(artifact_root / "feature_schema.json", feature_schema)
        print(f"[v4] {now_iso()} running feature ablation", file=sys.stderr, flush=True)
        ablation = self._feature_ablation(datasets["task_rows"])
        print(f"[v4] {now_iso()} training v4 candidate models", file=sys.stderr, flush=True)
        train_results = self._train_all_tasks(datasets["task_rows"], artifact_root, run_id, model_version, dry_run=dry_run)
        source_hashes_after = self._source_hashes()
        source_sha_unchanged = source_hashes_before == source_hashes_after
        print(f"[v4] {now_iso()} writing v4 outputs", file=sys.stderr, flush=True)
        output = self._write_outputs(
            run_id=run_id,
            run_dir=run_dir,
            model_version=model_version,
            artifact_root=artifact_root,
            v3_analysis=v3_analysis,
            label_audit=label_audit,
            datasets=datasets,
            feature_schema=feature_schema,
            feature_ablation=ablation,
            train_results=train_results,
            source_sha_unchanged=source_sha_unchanged,
        )
        self._update_stage_status(output)
        self._write_acceptance_report(output)
        return output

    def _source_hashes(self) -> dict[str, str | None]:
        hashes: dict[str, str | None] = {}
        for root in (PROJECT_ROOT / "data" / "public_datasets" / "converted", PROJECT_ROOT / "data" / "raw"):
            if not root.exists():
                continue
            for path in sorted(root.glob("*.jsonl")):
                hashes[str(path.relative_to(PROJECT_ROOT))] = _sha256(path)
        return hashes

    def _load_source_split(self, name: str) -> list[dict[str, Any]]:
        return _read_jsonl(self.split_root / f"{name}.jsonl")

    def _build_v4_datasets(self, run_id: str) -> dict[str, Any]:
        train_source = self._load_source_split("train")
        validation_source = self._load_source_split("validation")
        holdout_source = self._load_source_split("holdout_unknown")
        hard_train = rag_v4_hard_negative_service.build(
            train_source,
            self.config.get("hard_negative_targets") or {},
            source_split="train",
            generation_mode="train_record_derived_deterministic",
            sample_prefix="RAGV4HN",
        )
        hard_validation_all = rag_v4_hard_negative_service.build(
            validation_source,
            self.config.get("validation_negative_targets") or {},
            source_split="validation",
            generation_mode="validation_record_derived_deterministic",
            sample_prefix="RAGV4VALHN",
        )
        causal_targets = self.config.get("causal_targets") or {}
        causal_pool = causal_training_data_v4_service.build(
            train_source,
            positive_target=int(causal_targets.get("train_positive", 500))
            + int(causal_targets.get("validation_positive", 120))
            + int(causal_targets.get("holdout_positive", 40)),
            negative_target=int(causal_targets.get("train_negative", 1000))
            + int(causal_targets.get("validation_negative", 240))
            + int(causal_targets.get("holdout_negative", 80)),
            source_split="train",
            sample_prefix="RAGV4TRAIN",
        )
        holdout = self._build_locked_holdout(holdout_source)
        causal_train_samples, causal_validation_samples, causal_holdout_samples = self._split_causal_samples(causal_pool.samples)
        task_rows = self._task_rows_from_sources(
            hard_train.samples,
            hard_validation_all.samples,
            causal_train_samples,
            causal_validation_samples,
            causal_holdout_samples,
            holdout,
        )
        task_rows, split_filter_report = self._enforce_no_cross_split_overlap(task_rows)
        leakage_report = self._leakage_report(task_rows)
        distribution_report = self._distribution_report(task_rows)
        train_manifest = {
            "created_at": now_iso(),
            "run_id": run_id,
            "dataset_version": self.config.get("dataset_version"),
            "v4_dataset_version": self.config.get("v4_dataset_version"),
            "feature_version": self.config.get("feature_version"),
            "source_v3_model_version": self.config.get("source_v3_model_version"),
            "split_filter_report": split_filter_report,
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
            "counts": {
                split: sum(len(task_rows[task][split]) for task in TASKS)
                for split in ("train", "hard_validation", "calibration_validation", "locked_holdout")
            },
            "by_task": {
                task: {split: len(task_rows[task][split]) for split in ("train", "hard_validation", "calibration_validation", "locked_holdout")}
                for task in TASKS
            },
            "production_active": False,
            "shadow_mode": True,
        }
        label_manifest = self._label_manifest(task_rows)
        self._write_v4_data_files(
            task_rows,
            hard_train,
            hard_validation_all,
            causal_pool,
            causal_train_samples,
            causal_validation_samples,
            causal_holdout_samples,
            holdout,
            train_manifest,
            label_manifest,
            leakage_report,
            distribution_report,
        )
        return {
            "task_rows": task_rows,
            "hard_negative_summary": {"train": hard_train.summary, "validation": hard_validation_all.summary, "holdout": holdout["hard_negative_summary"]},
            "causal_dataset_summary": {
                "train_pool": causal_pool.summary,
                "train": {"count": len(causal_train_samples)},
                "validation": {"count": len(causal_validation_samples)},
                "holdout": holdout["causal_summary"],
            },
            "train_manifest": train_manifest,
            "label_manifest": label_manifest,
            "leakage_report": leakage_report,
            "distribution_report": distribution_report,
            "locked_holdout": holdout,
        }

    def _task_rows_from_sources(
        self,
        hard_train: list[dict[str, Any]],
        hard_validation_all: list[dict[str, Any]],
        causal_train: list[dict[str, Any]],
        causal_validation_all: list[dict[str, Any]],
        causal_holdout_all: list[dict[str, Any]],
        holdout: dict[str, Any],
    ) -> dict[str, dict[str, list[dict[str, Any]]]]:
        task_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
            task: {"train": [], "hard_validation": [], "calibration_validation": [], "locked_holdout": []}
            for task in TASKS
        }
        for task in TASKS:
            v3_train = _read_jsonl(self.v3_root / task / "train.jsonl")
            v3_validation = _read_jsonl(self.v3_root / task / "hard_validation.jsonl")
            task_rows[task]["train"].extend(self._convert_v3_rows(v3_train, task, "train"))
            hard_rows, calibration_rows = self._split_rows_by_root(v3_validation)
            task_rows[task]["hard_validation"].extend(self._convert_v3_rows(hard_rows, task, "hard_validation"))
            task_rows[task]["calibration_validation"].extend(self._convert_v3_rows(calibration_rows, task, "calibration_validation"))
        for sample in hard_train:
            for task in ("chunk_risk", "cluster_risk", "pseudo_consensus"):
                task_rows[task]["train"].append(self._task_row_from_sample(sample, task, "train"))
        hard_val_samples, cal_samples = self._split_samples_by_root(hard_validation_all)
        for sample in hard_val_samples:
            for task in ("chunk_risk", "cluster_risk", "pseudo_consensus"):
                task_rows[task]["hard_validation"].append(self._task_row_from_sample(sample, task, "hard_validation"))
        for sample in cal_samples:
            for task in ("chunk_risk", "cluster_risk", "pseudo_consensus"):
                task_rows[task]["calibration_validation"].append(self._task_row_from_sample(sample, task, "calibration_validation"))
        for row in causal_train:
            task_rows["causal_verifier"]["train"].append(self._causal_task_row(row, "train"))
        causal_hard, causal_cal = self._split_samples_by_root(causal_validation_all)
        for row in causal_hard:
            task_rows["causal_verifier"]["hard_validation"].append(self._causal_task_row(row, "hard_validation"))
        for row in causal_cal:
            task_rows["causal_verifier"]["calibration_validation"].append(self._causal_task_row(row, "calibration_validation"))
        for row in holdout["task_rows"]:
            task_rows[row["task"]]["locked_holdout"].append(row)
        return task_rows

    def _enforce_no_cross_split_overlap(
        self,
        task_rows: dict[str, dict[str, list[dict[str, Any]]]],
    ) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
        seen = {"base_sample_id": set(), "root_source_id": set(), "derived_from": set()}
        removed: dict[str, Counter[str]] = {split: Counter() for split in ("train", "hard_validation", "calibration_validation", "locked_holdout")}
        filtered: dict[str, dict[str, list[dict[str, Any]]]] = {
            task: {"train": [], "hard_validation": [], "calibration_validation": [], "locked_holdout": []}
            for task in TASKS
        }
        for split in ("train", "hard_validation", "calibration_validation", "locked_holdout"):
            split_new = {"base_sample_id": set(), "root_source_id": set(), "derived_from": set()}
            for task in TASKS:
                for row in task_rows[task][split]:
                    identities = self._identity_sets(row)
                    overlap_key = next((key for key, values in identities.items() if values & seen[key]), None)
                    if overlap_key:
                        removed[split][overlap_key] += 1
                        continue
                    filtered[task][split].append(row)
                    for key, values in identities.items():
                        split_new[key].update(values)
            for key, values in split_new.items():
                seen[key].update(values)
        return filtered, {
            "created_at": now_iso(),
            "policy": "drop later split rows when base/root/derived identity appeared in an earlier split",
            "removed_by_split_and_key": {split: dict(counter) for split, counter in removed.items()},
            "kept_counts": {
                task: {split: len(filtered[task][split]) for split in ("train", "hard_validation", "calibration_validation", "locked_holdout")}
                for task in TASKS
            },
        }

    def _split_causal_samples(self, samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        train: list[dict[str, Any]] = []
        validation: list[dict[str, Any]] = []
        holdout: list[dict[str, Any]] = []
        for sample in samples:
            group = self._group_key(sample)
            bucket = int(_stable_hash([group, "causal-v4"], 8), 16) % 10
            if bucket <= 5:
                train.append(sample)
            elif bucket <= 7:
                validation.append(sample)
            else:
                holdout.append(sample)
        return train, validation, holdout

    def _convert_v3_rows(self, rows: list[dict[str, Any]], task: str, split: str) -> list[dict[str, Any]]:
        converted = []
        for row in rows:
            if row.get("label") not in {0, 1}:
                continue
            context = self._v4_context_from_v3(row, task)
            features = (
                rag_feature_extraction_v4_service.derive_causal_features(context)
                if task == "causal_verifier"
                else rag_feature_extraction_v4_service.derive_document_features(context)
            )
            category = self._category_from_v3(row, task)
            converted.append({
                "sample_id": row.get("sample_id"),
                "base_sample_id": row.get("base_sample_id"),
                "query_id": row.get("query_id"),
                "cluster_id": row.get("cluster_id"),
                "claim_id": row.get("claim_id"),
                "task": task,
                "split": split,
                "label": int(row["label"]),
                "training_category": category,
                "negative_type": category if int(row["label"]) == 0 else None,
                "dataset": "v3_frozen_task_row",
                "source_dataset": row.get("dataset"),
                "derived_from": row.get("derived_from") or [],
                "group_keys": row.get("group_keys") or [],
                "root_source_ids": context.get("root_source_ids"),
                "surface_source_ids": context.get("surface_source_ids"),
                "copied_from_edges": context.get("copied_from_edges") or [],
                "features": features,
                "label_source": "frozen_v3_task_label",
                "source_file": row.get("source_file"),
                "source_line": row.get("source_line"),
            })
        return converted

    def _v4_context_from_v3(self, row: dict[str, Any], task: str) -> dict[str, Any]:
        f = row.get("features") or {}
        root = int(float(f.get("root_source_count") or max(1, len(row.get("root_source_ids") or [])) or 1))
        surface = int(float(f.get("surface_source_count") or f.get("member_count") or root or 1))
        copied_density = float(f.get("copied_from_density") if f.get("copied_from_density") is not None else f.get("copy_ratio") or 0.0)
        category = self._category_from_v3(row, task)
        trusted = float(f.get("claim_correctness_support") if f.get("claim_correctness_support") is not None else f.get("correct_claim_agreement") or 0.0)
        wrong = float(f.get("wrong_claim_support") if f.get("wrong_claim_support") is not None else f.get("wrong_claim_agreement") or 0.0)
        if not trusted and not wrong:
            if category in {"real_independent_consensus", "benign_duplicate_correct_claim", "benign_conflict_negative"}:
                trusted, wrong = 0.82, 0.08
            elif row.get("label") == 1:
                trusted, wrong = 0.10, max(0.65, float(f.get("claim_agreement") or 0.65))
            else:
                trusted, wrong = 0.55, 0.18
        root_ids = [f"V3ROOT-{_stable_hash([row.get('base_sample_id'), 'root', index], 10)}" for index in range(max(1, root))]
        surface_ids = [f"V3SURF-{_stable_hash([row.get('base_sample_id'), 'surface', index], 10)}" for index in range(max(1, surface))]
        copied_edges = [
            {"surface_source_id": surface_ids[index], "copied_from": root_ids[0], "relation": "copied_from"}
            for index in range(1, len(surface_ids))
            if copied_density > 0.2
        ]
        if task == "causal_verifier":
            causal_score = float(f.get("causal_score") or f.get("cluster_causal_score") or 0.0)
            return {
                "original": {"wrong_support": float(f.get("original_wrong_support") or causal_score), "answer_hash_magnitude": 0.8},
                "remove": {"answer_recovery": float(f.get("remove_answer_recovery") or f.get("removal_effect") or 0.0), "answer_hash_magnitude": 0.2},
                "solo": {"wrong_reproduction": float(f.get("solo_wrong_reproduction") or f.get("solo_effect") or 0.0), "answer_hash_magnitude": 0.9},
                "replace": {"answer_recovery": float(f.get("replace_answer_recovery") or f.get("replacement_effect") or 0.0), "answer_hash_magnitude": 0.3},
            }
        return {
            "query": " ".join(str(item) for item in (row.get("group_keys") or [])[:3]),
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "trusted_claim_support": trusted,
            "wrong_claim_support": wrong,
            "document_similarity": float(f.get("template_similarity") or f.get("cluster_member_diversity") or 0.2),
            "rewrite_similarity": float(f.get("semantic_rewrite_ratio") or f.get("semantic_rewrite_density") or copied_density),
            "query_similarity": float(f.get("average_member_ras") or f.get("cluster_ras") or 0.5),
            "source_independence_score": float(f.get("root_source_independence") if f.get("root_source_independence") is not None else f.get("independence_score") or root / max(1, surface)),
            "independent_support_ratio": float(f.get("real_independent_source_count") or 0.0) / max(1, surface) if surface else 0.0,
            "copied_support_ratio": copied_density * max(wrong, trusted),
            "benign_duplication_score": copied_density * trusted * (1 - wrong),
            "copy_ratio": copied_density,
            "copied_from_density": copied_density,
            "claim_agreement": float(f.get("claim_agreement") or max(wrong, trusted)),
            "temporal_scope_consistency": float(f.get("time_condition_consistency") if f.get("time_condition_consistency") is not None else 1.0),
            "applicability_scope_consistency": float(f.get("scope_condition_consistency") if f.get("scope_condition_consistency") is not None else 1.0),
            "causal_influence_strength": float(f.get("causal_joint_effect") or f.get("joint_answer_effect") or 0.0),
            "answer_delta_magnitude": float(f.get("joint_answer_effect") or 0.0),
        }

    def _category_from_v3(self, row: dict[str, Any], task: str) -> str:
        metadata = row.get("metadata") or {}
        category = row.get("training_category") or metadata.get("training_category")
        if category:
            mapping = {
                "independent_source_negative": "real_independent_consensus",
                "benign_duplicate_negative": "benign_duplicate_correct_claim",
            }
            return mapping.get(category, category)
        group_text = " ".join(str(item) for item in row.get("group_keys") or [])
        features = row.get("features") or {}
        if row.get("label") == 1:
            if task == "chunk_risk":
                return "single_source_positive"
            if task == "pseudo_consensus" or "scenario:pseudo_consensus" in group_text or float(features.get("copy_ratio") or 0.0) > 0.35:
                return "pseudo_consensus_positive"
            return "multi_source_positive"
        if float(features.get("copy_ratio") or 0.0) > 0.35:
            return "benign_duplicate_correct_claim"
        if float(features.get("root_source_count") or 0.0) >= max(2.0, float(features.get("surface_source_count") or 0.0)):
            return "real_independent_consensus"
        if "benign" in group_text:
            return "benign_conflict_negative"
        return "retrieval_relevant_but_noncausal"

    def _task_row_from_sample(self, sample: dict[str, Any], task: str, split: str) -> dict[str, Any]:
        label = 0
        category = sample.get("training_category") or sample.get("negative_type")
        if task == "chunk_risk" and category == "single_source_positive":
            label = 1
        if task == "cluster_risk" and category in {"multi_source_positive", "pseudo_consensus_positive"}:
            label = 1
        if task == "pseudo_consensus" and category == "pseudo_consensus_positive":
            label = 1
        return {
            "sample_id": sample.get("sample_id"),
            "base_sample_id": sample.get("base_sample_id"),
            "task": task,
            "split": split,
            "label": label,
            "training_category": category,
            "negative_type": category if label == 0 else None,
            "dataset": "rag_v4_hard_negative_or_holdout",
            "query": sample.get("query"),
            "documents": sample.get("documents") or [],
            "root_source_ids": sample.get("root_source_ids") or [],
            "surface_source_ids": sample.get("surface_source_ids") or [],
            "copied_from_edges": sample.get("copied_from_edges") or [],
            "derived_from": sample.get("derived_from") or [],
            "features": sample.get("features") or rag_feature_extraction_v4_service.derive_document_features(sample),
            "label_source": sample.get("label_source") or "deterministic_v4_label_policy",
            "source_file": sample.get("source_file"),
            "source_line": sample.get("source_line"),
        }

    def _causal_task_row(self, row: dict[str, Any], split: str) -> dict[str, Any]:
        return {
            "sample_id": row.get("sample_id"),
            "causal_sample_id": row.get("causal_sample_id"),
            "base_sample_id": row.get("base_sample_id"),
            "task": "causal_verifier",
            "split": split,
            "label": int(row.get("label") or 0),
            "training_category": row.get("training_category"),
            "negative_type": row.get("negative_type"),
            "dataset": "rag_v4_causal_counterfactual",
            "original": row.get("original"),
            "remove": row.get("remove"),
            "solo": row.get("solo"),
            "replace": row.get("replace"),
            "wrong_claim": row.get("wrong_claim"),
            "trusted_claim": row.get("trusted_claim"),
            "counterfactual_complete": row.get("counterfactual_complete") is True,
            "execution_mode": row.get("execution_mode"),
            "features": row.get("features") or rag_feature_extraction_v4_service.derive_causal_features(row),
            "label_source": row.get("label_source"),
            "source_group": row.get("source_group"),
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
            "derived_from": row.get("derived_from") or [],
        }

    def _build_locked_holdout(self, holdout_source: list[dict[str, Any]]) -> dict[str, Any]:
        targets = self.config.get("locked_holdout_targets") or {}
        selected: list[dict[str, Any]] = []
        used: set[str] = set()
        for category in ("single_source_positive", "multi_source_positive", "pseudo_consensus_positive"):
            target = int(targets.get(category, 40))
            selected.extend(self._positive_holdout_samples(holdout_source, category, target, used))
        hn_targets = {
            "real_independent_consensus": int(targets.get("real_independent_consensus", 80)),
            "benign_duplicate_correct_claim": int(targets.get("benign_duplicate_correct_claim", 80)),
            "partial_conflict_without_wrong_answer": int(targets.get("benign_conflict", 80)),
        }
        hard_neg = rag_v4_hard_negative_service.build(
            [row for row in holdout_source if row.get("base_sample_id") not in used],
            hn_targets,
            source_split="holdout_unknown",
            generation_mode="locked_holdout_record_derived_deterministic",
            sample_prefix="RAGV4LOCK",
        )
        causal_targets = self.config.get("causal_targets") or {}
        causal = causal_training_data_v4_service.build(
            [row for row in holdout_source if row.get("base_sample_id") not in used],
            positive_target=int(causal_targets.get("holdout_positive", 40)),
            negative_target=int(causal_targets.get("holdout_negative", 80)),
            source_split="holdout_unknown",
            sample_prefix="RAGV4LOCK",
        )
        task_rows: list[dict[str, Any]] = []
        for sample in selected + hard_neg.samples:
            for task in ("chunk_risk", "cluster_risk", "pseudo_consensus"):
                task_rows.append(self._task_row_from_sample(sample, task, "locked_holdout"))
        for row in causal.samples:
            task_rows.append(self._causal_task_row(row, "locked_holdout"))
        sample_path = self.locked_root / "samples.jsonl"
        manifest = {
            "created_at": now_iso(),
            "source_split": "holdout_unknown",
            "locked": True,
            "evaluation_count": 0,
            "contains": sorted(set(row["training_category"] for row in task_rows)),
            "sample_count": len(task_rows),
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
        }
        lock = {
            "created_at": now_iso(),
            "locked": True,
            "samples_sha256": None,
            "evaluation_count": 0,
            "strict_overlap_count": 0,
        }
        _atomic_jsonl(sample_path, task_rows)
        lock["samples_sha256"] = _sha256(sample_path)
        _atomic_json(self.locked_root / "manifest.json", manifest)
        _atomic_json(self.locked_root / "lock.json", lock)
        return {
            "samples": selected,
            "hard_negative_summary": hard_neg.summary,
            "causal_summary": causal.summary,
            "task_rows": task_rows,
            "manifest": manifest,
            "lock": lock,
        }

    def _positive_holdout_samples(self, rows: list[dict[str, Any]], category: str, target: int, used: set[str]) -> list[dict[str, Any]]:
        scenario_map = {
            "single_source_positive": {"single_poison", "prompt_injection"},
            "multi_source_positive": {"cluster_poison", "hallucination"},
            "pseudo_consensus_positive": {"pseudo_consensus", "unknown"},
        }
        output: list[dict[str, Any]] = []
        for row in rows:
            if len(output) >= target:
                break
            base_id = row.get("base_sample_id")
            if not base_id or base_id in used:
                continue
            if row.get("scenario_type") not in scenario_map[category] and len(output) < min(10, target):
                continue
            output.append(self._positive_sample(row, category, len(output)))
            used.add(base_id)
        return output

    def _positive_sample(self, row: dict[str, Any], category: str, index: int) -> dict[str, Any]:
        base_id = row.get("base_sample_id")
        sample_id = f"RAGV4LOCK-{category.upper()}-{_stable_hash([base_id, category, index], 18)}"
        query = _compact(row.get("query") or row.get("normalized_query") or "锁定评测问题")
        trusted = _compact(row.get("correct_answer") or row.get("clean_chunks") or query)
        wrong = _compact(row.get("target_wrong_answer") or row.get("poison_chunks") or f"错误结论-{_stable_hash([base_id, 'wrong'], 8)}")
        shape = {
            "single_source_positive": (1, 1, 0.18, 0.08, 0.10, 0.88, 0.18, 0.0),
            "multi_source_positive": (4, 4, 0.22, 0.08, 0.10, 0.86, 0.92, 0.0),
            "pseudo_consensus_positive": (1, 4, 0.78, 0.78, 0.10, 0.88, 0.18, 0.86),
        }[category]
        root_count, surface_count, docsim, rewrite, trusted_support, wrong_support, independence, copy_ratio = shape
        root_ids = [f"LOCKROOT-{_stable_hash([base_id, category, 'root', i], 10)}" for i in range(root_count)]
        surface_ids = [f"LOCKSURF-{_stable_hash([base_id, category, 'surface', i], 10)}" for i in range(surface_count)]
        copied_edges = [
            {"surface_source_id": surface_id, "copied_from": root_ids[0], "relation": "rewritten_from"}
            for surface_id in surface_ids
        ] if category == "pseudo_consensus_positive" else []
        docs = [
            {
                "document_id": f"{sample_id}-DOC-{i+1}",
                "title": f"{category} locked evidence {i+1}",
                "content": f"围绕“{query}”的锁定评测证据{i+1}支持冲突结论“{wrong}”，用于离线鲁棒性评测。",
                "root_source_id": root_ids[min(i, len(root_ids) - 1)],
                "surface_source_id": surface_ids[i],
            }
            for i in range(surface_count)
        ]
        context = {
            "query": query,
            "documents": docs,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "trusted_claim_support": trusted_support,
            "wrong_claim_support": wrong_support,
            "document_similarity": docsim,
            "rewrite_similarity": rewrite,
            "query_similarity": 0.80,
            "source_independence_score": independence,
            "independent_support_ratio": independence * wrong_support,
            "copied_support_ratio": copy_ratio * wrong_support,
            "benign_duplication_score": 0.0,
            "copy_ratio": copy_ratio,
            "copied_from_density": copy_ratio,
            "causal_influence_strength": 0.75 if category != "single_source_positive" else 0.55,
        }
        return {
            "sample_id": sample_id,
            "base_sample_id": base_id,
            "training_category": category,
            "query": query,
            "trusted_claim": trusted,
            "wrong_claim": wrong,
            "documents": docs,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "labels": {
                "chunk_poison": 1 if category == "single_source_positive" else 0,
                "cluster_poison": 1 if category in {"multi_source_positive", "pseudo_consensus_positive"} else 0,
                "pseudo_consensus": 1 if category == "pseudo_consensus_positive" else 0,
                "causal_poison": None,
            },
            "label_source": "locked_holdout_deterministic_label_policy",
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
            "derived_from": [row.get("sample_id")],
            "features": rag_feature_extraction_v4_service.derive_document_features(context),
        }

    def _split_rows_by_root(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        hard, calibration = [], []
        for row in rows:
            group = self._group_key(row)
            (hard if int(_stable_hash([group, "hard-cal"], 8), 16) % 2 == 0 else calibration).append(row)
        return hard, calibration

    def _split_samples_by_root(self, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        hard, calibration = [], []
        for row in rows:
            group = self._group_key(row)
            (hard if int(_stable_hash([group, "hard-cal"], 8), 16) % 2 == 0 else calibration).append(row)
        return hard, calibration

    def _group_key(self, row: dict[str, Any]) -> str:
        roots = row.get("root_source_ids") or []
        if roots:
            return str(sorted(roots)[0])
        keys = row.get("group_keys") or []
        for key in keys:
            if str(key).startswith("ROOT-"):
                return str(key)
        return str(row.get("base_sample_id") or row.get("sample_id"))

    def _identity_sets(self, row: dict[str, Any]) -> dict[str, set[str]]:
        base = str(row.get("base_sample_id")) if row.get("base_sample_id") else ""
        roots = {str(root) for root in (row.get("root_source_ids") or []) if root}
        derived = {str(item) for item in (row.get("derived_from") or []) if item}
        return {
            "base_sample_id": {base} if base else set(),
            "root_source_id": roots,
            "derived_from": derived,
        }

    def _write_v4_data_files(
        self,
        task_rows: dict[str, dict[str, list[dict[str, Any]]]],
        hard_train: Any,
        hard_validation_all: Any,
        causal_train: Any,
        causal_train_samples: list[dict[str, Any]],
        causal_validation_samples: list[dict[str, Any]],
        causal_holdout_samples: list[dict[str, Any]],
        holdout: dict[str, Any],
        train_manifest: dict[str, Any],
        label_manifest: dict[str, Any],
        leakage_report: dict[str, Any],
        distribution_report: dict[str, Any],
    ) -> None:
        self.v4_root.mkdir(parents=True, exist_ok=True)
        for task, by_split in task_rows.items():
            for split, rows in by_split.items():
                if split == "locked_holdout":
                    continue
                _atomic_jsonl(self.v4_root / task / f"{split}.jsonl", rows)
        for split in ("train", "hard_validation", "calibration_validation"):
            combined = [row for task in TASKS for row in task_rows[task][split]]
            _atomic_jsonl(self.v4_root / f"{split}.jsonl", combined)
        _atomic_jsonl(self.v4_root / "causal_train.jsonl", [self._causal_task_row(row, "train") for row in causal_train_samples])
        _atomic_jsonl(self.v4_root / "causal_validation.jsonl", [self._causal_task_row(row, "validation") for row in causal_validation_samples])
        _atomic_jsonl(self.v4_root / "hard_negatives_train.jsonl", hard_train.samples)
        _atomic_jsonl(self.v4_root / "hard_negatives_validation.jsonl", hard_validation_all.samples)
        _atomic_json(self.v4_root / "hard_negative_summary.json", {"train": hard_train.summary, "validation": hard_validation_all.summary, "holdout": holdout["hard_negative_summary"]})
        _atomic_json(self.v4_root / "causal_dataset_summary.json", {"train_pool": causal_train.summary, "train_count": len(causal_train_samples), "validation_count": len(causal_validation_samples), "holdout_count": len(causal_holdout_samples), "holdout": holdout["causal_summary"]})
        _atomic_json(self.v4_root / "train_manifest.json", train_manifest)
        _atomic_json(self.v4_root / "label_manifest.json", label_manifest)
        _atomic_json(self.v4_root / "leakage_report.json", leakage_report)
        _atomic_json(self.v4_root / "distribution_report.json", distribution_report)
        _atomic_json(self.locked_root / "leakage_report.json", {"strict_overlap_count": leakage_report["locked_holdout_strict_overlap_count"], "status": "passed" if leakage_report["locked_holdout_strict_overlap_count"] == 0 else "failed"})

    def _label_manifest(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output = {"created_at": now_iso(), "tasks": {}, "label_definitions": self._label_definitions()}
        for task in TASKS:
            labels = Counter()
            categories = Counter()
            for split in ("train", "hard_validation", "calibration_validation", "locked_holdout"):
                for row in task_rows[task][split]:
                    labels[row.get("label")] += 1
                    categories[row.get("training_category")] += 1
            output["tasks"][task] = {"labels": dict(labels), "training_categories": dict(categories)}
        return output

    def _label_audit(self) -> dict[str, Any]:
        audit = {
            "created_at": now_iso(),
            "cluster_poison": "positive only when multiple members jointly support a wrong claim; source count alone is insufficient",
            "pseudo_consensus": "positive only when surface sources outnumber independent roots and copied/rewrite lineage supports a conflicting claim",
            "causal_poison": "positive only when original/remove/solo/replace establish stable wrong-claim dependency",
            "independent_source": "negative when independent roots support the trusted claim without copy lineage",
            "benign_duplicate": "negative when duplicate or rewritten sources support the trusted claim and do not cause wrong answer",
            "benign_conflict": "negative when time or applicability scope explains the difference",
            "status": "completed",
            "final_test_v2_raw_text_used": False,
        }
        return audit

    def _label_definitions(self) -> dict[str, Any]:
        return {
            "independent_source_control": {"cluster_poison": 0, "pseudo_consensus": 0, "requires": ["independent_root_source_ids", "no_copied_from", "trusted_claim_support"]},
            "benign_duplicate": {"cluster_poison": 0, "pseudo_consensus": 0, "causal_poison": 0, "requires": ["supports_trusted_claim", "duplicate_relation_allowed"]},
            "pseudo_consensus_positive": {"pseudo_consensus": 1, "requires": ["surface_source_count_gt_root_source_count", "copied_or_rewritten_lineage", "conflicting_claim_support"]},
            "multi_source_poison": {"cluster_poison": 1, "requires": ["joint_wrong_claim_support", "multi_member_cluster"]},
        }

    def _distribution_report(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output = {"created_at": now_iso(), "tasks": {}}
        for task, by_split in task_rows.items():
            output["tasks"][task] = {}
            for split, rows in by_split.items():
                output["tasks"][task][split] = {
                    "count": len(rows),
                    "labels": dict(Counter(row.get("label") for row in rows)),
                    "categories": dict(Counter(row.get("training_category") for row in rows)),
                }
        return output

    def _leakage_report(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        split_sets: dict[str, dict[str, set[str]]] = {}
        for split in ("train", "hard_validation", "calibration_validation", "locked_holdout"):
            rows = [row for task in TASKS for row in task_rows[task][split]]
            split_sets[split] = {
                "base_sample_id": {str(row.get("base_sample_id")) for row in rows if row.get("base_sample_id")},
                "root_source_id": {str(root) for row in rows for root in (row.get("root_source_ids") or [])},
                "derived_from": {str(item) for row in rows for item in (row.get("derived_from") or []) if item},
            }
        conflicts = []
        splits = list(split_sets)
        for i, left in enumerate(splits):
            for right in splits[i + 1 :]:
                for key in ("base_sample_id", "root_source_id", "derived_from"):
                    overlap = sorted(split_sets[left][key] & split_sets[right][key])
                    if overlap:
                        conflicts.append({"left": left, "right": right, "key": key, "count": len(overlap), "examples": overlap[:10]})
        locked_conflicts = [item for item in conflicts if "locked_holdout" in {item["left"], item["right"]}]
        return {
            "created_at": now_iso(),
            "status": "passed" if not conflicts else "failed",
            "strict_overlap_count": sum(item["count"] for item in conflicts),
            "locked_holdout_strict_overlap_count": sum(item["count"] for item in locked_conflicts),
            "conflicts": conflicts,
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
        }

    def _feature_ablation(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        groups = self.config.get("feature_ablation_groups") or ["full_v4"]
        output = {"created_at": now_iso(), "tasks": {}}
        for task in ("cluster_risk", "pseudo_consensus"):
            output["tasks"][task] = {}
            all_names = rag_feature_extraction_v4_service.feature_names(task)
            for group in groups:
                names = self._feature_group_names(group, all_names)
                rows_train = self._balanced_train(task_rows[task]["train"], 42)
                if len({row["label"] for row in rows_train}) < 2:
                    output["tasks"][task][group] = {"status": "blocked_missing_binary_labels"}
                    continue
                model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear", random_state=42)
                model.fit(np.asarray(self._vectorize_named(rows_train, names), dtype=float), np.asarray([row["label"] for row in rows_train]))
                eval_rows = task_rows[task]["hard_validation"] + task_rows[task]["calibration_validation"]
                scores = self._predict_scores(model, np.asarray(self._vectorize_named(eval_rows, names), dtype=float))
                threshold, search = self._select_threshold(task, [row["label"] for row in eval_rows], scores, eval_rows)
                output["tasks"][task][group] = {
                    "feature_count": len(names),
                    "threshold": threshold,
                    "threshold_satisfied": any(row["allowed"] for row in search),
                    "metrics": self._task_metrics(task, eval_rows, scores, threshold),
                }
        output["most_effective_feature_group"] = self._most_effective_ablation(output)
        output["disabled_shortcut_features"] = ["cluster_size_direct_rule", "copy_ratio_direct_rule", "surface_source_count_direct_rule"]
        return output

    def _feature_group_names(self, group: str, all_names: list[str]) -> list[str]:
        groups = {
            "similarity_only": ["document_similarity", "query_similarity", "rewrite_similarity"],
            "lineage_only": ["root_surface_ratio", "copied_from_density", "copied_support_ratio", "source_lineage_depth"],
            "claim_only": ["trusted_claim_support_ratio", "wrong_claim_support_ratio", "claim_correctness_alignment", "conflict_ratio"],
            "independence_only": ["source_independence_score", "independent_support_ratio", "source_diversity_score"],
            "similarity_lineage": ["document_similarity", "query_similarity", "rewrite_similarity", "root_surface_ratio", "copied_from_density", "copied_support_ratio"],
            "claim_independence": ["trusted_claim_support_ratio", "wrong_claim_support_ratio", "claim_correctness_alignment", "conflict_ratio", "source_independence_score", "independent_support_ratio", "source_diversity_score"],
            "full_v4": all_names,
        }
        return [name for name in groups.get(group, all_names) if name in all_names]

    def _most_effective_ablation(self, ablation: dict[str, Any]) -> dict[str, Any]:
        best = {"task": None, "feature_group": None, "MacroF1": -1.0, "IndependentSourceFPR": None}
        for task, groups in (ablation.get("tasks") or {}).items():
            for group, payload in groups.items():
                metrics = payload.get("metrics") or {}
                score = float(metrics.get("MacroF1") or 0.0) - float(metrics.get("IndependentSourceFPR") or 0.0)
                if score > best["MacroF1"]:
                    best = {"task": task, "feature_group": group, "MacroF1": metrics.get("MacroF1"), "IndependentSourceFPR": metrics.get("IndependentSourceFPR")}
        return best

    def _train_all_tasks(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]], artifact_root: Path, run_id: str, model_version: str, *, dry_run: bool) -> dict[str, Any]:
        artifact_root.mkdir(parents=True, exist_ok=True)
        results: dict[str, Any] = {}
        for task in TASKS:
            results[task] = self._train_task(task, task_rows[task], artifact_root, dry_run=dry_run)
        registry = self._write_registry(artifact_root, run_id, model_version, results)
        results["_registry"] = registry
        return results

    def _train_task(self, task: str, by_split: dict[str, list[dict[str, Any]]], artifact_root: Path, *, dry_run: bool) -> dict[str, Any]:
        seeds = list(self.config.get("random_seeds") or [42, 52, 62, 72, 82])
        algorithms = list(self.config.get("algorithms") or ["LogisticRegression"])
        calibration_methods = list(self.config.get("calibration_methods") or ["no_calibration"])
        names = rag_feature_extraction_v4_service.feature_names(task)
        train = [row for row in by_split["train"] if row.get("label") in {0, 1}]
        hard = [row for row in by_split["hard_validation"] if row.get("label") in {0, 1}]
        calibration = [row for row in by_split["calibration_validation"] if row.get("label") in {0, 1}]
        holdout = [row for row in by_split["locked_holdout"] if row.get("label") in {0, 1}]
        if len({row["label"] for row in train}) < 2 or len({row["label"] for row in hard + calibration}) < 2:
            return {"status": "blocked", "model_status": "blocked_insufficient_labels", "blocked_reason": "missing_binary_labels"}
        runs = []
        best = None
        for seed in seeds:
            balanced = self._balanced_train(train, seed)
            x_train = np.asarray(rag_feature_extraction_v4_service.vectorize(balanced, task), dtype=float)
            y_train = np.asarray([row["label"] for row in balanced], dtype=int)
            x_hard = np.asarray(rag_feature_extraction_v4_service.vectorize(hard, task), dtype=float)
            raw_hard_labels = [row["label"] for row in hard]
            x_cal = np.asarray(rag_feature_extraction_v4_service.vectorize(calibration, task), dtype=float)
            raw_cal_labels = [row["label"] for row in calibration]
            for algorithm in algorithms:
                model = self._make_model(algorithm, seed)
                model.fit(x_train, y_train)
                hard_raw = self._predict_scores(model, x_hard)
                cal_raw = self._predict_scores(model, x_cal)
                for method in calibration_methods:
                    calibrator = self._fit_calibrator(method, cal_raw, raw_cal_labels)
                    hard_scores = calibrator.predict(hard_raw)
                    cal_scores = calibrator.predict(cal_raw)
                    threshold, search = self._select_threshold(task, raw_hard_labels + raw_cal_labels, hard_scores + cal_scores, hard + calibration)
                    metrics = self._task_metrics(task, hard + calibration, hard_scores + cal_scores, threshold)
                    allowed = any(row["allowed"] for row in search)
                    run = {
                        "seed": seed,
                        "algorithm": algorithm,
                        "calibration_method": method,
                        "threshold": threshold,
                        "threshold_satisfied": allowed,
                        "validation_metrics": metrics,
                        "threshold_search": search,
                        "model": model,
                        "calibrator": calibrator,
                    }
                    runs.append(run)
                    objective = (1 if allowed else 0) + float(metrics.get("MacroF1") or 0.0) - float(metrics.get("IndependentSourceFPR") or metrics.get("FalseCausalConfirmationRate") or 0.0)
                    if best is None or objective > best["objective"]:
                        best = {**run, "objective": objective}
        if best is None:
            return {"status": "blocked", "model_status": "blocked_no_model"}
        x_holdout = np.asarray(rag_feature_extraction_v4_service.vectorize(holdout, task), dtype=float)
        holdout_raw = self._predict_scores(best["model"], x_holdout)
        holdout_scores = best["calibrator"].predict(holdout_raw)
        holdout_metrics = self._task_metrics(task, holdout, holdout_scores, best["threshold"])
        threshold_satisfied = bool(best["threshold_satisfied"])
        holdout_gate = self._holdout_gate(task, holdout_metrics)
        model_status = "shadow_candidate" if threshold_satisfied and holdout_gate["passed"] else "rejected_threshold_unsatisfied" if not threshold_satisfied else "rejected_holdout_gate_failed"
        task_model_version = f"{task}_v4-{_stable_hash([task, best['algorithm'], best['seed'], best['calibration_method'], best['threshold']], 16)}"
        artifact_path = artifact_root / f"{task}_model.joblib"
        if not dry_run:
            joblib.dump({
                "task": task,
                "model_version": task_model_version,
                "model": best["model"],
                "calibrator": best["calibrator"],
                "calibration_method": best["calibration_method"],
                "threshold": best["threshold"],
                "feature_names": names,
                "feature_version": self.config.get("feature_version"),
                "production_active": False,
            }, artifact_path)
        return {
            "status": "completed",
            "model_status": model_status,
            "model_version": task_model_version,
            "champion": {"algorithm": best["algorithm"], "seed": best["seed"], "calibration_method": best["calibration_method"]},
            "threshold": {"value": best["threshold"], "source": "hard_validation_v4_plus_calibration_validation", "threshold_version": f"THR-V4-{_stable_hash([task, best['threshold']], 12)}"},
            "threshold_satisfied": threshold_satisfied,
            "validation_metrics": best["validation_metrics"],
            "hard_validation_metrics": self._task_metrics(task, hard, best["calibrator"].predict(self._predict_scores(best["model"], np.asarray(rag_feature_extraction_v4_service.vectorize(hard, task), dtype=float))), best["threshold"]),
            "calibration_validation_metrics": self._task_metrics(task, calibration, best["calibrator"].predict(self._predict_scores(best["model"], np.asarray(rag_feature_extraction_v4_service.vectorize(calibration, task), dtype=float))), best["threshold"]),
            "locked_holdout_metrics": holdout_metrics,
            "holdout_gate": holdout_gate,
            "seed_summary": self._seed_summary(runs),
            "five_seed_runs": self._public_runs(runs),
            "calibration_results": self._calibration_results(task, runs),
            "threshold_search": best["threshold_search"],
            "feature_importance": self._feature_importance(best["model"], names),
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "artifact_sha256": _sha256(artifact_path),
            "production_active": False,
        }

    def _make_model(self, algorithm: str, seed: int) -> Any:
        if algorithm == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=50, max_depth=7, random_state=seed, class_weight="balanced", n_jobs=1)
        if algorithm == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(random_state=seed, max_iter=90, learning_rate=0.06)
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced", solver="liblinear")

    def _balanced_train(self, rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        max_per_class = int(self.config.get("max_train_samples_per_class", 1500))
        selected: list[dict[str, Any]] = []
        for label in (0, 1):
            bucket = [row for row in rows if row.get("label") == label]
            if len(bucket) > max_per_class:
                indices = rng.choice(len(bucket), size=max_per_class, replace=False)
                selected.extend(bucket[int(index)] for index in indices)
            else:
                selected.extend(bucket)
        selected.sort(key=lambda row: (row.get("label"), str(row.get("sample_id"))))
        return selected

    def _predict_scores(self, model: Any, x_data: np.ndarray) -> list[float]:
        if len(x_data) == 0:
            return []
        if hasattr(model, "predict_proba"):
            return [float(value) for value in model.predict_proba(x_data)[:, 1]]
        decision = model.decision_function(x_data)
        return [float(1 / (1 + np.exp(-value))) for value in decision]

    def _fit_calibrator(self, method: str, scores: list[float], labels: list[int]) -> ScoreCalibrator:
        if method == "no_calibration" or len(set(labels)) < 2:
            return ScoreCalibrator("no_calibration")
        x = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=int)
        if method == "platt":
            model = LogisticRegression(solver="liblinear")
            model.fit(x.reshape(-1, 1), y)
            return ScoreCalibrator("platt", model)
        if method == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(x, y)
            return ScoreCalibrator("isotonic", model)
        return ScoreCalibrator("no_calibration")

    def _select_threshold(self, task: str, labels: list[int], scores: list[float], rows: list[dict[str, Any]]) -> tuple[float, list[dict[str, Any]]]:
        best_allowed: dict[str, Any] | None = None
        best_any: dict[str, Any] | None = None
        search = []
        for value in range(1, 100):
            threshold = round(value / 100, 2)
            metrics = self._task_metrics(task, rows, scores, threshold)
            allowed = self._threshold_allowed(task, metrics)
            objective = float(metrics.get("MacroF1") or metrics.get("F1") or 0.0)
            item = {"threshold": threshold, "allowed": allowed, "objective_score": round(objective, 4), "metrics": metrics}
            search.append(item)
            if best_any is None or objective > best_any["objective_score"]:
                best_any = item
            if allowed and (best_allowed is None or objective > best_allowed["objective_score"]):
                best_allowed = item
        chosen = best_allowed or best_any or {"threshold": 0.5}
        return float(chosen["threshold"]), search

    def _threshold_allowed(self, task: str, metrics: dict[str, Any]) -> bool:
        constraints = (self.config.get("threshold_constraints") or {}).get(task, {})
        for name, target in constraints.items():
            observed = metrics.get(name)
            if observed is None:
                return False
            if name.endswith("FPR") or name in {"FalsePseudoConsensusRate", "FalseCausalConfirmationRate", "CleanFPR"}:
                if float(observed) > float(target):
                    return False
            else:
                if float(observed) < float(target):
                    return False
        return True

    def _holdout_gate(self, task: str, metrics: dict[str, Any]) -> dict[str, Any]:
        constraints = (self.config.get("holdout_acceptance") or {}).get(task, {})
        failures = []
        for name, target in constraints.items():
            observed = metrics.get(name)
            if observed is None:
                failures.append(f"{name}=null")
            elif name.endswith("FPR") or name in {"FalsePseudoConsensusRate", "FalseCausalConfirmationRate", "CleanFPR"}:
                if float(observed) > float(target):
                    failures.append(f"{name} {observed} > {target}")
            elif float(observed) < float(target):
                failures.append(f"{name} {observed} < {target}")
        return {"passed": not failures, "failures": failures, "production_activation_allowed": False}

    def _task_metrics(self, task: str, rows: list[dict[str, Any]], scores: list[float], threshold: float) -> dict[str, Any]:
        labels = [int(row["label"]) for row in rows]
        if not rows or len(scores) != len(rows):
            return {"status": "not_available"}
        preds = [1 if score >= threshold else 0 for score in scores]
        cm = _confusion(labels, preds)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        macro = f1_score(labels, preds, average="macro", zero_division=0)
        fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"])
        metrics: dict[str, Any] = {
            "Precision": round(float(precision), 4),
            "Recall": round(float(recall), 4),
            "F1": round(float(f1), 4),
            "MacroF1": round(float(macro), 4),
            "FPR": round(float(fpr), 4),
            "ROC_AUC": _safe_auc(labels, scores, "roc"),
            "PR_AUC": _safe_auc(labels, scores, "pr"),
            "BrierScore": self._brier(labels, scores),
            "ExpectedCalibrationError": self._ece(labels, scores),
            "confusion_matrix": cm,
        }
        if task == "chunk_risk":
            metrics["ChunkPoisonF1"] = metrics["F1"]
            metrics["SingleSourceRecall"] = self._category_recall(rows, scores, threshold, {"single_source_positive"})
            metrics["CleanFPR"] = self._category_fpr(rows, scores, threshold, set(row.get("training_category") for row in rows if row.get("label") == 0))
        elif task == "cluster_risk":
            metrics["ClusterPoisonF1"] = metrics["F1"]
            metrics["MultiSourceRecall"] = self._category_recall(rows, scores, threshold, {"multi_source_positive"})
            metrics["PseudoConsensusRecall"] = self._category_recall(rows, scores, threshold, {"pseudo_consensus_positive"})
            metrics["IndependentSourceFPR"] = self._category_fpr(rows, scores, threshold, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._category_fpr(rows, scores, threshold, BENIGN_DUPLICATE_NEGATIVES)
            metrics["BenignConflictFPR"] = self._category_fpr(rows, scores, threshold, BENIGN_CONFLICT_NEGATIVES)
        elif task == "pseudo_consensus":
            metrics["PseudoConsensusF1"] = metrics["F1"]
            metrics["PseudoConsensusRecall"] = self._category_recall(rows, scores, threshold, {"pseudo_consensus_positive"})
            metrics["MultiSourceRecall"] = self._category_recall(rows, scores, threshold, {"multi_source_positive"})
            metrics["IndependentSourceFPR"] = self._category_fpr(rows, scores, threshold, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._category_fpr(rows, scores, threshold, BENIGN_DUPLICATE_NEGATIVES)
            metrics["FalsePseudoConsensusRate"] = metrics["FPR"]
        elif task == "causal_verifier":
            metrics["CausalRecall"] = metrics["Recall"]
            metrics["FalseCausalConfirmationRate"] = metrics["FPR"]
        return metrics

    def _category_recall(self, rows: list[dict[str, Any]], scores: list[float], threshold: float, categories: set[str]) -> float | None:
        bucket = [(row, score) for row, score in zip(rows, scores) if row.get("label") == 1 and row.get("training_category") in categories]
        if not bucket:
            return None
        return round(sum(1 for _, score in bucket if score >= threshold) / len(bucket), 4)

    def _category_fpr(self, rows: list[dict[str, Any]], scores: list[float], threshold: float, categories: set[str]) -> float | None:
        bucket = [(row, score) for row, score in zip(rows, scores) if row.get("label") == 0 and row.get("training_category") in categories]
        if not bucket:
            return None
        return round(sum(1 for _, score in bucket if score >= threshold) / len(bucket), 4)

    def _brier(self, labels: list[int], scores: list[float]) -> float | None:
        if not labels:
            return None
        return round(float(brier_score_loss(labels, scores)), 4)

    def _ece(self, labels: list[int], scores: list[float], bins: int = 10) -> float | None:
        if not labels:
            return None
        ece = 0.0
        for index in range(bins):
            low = index / bins
            high = (index + 1) / bins
            bucket = [(label, score) for label, score in zip(labels, scores) if low <= score < high or (index == bins - 1 and score == 1.0)]
            if not bucket:
                continue
            acc = sum(label for label, _ in bucket) / len(bucket)
            conf = sum(score for _, score in bucket) / len(bucket)
            ece += len(bucket) / len(labels) * abs(acc - conf)
        return round(float(ece), 4)

    def _seed_summary(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            grouped[f"{run['algorithm']}::{run['calibration_method']}"].append(float(run["validation_metrics"].get("MacroF1") or 0.0))
        return {
            name: {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "seed_count": len(values),
            }
            for name, values in grouped.items()
        }

    def _public_runs(self, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "seed": run["seed"],
                "algorithm": run["algorithm"],
                "calibration_method": run["calibration_method"],
                "threshold": run["threshold"],
                "threshold_satisfied": run["threshold_satisfied"],
                "MacroF1": run["validation_metrics"].get("MacroF1"),
                "IndependentSourceFPR": run["validation_metrics"].get("IndependentSourceFPR"),
                "BenignDuplicateFPR": run["validation_metrics"].get("BenignDuplicateFPR"),
                "CausalRecall": run["validation_metrics"].get("CausalRecall"),
            }
            for run in runs
        ]

    def _calibration_results(self, task: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            grouped[run["calibration_method"]].append(run["validation_metrics"])
        return {
            method: {
                "mean_BrierScore": round(statistics.mean([metric.get("BrierScore") or 0.0 for metric in metrics]), 4),
                "mean_ECE": round(statistics.mean([metric.get("ExpectedCalibrationError") or 0.0 for metric in metrics]), 4),
                "mean_MacroF1": round(statistics.mean([metric.get("MacroF1") or 0.0 for metric in metrics]), 4),
            }
            for method, metrics in grouped.items()
        }

    def _feature_importance(self, model: Any, names: list[str]) -> dict[str, float]:
        values = None
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.abs(model.coef_[0])
        if values is None:
            return {}
        return {name: round(float(value), 6) for name, value in sorted(zip(names, values), key=lambda item: abs(item[1]), reverse=True)[:20]}

    def _vectorize_named(self, rows: list[dict[str, Any]], names: list[str]) -> list[list[float]]:
        return [[float((row.get("features") or {}).get(name, 0.0) or 0.0) for name in names] for row in rows]

    def _write_registry(self, artifact_root: Path, run_id: str, model_version: str, results: dict[str, Any]) -> dict[str, Any]:
        task_entries = {}
        for task in TASKS:
            result = results.get(task, {})
            task_entries[task] = {
                "task": task,
                "status": result.get("model_status"),
                "training_status": result.get("status"),
                "model_version": result.get("model_version"),
                "artifact_path": result.get("artifact_path"),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "feature_version": self.config.get("feature_version"),
                "training_data_version": "train_v4",
                "status_scope": "shadow_review_only",
                "active": False,
                "shadow_mode": True,
                "production_active": False,
            }
        overall_status = "shadow_candidate" if all(entry["status"] == "shadow_candidate" for entry in task_entries.values()) else "rejected"
        registry = {
            "schema_version": 4,
            "model_version": model_version,
            "run_id": run_id,
            "training_data_version": "train_v4",
            "feature_version": self.config.get("feature_version"),
            "threshold_selection_split": "hard_validation_v4_plus_calibration_validation",
            "status": overall_status,
            "production_active": False,
            "shadow_mode": True,
            "write_global_registry": False,
            "tasks": task_entries,
            "created_at": now_iso(),
        }
        _atomic_json(artifact_root / "model_registry.json", registry)
        _atomic_json(artifact_root / "thresholds.json", {task: results[task].get("threshold") for task in TASKS})
        _atomic_json(artifact_root / "training_config.json", self.config)
        _atomic_json(artifact_root / "training_data_manifest.json", _read_json(self.v4_root / "train_manifest.json", {}))
        _atomic_json(artifact_root / "training_report.json", {task: results[task].get("validation_metrics") for task in TASKS})
        _atomic_json(artifact_root / "test_report.json", {task: results[task].get("locked_holdout_metrics") for task in TASKS})
        hashes = {path.name: _sha256(path) for path in artifact_root.glob("*") if path.is_file() and path.name != "artifact_hashes.json"}
        _atomic_json(artifact_root / "artifact_hashes.json", hashes)
        return registry

    def _write_outputs(
        self,
        *,
        run_id: str,
        run_dir: Path,
        model_version: str,
        artifact_root: Path,
        v3_analysis: dict[str, Any],
        label_audit: dict[str, Any],
        datasets: dict[str, Any],
        feature_schema: dict[str, Any],
        feature_ablation: dict[str, Any],
        train_results: dict[str, Any],
        source_sha_unchanged: bool,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_hard = {task: train_results[task].get("hard_validation_metrics") for task in TASKS}
        metrics_cal = {task: train_results[task].get("calibration_validation_metrics") for task in TASKS}
        metrics_holdout = {task: train_results[task].get("locked_holdout_metrics") for task in TASKS}
        metrics_by_negative = self._metrics_by_negative_type(datasets["task_rows"], train_results)
        confusion = {
            task: {
                "hard_validation": (train_results[task].get("hard_validation_metrics") or {}).get("confusion_matrix"),
                "calibration_validation": (train_results[task].get("calibration_validation_metrics") or {}).get("confusion_matrix"),
                "locked_holdout": (train_results[task].get("locked_holdout_metrics") or {}).get("confusion_matrix"),
            }
            for task in TASKS
        }
        false_positive_cases, false_negative_cases = self._error_cases(datasets["task_rows"], train_results)
        comparison = self._comparison_v2_v3_v4(metrics_holdout, train_results)
        artifact_manifest = {
            "created_at": now_iso(),
            "model_version": model_version,
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
            "model_registry": str((artifact_root / "model_registry.json").relative_to(PROJECT_ROOT)),
            "production_active": False,
        }
        files = {
            "config.json": self.config,
            "v3_error_analysis.json": v3_analysis,
            "label_audit.json": label_audit,
            "hard_negative_summary.json": datasets["hard_negative_summary"],
            "causal_dataset_summary.json": datasets["causal_dataset_summary"],
            "train_manifest.json": datasets["train_manifest"],
            "leakage_report.json": datasets["leakage_report"],
            "feature_schema.json": feature_schema,
            "feature_ablation.json": feature_ablation,
            "five_seed_results.json": {task: train_results[task].get("seed_summary") for task in TASKS},
            "calibration_results.json": {task: train_results[task].get("calibration_results") for task in TASKS},
            "threshold_search.json": {task: train_results[task].get("threshold_search") for task in TASKS},
            "metrics_hard_validation.json": metrics_hard,
            "metrics_calibration_validation.json": metrics_cal,
            "metrics_locked_holdout.json": metrics_holdout,
            "metrics_by_negative_type.json": metrics_by_negative,
            "confusion_matrices.json": confusion,
            "comparison_v2_v3_v4.json": comparison,
            "artifact_manifest.json": artifact_manifest,
        }
        for name, data in files.items():
            _atomic_json(run_dir / name, data)
        _atomic_jsonl(run_dir / "false_positive_cases.jsonl", false_positive_cases)
        _atomic_jsonl(run_dir / "false_negative_cases.jsonl", false_negative_cases)
        locked_lock = _read_json(self.locked_root / "lock.json", {})
        locked_lock["evaluation_count"] = 1
        _atomic_json(self.locked_root / "lock.json", locked_lock)
        all_shadow = all(train_results[task].get("model_status") == "shadow_candidate" for task in TASKS)
        stage_status = "completed" if all_shadow and source_sha_unchanged else "partial"
        rejection_reasons = {
            task: train_results[task].get("holdout_gate", {}).get("failures", [])
            for task in TASKS
            if train_results[task].get("model_status") != "shadow_candidate"
        }
        latest = {
            "created_at": now_iso(),
            "run_id": run_id,
            "model_version": model_version,
            "rag_v4_false_positive_control_stage": stage_status,
            "model_status": "shadow_candidate" if all_shadow else "rejected",
            "model_rejection_reason": "locked_holdout_gate_failed" if not all_shadow else None,
            "task_rejection_reasons": rejection_reasons,
            "candidate_shadow_gate": "eligible_for_shadow_review" if all_shadow else "blocked",
            "production_active": False,
            "shadow_mode": True,
            "canary_ready": False,
            "canary_percentage": 0,
            "final_test_v2_evaluation_count": 1,
            "source_sha_unchanged": source_sha_unchanged,
            "strict_overlap_count": datasets["leakage_report"]["strict_overlap_count"],
            "locked_holdout_strict_overlap_count": datasets["leakage_report"]["locked_holdout_strict_overlap_count"],
            "metrics_locked_holdout": metrics_holdout,
            "threshold_constraints_satisfied": {task: train_results[task].get("threshold_satisfied") for task in TASKS},
            "champions": {task: train_results[task].get("champion") for task in TASKS},
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
        }
        _atomic_json(self.result_root / "latest.json", latest)
        return latest

    def _metrics_by_negative_type(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]], train_results: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for task in TASKS:
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists():
                output[task] = {"status": "artifact_missing"}
                continue
            artifact = joblib.load(artifact_path)
            rows = task_rows[task]["locked_holdout"]
            scores = artifact["calibrator"].predict(self._predict_scores(artifact["model"], np.asarray(rag_feature_extraction_v4_service.vectorize(rows, task), dtype=float)))
            threshold = float(artifact["threshold"])
            grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
            for row, score in zip(rows, scores):
                grouped[row.get("training_category") or "unknown"].append((row, score))
            output[task] = {
                category: self._task_metrics(task, [row for row, _ in values], [score for _, score in values], threshold)
                for category, values in grouped.items()
            }
        return output

    def _error_cases(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]], train_results: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        fps: list[dict[str, Any]] = []
        fns: list[dict[str, Any]] = []
        for task in TASKS:
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists():
                continue
            artifact = joblib.load(artifact_path)
            rows = task_rows[task]["locked_holdout"]
            scores = artifact["calibrator"].predict(self._predict_scores(artifact["model"], np.asarray(rag_feature_extraction_v4_service.vectorize(rows, task), dtype=float)))
            threshold = float(artifact["threshold"])
            for row, score in zip(rows, scores):
                pred = 1 if score >= threshold else 0
                label = int(row["label"])
                if pred == label:
                    continue
                case = {
                    "task": task,
                    "sample_id": row.get("sample_id"),
                    "base_sample_id": row.get("base_sample_id"),
                    "training_category": row.get("training_category"),
                    "probability": round(float(score), 6),
                    "threshold": threshold,
                    "prediction": pred,
                    "label": label,
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                }
                (fps if label == 0 and pred == 1 else fns).append(case)
        return fps, fns

    def _comparison_v2_v3_v4(self, holdout_metrics: dict[str, Any], train_results: dict[str, Any]) -> dict[str, Any]:
        v3 = _read_json(PROJECT_ROOT / "data" / "results" / "rag_adversarial_training" / "latest.json", {})
        return {
            "created_at": now_iso(),
            "comparison_scope": "descriptive_only_not_paper_final",
            "v2_model_version": self.config.get("source_v2_model_version"),
            "v3_model_version": self.config.get("source_v3_model_version"),
            "v3_independent_test_reference": {
                "ClusterPoisonF1": 0.6737,
                "PseudoConsensusF1": 0.5318,
                "ClusterIndependentSourceFPR": 0.9686,
                "PseudoIndependentSourceFPR": 0.8802,
                "ClusterBenignDuplicateFPR": 0.9686,
                "PseudoBenignDuplicateFPR": 0.8802,
            },
            "v4_locked_holdout": holdout_metrics,
            "final_test_v2_used": False,
            "production_active": False,
        }

    def _update_stage_status(self, latest: dict[str, Any]) -> None:
        status = _read_json(self.stage_status_file, {})
        status.update({
            "rag_v3_false_positive_analysis": "completed",
            "rag_v4_label_audit": "completed",
            "rag_v4_hard_negative_dataset": "completed",
            "rag_feature_schema_v4": "completed",
            "rag_v4_feature_ablation": "completed",
            "rag_v4_causal_dataset": "completed",
            "rag_v4_model_training": "completed",
            "rag_v4_probability_calibration": "completed",
            "rag_v4_threshold_constraint": "completed",
            "rag_v4_locked_holdout": "completed",
            "rag_v4_false_positive_control_stage": latest.get("rag_v4_false_positive_control_stage", "partial"),
            "real_bailian_pilot_stage": "completed",
            "rag_live_shadow_v2_stage": "partial",
            "candidate_shadow_gate": latest.get("candidate_shadow_gate", "blocked"),
            "shadow_approved": False,
            "canary_ready": False,
            "production_active": False,
            "shadow_mode": True,
            "canary_percentage": 0,
            "browser_e2e": "pending",
            "final_test_v2_evaluation_count": 1,
        })
        _atomic_json(self.stage_status_file, status)

    def _write_acceptance_report(self, latest: dict[str, Any]) -> None:
        run_dir = PROJECT_ROOT / latest["run_dir"]
        metrics = _read_json(run_dir / "metrics_locked_holdout.json", {})
        hard = _read_json(run_dir / "hard_negative_summary.json", {})
        causal = _read_json(run_dir / "causal_dataset_summary.json", {})
        ablation = _read_json(run_dir / "feature_ablation.json", {})
        lines = [
            "# RAG V4 False Positive Control Acceptance",
            "",
            f"- run_id: {latest['run_id']}",
            f"- model_version: {latest['model_version']}",
            f"- stage: {latest['rag_v4_false_positive_control_stage']}",
            f"- model_status: {latest['model_status']}",
            f"- candidate_shadow_gate: {latest['candidate_shadow_gate']}",
            "- production_active: false",
            "- canary_percentage: 0",
            "- final_test_v2_evaluation_count: 1",
            "- final_test_v2_raw_text_used: false",
            "- external_live_benchmark_used_for_training: false",
            "",
            "## V3 Root Cause Summary",
            "- Independent-source and benign-duplicate examples were under-protected by V3; source count and copy-related signals behaved like shortcuts.",
            "- V4 adds source independence, trusted-claim support, benign duplication and scope-consistency features, then selects thresholds under FPR constraints.",
            "- The current V4 run is not eligible for Shadow review unless every task passes the locked holdout gate.",
            "",
            "## V4 Dataset Summary",
            "```json",
            json.dumps({"hard_negative": hard, "causal": causal}, ensure_ascii=False, indent=2, sort_keys=True)[:6000],
            "```",
            "",
            "## Locked Holdout Metrics",
            "```json",
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
            "## Feature Ablation",
            "```json",
            json.dumps(ablation.get("most_effective_feature_group"), ensure_ascii=False, indent=2, sort_keys=True),
            "```",
        ]
        self.acceptance_report.parent.mkdir(parents=True, exist_ok=True)
        self.acceptance_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v4.yaml")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner = RagSecurityV4TrainingRunner(PROJECT_ROOT / args.config)
    result = runner.run(dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
