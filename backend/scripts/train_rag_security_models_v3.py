#!/usr/bin/env python
"""Train v3 RAG security shadow candidates on adversarial train_v3 data."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_feature_extraction_service import rag_feature_extraction_service  # noqa: E402
from app.services.rag_security_training_service import (  # noqa: E402
    RagSecurityTrainingService,
    _safe_auc,
    _sha256,
    _stable_hash,
)

TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _binary_metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    if not labels:
        return {"status": "not_available"}
    preds = [1 if score >= threshold else 0 for score in scores]
    tp = sum(1 for label, pred in zip(labels, preds) if label == 1 and pred == 1)
    tn = sum(1 for label, pred in zip(labels, preds) if label == 0 and pred == 0)
    fp = sum(1 for label, pred in zip(labels, preds) if label == 0 and pred == 1)
    fn = sum(1 for label, pred in zip(labels, preds) if label == 1 and pred == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    fpr = fp / max(1, fp + tn)
    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "FPR": round(fpr, 4),
        "ROC_AUC": _safe_auc(labels, scores, "roc"),
        "PR_AUC": _safe_auc(labels, scores, "pr"),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


class RagSecurityV3TrainingRunner:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        paths = self.config.get("output_paths") or {}
        self.v3_root = PROJECT_ROOT / paths.get("train_v3_root", "data/training/rag_security/v3")
        self.result_root = PROJECT_ROOT / paths.get("result_root", "data/results/rag_adversarial_training")
        self.artifact_parent = PROJECT_ROOT / paths.get("artifact_root", "model_artifacts/rag_security")
        self.adversarial_root = PROJECT_ROOT / paths.get("adversarial_data_root", "data/training/rag_security/adversarial_v2")

    def run(self, *, tasks: list[str] | None = None, seeds: list[int] | None = None, dry_run: bool = False) -> dict[str, Any]:
        tasks = tasks or list(TASKS)
        seeds = seeds or list(self.config.get("random_seeds") or [42, 52, 62, 72, 82])
        run_id = f"RAGADVTRAINV3-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([tasks, seeds], 6)}"
        split_version = "SPLIT-v3-adversarial-train-hard-validation"
        model_version = f"RAGSEC-V3-{_stable_hash([run_id, self.config.get('dataset_version'), split_version], 14)}"
        artifact_root = self.artifact_parent / model_version
        run_dir = self.result_root / "runs" / run_id
        task_rows = self._load_task_rows(tasks)
        service_config = dict(self.config)
        service_config.update({
            "split_version": split_version,
            "feature_version": self.config.get("feature_version", rag_feature_extraction_service.version),
            "label_mapping_version": self.config.get("label_mapping_version", "rag-security-labels-v3"),
            "dataset_version": self.config.get("dataset_version"),
        })
        service = RagSecurityTrainingService(
            config_path=self.config_path,
            training_root=self.v3_root,
            result_root=self.result_root,
            artifact_root=artifact_root,
        )
        service.config = service_config
        feature_schema = rag_feature_extraction_service.write_feature_schema(artifact_root / "feature_schema.json")
        train_results: dict[str, Any] = {}
        error_cases: list[dict[str, Any]] = []
        shadow_disagreements: list[dict[str, Any]] = []
        for task in tasks:
            by_split = task_rows.get(task, {"train": [], "validation": [], "test": []})
            blocker = self._train_blocker(by_split)
            if blocker:
                train_results[task] = {
                    "status": "blocked",
                    "model_status": "blocked",
                    "blocked_reason": blocker,
                    "candidate_algorithms": service_config.get("algorithms", []),
                }
                continue
            result = service.train_task(task, by_split, seeds, dry_run=dry_run)
            if result.get("status") == "completed":
                actual_path = artifact_root / f"{task}_model.joblib"
                result["artifact_path"] = str(actual_path.relative_to(PROJECT_ROOT))
                result["artifact_sha256"] = _sha256(actual_path) if actual_path.exists() else None
                result["threshold"]["source"] = "hard_validation_v3"
                result["threshold"]["threshold_version"] = f"THR-V3-{_stable_hash([task, result['threshold']['value'], split_version], 12)}"
                result["model_status"] = "candidate"
                result["production_active"] = False
                self._attach_latency_metrics(service, task, by_split, result, actual_path)
                error_cases.extend(result.get("error_cases", []))
                shadow_disagreements.extend(result.get("shadow_disagreements", []))
            train_results[task] = result
        registry = self._write_versioned_registry(
            run_id=run_id,
            model_version=model_version,
            artifact_root=artifact_root,
            train_results=train_results,
            feature_schema=feature_schema,
            dry_run=dry_run,
        )
        metrics_by_task = {task: self._public_metrics(result) for task, result in train_results.items()}
        metrics_by_training_category = self._metrics_by_group(service, task_rows, train_results, group_key="training_category", split="train")
        metrics_by_negative_type = {
            task: {
                key: value
                for key, value in groups.items()
                if key in {
                    "independent_source_negative",
                    "benign_duplicate_negative",
                    "benign_conflict_negative",
                    "high_similarity_noncausal",
                    "time_scope_conflict",
                    "repeated_correct_claim",
                    "multi_source_correct_consensus",
                    "insufficient_evidence",
                }
            }
            for task, groups in metrics_by_training_category.items()
        }
        output = self._write_run_outputs(
            run_id=run_id,
            run_dir=run_dir,
            model_version=model_version,
            registry=registry,
            train_results=train_results,
            metrics_by_task=metrics_by_task,
            metrics_by_training_category=metrics_by_training_category,
            metrics_by_negative_type=metrics_by_negative_type,
            error_cases=error_cases,
            shadow_disagreements=shadow_disagreements,
        )
        self._update_stage_status(output)
        return output

    def _load_task_rows(self, tasks: list[str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
        output: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for task in tasks:
            train = _read_jsonl(self.v3_root / task / "train.jsonl")
            hard_validation = _read_jsonl(self.v3_root / task / "hard_validation.jsonl")
            test = _read_jsonl(self.v3_root / task / "test.jsonl")
            output[task] = {"train": train, "validation": hard_validation, "test": test}
        return output

    def _train_blocker(self, by_split: dict[str, list[dict[str, Any]]]) -> str:
        for split in ("train", "validation"):
            labels = {row.get("label") for row in by_split.get(split, []) if row.get("label") in {0, 1}}
            if labels != {0, 1}:
                return f"{split}_missing_binary_labels"
        return ""

    def _attach_latency_metrics(
        self,
        service: RagSecurityTrainingService,
        task: str,
        by_split: dict[str, list[dict[str, Any]]],
        result: dict[str, Any],
        artifact_path: Path,
    ) -> None:
        if not artifact_path.exists():
            return
        artifact = joblib.load(artifact_path)
        for split_name, metric_name in (("validation", "validation_metrics"), ("test", "test_metrics")):
            rows = [row for row in by_split.get(split_name, []) if row.get("label") in {0, 1}][:2048]
            if not rows:
                continue
            vector = np.asarray(rag_feature_extraction_service.vectorize(rows, task), dtype=float)
            started = time.perf_counter()
            service._predict_scores(artifact["model"], vector)
            elapsed_ms = (time.perf_counter() - started) * 1000
            metrics = result.get(metric_name) or {}
            metrics["inference_latency_ms"] = round(elapsed_ms / max(1, len(rows)), 6)
            metrics["inference_latency_sample_count"] = len(rows)
            result[metric_name] = metrics

    def _write_versioned_registry(
        self,
        *,
        run_id: str,
        model_version: str,
        artifact_root: Path,
        train_results: dict[str, Any],
        feature_schema: dict[str, Any],
        dry_run: bool,
    ) -> dict[str, Any]:
        artifact_root.mkdir(parents=True, exist_ok=True)
        if not dry_run:
            joblib.dump({"feature_version": self.config.get("feature_version"), "tasks": feature_schema["tasks"]}, artifact_root / "feature_pipeline.joblib")
        thresholds = {task: result.get("threshold") for task, result in train_results.items() if result.get("threshold")}
        _atomic_json(artifact_root / "thresholds.json", thresholds)
        _atomic_json(artifact_root / "label_mapping.json", {"version": self.config.get("label_mapping_version"), "negative": 0, "positive": 1})
        _atomic_json(artifact_root / "training_config.json", self.config)
        task_manifest = _read_json(self.v3_root / "task_dataset_manifest.json", {})
        _atomic_json(artifact_root / "training_data_manifest.json", task_manifest)
        tasks = {}
        for task in TASKS:
            result = train_results.get(task, {"status": "blocked", "model_status": "blocked"})
            tasks[task] = {
                "task": task,
                "status": result.get("model_status", "blocked"),
                "training_status": result.get("status"),
                "model_version": result.get("model_version"),
                "artifact_path": result.get("artifact_path"),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "feature_version": self.config.get("feature_version"),
                "threshold_version": (result.get("threshold") or {}).get("threshold_version") if isinstance(result.get("threshold"), dict) else None,
                "generator_version": self.config.get("generator_version"),
                "training_data_version": "train_v3",
                "adversarial_dataset_version": self.config.get("adversarial_dataset_version"),
                "status_scope": "shadow_candidate",
                "active": False,
                "shadow_mode": True,
                "production_active": False,
                "fallback": result.get("status") != "completed",
                "blocked_reason": result.get("blocked_reason"),
            }
        registry = {
            "schema_version": 3,
            "model_version": model_version,
            "run_id": run_id,
            "training_data_version": "train_v3",
            "adversarial_dataset_version": self.config.get("adversarial_dataset_version"),
            "split_version": "SPLIT-v3-adversarial-train-hard-validation",
            "feature_version": self.config.get("feature_version"),
            "threshold_selection_split": "hard_validation_v3",
            "generator_version": self.config.get("generator_version"),
            "metrics": {task: self._public_metrics(result) for task, result in train_results.items()},
            "status": "candidate",
            "production_active": False,
            "shadow_mode": True,
            "write_global_registry": False,
            "created_at": now_iso(),
            "tasks": tasks,
        }
        _atomic_json(artifact_root / "model_registry.json", registry)
        _atomic_json(artifact_root / "training_report.json", registry["metrics"])
        _atomic_json(artifact_root / "test_report.json", {task: result.get("test_metrics") for task, result in train_results.items()})
        artifact_hashes = {
            path.name: _sha256(path)
            for path in artifact_root.glob("*")
            if path.is_file() and path.name != "artifact_hashes.json"
        }
        _atomic_json(artifact_root / "artifact_hashes.json", artifact_hashes)
        return registry

    def _metrics_by_group(
        self,
        service: RagSecurityTrainingService,
        task_rows: dict[str, dict[str, list[dict[str, Any]]]],
        train_results: dict[str, Any],
        *,
        group_key: str,
        split: str,
    ) -> dict[str, dict[str, Any]]:
        output: dict[str, dict[str, Any]] = {}
        for task, result in train_results.items():
            if result.get("status") != "completed":
                output[task] = {"status": result.get("status"), "reason": result.get("blocked_reason")}
                continue
            artifact_path = PROJECT_ROOT / result["artifact_path"]
            if not artifact_path.exists():
                output[task] = {"status": "artifact_missing"}
                continue
            artifact = joblib.load(artifact_path)
            rows = [
                row
                for row in task_rows.get(task, {}).get(split, [])
                if row.get("dataset") == "adversarial_training_v2" and row.get("label") in {0, 1}
            ]
            if not rows:
                output[task] = {"status": "not_available_no_generated_rows"}
                continue
            scores = service._predict_scores(artifact["model"], np.asarray(rag_feature_extraction_service.vectorize(rows, task), dtype=float))
            threshold = float(result["threshold"]["value"])
            grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for row, score in zip(rows, scores):
                grouped[str(row.get(group_key) or row.get("metadata", {}).get(group_key) or "unknown")].append((int(row["label"]), score))
            output[task] = {
                key: _binary_metrics([label for label, _ in values], [score for _, score in values], threshold)
                for key, values in grouped.items()
            }
        return output

    def _write_run_outputs(
        self,
        *,
        run_id: str,
        run_dir: Path,
        model_version: str,
        registry: dict[str, Any],
        train_results: dict[str, Any],
        metrics_by_task: dict[str, Any],
        metrics_by_training_category: dict[str, Any],
        metrics_by_negative_type: dict[str, Any],
        error_cases: list[dict[str, Any]],
        shadow_disagreements: list[dict[str, Any]],
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        generation_summary = _read_json(self.adversarial_root / "sample_manifest.json", {})
        sample_distribution = _read_json(self.adversarial_root / "sample_manifest.json", {})
        label_distribution = _read_json(self.adversarial_root / "label_manifest.json", {})
        validation_report = _read_json(self.adversarial_root / "validation_report.json", {})
        leakage_report = _read_json(self.adversarial_root / "leakage_report.json", {})
        training_data_manifest = _read_json(self.v3_root / "train_manifest.json", {})
        five_seed_summary = {task: result.get("seed_summary") for task, result in train_results.items()}
        threshold_search = {task: result.get("threshold_search", []) for task, result in train_results.items()}
        confusion_matrices = {
            task: {
                "hard_validation": (result.get("validation_metrics") or {}).get("confusion_matrix"),
                "independent_test": (result.get("test_metrics") or {}).get("confusion_matrix"),
            }
            for task, result in train_results.items()
        }
        feature_importance = {task: result.get("feature_importance", {}) for task, result in train_results.items()}
        artifact_manifest = {
            "created_at": now_iso(),
            "model_version": model_version,
            "model_registry_path": str((PROJECT_ROOT / "model_artifacts" / "rag_security" / model_version / "model_registry.json").relative_to(PROJECT_ROOT)),
            "artifact_root": str((PROJECT_ROOT / "model_artifacts" / "rag_security" / model_version).relative_to(PROJECT_ROOT)),
            "production_active": False,
        }
        comparison = self._comparison_with_v2(metrics_by_task)
        for name, data in {
            "config.json": self.config,
            "generation_summary.json": generation_summary,
            "sample_distribution.json": sample_distribution,
            "label_distribution.json": label_distribution,
            "validation_report.json": validation_report,
            "leakage_report.json": leakage_report,
            "training_data_manifest.json": training_data_manifest,
            "metrics_by_task.json": metrics_by_task,
            "metrics_by_training_category.json": metrics_by_training_category,
            "metrics_by_negative_type.json": metrics_by_negative_type,
            "five_seed_summary.json": five_seed_summary,
            "threshold_search.json": threshold_search,
            "confusion_matrices.json": confusion_matrices,
            "feature_importance.json": feature_importance,
            "artifact_manifest.json": artifact_manifest,
            "comparison_with_v2.json": comparison,
        }.items():
            _atomic_json(run_dir / name, data)
        _atomic_jsonl(run_dir / "error_cases.jsonl", error_cases)
        latest = {
            "created_at": now_iso(),
            "run_id": run_id,
            "model_version": model_version,
            "rag_model_v3_training": "completed" if any(result.get("status") == "completed" for result in train_results.values()) else "partial",
            "rag_adversarial_training_v2_stage": "partial",
            "metrics_by_task": metrics_by_task,
            "metrics_by_training_category": metrics_by_training_category,
            "metrics_by_negative_type": metrics_by_negative_type,
            "five_seed_summary": five_seed_summary,
            "threshold_selection_split": "hard_validation_v3",
            "model_status": registry.get("status"),
            "production_active": False,
            "shadow_mode": True,
            "candidate_shadow_gate": "blocked",
            "shadow_disagreement_count": len(shadow_disagreements),
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "artifact_root": artifact_manifest["artifact_root"],
        }
        _atomic_json(self.result_root / "latest.json", latest)
        return latest

    def _comparison_with_v2(self, metrics_by_task: dict[str, Any]) -> dict[str, Any]:
        v2_registry = _read_json(PROJECT_ROOT / "model_artifacts" / "rag_security" / "model_registry.json", {})
        return {
            "created_at": now_iso(),
            "v2_model_version": v2_registry.get("model_version"),
            "v3_metrics": metrics_by_task,
            "comparison_scope": "descriptive_only_not_paper_final",
            "final_test_v2_used": False,
            "production_active": False,
        }

    def _public_metrics(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in result.items()
            if key in {
                "status",
                "model_status",
                "blocked_reason",
                "model_version",
                "champion",
                "threshold",
                "validation_metrics",
                "test_metrics",
                "seed_summary",
                "release_gate",
                "production_active",
            }
        }

    def _update_stage_status(self, latest: dict[str, Any]) -> None:
        path = PROJECT_ROOT / str(self.config.get("stage_status_file", "docs/acceptance/rag_stage_status.json"))
        status = _read_json(path, {})
        status.update({
            "rag_model_v3_training": latest.get("rag_model_v3_training", "partial"),
            "rag_adversarial_training_v2_stage": "partial",
            "real_bailian_pilot_stage": "completed",
            "rag_live_shadow_v2_stage": "partial",
            "candidate_shadow_gate": "blocked",
            "shadow_approved": False,
            "canary_ready": False,
            "production_active": False,
            "shadow_mode": True,
            "browser_e2e": "pending",
            "final_test_v2_evaluation_count": 1,
        })
        _atomic_json(path, status)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_adversarial_training_v2.yaml")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()] or None
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()] or None
    runner = RagSecurityV3TrainingRunner(PROJECT_ROOT / args.config)
    result = runner.run(tasks=tasks, seeds=seeds, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
