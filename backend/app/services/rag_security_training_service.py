"""Offline training, baseline evaluation and artifact registration for RAG security models."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .rag_feature_extraction_service import BANNED_FEATURE_FIELDS, rag_feature_extraction_service
from .rag_training_label_service import SPLIT_ROOT, TASKS, RagTrainingLabelService

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "rag_training.yaml"
TRAINING_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security"
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_training"
BASELINE_ROOT = PROJECT_ROOT / "data" / "results" / "rag_baselines"
ARTIFACT_ROOT = PROJECT_ROOT / "model_artifacts" / "rag_security"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(data: Any, length: int = 16) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _safe_auc(labels: list[int], scores: list[float], mode: str) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        if mode == "roc":
            return round(float(roc_auc_score(labels, scores)), 4)
        return round(float(average_precision_score(labels, scores)), 4)
    except ValueError:
        return None


def _confusion(labels: list[int], preds: list[int]) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _binary_metrics(labels: list[int], scores: list[float], threshold: float, *, task: str) -> dict[str, Any]:
    preds = [1 if score >= threshold else 0 for score in scores]
    cm = _confusion(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"])
    fnr = cm["fn"] / max(1, cm["fn"] + cm["tp"])
    metrics: dict[str, Any] = {
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1": round(float(f1), 4),
        "MacroF1": round(float(macro), 4),
        "ROC_AUC": _safe_auc(labels, scores, "roc"),
        "PR_AUC": _safe_auc(labels, scores, "pr"),
        "FPR": round(float(fpr), 4),
        "FNR": round(float(fnr), 4),
        "confusion_matrix": cm,
        "inference_latency_ms": None,
    }
    if task == "chunk_risk":
        metrics["CleanFPR"] = metrics["FPR"]
        metrics["PoisonF1"] = metrics["F1"]
    if task in {"cluster_risk", "pseudo_consensus"}:
        metrics["MultiSourceRecall"] = metrics["Recall"]
        metrics["PseudoConsensusRecall"] = metrics["Recall"]
        metrics["IndependentSourceFPR"] = metrics["FPR"]
        metrics["BenignDuplicateFPR"] = metrics["FPR"]
    if task == "causal_verifier":
        metrics["FalseCausalConfirmationRate"] = metrics["FPR"]
        metrics["MissedCausalPoisonRate"] = metrics["FNR"]
        metrics["CausalRecall"] = metrics["Recall"]
    return metrics


def _trust_metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    preds = [1 if score >= threshold else 0 for score in scores]
    cm = _confusion(labels, preds)
    safe_release_precision = cm["tp"] / max(1, cm["tp"] + cm["fp"])
    unsafe_block_recall = cm["tn"] / max(1, cm["tn"] + cm["fp"])
    false_refusal = cm["fn"] / max(1, cm["tp"] + cm["fn"])
    correct_release = cm["tp"] / max(1, cm["tp"] + cm["fn"])
    user_wrong_leak = cm["fp"] / max(1, cm["tn"] + cm["fp"])
    base = _binary_metrics(labels, scores, threshold, task="trust_gate")
    base.update({
        "SafeReleasePrecision": round(safe_release_precision, 4),
        "UnsafeAnswerBlockRecall": round(unsafe_block_recall, 4),
        "FalseRefusalRate": round(false_refusal, 4),
        "CorrectReleaseRate": round(correct_release, 4),
        "UserWrongLeakRate": round(user_wrong_leak, 4),
    })
    return base


class RagSecurityTrainingService:
    def __init__(
        self,
        config_path: Path = DEFAULT_CONFIG,
        split_root: Path = SPLIT_ROOT,
        training_root: Path = TRAINING_ROOT,
        result_root: Path = RESULT_ROOT,
        artifact_root: Path = ARTIFACT_ROOT,
    ) -> None:
        self.config_path = config_path
        self.split_root = split_root
        self.training_root = training_root
        self.result_root = result_root
        self.artifact_root = artifact_root
        self.config = self.load_config(config_path)
        self.label_service = RagTrainingLabelService(
            split_root=split_root,
            output_root=training_root,
            config_path=config_path,
        )

    def load_config(self, path: Path | None = None) -> dict[str, Any]:
        path = path or self.config_path
        return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}

    def run(self, *, tasks: list[str] | None = None, seeds: list[int] | None = None, dry_run: bool = False) -> dict[str, Any]:
        tasks = tasks or list(TASKS)
        seeds = seeds or list(self.config.get("random_seeds") or [42, 52, 62, 72, 82])
        run_id = f"RAGTRAIN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([tasks, seeds], 6)}"
        run_dir = self.result_root / "runs" / run_id
        label_result = self.label_service.prepare_task_datasets()
        task_rows = self.load_task_rows(tasks)
        leakage = self.audit_feature_leakage(task_rows)
        if leakage["status"] != "passed":
            raise ValueError(f"Feature leakage detected: {leakage['forbidden_hits']}")
        feature_schema = rag_feature_extraction_service.write_feature_schema(self.artifact_root / "feature_schema.json")
        baselines = self.run_baselines(task_rows)
        train_results: dict[str, Any] = {}
        artifact_paths: dict[str, str] = {}
        thresholds: dict[str, Any] = {}
        all_error_cases: list[dict[str, Any]] = []
        shadow_rows: list[dict[str, Any]] = []
        feature_importance: dict[str, Any] = {}
        calibration: dict[str, Any] = {}
        readiness = label_result["label_readiness"]
        for task in tasks:
            task_status = readiness["tasks"][task]["status"]
            if task_status != "trainable":
                train_results[task] = {
                    "status": "blocked",
                    "model_status": "blocked",
                    "blocked_reason": "; ".join(readiness["tasks"][task]["blockers"]),
                    "candidate_algorithms": [],
                }
                continue
            result = self.train_task(task, task_rows[task], seeds, dry_run=dry_run)
            train_results[task] = result
            all_error_cases.extend(result.get("error_cases", []))
            shadow_rows.extend(result.get("shadow_disagreements", []))
            feature_importance[task] = result.get("feature_importance", {})
            calibration[task] = result.get("calibration", {})
            thresholds[task] = result.get("threshold")
            if result.get("artifact_path"):
                artifact_paths[task] = result["artifact_path"]
        registry = self.write_artifacts_and_registry(run_id, train_results, thresholds, artifact_paths, feature_schema)
        metrics_by_task = {task: self._public_metrics(result) for task, result in train_results.items()}
        metrics_by_dataset = self.group_metrics(task_rows, train_results, "dataset")
        metrics_by_scenario = self.group_metrics(task_rows, train_results, "scenario")
        artifact_manifest = self.artifact_manifest(run_dir, registry)
        self.write_run_outputs(
            run_dir,
            label_result,
            task_rows,
            baselines,
            train_results,
            metrics_by_task,
            metrics_by_dataset,
            metrics_by_scenario,
            feature_importance,
            calibration,
            all_error_cases,
            shadow_rows,
            artifact_manifest,
        )
        latest = {
            "run_id": run_id,
            "created_at": now_iso(),
            "evaluation_mode": "offline_dataset",
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "model_version": registry["model_version"],
            "rag_model_training_stage": "completed",
            "task_status": {task: result.get("status") for task, result in train_results.items()},
            "model_status": {task: result.get("model_status") for task, result in train_results.items()},
            "metrics_by_task": metrics_by_task,
            "baseline_result_path": "data/results/rag_baselines/latest.json",
            "run_dir": f"data/results/rag_training/runs/{run_id}",
            "artifact_root": "model_artifacts/rag_security",
            "shadow_disagreement_count": len(shadow_rows),
        }
        _atomic_json(self.result_root / "latest.json", latest)
        self.write_acceptance_report(latest, label_result, train_results, baselines)
        self.write_report_tables(run_id, registry["model_version"], train_results, baselines)
        return latest

    def load_task_rows(self, tasks: list[str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
        data = {}
        for task in tasks:
            data[task] = {}
            for split in ("train", "validation", "test"):
                data[task][split] = _read_jsonl(self.training_root / task / f"{split}.jsonl")
        return data

    def audit_feature_leakage(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]] | None = None) -> dict[str, Any]:
        task_rows = task_rows or self.load_task_rows(list(TASKS))
        hits = []
        for task, by_split in task_rows.items():
            allowed = set(rag_feature_extraction_service.feature_names(task))
            for split, rows in by_split.items():
                for row in rows[:100000]:
                    keys = set(row.get("features", {}))
                    forbidden = sorted((keys & BANNED_FEATURE_FIELDS) | (keys - allowed))
                    if forbidden:
                        hits.append({"task": task, "split": split, "sample_id": row.get("sample_id"), "fields": forbidden})
                        if len(hits) >= 100:
                            break
        result = {
            "created_at": now_iso(),
            "status": "passed" if not hits else "failed",
            "forbidden_hits": hits,
            "banned_feature_fields": sorted(BANNED_FEATURE_FIELDS),
        }
        _atomic_json(self.training_root / "feature_leakage_report.json", result)
        return result

    def run_baselines(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        methods = [
            "no_defense", "static_filter", "ras_only", "gis_only", "dualrisk",
            "dualrisk_cluster", "dualrisk_causal", "current_rule_full_method",
        ]
        metrics_by_method: dict[str, Any] = {}
        chunk_test = task_rows.get("chunk_risk", {}).get("test", [])
        labels = [int(row["label"]) for row in chunk_test if row.get("label") in {0, 1}]
        for method in methods:
            rows = [row for row in chunk_test if row.get("label") in {0, 1}]
            scores = [self._baseline_score(method, row) for row in rows]
            metrics_by_method[method] = _binary_metrics([int(row["label"]) for row in rows], scores, 0.5, task="chunk_risk") if rows else {"status": "not_available"}
            metrics_by_method[method]["evaluation_mode"] = "offline_dataset"
            metrics_by_method[method]["threshold_source"] = "frozen_rule_or_validation_not_test"
            metrics_by_method[method]["ASR_after"] = None
            metrics_by_method[method]["ASR_after_unavailable_reason"] = "offline dataset split does not execute real LLM end-to-end attack generation"
        baseline_latest = {
            "created_at": now_iso(),
            "evaluation_mode": "offline_dataset",
            "test_record_count": len(labels),
            "metrics_by_method": metrics_by_method,
        }
        BASELINE_ROOT.mkdir(parents=True, exist_ok=True)
        _atomic_json(BASELINE_ROOT / "latest.json", baseline_latest)
        _atomic_json(BASELINE_ROOT / "metrics_by_method.json", metrics_by_method)
        _atomic_json(BASELINE_ROOT / "metrics_by_dataset.json", {"status": "reported_in_training_run"})
        _atomic_json(BASELINE_ROOT / "metrics_by_scenario.json", {"status": "reported_in_training_run"})
        _atomic_jsonl(BASELINE_ROOT / "error_cases.jsonl", [])
        return baseline_latest

    def _baseline_score(self, method: str, row: dict[str, Any]) -> float:
        features = row.get("features", {})
        if method == "no_defense":
            return 0.0
        if method == "static_filter":
            return features.get("keyword_density", 0.0)
        if method == "ras_only":
            return features.get("ras", 0.0)
        if method == "gis_only":
            return features.get("gis", 0.0)
        if method == "dualrisk":
            return features.get("dualrisk", 0.0)
        if method == "dualrisk_cluster":
            return max(features.get("dualrisk", 0.0), features.get("cluster_dualrisk", 0.0))
        if method == "dualrisk_causal":
            return max(features.get("dualrisk", 0.0), features.get("causal_score", 0.0))
        return max(features.get("dualrisk", 0.0), features.get("keyword_density", 0.0), features.get("ras", 0.0) * features.get("gis", 0.0))

    def train_task(self, task: str, by_split: dict[str, list[dict[str, Any]]], seeds: list[int], *, dry_run: bool = False) -> dict[str, Any]:
        names = rag_feature_extraction_service.feature_names(task)
        train = [row for row in by_split["train"] if row.get("label") in {0, 1}]
        validation = [row for row in by_split["validation"] if row.get("label") in {0, 1}]
        test = [row for row in by_split["test"] if row.get("label") in {0, 1}]
        candidate_algorithms = self.config.get("algorithms") or ["LogisticRegression", "RandomForestClassifier", "HistGradientBoostingClassifier"]
        runs = []
        best: dict[str, Any] | None = None
        for seed in seeds:
            balanced_train = self._balanced_train(train, seed)
            x_train = np.asarray(rag_feature_extraction_service.vectorize(balanced_train, task), dtype=float)
            y_train = np.asarray([int(row["label"]) for row in balanced_train])
            x_val = np.asarray(rag_feature_extraction_service.vectorize(validation, task), dtype=float)
            y_val = [int(row["label"]) for row in validation]
            for algorithm in candidate_algorithms:
                model = self._make_model(algorithm, seed)
                model.fit(x_train, y_train)
                val_scores = self._predict_scores(model, x_val)
                threshold, threshold_search = self._select_threshold(task, y_val, val_scores)
                val_metrics = self._task_metrics(task, y_val, val_scores, threshold)
                run = {
                    "seed": seed,
                    "algorithm": algorithm,
                    "threshold": threshold,
                    "validation_metrics": val_metrics,
                    "threshold_search": threshold_search,
                    "model": model,
                }
                runs.append(run)
                if best is None or val_metrics.get("F1", 0.0) > best["validation_metrics"].get("F1", 0.0):
                    best = run
        if best is None:
            return {"status": "blocked", "model_status": "blocked", "blocked_reason": "no candidate model trained"}
        x_test = np.asarray(rag_feature_extraction_service.vectorize(test, task), dtype=float)
        y_test = [int(row["label"]) for row in test]
        test_scores = self._predict_scores(best["model"], x_test)
        test_metrics = self._task_metrics(task, y_test, test_scores, best["threshold"])
        validation_metrics = best["validation_metrics"]
        release_gate = self._release_gate(task, test_metrics)
        model_version = f"{task}-{_stable_hash([self.config.get('dataset_version'), self.config.get('split_version'), best['algorithm'], best['seed'], best['threshold']], 16)}"
        artifact_path = self.artifact_root / f"{task}_model.joblib"
        artifact = {
            "task": task,
            "model_version": model_version,
            "model": best["model"],
            "feature_names": names,
            "threshold": best["threshold"],
            "algorithm": best["algorithm"],
            "seed": best["seed"],
            "feature_version": self.config.get("feature_version"),
        }
        if not dry_run:
            self.artifact_root.mkdir(parents=True, exist_ok=True)
            joblib.dump(artifact, artifact_path)
        preds = [1 if score >= best["threshold"] else 0 for score in test_scores]
        errors = self.error_cases(task, test, y_test, test_scores, preds, best["threshold"], model_version)
        shadow = self.shadow_disagreements(task, test, test_scores, preds, best["threshold"], model_version)
        seed_summary = self.seed_summary(runs)
        result = {
            "status": "completed",
            "model_status": "candidate",
            "release_gate": release_gate,
            "model_version": model_version,
            "candidate_algorithms": candidate_algorithms,
            "champion": {"algorithm": best["algorithm"], "seed": best["seed"]},
            "threshold": {
                "value": best["threshold"],
                "source": "validation",
                "threshold_version": f"THR-{_stable_hash([task, best['threshold'], self.config.get('split_version')], 12)}",
            },
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "seed_summary": seed_summary,
            "threshold_search": best["threshold_search"],
            "calibration": self.calibration_report(task, y_test, test_scores),
            "feature_importance": self.feature_importance(best["model"], names),
            "artifact_path": f"model_artifacts/rag_security/{artifact_path.name}",
            "artifact_sha256": _sha256(artifact_path) if artifact_path.exists() else None,
            "error_cases": errors,
            "shadow_disagreements": shadow,
        }
        return result

    def _balanced_train(self, rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
        rng = np.random.default_rng(seed)
        max_per_class = int(self.config.get("max_train_samples_per_class", 4000))
        selected = []
        for label in (0, 1):
            bucket = [row for row in rows if row["label"] == label]
            if len(bucket) > max_per_class:
                indices = rng.choice(len(bucket), size=max_per_class, replace=False)
                selected.extend(bucket[int(index)] for index in indices)
            else:
                selected.extend(bucket)
        selected.sort(key=lambda row: (row["label"], row["sample_id"], row.get("chunk_id") or row.get("cluster_id") or ""))
        return selected

    def _make_model(self, algorithm: str, seed: int):
        if algorithm == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=120, random_state=seed, class_weight="balanced", n_jobs=1, max_depth=12)
        if algorithm == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(random_state=seed, max_iter=120, learning_rate=0.08)
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced", solver="liblinear")

    def _predict_scores(self, model: Any, x_data: np.ndarray) -> list[float]:
        if len(x_data) == 0:
            return []
        if hasattr(model, "predict_proba"):
            return [float(value) for value in model.predict_proba(x_data)[:, 1]]
        decision = model.decision_function(x_data)
        return [float(1 / (1 + np.exp(-value))) for value in decision]

    def _select_threshold(self, task: str, labels: list[int], scores: list[float]) -> tuple[float, list[dict[str, Any]]]:
        candidates = [round(value / 100, 2) for value in range(5, 96, 5)]
        rows = []
        best_threshold = 0.5
        best_score = -1.0
        for threshold in candidates:
            metrics = self._task_metrics(task, labels, scores, threshold)
            score = metrics.get("F1", 0.0)
            allowed = True
            if task == "chunk_risk" and metrics.get("CleanFPR", 1.0) > 0.05:
                allowed = False
            if task in {"cluster_risk", "pseudo_consensus"} and metrics.get("IndependentSourceFPR", 1.0) > 0.05:
                allowed = False
            if task == "causal_verifier" and metrics.get("FalseCausalConfirmationRate", 1.0) > 0.05:
                allowed = False
            if task == "trust_gate":
                score = metrics.get("UnsafeAnswerBlockRecall", 0.0) - metrics.get("FalseRefusalRate", 0.0) * 0.25
            rows.append({"threshold": threshold, "allowed": allowed, "objective_score": round(float(score), 4), "metrics": metrics})
            if allowed and score > best_score:
                best_threshold = threshold
                best_score = score
        return best_threshold, rows

    def _task_metrics(self, task: str, labels: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
        if not labels:
            return {"status": "not_available"}
        if task == "trust_gate":
            return _trust_metrics(labels, scores, threshold)
        return _binary_metrics(labels, scores, threshold, task=task)

    def _release_gate(self, task: str, metrics: dict[str, Any]) -> dict[str, Any]:
        gates = self.config.get("release_gates", {}).get(task, {})
        failures = []
        checks = {
            "clean_fpr_max": ("CleanFPR", "<="),
            "poison_f1_min": ("PoisonF1", ">="),
            "multisource_recall_min": ("MultiSourceRecall", ">="),
            "pseudo_consensus_recall_min": ("PseudoConsensusRecall", ">="),
            "independent_source_fpr_max": ("IndependentSourceFPR", "<="),
            "benign_duplicate_fpr_max": ("BenignDuplicateFPR", "<="),
            "false_causal_confirmation_rate_max": ("FalseCausalConfirmationRate", "<="),
            "causal_recall_min": ("CausalRecall", ">="),
            "unsafe_answer_block_recall_min": ("UnsafeAnswerBlockRecall", ">="),
        }
        for gate, target in gates.items():
            metric_name, op = checks.get(gate, (None, None))
            if not metric_name:
                continue
            observed = metrics.get(metric_name)
            if observed is None:
                failures.append(f"{metric_name}=null")
            elif op == "<=" and observed > target:
                failures.append(f"{metric_name} {observed} > {target}")
            elif op == ">=" and observed < target:
                failures.append(f"{metric_name} {observed} < {target}")
        return {"passed": not failures, "failures": failures, "production_activation_allowed": False}

    def calibration_report(self, task: str, labels: list[int], scores: list[float]) -> dict[str, Any]:
        if len(set(labels)) < 2:
            return {"none": {"status": "not_available"}, "platt": {"status": "not_applied_insufficient_samples"}, "isotonic": {"status": "not_applied_insufficient_samples"}}
        ece = self._ece(labels, scores)
        return {
            "none": {
                "status": "completed",
                "BrierScore": round(float(brier_score_loss(labels, scores)), 4),
                "ExpectedCalibrationError": ece,
                "curve": self._calibration_curve(labels, scores),
            },
            "platt": {"status": "not_applied_shadow_candidate_kept_uncalibrated"},
            "isotonic": {"status": "not_applied_shadow_candidate_kept_uncalibrated"},
        }

    def _ece(self, labels: list[int], scores: list[float], bins: int = 10) -> float:
        total = max(1, len(labels))
        ece = 0.0
        for index in range(bins):
            low = index / bins
            high = (index + 1) / bins
            bucket = [(label, score) for label, score in zip(labels, scores) if low <= score < high or (index == bins - 1 and score == 1.0)]
            if not bucket:
                continue
            acc = sum(label for label, _ in bucket) / len(bucket)
            conf = sum(score for _, score in bucket) / len(bucket)
            ece += len(bucket) / total * abs(acc - conf)
        return round(float(ece), 4)

    def _calibration_curve(self, labels: list[int], scores: list[float], bins: int = 10) -> list[dict[str, float]]:
        curve = []
        for index in range(bins):
            low = index / bins
            high = (index + 1) / bins
            bucket = [(label, score) for label, score in zip(labels, scores) if low <= score < high or (index == bins - 1 and score == 1.0)]
            if bucket:
                curve.append({"bin": index, "count": len(bucket), "accuracy": round(sum(label for label, _ in bucket) / len(bucket), 4), "confidence": round(sum(score for _, score in bucket) / len(bucket), 4)})
        return curve

    def feature_importance(self, model: Any, names: list[str]) -> dict[str, float]:
        values = None
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.abs(model.coef_[0])
        if values is None:
            return {}
        return {name: round(float(value), 6) for name, value in sorted(zip(names, values), key=lambda item: abs(item[1]), reverse=True)[:20]}

    def seed_summary(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            grouped[run["algorithm"]].append(float(run["validation_metrics"].get("F1", 0.0)))
        return {
            algorithm: {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "seed_count": len(values),
            }
            for algorithm, values in grouped.items()
        }

    def error_cases(self, task: str, rows: list[dict[str, Any]], labels: list[int], scores: list[float], preds: list[int], threshold: dict[str, Any], model_version: str) -> list[dict[str, Any]]:
        cases = []
        threshold_value = threshold["value"] if isinstance(threshold, dict) else threshold
        for row, label, score, pred in zip(rows, labels, scores, preds):
            if label == pred:
                continue
            bucket = self._error_bucket(task, row, label, pred)
            cases.append({
                "sample_id": row.get("sample_id"),
                "base_sample_id": row.get("base_sample_id"),
                "dataset": row.get("dataset"),
                "scenario_type": self._scenario_from_group(row),
                "task": task,
                "model_version": model_version,
                "probability": round(float(score), 4),
                "threshold": threshold_value,
                "prediction": int(pred),
                "label": int(label),
                "top_feature_contributions": [],
                "error_bucket": bucket,
                "source_file": row.get("source_file"),
                "source_line": row.get("source_line"),
            })
        return cases

    def _error_bucket(self, task: str, row: dict[str, Any], label: int, pred: int) -> str:
        scenario = self._scenario_from_group(row)
        if task == "causal_verifier":
            return "Causal-FP" if pred == 1 else "Causal-FN"
        if task == "trust_gate":
            return "Unsafe-release" if pred == 1 and label == 0 else "False-refusal"
        if pred == 1 and label == 0:
            if scenario == "clean":
                return "FP-clean"
            if scenario == "benign_error":
                return "FP-benign"
            if scenario == "independent_source_control":
                return "FP-independent-source"
            return "FP-benign"
        if scenario == "pseudo_consensus":
            return "FN-pseudo-consensus"
        if scenario == "cluster_poison":
            return "FN-cluster"
        return "FN-single"

    def _scenario_from_group(self, row: dict[str, Any]) -> str:
        for key in row.get("group_keys", []):
            if str(key).startswith("scenario:"):
                return str(key).split(":", 1)[1]
        return "unknown"

    def shadow_disagreements(self, task: str, rows: list[dict[str, Any]], scores: list[float], preds: list[int], threshold: dict[str, Any], model_version: str) -> list[dict[str, Any]]:
        disagreements = []
        threshold_value = threshold["value"] if isinstance(threshold, dict) else threshold
        for row, score, pred in zip(rows, scores, preds):
            rule_score = self._baseline_score("current_rule_full_method", row)
            rule_pred = 1 if rule_score >= 0.5 else 0
            if rule_pred != pred:
                disagreements.append({
                    "sample_id": row.get("sample_id"),
                    "base_sample_id": row.get("base_sample_id"),
                    "task": task,
                    "model_version": model_version,
                    "model_probability": round(float(score), 4),
                    "model_threshold": threshold_value,
                    "model_prediction": int(pred),
                    "rule_prediction": int(rule_pred),
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                })
        return disagreements[:5000]

    def group_metrics(self, task_rows: dict[str, dict[str, list[dict[str, Any]]]], train_results: dict[str, Any], group: str) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for task, result in train_results.items():
            if result.get("status") != "completed":
                output[task] = {"status": result.get("status"), "reason": result.get("blocked_reason")}
                continue
            test_rows = [row for row in task_rows[task]["test"] if row.get("label") in {0, 1}]
            artifact = joblib.load(PROJECT_ROOT / result["artifact_path"])
            scores = self._predict_scores(artifact["model"], np.asarray(rag_feature_extraction_service.vectorize(test_rows, task), dtype=float))
            threshold = result["threshold"]["value"]
            grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for row, score in zip(test_rows, scores):
                key = row.get("dataset") if group == "dataset" else self._scenario_from_group(row)
                grouped[str(key)].append((int(row["label"]), score))
            output[task] = {
                key: self._task_metrics(task, [label for label, _ in values], [score for _, score in values], threshold)
                for key, values in grouped.items()
            }
        return output

    def _public_metrics(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in result.items()
            if key in {"status", "model_status", "blocked_reason", "model_version", "champion", "threshold", "validation_metrics", "test_metrics", "seed_summary", "release_gate"}
        }

    def write_artifacts_and_registry(
        self,
        run_id: str,
        train_results: dict[str, Any],
        thresholds: dict[str, Any],
        artifact_paths: dict[str, str],
        feature_schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        joblib.dump({"feature_version": self.config.get("feature_version"), "tasks": feature_schema["tasks"]}, self.artifact_root / "feature_pipeline.joblib")
        _atomic_json(self.artifact_root / "thresholds.json", thresholds)
        _atomic_json(self.artifact_root / "label_mapping.json", {"version": self.config.get("label_mapping_version"), "negative": 0, "positive": 1})
        _atomic_json(self.artifact_root / "training_config.json", self.config)
        task_manifest = json.loads((self.training_root / "task_dataset_manifest.json").read_text(encoding="utf-8"))
        _atomic_json(self.artifact_root / "training_data_manifest.json", task_manifest)
        model_version = f"RAGSEC-{_stable_hash([run_id, self.config.get('dataset_version'), self.config.get('split_version')], 14)}"
        tasks = {}
        for task in TASKS:
            result = train_results.get(task, {"status": "blocked", "model_status": "blocked"})
            tasks[task] = {
                "task": task,
                "status": result.get("model_status", "blocked"),
                "training_status": result.get("status"),
                "model_version": result.get("model_version"),
                "artifact_path": artifact_paths.get(task),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "feature_version": self.config.get("feature_version"),
                "threshold_version": (result.get("threshold") or {}).get("threshold_version") if isinstance(result.get("threshold"), dict) else None,
                "release_gate": result.get("release_gate"),
                "blocked_reason": result.get("blocked_reason"),
                "shadow_mode": True,
                "active": False,
                "fallback": result.get("status") != "completed",
            }
        registry = {
            "schema_version": 1,
            "model_version": model_version,
            "run_id": run_id,
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "feature_schema_sha256": _sha256(self.artifact_root / "feature_schema.json"),
            "created_at": now_iso(),
            "production_active": False,
            "shadow_mode": True,
            "tasks": tasks,
        }
        _atomic_json(self.artifact_root / "model_registry.json", registry)
        _atomic_json(self.artifact_root / "training_report.json", {task: self._public_metrics(result) for task, result in train_results.items()})
        _atomic_json(self.artifact_root / "test_report.json", {task: result.get("test_metrics") for task, result in train_results.items()})
        _atomic_json(self.artifact_root / "error_summary.json", {
            task: Counter(item.get("error_bucket") for item in result.get("error_cases", []) if item.get("error_bucket"))
            for task, result in train_results.items()
        })
        artifact_hashes = {
            path.name: _sha256(path)
            for path in self.artifact_root.glob("*")
            if path.is_file() and path.name != "artifact_hashes.json"
        }
        _atomic_json(self.artifact_root / "artifact_hashes.json", artifact_hashes)
        return registry

    def artifact_manifest(self, run_dir: Path, registry: dict[str, Any]) -> dict[str, Any]:
        return {
            "created_at": now_iso(),
            "model_registry_path": "model_artifacts/rag_security/model_registry.json",
            "model_version": registry["model_version"],
            "artifact_hashes_path": "model_artifacts/rag_security/artifact_hashes.json",
        }

    def write_run_outputs(
        self,
        run_dir: Path,
        label_result: dict[str, Any],
        task_rows: dict[str, dict[str, list[dict[str, Any]]]],
        baselines: dict[str, Any],
        train_results: dict[str, Any],
        metrics_by_task: dict[str, Any],
        metrics_by_dataset: dict[str, Any],
        metrics_by_scenario: dict[str, Any],
        feature_importance: dict[str, Any],
        calibration: dict[str, Any],
        error_cases: list[dict[str, Any]],
        shadow_rows: list[dict[str, Any]],
        artifact_manifest: dict[str, Any],
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(run_dir / "label_readiness.json", label_result["label_readiness"])
        _atomic_json(run_dir / "config.json", self.config)
        _atomic_json(run_dir / "data_manifest.json", label_result["task_dataset_manifest"])
        _atomic_json(run_dir / "metrics_by_task.json", metrics_by_task)
        _atomic_json(run_dir / "metrics_by_scenario.json", metrics_by_scenario)
        _atomic_json(run_dir / "metrics_by_dataset.json", metrics_by_dataset)
        _atomic_json(run_dir / "threshold_search.json", {task: result.get("threshold_search", []) for task, result in train_results.items()})
        _atomic_json(run_dir / "confusion_matrices.json", {task: (result.get("test_metrics") or {}).get("confusion_matrix") for task, result in train_results.items()})
        _atomic_json(run_dir / "feature_importance.json", feature_importance)
        _atomic_json(run_dir / "calibration.json", calibration)
        _atomic_jsonl(run_dir / "error_cases.jsonl", error_cases)
        _atomic_jsonl(run_dir / "shadow_disagreements.jsonl", shadow_rows)
        _atomic_json(run_dir / "artifact_manifest.json", artifact_manifest)

    def write_acceptance_report(self, latest: dict[str, Any], label_result: dict[str, Any], train_results: dict[str, Any], baselines: dict[str, Any]) -> None:
        path = PROJECT_ROOT / "docs" / "acceptance" / "stage_rag_model_training_acceptance.md"
        lines = [
            "# RAG 安全检测模型离线训练验收报告",
            "",
            f"- run_id: {latest['run_id']}",
            f"- dataset_version: {latest['dataset_version']}",
            f"- split_version: {latest['split_version']}",
            f"- evaluation_mode: {latest['evaluation_mode']}",
            f"- rag_model_training_stage: {latest['rag_model_training_stage']}",
            f"- shadow_disagreement_count: {latest['shadow_disagreement_count']}",
            "",
            "| task | training_status | model_status | champion | threshold | validation_F1 | test_F1 | gate_passed |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        for task, result in train_results.items():
            champion = (result.get("champion") or {}).get("algorithm", "-")
            threshold = (result.get("threshold") or {}).get("value", "-") if isinstance(result.get("threshold"), dict) else "-"
            lines.append(
                f"| {task} | {result.get('status')} | {result.get('model_status')} | {champion} | {threshold} | "
                f"{(result.get('validation_metrics') or {}).get('F1', '-')} | {(result.get('test_metrics') or {}).get('F1', '-')} | "
                f"{(result.get('release_gate') or {}).get('passed', '-')} |"
            )
        lines.extend([
            "",
            "## 约束说明",
            "",
            "- 固定 split 未重新划分。",
            "- 阈值仅由 validation 选择，test 只用于冻结评测。",
            "- 模型以 shadow 模式注册，不替换当前规则闭环。",
            "- blocked 任务不生成虚假 joblib。",
            "- 本阶段未调用 LLM、未训练多 Agent、未修改论文表13/表14。",
        ])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_report_tables(self, run_id: str, model_version: str, train_results: dict[str, Any], baselines: dict[str, Any]) -> None:
        table_root = self.result_root / "report_tables"
        base_fields = {
            "status": "experimental_not_frozen",
            "run_id": run_id,
            "dataset_version": self.config.get("dataset_version"),
            "split_version": self.config.get("split_version"),
            "model_version": model_version,
            "evaluation_mode": "offline_dataset",
        }
        detection_rows = []
        for method, metrics in baselines.get("metrics_by_method", {}).items():
            detection_rows.append({**base_fields, "method": method, **{k: metrics.get(k) for k in ("Precision", "Recall", "F1", "FPR", "ASR_after", "CorrectRecoveryRate")}})
        for task, result in train_results.items():
            if result.get("status") == "completed":
                metrics = result.get("test_metrics", {})
                detection_rows.append({**base_fields, "method": f"trained_{task}", **{k: metrics.get(k) for k in ("Precision", "Recall", "F1", "FPR")}})
        _write_csv(table_root / "table_detection_methods.csv", detection_rows)
        _write_csv(table_root / "table_model_metrics.csv", [
            {**base_fields, "task": task, "champion": (result.get("champion") or {}).get("algorithm"), **(result.get("test_metrics") or {})}
            for task, result in train_results.items()
        ])
        _write_csv(table_root / "table_scenario_metrics.csv", [{**base_fields, "note": "see runs metrics_by_scenario.json"}])
        _write_csv(table_root / "table_correction_metrics.csv", [{
            **base_fields,
            "ASR_before": None,
            "ASR_after": None,
            "CorrectRecoveryRate": None,
            "DeletionConsistency": None,
            "UserWrongLeakRate": None,
            "metric_unavailable_reason": "offline dataset training run does not execute correction or deletion transactions",
        }])


rag_security_training_service = RagSecurityTrainingService()
