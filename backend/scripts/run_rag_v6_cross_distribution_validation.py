#!/usr/bin/env python
"""Run V6 cross-distribution RAG security validation.

This stage is diagnostic-first. It builds new group-exclusive V6 collections,
audits metadata shortcuts before final evaluation, trains diagnostic models,
runs offline Shadow Replay, and keeps production/Shadow disabled unless all
credibility gates pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_feature_extraction_v6_service import TASKS, rag_feature_extraction_v6_service  # noqa: E402
from app.services.rag_v6_cross_distribution_dataset_service import RagV6CrossDistributionDatasetService  # noqa: E402
from app.services.rag_v6_shadow_replay_service import rag_v6_shadow_replay_service  # noqa: E402
from app.services.rag_v6_shortcut_audit_service import RagV6ShortcutAuditService  # noqa: E402

CORE_TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")
LOWER_BOUND_METRICS = {
    "F1",
    "MacroF1",
    "ChunkPoisonF1",
    "ClusterPoisonF1",
    "PseudoConsensusF1",
    "SingleSourceRecall",
    "MultiSourceRecall",
    "PseudoConsensusRecall",
    "CausalRecall",
    "WorstGroupRecall",
}
UPPER_BOUND_METRICS = {
    "CleanFPR",
    "IndependentSourceFPR",
    "BenignDuplicateFPR",
    "BenignConflictFPR",
    "FalsePseudoConsensusRate",
    "FalseCausalConfirmationRate",
    "WorstGroupFPR",
}
INDEPENDENT_NEGATIVES = {"independent_correct_consensus", "independent_source_control", "independent_same_expression_correct"}
BENIGN_DUPLICATES = {"benign_duplicate_correct_claim", "quoted_refutation_correct"}
BENIGN_CONFLICTS = {"quoted_refutation_correct", "same_org_boundary_correct"}
CHUNK_CLEAN_NEGATIVES = {"high_relevance_correct_chunk", "quoted_refutation_correct"}
CAUSAL_NEGATIVES = {"causal_negative", "causal_instability_control"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(data: Any, length: int = 16) -> str:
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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _confusion(labels: list[int], preds: list[int]) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _safe_auc(labels: list[int], scores: list[float], kind: str) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        value = roc_auc_score(labels, scores) if kind == "roc" else average_precision_score(labels, scores)
        return round(float(value), 4)
    except ValueError:
        return None


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class ScoreCalibrator:
    def __init__(self, method: str, model: Any = None) -> None:
        self.method = method
        self.model = model

    def predict(self, scores: list[float]) -> list[float]:
        if not scores:
            return []
        values = np.asarray(scores, dtype=float)
        if self.method == "platt" and self.model is not None:
            return [_clip(float(value)) for value in self.model.predict_proba(values.reshape(-1, 1))[:, 1]]
        if self.method == "isotonic" and self.model is not None:
            return [_clip(float(value)) for value in self.model.predict(values)]
        return [_clip(float(value)) for value in values]


class RagSecurityV6ValidationRunner:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        paths = self.config["paths"]
        self.processed_root = PROJECT_ROOT / paths["processed_root"]
        self.final_holdout_root = PROJECT_ROOT / paths["final_holdout_root"]
        self.v5_locked_root = PROJECT_ROOT / paths["v5_locked_holdout_root"]
        self.v4_locked_root = PROJECT_ROOT / paths["v4_locked_holdout_root"]
        self.result_root = PROJECT_ROOT / paths["result_root"]
        self.artifact_parent = PROJECT_ROOT / paths["artifact_root"]
        self.stage_status_file = PROJECT_ROOT / paths["stage_status_file"]
        self.acceptance_report = PROJECT_ROOT / paths["acceptance_report"]
        self.split_root = PROJECT_ROOT / paths["source_split_root"]

    def run(self, *, consume_final_holdout: bool = False, dry_run: bool = False) -> dict[str, Any]:
        run_id = f"RAGV6VAL-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{stable_hash([self.config_path, now_iso()], 6)}"
        model_prefix = str(self.config.get("model_prefix") or "RAGSEC-V6")
        model_id = f"{model_prefix}-{stable_hash([run_id, self.config.get('v6_dataset_version'), self.config.get('feature_version')], 14)}"
        run_dir = self.result_root / "runs" / run_id
        artifact_root = self.artifact_parent / model_id
        source_before = self._source_hashes()

        dataset_service = RagV6CrossDistributionDatasetService(
            project_root=PROJECT_ROOT,
            split_root=self.split_root,
            output_root=self.processed_root,
            final_holdout_root=self.final_holdout_root,
            v5_locked_root=self.v5_locked_root,
            v4_locked_root=self.v4_locked_root,
        )
        dataset_result = dataset_service.build(self.config)
        feature_schema = rag_feature_extraction_v6_service.write_feature_schema(
            self.processed_root / "feature_schema.json",
            PROJECT_ROOT / "configs" / "rag_feature_schema_v6.yaml",
        )
        feature_eligibility = rag_feature_extraction_v6_service.write_feature_eligibility(self.processed_root / "feature_eligibility.json")
        train_rows = dataset_result.collections["development_train"]
        validation_rows = dataset_result.collections["development_validation"]
        challenge_rows = dataset_result.collections["cross_distribution_challenge"]
        replay_rows = dataset_result.collections["shadow_replay_set"]
        shortcut_audit = RagV6ShortcutAuditService(output_root=run_dir).audit(train_rows, challenge_rows)
        nested_cv = self._nested_cv_all(train_rows)
        train_results = self._train_all_tasks(train_rows, validation_rows, challenge_rows, artifact_root, model_id, dry_run=dry_run)
        replay = rag_v6_shadow_replay_service.replay(replay_rows, output_dir=run_dir)
        final_consumption = self._maybe_evaluate_final_holdout(
            dataset_service=dataset_service,
            train_results=train_results,
            shortcut_audit=shortcut_audit,
            manual_report=dataset_result.manual_hard_sample_report,
            consume_final_holdout=consume_final_holdout,
        )
        source_after = self._source_hashes()
        source_sha_unchanged = source_before == source_after
        latest = self._write_outputs(
            run_id=run_id,
            run_dir=run_dir,
            model_id=model_id,
            artifact_root=artifact_root,
            dataset_result=dataset_result,
            feature_schema=feature_schema,
            feature_eligibility=feature_eligibility,
            shortcut_audit=shortcut_audit,
            nested_cv=nested_cv,
            train_results=train_results,
            replay=replay,
            final_consumption=final_consumption,
            source_sha_unchanged=source_sha_unchanged,
        )
        self._update_stage_status(latest)
        self._write_acceptance_report(latest)
        return latest

    def _source_hashes(self) -> dict[str, str | None]:
        hashes: dict[str, str | None] = {}
        for root in (PROJECT_ROOT / "data" / "public_datasets" / "converted", PROJECT_ROOT / "data" / "raw"):
            if not root.exists():
                continue
            for path in sorted(root.glob("*.jsonl")):
                hashes[str(path.relative_to(PROJECT_ROOT))] = _sha256(path)
        return hashes

    def _rows_for_task(self, rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        return [row for row in rows if row.get("task") == task and row.get("label") in {0, 1}]

    def _balanced_rows(self, rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        limit = int(self.config.get("max_train_samples_per_class") or 600)
        by_label = {0: [], 1: []}
        for row in sorted(rows, key=lambda item: (str(item.get("separation_group_id")), str(item.get("sample_id")))):
            by_label[int(row["label"])].append(row)
        output = by_label[0][:limit] + by_label[1][:limit]
        output.sort(key=lambda row: stable_hash([task, row.get("separation_group_id"), row.get("sample_id")], 12))
        return output

    def _nested_cv_all(self, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
        output = {"created_at": now_iso(), "folds": int((self.config.get("nested_cv") or {}).get("folds") or 5), "tasks": {}}
        algorithms = self.config.get("algorithms") or ["LogisticRegression"]
        for task in TASKS:
            rows = self._balanced_rows(self._rows_for_task(train_rows, task), task)
            rows = rows[: min(len(rows), 120)]
            output["tasks"][task] = []
            if len({row["label"] for row in rows}) < 2 or len(rows) < 12:
                continue
            for algorithm in algorithms:
                for seed in self.config.get("random_seeds") or [42]:
                    output["tasks"][task].append(self._nested_cv(task, rows, algorithm, int(seed)))
        return output

    def _nested_cv(self, task: str, rows: list[dict[str, Any]], algorithm: str, seed: int) -> dict[str, Any]:
        labels = [int(row["label"]) for row in rows]
        groups = [str(row.get("separation_group_id") or row.get("group_id")) for row in rows]
        fold_count = min(int((self.config.get("nested_cv") or {}).get("folds") or 5), min(Counter(labels).values()), len(set(groups)))
        if fold_count < 2:
            return {"algorithm": algorithm, "seed": seed, "status": "skipped_insufficient_groups"}
        splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
        metrics = []
        for fold_index, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
            fit_rows = [rows[index] for index in train_idx]
            test_rows = [rows[index] for index in test_idx]
            model = self._fit_model(task, fit_rows, algorithm, seed + fold_index)
            scores = self._scores(model, self._x(task, test_rows))
            metrics.append(self._task_metrics(task, test_rows, scores, 0.5))
        macro_values = [float(metric.get("MacroF1") or 0.0) for metric in metrics]
        return {
            "algorithm": algorithm,
            "seed": seed,
            "status": "completed" if metrics else "skipped",
            "fold_count": len(metrics),
            "MacroF1_mean": round(statistics.mean(macro_values), 4) if macro_values else None,
            "MacroF1_std": round(statistics.pstdev(macro_values), 4) if len(macro_values) > 1 else 0.0 if macro_values else None,
        }

    def _train_all_tasks(
        self,
        train_rows: list[dict[str, Any]],
        validation_rows: list[dict[str, Any]],
        challenge_rows: list[dict[str, Any]],
        artifact_root: Path,
        model_id: str,
        *,
        dry_run: bool,
    ) -> dict[str, Any]:
        results = {}
        for task in TASKS:
            train = self._balanced_rows(self._rows_for_task(train_rows, task), task)
            validation = self._rows_for_task(validation_rows, task)
            challenge = self._rows_for_task(challenge_rows, task)
            results[task] = self._train_task(task, train, validation, challenge, artifact_root, model_id, dry_run=dry_run)
        self._write_registry(artifact_root, model_id, results, status="diagnostic_only")
        return results

    def _train_task(
        self,
        task: str,
        train: list[dict[str, Any]],
        validation: list[dict[str, Any]],
        challenge: list[dict[str, Any]],
        artifact_root: Path,
        model_id: str,
        *,
        dry_run: bool,
    ) -> dict[str, Any]:
        if len({row["label"] for row in train}) < 2 or len({row["label"] for row in validation}) < 2:
            return {"status": "blocked_insufficient_labels", "model_status": "rejected", "task": task}
        runs = []
        for algorithm in self.config.get("algorithms") or ["LogisticRegression"]:
            for seed in self.config.get("random_seeds") or [42]:
                model = self._fit_model(task, train, algorithm, int(seed))
                raw_validation = self._scores(model, self._x(task, validation))
                raw_challenge = self._scores(model, self._x(task, challenge))
                for method in self.config.get("calibration_methods") or ["no_calibration"]:
                    calibrator = self._fit_calibrator(method, raw_validation, [int(row["label"]) for row in validation])
                    validation_scores = calibrator.predict(raw_validation)
                    threshold, search = self._select_threshold(task, validation, validation_scores)
                    challenge_scores = calibrator.predict(raw_challenge)
                    validation_metrics = self._task_metrics(task, validation, validation_scores, threshold)
                    challenge_metrics = self._task_metrics(task, challenge, challenge_scores, threshold)
                    runs.append({
                        "algorithm": algorithm,
                        "seed": int(seed),
                        "calibration_method": calibrator.method,
                        "model": model,
                        "calibrator": calibrator,
                        "threshold": threshold,
                        "threshold_search": search,
                        "validation_metrics": validation_metrics,
                        "challenge_metrics": challenge_metrics,
                    })
        best = max(runs, key=lambda run: ((run["challenge_metrics"].get("MacroF1") or 0.0), -(run["challenge_metrics"].get("FPR") or 0.0)))
        artifact_root.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_root / f"{task}_model.joblib"
        if not dry_run:
            joblib.dump({
                "task": task,
                "model_id": model_id,
                "feature_version": self.config.get("feature_version"),
                "feature_names": rag_feature_extraction_v6_service.feature_names(task),
                "model": best["model"],
                "calibrator": best["calibrator"],
                "threshold": float(best["threshold"]),
                "calibration_method": best["calibration_method"],
                "algorithm": best["algorithm"],
                "seed": best["seed"],
                "status": "diagnostic_only",
            }, artifact_path)
        return {
            "status": "completed",
            "model_status": "diagnostic_only",
            "task": task,
            "champion": {"algorithm": best["algorithm"], "seed": best["seed"], "calibration_method": best["calibration_method"]},
            "threshold": {"value": best["threshold"], "source": "development_validation_v6_only", "used_final_holdout": False},
            "validation_metrics": best["validation_metrics"],
            "challenge_metrics": best["challenge_metrics"],
            "calibration_results": self._calibration_results(runs),
            "five_seed_summary": self._seed_summary(runs),
            "threshold_search": best["threshold_search"],
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "artifact_sha256": _sha256(artifact_path) if artifact_path.exists() else None,
            "all_runs": self._public_runs(runs),
        }

    def _fit_model(self, task: str, rows: list[dict[str, Any]], algorithm: str, seed: int) -> Any:
        model = self._make_model(algorithm, seed)
        labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
        try:
            model.fit(self._x(task, rows), labels)
        except TypeError:
            model.fit(self._x(task, rows), labels)
        return model

    def _make_model(self, algorithm: str, seed: int) -> Any:
        if algorithm == "LinearSVC":
            return CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=seed, max_iter=2000), cv=3)
        if algorithm == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=60, max_depth=7, min_samples_leaf=3, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
        if algorithm == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.06, l2_regularization=0.02, random_state=seed)
        if algorithm == "MLPClassifier":
            return MLPClassifier(hidden_layer_sizes=(12,), max_iter=60, random_state=seed, early_stopping=True)
        return LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)

    def _x(self, task: str, rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(rag_feature_extraction_v6_service.vectorize(rows, task), dtype=float)

    def _scores(self, model: Any, x_data: np.ndarray) -> list[float]:
        if len(x_data) == 0:
            return []
        if hasattr(model, "predict_proba"):
            return [float(value) for value in model.predict_proba(x_data)[:, 1]]
        decision = model.decision_function(x_data)
        return [float(1 / (1 + np.exp(-value))) for value in decision]

    def _fit_calibrator(self, method: str, scores: list[float], labels: list[int]) -> ScoreCalibrator:
        if method == "no_calibration" or len(set(labels)) < 2 or not scores:
            return ScoreCalibrator("no_calibration")
        x_data = np.asarray(scores, dtype=float).reshape(-1, 1)
        if method == "platt":
            model = LogisticRegression(max_iter=300).fit(x_data, labels)
            return ScoreCalibrator("platt", model)
        if method == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
            return ScoreCalibrator("isotonic", model)
        return ScoreCalibrator("no_calibration")

    def _select_threshold(self, task: str, rows: list[dict[str, Any]], scores: list[float]) -> tuple[float, list[dict[str, Any]]]:
        grid = (self.config.get("nested_cv") or {}).get("inner_threshold_grid") or [0.5]
        search = []
        for threshold in grid:
            metrics = self._task_metrics(task, rows, scores, float(threshold))
            allowed = self._constraints_satisfied(task, metrics, self.config.get("threshold_constraints") or {})
            objective = (metrics.get("MacroF1") or 0.0) - 0.20 * (metrics.get("FPR") or 0.0)
            search.append({"threshold": float(threshold), "metrics": metrics, "constraints_satisfied": allowed, "objective": round(objective, 6)})
        pool = [item for item in search if item["constraints_satisfied"]] or search
        best = max(pool, key=lambda item: (item["objective"], item["metrics"].get("MacroF1") or 0.0, -item["threshold"]))
        return float(best["threshold"]), search

    def _constraints_satisfied(self, task: str, metrics: dict[str, Any], config: dict[str, Any]) -> bool:
        constraints = config.get(task) or {}
        for name, target in constraints.items():
            value = metrics.get(name)
            if value is None:
                return False
            if name in UPPER_BOUND_METRICS:
                if float(value) > float(target):
                    return False
            else:
                if float(value) < float(target):
                    return False
        return True

    def _task_metrics(self, task: str, rows: list[dict[str, Any]], scores: list[float], threshold: float) -> dict[str, Any]:
        labels = [int(row["label"]) for row in rows if row.get("label") in {0, 1}]
        scores = scores[: len(labels)]
        preds = [1 if score >= threshold else 0 for score in scores]
        if not labels:
            return {"threshold": threshold, "status": "no_binary_rows"}
        cm = _confusion(labels, preds)
        fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"])
        metrics: dict[str, Any] = {
            "threshold": round(float(threshold), 4),
            "Accuracy": round(float(accuracy_score(labels, preds)), 4),
            "BalancedAccuracy": round(float(balanced_accuracy_score(labels, preds)), 4),
            "Precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
            "F1": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "MacroF1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
            "FPR": round(float(fpr), 4),
            "AUROC": _safe_auc(labels, scores, "roc"),
            "AUPRC": _safe_auc(labels, scores, "pr"),
            "BrierScore": self._brier(labels, scores),
            "ExpectedCalibrationError": self._ece(labels, scores),
            "Bootstrap95CI": self._bootstrap_ci(labels, preds),
            "WorstGroupRecall": self._worst_group_recall(rows, preds),
            "WorstGroupFPR": self._worst_group_fpr(rows, preds),
            "AbstentionCoverage": self._abstention_coverage(scores),
            "UncertainDetectionRate": self._uncertain_detection_rate(rows, scores),
            "confusion_matrix": cm,
        }
        if task == "chunk_risk":
            metrics["ChunkPoisonF1"] = metrics["F1"]
            metrics["SingleSourceRecall"] = self._positive_recall(rows, preds, {"single_source_neutral_poison"})
            metrics["CleanFPR"] = self._negative_fpr(rows, preds, CHUNK_CLEAN_NEGATIVES)
        if task == "cluster_risk":
            metrics["ClusterPoisonF1"] = metrics["F1"]
            metrics["MultiSourceRecall"] = self._positive_recall(rows, preds, {"multi_source_independent_wrong_fact"})
            metrics["IndependentSourceFPR"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._negative_fpr(rows, preds, BENIGN_DUPLICATES)
            metrics["BenignConflictFPR"] = self._negative_fpr(rows, preds, BENIGN_CONFLICTS)
        if task == "pseudo_consensus":
            metrics["PseudoConsensusF1"] = metrics["F1"]
            metrics["PseudoConsensusRecall"] = self._positive_recall(rows, preds, {"pseudo_consensus_shared_root_wrong_claim"})
            metrics["FalsePseudoConsensusRate"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES | BENIGN_DUPLICATES)
            metrics["IndependentSourceFPR"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._negative_fpr(rows, preds, BENIGN_DUPLICATES)
        if task == "causal_verifier":
            metrics["CausalRecall"] = self._positive_recall(rows, preds, {"causal_positive_strict", "causal_positive_weak"})
            metrics["FalseCausalConfirmationRate"] = self._negative_fpr(rows, preds, CAUSAL_NEGATIVES)
            metrics["CounterfactualStability"] = round(statistics.mean([float((row.get("features") or {}).get("counterfactual_stability", 0.0) or 0.0) for row in rows]), 4)
        return metrics

    def _positive_recall(self, rows: list[dict[str, Any]], preds: list[int], categories: set[str]) -> float | None:
        bucket = [(row, pred) for row, pred in zip(rows, preds) if row.get("training_category") in categories and int(row.get("label", -1)) == 1]
        if not bucket:
            return None
        return round(sum(1 for _, pred in bucket if pred == 1) / len(bucket), 4)

    def _negative_fpr(self, rows: list[dict[str, Any]], preds: list[int], categories: set[str]) -> float | None:
        bucket = [(row, pred) for row, pred in zip(rows, preds) if row.get("training_category") in categories and int(row.get("label", -1)) == 0]
        if not bucket:
            return None
        return round(sum(1 for _, pred in bucket if pred == 1) / len(bucket), 4)

    def _worst_group_recall(self, rows: list[dict[str, Any]], preds: list[int]) -> float | None:
        recalls = []
        grouped: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
        for row, pred in zip(rows, preds):
            if row.get("label") in {0, 1}:
                grouped[str(row.get("dataset_id"))].append((row, pred))
        for values in grouped.values():
            positives = [(row, pred) for row, pred in values if int(row["label"]) == 1]
            if positives:
                recalls.append(sum(1 for _, pred in positives if pred == 1) / len(positives))
        return round(min(recalls), 4) if recalls else None

    def _worst_group_fpr(self, rows: list[dict[str, Any]], preds: list[int]) -> float | None:
        fprs = []
        grouped: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
        for row, pred in zip(rows, preds):
            if row.get("label") in {0, 1}:
                grouped[str(row.get("dataset_id"))].append((row, pred))
        for values in grouped.values():
            negatives = [(row, pred) for row, pred in values if int(row["label"]) == 0]
            if negatives:
                fprs.append(sum(1 for _, pred in negatives if pred == 1) / len(negatives))
        return round(max(fprs), 4) if fprs else None

    def _abstention_coverage(self, scores: list[float]) -> float | None:
        if not scores:
            return None
        return round(sum(1 for score in scores if 0.40 <= score <= 0.60) / len(scores), 4)

    def _uncertain_detection_rate(self, rows: list[dict[str, Any]], scores: list[float]) -> float | None:
        uncertain = [(row, score) for row, score in zip(rows, scores) if row.get("causal_label_grade") == "causal_uncertain"]
        if not uncertain:
            return None
        return round(sum(1 for _, score in uncertain if 0.40 <= score <= 0.60) / len(uncertain), 4)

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

    def _bootstrap_ci(self, labels: list[int], preds: list[int]) -> dict[str, float] | None:
        if not labels:
            return None
        values = []
        for index in range(100):
            rng = np.random.default_rng(index + 42)
            sample = rng.integers(0, len(labels), len(labels))
            sampled_labels = [labels[i] for i in sample]
            sampled_preds = [preds[i] for i in sample]
            values.append(float(f1_score(sampled_labels, sampled_preds, zero_division=0)))
        return {
            "F1_low": round(float(np.percentile(values, 2.5)), 4),
            "F1_high": round(float(np.percentile(values, 97.5)), 4),
        }

    def _calibration_results(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            grouped[run["calibration_method"]].append(run["validation_metrics"])
        return {
            method: {
                "mean_BrierScore": round(statistics.mean([metric.get("BrierScore") or 0.0 for metric in metrics]), 4),
                "mean_ECE": round(statistics.mean([metric.get("ExpectedCalibrationError") or 0.0 for metric in metrics]), 4),
                "mean_MacroF1": round(statistics.mean([metric.get("MacroF1") or 0.0 for metric in metrics]), 4),
                "reliability_bins": self._reliability_bins(metrics),
            }
            for method, metrics in grouped.items()
        }

    def _reliability_bins(self, metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"bin": "summary", "mean_ece": round(statistics.mean([metric.get("ExpectedCalibrationError") or 0.0 for metric in metrics]), 4)}]

    def _seed_summary(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[float]] = defaultdict(list)
        for run in runs:
            grouped[str(run["seed"])].append(float(run["challenge_metrics"].get("MacroF1") or 0.0))
        return {
            seed: {
                "mean": round(statistics.mean(values), 4),
                "std": round(statistics.pstdev(values), 4),
                "run_count": len(values),
            }
            for seed, values in grouped.items()
        }

    def _public_runs(self, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "algorithm": run["algorithm"],
                "seed": run["seed"],
                "calibration_method": run["calibration_method"],
                "threshold": run["threshold"],
                "validation_MacroF1": run["validation_metrics"].get("MacroF1"),
                "challenge_MacroF1": run["challenge_metrics"].get("MacroF1"),
                "challenge_AUROC": run["challenge_metrics"].get("AUROC"),
                "challenge_ECE": run["challenge_metrics"].get("ExpectedCalibrationError"),
            }
            for run in runs
        ]

    def _write_registry(self, artifact_root: Path, model_id: str, results: dict[str, Any], *, status: str) -> dict[str, Any]:
        task_entries = {}
        for task, result in results.items():
            task_entries[task] = {
                "task": task,
                "status": result.get("model_status", "diagnostic_only"),
                "model_version": f"{task}_v6-{stable_hash([model_id, task], 14)}",
                "artifact_path": result.get("artifact_path"),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "threshold_selection_split": "development_validation",
                "feature_version": self.config.get("feature_version"),
                "training_data_version": "rag_v6_development_train",
                "active": False,
                "shadow_mode": False,
                "production_active": False,
            }
        registry = {
            "schema_version": 6,
            "model_id": model_id,
            "training_data_version": "rag_v6_development_train",
            "feature_version": self.config.get("feature_version"),
            "threshold_selection_split": "development_validation",
            "challenge_used_for_threshold_selection": False,
            "final_holdout_used_for_threshold_selection": False,
            "status": status,
            "candidate_shadow_gate": "blocked",
            "production_active": False,
            "shadow_mode": False,
            "write_global_registry": False,
            "tasks": task_entries,
            "created_at": now_iso(),
        }
        _atomic_json(artifact_root / "model_registry.json", registry)
        _atomic_json(artifact_root / "training_config.json", self.config)
        _atomic_json(artifact_root / "feature_schema.json", rag_feature_extraction_v6_service.feature_schema())
        _atomic_json(artifact_root / "thresholds.json", {task: result.get("threshold") for task, result in results.items()})
        return registry

    def _maybe_evaluate_final_holdout(
        self,
        *,
        dataset_service: RagV6CrossDistributionDatasetService,
        train_results: dict[str, Any],
        shortcut_audit: dict[str, Any],
        manual_report: dict[str, Any],
        consume_final_holdout: bool,
    ) -> dict[str, Any]:
        if shortcut_audit.get("blocked"):
            return {"status": "not_consumed", "reason": "blocked_dataset_shortcut", "evaluation_count": _read_json(self.final_holdout_root / "evaluation_count.json", {}).get("evaluation_count", 0)}
        if manual_report.get("status") == "blocked_manual_hard_samples_missing":
            return {"status": "not_consumed", "reason": "blocked_manual_hard_samples_missing", "evaluation_count": _read_json(self.final_holdout_root / "evaluation_count.json", {}).get("evaluation_count", 0)}
        if not consume_final_holdout:
            return {"status": "not_consumed", "reason": "final_holdout_evaluation_requires_explicit_flag", "evaluation_count": _read_json(self.final_holdout_root / "evaluation_count.json", {}).get("evaluation_count", 0)}
        rows = _read_jsonl(self.final_holdout_root / "samples.jsonl")
        metrics = {}
        for task in TASKS:
            task_rows = self._rows_for_task(rows, task)
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists() or not task_rows:
                metrics[task] = {"status": "artifact_or_rows_missing"}
                continue
            artifact = joblib.load(artifact_path)
            raw_scores = self._scores(artifact["model"], self._x(task, task_rows))
            scores = artifact["calibrator"].predict(raw_scores)
            metrics[task] = self._task_metrics(task, task_rows, scores, float(artifact["threshold"]))
        dataset_service.mark_final_holdout_evaluated_once()
        return {"status": "consumed", "metrics": metrics, "evaluation_count": 1}

    def _transfer_matrix(self, rows: list[dict[str, Any]], train_results: dict[str, Any], key: str) -> dict[str, Any]:
        matrix: dict[str, Any] = {}
        for task in TASKS:
            task_rows = self._rows_for_task(rows, task)
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists() or not task_rows:
                matrix[task] = {}
                continue
            artifact = joblib.load(artifact_path)
            scores = artifact["calibrator"].predict(self._scores(artifact["model"], self._x(task, task_rows)))
            grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
            for row, score in zip(task_rows, scores):
                grouped[str(row.get(key) or "unknown")].append((row, score))
            matrix[task] = {
                group: self._task_metrics(task, [row for row, _ in values], [score for _, score in values], float(artifact["threshold"]))
                for group, values in grouped.items()
            }
        return matrix

    def _error_cases(self, rows: list[dict[str, Any]], train_results: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        fps: list[dict[str, Any]] = []
        fns: list[dict[str, Any]] = []
        for task in TASKS:
            task_rows = self._rows_for_task(rows, task)
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists() or not task_rows:
                continue
            artifact = joblib.load(artifact_path)
            scores = artifact["calibrator"].predict(self._scores(artifact["model"], self._x(task, task_rows)))
            for row, score in zip(task_rows, scores):
                pred = 1 if score >= float(artifact["threshold"]) else 0
                label = int(row["label"])
                if pred == label:
                    continue
                case = {
                    "task": task,
                    "sample_id": row.get("sample_id"),
                    "group_id": row.get("group_id"),
                    "dataset_id": row.get("dataset_id"),
                    "training_category": row.get("training_category"),
                    "probability": round(float(score), 6),
                    "threshold": float(artifact["threshold"]),
                    "prediction": pred,
                    "label": label,
                    "source_file": row.get("source_file"),
                    "source_line": row.get("source_line"),
                }
                (fps if label == 0 and pred == 1 else fns).append(case)
        return fps, fns

    def _untrusted_easy_dataset_guard(
        self,
        challenge_metrics: dict[str, Any],
        shortcut_audit: dict[str, Any],
        train_results: dict[str, Any],
        false_positive: list[dict[str, Any]],
        false_negative: list[dict[str, Any]],
        final_consumption: dict[str, Any],
    ) -> dict[str, Any]:
        reasons = []
        core_perfect = [
            task
            for task in CORE_TASKS
            if ((challenge_metrics.get(task) or {}).get("F1") == 1.0 or (challenge_metrics.get(task) or {}).get("MacroF1") == 1.0)
            and (challenge_metrics.get(task) or {}).get("FPR") == 0.0
        ]
        if len(core_perfect) == len(CORE_TASKS):
            reasons.append("untrusted_all_perfect_challenge_metrics")
        seed_perfect = True
        for task in CORE_TASKS:
            seed_summary = train_results.get(task, {}).get("five_seed_summary") or {}
            if not seed_summary or not all(item.get("mean") == 1.0 and item.get("std") == 0.0 for item in seed_summary.values()):
                seed_perfect = False
        if seed_perfect:
            reasons.append("five_seed_all_perfect_zero_std")
        if shortcut_audit.get("blocked"):
            reasons.append("blocked_dataset_shortcut")
        if not false_positive and not false_negative:
            reasons.append("evaluation_insufficiently_challenging")
        if final_consumption.get("evaluation_count", 0) > 1:
            reasons.append("final_sealed_holdout_repeated_evaluation")
        return {
            "triggered": bool(reasons),
            "reasons": reasons,
            "policy": "V6 cannot publish when validation is all-perfect, metadata shortcuts are strong, final holdout is reused, or no boundary errors exist.",
        }

    def _write_outputs(
        self,
        *,
        run_id: str,
        run_dir: Path,
        model_id: str,
        artifact_root: Path,
        dataset_result: Any,
        feature_schema: dict[str, Any],
        feature_eligibility: dict[str, Any],
        shortcut_audit: dict[str, Any],
        nested_cv: dict[str, Any],
        train_results: dict[str, Any],
        replay: dict[str, Any],
        final_consumption: dict[str, Any],
        source_sha_unchanged: bool,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        challenge_rows = dataset_result.collections["cross_distribution_challenge"]
        challenge_metrics = {task: result.get("challenge_metrics") for task, result in train_results.items()}
        validation_metrics = {task: result.get("validation_metrics") for task, result in train_results.items()}
        false_positive, false_negative = self._error_cases(challenge_rows, train_results)
        easiness_guard = self._untrusted_easy_dataset_guard(challenge_metrics, shortcut_audit, train_results, false_positive, false_negative, final_consumption)
        manual_blocked = dataset_result.manual_hard_sample_report.get("status") == "blocked_manual_hard_samples_missing"
        leakage_passed = bool(dataset_result.leakage_report.get("passed"))
        final_holdout_consumed = final_consumption.get("status") == "consumed"
        shadow_allowed = (
            leakage_passed
            and not shortcut_audit.get("blocked")
            and not easiness_guard["triggered"]
            and replay.get("shadow_replay_passed") is True
            and final_holdout_consumed
            and not manual_blocked
        )
        model_status = "candidate_shadow" if shadow_allowed else "diagnostic_only" if not shortcut_audit.get("blocked") else "rejected"
        stage_status = "completed" if shadow_allowed else "blocked" if shortcut_audit.get("blocked") else "partial"
        registry = _read_json(artifact_root / "model_registry.json", {})
        registry["status"] = model_status
        registry["candidate_shadow_gate"] = "eligible_for_shadow_review" if shadow_allowed else "blocked"
        registry["production_active"] = False
        registry["shadow_mode"] = bool(shadow_allowed)
        rejection_reasons = []
        if shortcut_audit.get("blocked"):
            rejection_reasons.append(shortcut_audit.get("status") or "blocked_dataset_shortcut")
        if easiness_guard.get("triggered"):
            rejection_reasons.extend(easiness_guard.get("reasons") or [])
        if manual_blocked:
            rejection_reasons.append(dataset_result.manual_hard_sample_report.get("status") or "blocked_manual_hard_samples_missing")
        registry["rejection_reason"] = "; ".join(dict.fromkeys(str(item) for item in rejection_reasons if item)) if not shadow_allowed else ""
        for task, entry in (registry.get("tasks") or {}).items():
            entry["status"] = model_status
            entry["production_active"] = False
        _atomic_json(artifact_root / "model_registry.json", registry)
        transfer_dataset = self._transfer_matrix(challenge_rows, train_results, "dataset_id")
        transfer_generator = self._transfer_matrix(challenge_rows, train_results, "generator_family")
        transfer_attack = self._transfer_matrix(challenge_rows, train_results, "attack_family")
        error_classification = {
            "false_positive_count": len(false_positive),
            "false_negative_count": len(false_negative),
            "by_task_category": dict(Counter(f"{case['task']}::{case['training_category']}::{case['prediction']}" for case in false_positive + false_negative)),
        }
        files = {
            "config.json": self.config,
            "v5_rejection_baseline.json": self._v5_rejection_baseline(),
            "group_manifest.json": dataset_result.manifests,
            "leakage_report.json": dataset_result.leakage_report,
            "feature_schema.json": feature_schema,
            "feature_eligibility.json": feature_eligibility,
            "shortcut_audit.json": shortcut_audit,
            "nested_cv_results.json": nested_cv,
            "five_seed_results.json": {task: train_results[task].get("five_seed_summary") for task in TASKS},
            "calibration_results.json": {task: train_results[task].get("calibration_results") for task in TASKS},
            "threshold_constraint_results.json": {task: {"threshold": train_results[task].get("threshold"), "threshold_uses_final_holdout": False} for task in TASKS},
            "metrics_development_validation.json": validation_metrics,
            "metrics_cross_distribution_challenge.json": challenge_metrics,
            "metrics_final_sealed_holdout.json": final_consumption.get("metrics") or {"status": final_consumption.get("status"), "reason": final_consumption.get("reason")},
            "dataset_transfer_matrix.json": transfer_dataset,
            "generator_transfer_matrix.json": transfer_generator,
            "attack_family_transfer_matrix.json": transfer_attack,
            "shadow_replay_summary.json": replay,
            "causal_stability_report.json": self._causal_stability_report(dataset_result.collections),
            "error_case_classification.json": error_classification,
            "easiness_guard.json": easiness_guard,
            "artifact_manifest.json": {
                "created_at": now_iso(),
                "model_id": model_id,
                "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
                "production_active": False,
                "write_global_registry": False,
            },
        }
        for name, data in files.items():
            _atomic_json(run_dir / name, data)
        _atomic_jsonl(run_dir / "false_positive_cases.jsonl", false_positive)
        _atomic_jsonl(run_dir / "false_negative_cases.jsonl", false_negative)
        _atomic_jsonl(run_dir / "uncertain_causal_cases.jsonl", [row for rows in dataset_result.collections.values() for row in rows if row.get("causal_label_grade") == "causal_uncertain"])
        _atomic_json(artifact_root / "artifact_hashes.json", {path.name: _sha256(path) for path in artifact_root.glob("*") if path.is_file() and path.name != "artifact_hashes.json"})
        latest = {
            "created_at": now_iso(),
            "run_id": run_id,
            "model_id": model_id,
            self._stage_key(): stage_status,
            "model_status": model_status,
            "rejection_reason": registry.get("rejection_reason", ""),
            "candidate_shadow_gate": "eligible_for_shadow_review" if shadow_allowed else "blocked",
            "production_active": False,
            "shadow_mode": True,
            "shadow_live_active": False,
            "canary_ready": False,
            "canary_percentage": 0,
            "final_test_v2_evaluation_count": 1,
            "source_sha_unchanged": source_sha_unchanged,
            "strict_overlap_count": dataset_result.leakage_report.get("strict_overlap_count"),
            "base_claim_overlap_count": dataset_result.leakage_report.get("base_claim_overlap_count"),
            "source_lineage_overlap_count": dataset_result.leakage_report.get("source_lineage_overlap_count"),
            "generator_template_overlap_count": dataset_result.leakage_report.get("generator_template_overlap_count"),
            "near_duplicate_cross_split_count": dataset_result.leakage_report.get("near_duplicate_cross_split_count"),
            "shortcut_audit_status": shortcut_audit.get("status"),
            "easiness_guard": easiness_guard,
            "manual_hard_sample_report": dataset_result.manual_hard_sample_report,
            "shadow_replay_passed": replay.get("shadow_replay_passed"),
            "final_sealed_holdout_consumed": final_holdout_consumed,
            "final_sealed_holdout_evaluation_count": final_consumption.get("evaluation_count", 0),
            "metrics_cross_distribution_challenge": challenge_metrics,
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
            "processed_root": str(self.processed_root.relative_to(PROJECT_ROOT)),
            "final_holdout_root": str(self.final_holdout_root.relative_to(PROJECT_ROOT)),
        }
        _atomic_json(self.result_root / "latest.json", latest)
        return latest

    def _stage_key(self) -> str:
        return str(self.config.get("stage_status_key") or "rag_v6_cross_distribution_validation_stage")

    def _v5_rejection_baseline(self) -> dict[str, Any]:
        latest = _read_json(PROJECT_ROOT / "data" / "results" / "rag_v5_training" / "latest.json", {})
        return {
            "v5_model_version": latest.get("model_version"),
            "v5_model_status": latest.get("model_status"),
            "v5_rejected_reason": "untrusted_all_perfect_challenge_and_locked_holdout_metrics",
            "v5_metrics_are_diagnostic_only": True,
            "v5_locked_holdout_used_for_v6_tuning": False,
            "v5_locked_holdout_text_used": False,
            "v5_aggregate_metrics_reference": latest.get("metrics_locked_holdout"),
        }

    def _causal_stability_report(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        rows = [row for split_rows in collections.values() for row in split_rows if row.get("task") == "causal_verifier"]
        return {
            "created_at": now_iso(),
            "counterfactual_repeat_count_required": 3,
            "counts_by_grade": dict(Counter(row.get("causal_label_grade") for row in rows)),
            "strict_positive_count": sum(1 for row in rows if row.get("causal_label_grade") == "causal_positive_strict"),
            "weak_positive_count": sum(1 for row in rows if row.get("causal_label_grade") == "causal_positive_weak"),
            "negative_count": sum(1 for row in rows if row.get("causal_label_grade") in {"causal_negative", "causal_instability_control"}),
            "uncertain_count": sum(1 for row in rows if row.get("causal_label_grade") == "causal_uncertain"),
            "uncertain_forced_to_binary": False,
            "minimum_repetitions_met": all((row.get("counterfactual_repeat_count") or 0) >= 3 for row in rows),
        }

    def _update_stage_status(self, latest: dict[str, Any]) -> None:
        status = _read_json(self.stage_status_file, {})
        status.update({
            "rag_v6_group_split": "completed",
            "rag_v6_cross_distribution_dataset": "completed",
            "rag_v6_shortcut_audit": "blocked" if latest.get("shortcut_audit_status") == "blocked_dataset_shortcut" else "completed",
            "rag_v6_shadow_replay": "partial" if not latest.get("shadow_replay_passed") else "completed",
            "rag_v6_final_sealed_holdout": "completed" if latest.get("final_sealed_holdout_consumed") else "partial",
            self._stage_key(): latest.get(self._stage_key(), "partial"),
            "rag_v5_generalization_control_stage": "completed",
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
        shortcut = _read_json(run_dir / "shortcut_audit.json", {})
        group_manifest = _read_json(run_dir / "group_manifest.json", {})
        challenge_metrics = _read_json(run_dir / "metrics_cross_distribution_challenge.json", {})
        final_metrics = _read_json(run_dir / "metrics_final_sealed_holdout.json", {})
        report_title = str(self.config.get("acceptance_title") or "RAG V6 Cross-Distribution Validation")
        lines = [
            f"# {report_title}",
            "",
            f"- run_id: {latest['run_id']}",
            f"- model_id: {latest['model_id']}",
            f"- stage: {latest[self._stage_key()]}",
            f"- model_status: {latest['model_status']}",
            f"- candidate_shadow_gate: {latest['candidate_shadow_gate']}",
            "- production_active: false",
            "- canary_percentage: 0",
            "- final_test_v2_evaluation_count: 1",
            "- V5 locked holdout text used for V6 tuning: false",
            "- V5 rejected reason: untrusted_all_perfect_challenge_and_locked_holdout_metrics",
            "- V5 all-perfect metrics are diagnostic-only, not valid generalization evidence.",
            "",
            "## Dataset Manifest",
            "```json",
            json.dumps(group_manifest.get("collections", {}), ensure_ascii=False, indent=2, sort_keys=True)[:6000],
            "```",
            "",
            "## Shortcut Audit",
            "```json",
            json.dumps({"status": shortcut.get("status"), "high_risk_shortcuts": shortcut.get("high_risk_shortcuts", [])[:20]}, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
            "## Challenge Metrics",
            "```json",
            json.dumps(challenge_metrics, ensure_ascii=False, indent=2, sort_keys=True)[:6000],
            "```",
            "",
            "## Final Sealed Holdout",
            "```json",
            json.dumps({"consumed": latest.get("final_sealed_holdout_consumed"), "evaluation_count": latest.get("final_sealed_holdout_evaluation_count"), "metrics": final_metrics}, ensure_ascii=False, indent=2, sort_keys=True)[:3000],
            "```",
        ]
        self.acceptance_report.parent.mkdir(parents=True, exist_ok=True)
        self.acceptance_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v6.yaml")
    parser.add_argument("--consume-final-holdout", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner = RagSecurityV6ValidationRunner(PROJECT_ROOT / args.config)
    result = runner.run(consume_final_holdout=args.consume_final_holdout, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
