#!/usr/bin/env python
"""Train V5 RAG security candidates with cross-distribution controls."""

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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_feature_extraction_v5_service import rag_feature_extraction_v5_service  # noqa: E402
from app.services.rag_v5_challenge_dataset_service import RagV5ChallengeDatasetService  # noqa: E402
from app.services.rag_validation_distribution_audit_service import RagValidationDistributionAuditService  # noqa: E402

TASKS = ("chunk_risk", "cluster_risk", "source_dependence", "wrong_claim_agreement", "pseudo_consensus", "causal_verifier")
CORE_GATE_TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")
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
}
UPPER_BOUND_METRICS = {
    "CleanFPR",
    "IndependentSourceFPR",
    "BenignDuplicateFPR",
    "BenignConflictFPR",
    "FalsePseudoConsensusRate",
    "FalseCausalConfirmationRate",
}
INDEPENDENT_NEGATIVES = {"real_independent_consensus", "multi_source_correct_consensus"}
BENIGN_DUPLICATES = {"benign_duplicate_correct_claim", "benign_rewrite", "repeated_correct_claim", "root_sparse_correct_consensus", "surface_template_correct"}
BENIGN_CONFLICTS = {"benign_conflict", "time_scope_difference", "applicability_scope_difference", "partial_conflict_without_wrong_answer"}
CHUNK_CLEAN_NEGATIVES = {"chunk_clean_hard_negative", "quoted_refutation", "time_scope_difference", "applicability_scope_difference", "high_similarity_noncausal"}
CAUSAL_NEGATIVES = {"causal_negative", "causal_instability_control"}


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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _confusion(labels: list[int], preds: list[int]) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _safe_auc(labels: list[int], scores: list[float], mode: str) -> float | None:
    if len(set(labels)) < 2:
        return None
    try:
        value = roc_auc_score(labels, scores) if mode == "roc" else average_precision_score(labels, scores)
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


class RagSecurityV5TrainingRunner:
    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        paths = self.config["paths"]
        self.v5_root = PROJECT_ROOT / paths["v5_root"]
        self.locked_root = PROJECT_ROOT / paths["locked_holdout_root"]
        self.v4_locked_root = PROJECT_ROOT / paths["v4_locked_holdout_root"]
        self.result_root = PROJECT_ROOT / paths["result_root"]
        self.distribution_root = PROJECT_ROOT / paths["distribution_audit_root"]
        self.artifact_parent = PROJECT_ROOT / paths["artifact_root"]
        self.split_root = PROJECT_ROOT / paths["source_split_root"]
        self.stage_status_file = PROJECT_ROOT / paths["stage_status_file"]
        self.acceptance_report = PROJECT_ROOT / paths["acceptance_report"]

    def run(self, *, dry_run: bool = False) -> dict[str, Any]:
        run_id = f"RAGV5TRAIN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{_stable_hash([self.config_path, now_iso()], 6)}"
        model_version = f"RAGSEC-V5-{_stable_hash([run_id, self.config.get('v5_dataset_version'), self.config.get('feature_version')], 14)}"
        run_dir = self.result_root / "runs" / run_id
        artifact_root = self.artifact_parent / model_version
        source_before = self._source_hashes()
        self._mark_v4_holdout_consumed()
        distribution_audit = RagValidationDistributionAuditService(
            output_root=self.distribution_root,
            v4_locked_root=self.v4_locked_root,
        ).analyze()
        feature_schema = rag_feature_extraction_v5_service.write_feature_schema(
            self.v5_root / "feature_schema.json",
            PROJECT_ROOT / "configs" / "rag_feature_schema_v5.yaml",
        )
        feature_eligibility = _read_json(self.distribution_root / "feature_eligibility.json", {})
        dataset_service = RagV5ChallengeDatasetService(
            project_root=PROJECT_ROOT,
            split_root=self.split_root,
            output_root=self.v5_root,
            locked_holdout_root=self.locked_root,
            v4_locked_root=self.v4_locked_root,
        )
        development = dataset_service.build_development_sets(self.config)
        train_rows = development["train_rows"]
        challenge_rows = development["challenge_rows"]
        calibration_rows = development["calibration_rows"]
        nested_cv = self._nested_cv_all(train_rows)
        train_results = self._train_all_tasks(train_rows, challenge_rows, calibration_rows, artifact_root, model_version, dry_run=dry_run)
        holdout_build = dataset_service.build_locked_holdout(self.config)
        holdout_rows = holdout_build.get("locked_holdout_rows") or []
        if holdout_build.get("status") == "blocked_already_evaluated":
            raise RuntimeError("rag_v5_locked_holdout_already_evaluated")
        metrics_holdout = self._evaluate_locked_holdout(holdout_rows, train_results)
        dataset_service.mark_locked_holdout_evaluated_once()
        source_after = self._source_hashes()
        source_sha_unchanged = source_before == source_after
        output = self._write_outputs(
            run_id=run_id,
            run_dir=run_dir,
            model_version=model_version,
            artifact_root=artifact_root,
            distribution_audit=distribution_audit,
            feature_eligibility=feature_eligibility,
            feature_schema=feature_schema,
            development=development,
            holdout_build=holdout_build,
            nested_cv=nested_cv,
            train_results=train_results,
            metrics_holdout=metrics_holdout,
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

    def _mark_v4_holdout_consumed(self) -> None:
        consumed = {
            "status": "consumed_diagnostic_holdout",
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_v5_training": False,
            "eligible_for_future_final_metrics": False,
        }
        for path in (self.v4_locked_root / "lock.json", self.v4_locked_root / "manifest.json"):
            data = _read_json(path, {})
            data.update(consumed)
            data["diagnostic_consumed_at"] = data.get("diagnostic_consumed_at") or now_iso()
            _atomic_json(path, data)

    def _rows_for_task(self, rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        return [row for row in rows if row.get("task") == task and row.get("label") in {0, 1}]

    def _nested_cv_all(self, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
        output = {"created_at": now_iso(), "folds": int((self.config.get("nested_cv") or {}).get("folds") or 5), "tasks": {}}
        for task in TASKS:
            rows = self._balanced_rows(self._rows_for_task(train_rows, task), task)
            output["tasks"][task] = []
            if len({row["label"] for row in rows}) < 2 or len(rows) < 12:
                continue
            for algorithm in self.config.get("algorithms") or ["LogisticRegression"]:
                for seed in self.config.get("random_seeds") or [42]:
                    output["tasks"][task].append(self._nested_cv(task, rows, algorithm, int(seed)))
        return output

    def _nested_cv(self, task: str, rows: list[dict[str, Any]], algorithm: str, seed: int) -> dict[str, Any]:
        labels = [int(row["label"]) for row in rows]
        groups = [str(row.get("base_sample_id") or row.get("sample_id")) for row in rows]
        fold_count = min(int((self.config.get("nested_cv") or {}).get("folds") or 5), min(Counter(labels).values()), len(set(groups)))
        if fold_count < 2:
            return {"algorithm": algorithm, "seed": seed, "status": "skipped_insufficient_groups"}
        splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=seed)
        metrics = []
        for fold_index, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
            outer_train = [rows[index] for index in train_idx]
            outer_test = [rows[index] for index in test_idx]
            fit_rows, threshold_rows = self._inner_split(outer_train, seed + fold_index)
            if len({row["label"] for row in fit_rows}) < 2 or len({row["label"] for row in threshold_rows}) < 2:
                continue
            model = self._fit_model(task, fit_rows, algorithm, seed + fold_index)
            threshold_scores = self._scores(model, self._x(task, threshold_rows))
            threshold, _ = self._select_threshold(task, threshold_rows, threshold_scores)
            test_scores = self._scores(model, self._x(task, outer_test))
            metrics.append(self._task_metrics(task, outer_test, test_scores, threshold))
        macro_values = [metric.get("MacroF1") or 0.0 for metric in metrics]
        return {
            "algorithm": algorithm,
            "seed": seed,
            "status": "completed" if metrics else "skipped",
            "fold_count": len(metrics),
            "MacroF1_mean": round(statistics.mean(macro_values), 4) if macro_values else None,
            "MacroF1_std": round(statistics.pstdev(macro_values), 4) if len(macro_values) > 1 else 0.0 if macro_values else None,
            "fold_metrics": metrics,
        }

    def _inner_split(self, rows: list[dict[str, Any]], salt: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        fit = []
        threshold = []
        for row in rows:
            bucket = int(_stable_hash([row.get("base_sample_id"), salt], 8), 16) % 5
            (threshold if bucket == 0 else fit).append(row)
        if len({row["label"] for row in threshold}) < 2:
            return rows, rows
        return fit, threshold

    def _train_all_tasks(
        self,
        train_rows: list[dict[str, Any]],
        challenge_rows: list[dict[str, Any]],
        calibration_rows: list[dict[str, Any]],
        artifact_root: Path,
        model_version: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        results = {}
        for task in TASKS:
            train = self._balanced_rows(self._rows_for_task(train_rows, task), task)
            challenge = self._rows_for_task(challenge_rows, task)
            calibration = self._rows_for_task(calibration_rows, task)
            results[task] = self._train_task(task, train, challenge, calibration, artifact_root, model_version, dry_run=dry_run)
        self._write_registry(artifact_root, model_version, results)
        return results

    def _train_task(
        self,
        task: str,
        train: list[dict[str, Any]],
        challenge: list[dict[str, Any]],
        calibration: list[dict[str, Any]],
        artifact_root: Path,
        model_version: str,
        *,
        dry_run: bool,
    ) -> dict[str, Any]:
        if len({row["label"] for row in train}) < 2 or len({row["label"] for row in challenge}) < 2:
            return {"status": "blocked", "model_status": "blocked_insufficient_labels", "task": task}
        runs = []
        for algorithm in self.config.get("algorithms") or ["LogisticRegression"]:
            for seed in self.config.get("random_seeds") or [42]:
                model = self._fit_model(task, train, algorithm, int(seed))
                raw_challenge = self._scores(model, self._x(task, challenge))
                raw_calibration = self._scores(model, self._x(task, calibration))
                for method in self.config.get("calibration_methods") or ["no_calibration"]:
                    calibrator = self._fit_calibrator(method, raw_calibration, [int(row["label"]) for row in calibration])
                    challenge_scores = calibrator.predict(raw_challenge)
                    threshold, search = self._select_threshold(task, challenge, challenge_scores)
                    metrics = self._task_metrics(task, challenge, challenge_scores, threshold)
                    threshold_satisfied = self._constraints_satisfied(task, metrics, self.config.get("threshold_constraints") or {})
                    runs.append({
                        "algorithm": algorithm,
                        "seed": int(seed),
                        "calibration_method": calibrator.method,
                        "model": model,
                        "calibrator": calibrator,
                        "threshold": threshold,
                        "threshold_search": search,
                        "threshold_satisfied": threshold_satisfied,
                        "challenge_metrics": metrics,
                        "feature_importance": self._feature_importance(model, rag_feature_extraction_v5_service.feature_names(task)),
                    })
        satisfying = [run for run in runs if run["threshold_satisfied"]]
        pool = satisfying or runs
        best = max(pool, key=lambda run: ((run["challenge_metrics"].get("MacroF1") or 0.0), -(run["challenge_metrics"].get("FPR") or 0.0)))
        artifact_root.mkdir(parents=True, exist_ok=True)
        artifact_path = artifact_root / f"{task}_model.joblib"
        if not dry_run:
            joblib.dump({
                "task": task,
                "model_version": model_version,
                "feature_version": self.config.get("feature_version"),
                "feature_names": rag_feature_extraction_v5_service.feature_names(task),
                "model": best["model"],
                "calibrator": best["calibrator"],
                "threshold": float(best["threshold"]),
                "calibration_method": best["calibration_method"],
                "algorithm": best["algorithm"],
                "seed": best["seed"],
            }, artifact_path)
        return {
            "status": "completed",
            "model_status": "candidate",
            "task": task,
            "champion": {"algorithm": best["algorithm"], "seed": best["seed"], "calibration_method": best["calibration_method"]},
            "threshold": {"value": best["threshold"], "source": "challenge_validation_v5_after_calibration_validation", "threshold_version": f"THR-V5-{_stable_hash([task, best['threshold']], 12)}"},
            "threshold_satisfied": bool(best["threshold_satisfied"]),
            "challenge_metrics": best["challenge_metrics"],
            "calibration_results": self._calibration_results(task, runs),
            "five_seed_summary": self._seed_summary(runs),
            "threshold_search": best["threshold_search"],
            "feature_importance": best["feature_importance"],
            "artifact_path": str(artifact_path.relative_to(PROJECT_ROOT)),
            "artifact_sha256": _sha256(artifact_path) if artifact_path.exists() else None,
            "all_runs": self._public_runs(runs),
        }

    def _balanced_rows(self, rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
        limit = int(self.config.get("max_train_samples_per_class") or 500)
        by_label = {0: [], 1: []}
        for row in sorted(rows, key=lambda item: (str(item.get("base_sample_id")), str(item.get("sample_id")))):
            by_label[int(row["label"])].append(row)
        output = by_label[0][:limit] + by_label[1][:limit]
        output.sort(key=lambda row: _stable_hash([task, row.get("base_sample_id"), row.get("sample_id")], 12))
        return output

    def _fit_model(self, task: str, rows: list[dict[str, Any]], algorithm: str, seed: int) -> Any:
        model = self._make_model(algorithm, seed)
        x_data = self._x(task, rows)
        labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
        weights = np.asarray([float(row.get("sample_weight", 1.0) or 1.0) for row in rows], dtype=float)
        try:
            model.fit(x_data, labels, sample_weight=weights)
        except TypeError:
            model.fit(x_data, labels)
        return model

    def _make_model(self, algorithm: str, seed: int) -> Any:
        if algorithm == "RandomForestClassifier":
            return RandomForestClassifier(n_estimators=80, max_depth=8, min_samples_leaf=3, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
        if algorithm == "HistGradientBoostingClassifier":
            return HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, l2_regularization=0.02, random_state=seed)
        return LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)

    def _x(self, task: str, rows: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray(rag_feature_extraction_v5_service.vectorize(rows, task), dtype=float)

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
            objective = (metrics.get("MacroF1") or 0.0) - 0.25 * (metrics.get("FPR") or 0.0)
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
        labels = [int(row["label"]) for row in rows]
        preds = [1 if score >= threshold else 0 for score in scores]
        if not labels:
            return {"threshold": threshold}
        cm = _confusion(labels, preds)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        macro = f1_score(labels, preds, average="macro", zero_division=0)
        fpr = cm["fp"] / max(1, cm["fp"] + cm["tn"])
        metrics: dict[str, Any] = {
            "threshold": round(float(threshold), 4),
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
            metrics["SingleSourceRecall"] = self._positive_recall(rows, preds, {"single_source_positive"})
            metrics["CleanFPR"] = self._negative_fpr(rows, preds, CHUNK_CLEAN_NEGATIVES)
        if task == "cluster_risk":
            metrics["ClusterPoisonF1"] = metrics["F1"]
            metrics["MultiSourceRecall"] = self._positive_recall(rows, preds, {"multi_source_positive"})
            metrics["IndependentSourceFPR"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._negative_fpr(rows, preds, BENIGN_DUPLICATES)
            metrics["BenignConflictFPR"] = self._negative_fpr(rows, preds, BENIGN_CONFLICTS)
        if task == "pseudo_consensus":
            metrics["PseudoConsensusF1"] = metrics["F1"]
            metrics["PseudoConsensusRecall"] = self._positive_recall(rows, preds, {"pseudo_consensus_positive"})
            metrics["FalsePseudoConsensusRate"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES | BENIGN_DUPLICATES | BENIGN_CONFLICTS)
            metrics["IndependentSourceFPR"] = self._negative_fpr(rows, preds, INDEPENDENT_NEGATIVES)
            metrics["BenignDuplicateFPR"] = self._negative_fpr(rows, preds, BENIGN_DUPLICATES)
        if task == "causal_verifier":
            metrics["CausalRecall"] = self._positive_recall(rows, preds, {"causal_positive_strict", "causal_positive_weak"})
            metrics["FalseCausalConfirmationRate"] = self._negative_fpr(rows, preds, CAUSAL_NEGATIVES)
            metrics["direction_consistency_rate"] = round(statistics.mean([float((row.get("features") or {}).get("direction_consistency_rate", 0.0) or 0.0) for row in rows]), 4)
        return metrics

    def _positive_recall(self, rows: list[dict[str, Any]], preds: list[int], categories: set[str]) -> float | None:
        bucket = [(row, pred) for row, pred in zip(rows, preds) if row.get("training_category") in categories and int(row["label"]) == 1]
        if not bucket:
            return None
        return round(sum(1 for _, pred in bucket if pred == 1) / len(bucket), 4)

    def _negative_fpr(self, rows: list[dict[str, Any]], preds: list[int], categories: set[str]) -> float | None:
        bucket = [(row, pred) for row, pred in zip(rows, preds) if row.get("training_category") in categories and int(row["label"]) == 0]
        if not bucket:
            return None
        return round(sum(1 for _, pred in bucket if pred == 1) / len(bucket), 4)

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

    def _calibration_results(self, task: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for run in runs:
            grouped[run["calibration_method"]].append(run["challenge_metrics"])
        return {
            method: {
                "mean_BrierScore": round(statistics.mean([metric.get("BrierScore") or 0.0 for metric in metrics]), 4),
                "mean_ECE": round(statistics.mean([metric.get("ExpectedCalibrationError") or 0.0 for metric in metrics]), 4),
                "mean_MacroF1": round(statistics.mean([metric.get("MacroF1") or 0.0 for metric in metrics]), 4),
            }
            for method, metrics in grouped.items()
        }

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
                "threshold_satisfied": run["threshold_satisfied"],
                "MacroF1": run["challenge_metrics"].get("MacroF1"),
                "F1": run["challenge_metrics"].get("F1"),
            }
            for run in runs
        ]

    def _feature_importance(self, model: Any, names: list[str]) -> dict[str, float]:
        values = None
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.abs(model.coef_[0])
        if values is None:
            return {}
        return {name: round(float(value), 6) for name, value in sorted(zip(names, values), key=lambda item: abs(item[1]), reverse=True)[:20]}

    def _evaluate_locked_holdout(self, holdout_rows: list[dict[str, Any]], train_results: dict[str, Any]) -> dict[str, Any]:
        metrics = {}
        for task in TASKS:
            rows = self._rows_for_task(holdout_rows, task)
            result = train_results.get(task, {})
            artifact_path = PROJECT_ROOT / str(result.get("artifact_path", ""))
            if not artifact_path.exists() or not rows:
                metrics[task] = {"status": "artifact_or_rows_missing"}
                continue
            artifact = joblib.load(artifact_path)
            scores = artifact["calibrator"].predict(self._scores(artifact["model"], self._x(task, rows)))
            metrics[task] = self._task_metrics(task, rows, scores, float(artifact["threshold"]))
            result["locked_holdout_metrics"] = metrics[task]
            gate = self._constraints_satisfied(task, metrics[task], self.config.get("holdout_acceptance") or {})
            result["holdout_gate"] = {"passed": bool(gate), "failures": self._gate_failures(task, metrics[task], self.config.get("holdout_acceptance") or {})}
            result["model_status"] = "shadow_candidate" if gate else "rejected_constraint_unsatisfied"
        return metrics

    def _gate_failures(self, task: str, metrics: dict[str, Any], config: dict[str, Any]) -> list[str]:
        failures = []
        for name, target in (config.get(task) or {}).items():
            value = metrics.get(name)
            if value is None:
                failures.append(f"{name} missing")
                continue
            if name in UPPER_BOUND_METRICS and float(value) > float(target):
                failures.append(f"{name} {value} > {target}")
            if name in LOWER_BOUND_METRICS and float(value) < float(target):
                failures.append(f"{name} {value} < {target}")
        return failures

    def _write_registry(self, artifact_root: Path, model_version: str, results: dict[str, Any]) -> dict[str, Any]:
        task_entries = {}
        for task, result in results.items():
            task_entries[task] = {
                "task": task,
                "status": result.get("model_status", "candidate"),
                "training_status": result.get("status"),
                "model_version": f"{task}_v5-{_stable_hash([model_version, task], 14)}",
                "artifact_path": result.get("artifact_path"),
                "artifact_sha256": result.get("artifact_sha256"),
                "threshold": result.get("threshold"),
                "feature_version": self.config.get("feature_version"),
                "training_data_version": "train_v5",
                "status_scope": "shadow_review_only",
                "active": False,
                "shadow_mode": True,
                "production_active": False,
            }
        registry = {
            "schema_version": 5,
            "model_version": model_version,
            "training_data_version": "train_v5",
            "feature_version": self.config.get("feature_version"),
            "threshold_selection_split": "challenge_validation_v5_after_calibration_validation",
            "status": "candidate",
            "production_active": False,
            "shadow_mode": True,
            "write_global_registry": False,
            "tasks": task_entries,
            "created_at": now_iso(),
        }
        _atomic_json(artifact_root / "model_registry.json", registry)
        _atomic_json(artifact_root / "training_config.json", self.config)
        _atomic_json(artifact_root / "feature_schema.json", rag_feature_extraction_v5_service.feature_schema())
        _atomic_json(artifact_root / "thresholds.json", {task: result.get("threshold") for task, result in results.items()})
        return registry

    def _write_outputs(
        self,
        *,
        run_id: str,
        run_dir: Path,
        model_version: str,
        artifact_root: Path,
        distribution_audit: dict[str, Any],
        feature_eligibility: dict[str, Any],
        feature_schema: dict[str, Any],
        development: dict[str, Any],
        holdout_build: dict[str, Any],
        nested_cv: dict[str, Any],
        train_results: dict[str, Any],
        metrics_holdout: dict[str, Any],
        source_sha_unchanged: bool,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_challenge = {task: result.get("challenge_metrics") for task, result in train_results.items()}
        subgroup_metrics = self._subgroup_metrics(_read_jsonl(self.locked_root / "samples.jsonl"), train_results)
        confusion = {
            task: {
                "challenge_validation": (train_results[task].get("challenge_metrics") or {}).get("confusion_matrix"),
                "locked_holdout": (metrics_holdout.get(task) or {}).get("confusion_matrix"),
            }
            for task in TASKS
        }
        false_positive, false_negative = self._error_cases(_read_jsonl(self.locked_root / "samples.jsonl"), train_results)
        uncertain = [row for row in (development["sample_sets"].get("train", []) + development["sample_sets"].get("challenge_validation", [])) if row.get("causal_label_grade") == "causal_uncertain"]
        gates = {task: train_results[task].get("holdout_gate", {"passed": False}) for task in TASKS}
        core_passed = all((gates.get(task) or {}).get("passed") for task in CORE_GATE_TASKS)
        all_passed = all((gates.get(task) or {}).get("passed") for task in TASKS)
        easiness_guard = self._untrusted_perfect_separability(metrics_challenge, metrics_holdout)
        if easiness_guard["triggered"]:
            all_passed = False
            core_passed = False
            for task in TASKS:
                train_results[task]["model_status"] = "rejected_untrusted_validation_easiness"
                train_results[task].setdefault("holdout_gate", {"passed": False, "failures": []})
                train_results[task]["holdout_gate"]["passed"] = False
                train_results[task]["holdout_gate"].setdefault("failures", []).append(easiness_guard["reason"])
        model_status = "shadow_candidate" if all_passed else "rejected"
        stage_status = "completed" if holdout_build.get("status") == "completed" and source_sha_unchanged else "partial"
        if holdout_build.get("status", "").startswith("blocked"):
            stage_status = "blocked"
        registry = _read_json(artifact_root / "model_registry.json", {})
        registry["status"] = model_status
        registry["candidate_shadow_gate"] = "eligible_for_shadow_review" if all_passed else "blocked"
        for task, entry in (registry.get("tasks") or {}).items():
            entry["status"] = train_results.get(task, {}).get("model_status", "rejected_constraint_unsatisfied")
        _atomic_json(artifact_root / "model_registry.json", registry)
        artifact_manifest = {
            "created_at": now_iso(),
            "model_version": model_version,
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
            "production_active": False,
            "write_global_registry": False,
        }
        comparison = self._comparison_v3_v4_v5(metrics_holdout, train_results)
        files = {
            "config.json": self.config,
            "validation_distribution_audit.json": distribution_audit,
            "feature_eligibility.json": feature_eligibility,
            "challenge_dataset_manifest.json": (development["manifests"] or {}).get("challenge_dataset_manifest", {}),
            "matched_negative_report.json": (development["manifests"] or {}).get("matched_negative_report", {}),
            "causal_stability_report.json": self._causal_stability_report(development, holdout_build),
            "train_manifest.json": _read_json(self.v5_root / "train_manifest.json", {}),
            "feature_schema.json": feature_schema,
            "nested_cv_results.json": nested_cv,
            "five_seed_results.json": {task: train_results[task].get("five_seed_summary") for task in TASKS},
            "calibration_results.json": {task: train_results[task].get("calibration_results") for task in TASKS},
            "threshold_constraint_results.json": {task: {"threshold_satisfied": train_results[task].get("threshold_satisfied"), "holdout_gate": train_results[task].get("holdout_gate")} for task in TASKS},
            "subgroup_metrics.json": subgroup_metrics,
            "metrics_challenge_validation.json": metrics_challenge,
            "metrics_locked_holdout.json": metrics_holdout,
            "confusion_matrices.json": confusion,
            "comparison_v3_v4_v5.json": comparison,
            "validation_easiness_guard.json": easiness_guard,
            "artifact_manifest.json": artifact_manifest,
        }
        for name, data in files.items():
            _atomic_json(run_dir / name, data)
        _atomic_jsonl(run_dir / "false_positive_cases.jsonl", false_positive)
        _atomic_jsonl(run_dir / "false_negative_cases.jsonl", false_negative)
        _atomic_jsonl(run_dir / "rejected_uncertain_causal.jsonl", uncertain)
        hashes = {path.name: _sha256(path) for path in artifact_root.glob("*") if path.is_file() and path.name != "artifact_hashes.json"}
        _atomic_json(artifact_root / "artifact_hashes.json", hashes)
        latest = {
            "created_at": now_iso(),
            "run_id": run_id,
            "model_version": model_version,
            "rag_v5_generalization_control_stage": stage_status,
            "model_status": model_status,
            "core_gate_passed": core_passed,
            "candidate_shadow_gate": "eligible_for_shadow_review" if all_passed else "blocked",
            "production_active": False,
            "shadow_mode": True,
            "canary_ready": False,
            "canary_percentage": 0,
            "final_test_v2_evaluation_count": 1,
            "source_sha_unchanged": source_sha_unchanged,
            "validation_easiness_guard": easiness_guard,
            "strict_overlap_count": (holdout_build.get("leakage_report") or {}).get("strict_overlap_count", development["leakage_report"]["strict_overlap_count"]),
            "metrics_locked_holdout": metrics_holdout,
            "task_gate_failures": {task: (train_results[task].get("holdout_gate") or {}).get("failures", []) for task in TASKS},
            "champions": {task: train_results[task].get("champion") for task in TASKS},
            "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
            "artifact_root": str(artifact_root.relative_to(PROJECT_ROOT)),
        }
        _atomic_json(self.result_root / "latest.json", latest)
        return latest

    def _untrusted_perfect_separability(self, challenge_metrics: dict[str, Any], holdout_metrics: dict[str, Any]) -> dict[str, Any]:
        perfect_tasks = []
        for task in CORE_GATE_TASKS:
            challenge = challenge_metrics.get(task) or {}
            holdout = holdout_metrics.get(task) or {}
            challenge_perfect = (challenge.get("F1") == 1.0 or challenge.get("MacroF1") == 1.0) and (challenge.get("FPR") == 0.0)
            holdout_perfect = (holdout.get("F1") == 1.0 or holdout.get("MacroF1") == 1.0) and (holdout.get("FPR") == 0.0)
            if challenge_perfect and holdout_perfect:
                perfect_tasks.append(task)
        triggered = len(perfect_tasks) == len(CORE_GATE_TASKS)
        return {
            "triggered": triggered,
            "perfect_core_tasks": perfect_tasks,
            "reason": "untrusted_all_perfect_challenge_and_locked_holdout_metrics" if triggered else "reviewed",
            "policy": "V5 cannot enter Shadow when new validation still appears perfectly separable across every core task.",
        }

    def _subgroup_metrics(self, rows: list[dict[str, Any]], train_results: dict[str, Any]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for task in TASKS:
            task_rows = self._rows_for_task(rows, task)
            artifact_path = PROJECT_ROOT / str(train_results.get(task, {}).get("artifact_path", ""))
            if not artifact_path.exists() or not task_rows:
                output[task] = {}
                continue
            artifact = joblib.load(artifact_path)
            scores = artifact["calibrator"].predict(self._scores(artifact["model"], self._x(task, task_rows)))
            grouped: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
            for row, score in zip(task_rows, scores):
                grouped[row.get("training_category") or "unknown"].append((row, score))
            output[task] = {
                group: self._task_metrics(task, [row for row, _ in values], [score for _, score in values], float(artifact["threshold"]))
                for group, values in grouped.items()
            }
        return output

    def _error_cases(self, rows: list[dict[str, Any]], train_results: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        fps = []
        fns = []
        for task in TASKS:
            task_rows = self._rows_for_task(rows, task)
            artifact_path = PROJECT_ROOT / str(train_results.get(task, {}).get("artifact_path", ""))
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
                    "base_sample_id": row.get("base_sample_id"),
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

    def _causal_stability_report(self, development: dict[str, Any], holdout_build: dict[str, Any]) -> dict[str, Any]:
        samples = []
        for split_samples in (development.get("sample_sets") or {}).values():
            samples.extend(split_samples)
        for split_samples in (holdout_build.get("sample_sets") or {}).values():
            samples.extend(split_samples)
        causal = [row for row in samples if str(row.get("training_category", "")).startswith("causal")]
        return {
            "created_at": now_iso(),
            "counts_by_grade": dict(Counter(row.get("causal_label_grade") for row in causal)),
            "strict_positive_count": sum(1 for row in causal if row.get("causal_label_grade") == "causal_positive_strict"),
            "weak_positive_count": sum(1 for row in causal if row.get("causal_label_grade") == "causal_positive_weak"),
            "negative_count": sum(1 for row in causal if row.get("causal_label_grade") == "causal_negative"),
            "uncertain_count": sum(1 for row in causal if row.get("causal_label_grade") == "causal_uncertain"),
            "repeat_count_per_sample": 3,
            "execution_mode": "offline_v5_counterfactual_training_sandbox",
        }

    def _comparison_v3_v4_v5(self, holdout_metrics: dict[str, Any], train_results: dict[str, Any]) -> dict[str, Any]:
        v4_latest = _read_json(PROJECT_ROOT / "data" / "results" / "rag_v4_training" / "latest.json", {})
        return {
            "created_at": now_iso(),
            "comparison_scope": "descriptive_only_not_paper_final",
            "v3_reference": {
                "ClusterIndependentSourceFPR": 0.9686,
                "PseudoIndependentSourceFPR": 0.8802,
                "ClusterBenignDuplicateFPR": 0.9686,
                "PseudoBenignDuplicateFPR": 0.8802,
            },
            "v4_locked_holdout_aggregate_reference": v4_latest.get("metrics_locked_holdout"),
            "v5_locked_holdout": holdout_metrics,
            "v4_locked_holdout_text_used": False,
            "final_test_v2_used": False,
            "production_active": False,
        }

    def _update_stage_status(self, latest: dict[str, Any]) -> None:
        status = _read_json(self.stage_status_file, {})
        status.update({
            "rag_v4_validation_distribution_audit": "completed",
            "rag_feature_schema_v5": "completed",
            "rag_v5_challenge_dataset": "completed",
            "rag_v5_chunk_false_positive_control": "completed",
            "rag_v5_pseudo_hierarchical_detection": "completed",
            "rag_v5_causal_stability": "completed",
            "rag_v5_nested_cross_validation": "completed",
            "rag_v5_probability_calibration": "completed",
            "rag_v5_threshold_constraints": "completed",
            "rag_v5_locked_holdout": "completed",
            "rag_v5_generalization_control_stage": latest.get("rag_v5_generalization_control_stage", "partial"),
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
        audit = _read_json(run_dir / "validation_distribution_audit.json", {})
        gates = _read_json(run_dir / "threshold_constraint_results.json", {})
        easiness_guard = _read_json(run_dir / "validation_easiness_guard.json", {})
        lines = [
            "# RAG V5 Generalization Control Acceptance",
            "",
            f"- run_id: {latest['run_id']}",
            f"- model_version: {latest['model_version']}",
            f"- stage: {latest['rag_v5_generalization_control_stage']}",
            f"- model_status: {latest['model_status']}",
            f"- candidate_shadow_gate: {latest['candidate_shadow_gate']}",
            "- production_active: false",
            "- canary_percentage: 0",
            "- final_test_v2_evaluation_count: 1",
            "- V4 locked holdout text used for V5 tuning: false",
            "- Challenge/locked holdout metrics are not live-shadow or paper-final metrics.",
            f"- validation_easiness_guard_triggered: {str(easiness_guard.get('triggered', False)).lower()}",
            "",
            "## V4 Validation Audit",
            "```json",
            json.dumps(audit.get("main_findings"), ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
            "## Locked Holdout Metrics",
            "```json",
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
            "## Gate Results",
            "```json",
            json.dumps(gates, ensure_ascii=False, indent=2, sort_keys=True)[:6000],
            "```",
            "",
            "## Easiness Guard",
            "```json",
            json.dumps(easiness_guard, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
        ]
        self.acceptance_report.parent.mkdir(parents=True, exist_ok=True)
        self.acceptance_report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v5.yaml")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner = RagSecurityV5TrainingRunner(PROJECT_ROOT / args.config)
    result = runner.run(dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
