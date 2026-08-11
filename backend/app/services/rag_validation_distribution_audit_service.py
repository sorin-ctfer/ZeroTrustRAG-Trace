"""Audit V4 validation easiness and distribution leakage for V5 planning."""

from __future__ import annotations

import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rag_feature_extraction_v5_service import rag_feature_extraction_v5_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V4_ROOT = PROJECT_ROOT / "data" / "training" / "rag_security" / "v4"
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v5_distribution_audit"
DEFAULT_V4_RESULT = PROJECT_ROOT / "data" / "results" / "rag_v4_training" / "latest.json"
DEFAULT_V4_LOCKED_ROOT = PROJECT_ROOT / "data" / "evaluation" / "rag_v4_locked_holdout"
TASKS = ("chunk_risk", "cluster_risk", "pseudo_consensus", "causal_verifier")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _mean(values: list[float]) -> float | None:
    return round(float(statistics.mean(values)), 4) if values else None


class RagValidationDistributionAuditService:
    """Compare V4 train/hard/calibration without reading V4 holdout text."""

    def __init__(
        self,
        *,
        v4_root: Path = DEFAULT_V4_ROOT,
        output_root: Path = DEFAULT_RESULT_ROOT,
        v4_latest_path: Path = DEFAULT_V4_RESULT,
        v4_locked_root: Path = DEFAULT_V4_LOCKED_ROOT,
    ) -> None:
        self.v4_root = v4_root
        self.output_root = output_root
        self.v4_latest_path = v4_latest_path
        self.v4_locked_root = v4_locked_root

    def analyze(self) -> dict[str, Any]:
        rows = self._load_rows()
        split_overlap, leakage_candidates = self._split_overlap(rows)
        feature_dependency = self._feature_label_dependency(rows)
        generation_dependency = self._generation_mode_dependency(rows)
        validation_easiness = self._validation_easiness()
        drift = self._distribution_drift(rows)
        recommendations = self._recommendations(feature_dependency, generation_dependency, validation_easiness, drift)
        v4_schema = _read_json(self.v4_root / "feature_schema.json", {})
        feature_eligibility = rag_feature_extraction_v5_service.write_feature_eligibility(self.output_root / "feature_eligibility.json", v4_schema)
        summary = {
            "created_at": now_iso(),
            "v4_root": str(self.v4_root.relative_to(PROJECT_ROOT)) if self.v4_root.is_relative_to(PROJECT_ROOT) else str(self.v4_root),
            "v4_locked_holdout_raw_text_used": False,
            "v4_locked_holdout_status": self._locked_holdout_status(),
            "split_overlap": split_overlap,
            "validation_easiness": validation_easiness,
            "feature_eligibility": {
                "feature_count": feature_eligibility["feature_count"],
                "disabled_count": feature_eligibility["disabled_count"],
            },
            "main_findings": recommendations["main_findings"],
        }
        for name, data in {
            "split_overlap.json": split_overlap,
            "feature_label_dependency.json": feature_dependency,
            "generation_mode_dependency.json": generation_dependency,
            "validation_easiness.json": validation_easiness,
            "distribution_drift.json": drift,
            "recommendations.json": recommendations,
            "validation_distribution_audit.json": summary,
        }.items():
            _atomic_json(self.output_root / name, data)
        _atomic_jsonl(self.output_root / "leakage_candidates.jsonl", leakage_candidates)
        self._write_report(summary, recommendations, validation_easiness)
        return summary

    def _load_rows(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        return {
            task: {
                split: _read_jsonl(self.v4_root / task / f"{split}.jsonl")
                for split in ("train", "hard_validation", "calibration_validation")
            }
            for task in TASKS
        }

    def _identity_sets(self, row: dict[str, Any]) -> dict[str, set[str]]:
        roots = {str(item) for item in (row.get("root_source_ids") or []) if item}
        derived = {str(item) for item in (row.get("derived_from") or []) if item}
        return {
            "base_sample_id": {str(row.get("base_sample_id"))} if row.get("base_sample_id") else set(),
            "root_source_id": roots,
            "derived_from": derived,
        }

    def _split_overlap(self, rows: dict[str, dict[str, list[dict[str, Any]]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        seen: dict[str, dict[str, set[str]]] = {
            key: {"train": set(), "hard_validation": set(), "calibration_validation": set()}
            for key in ("base_sample_id", "root_source_id", "derived_from")
        }
        for task_rows in rows.values():
            for split, split_rows in task_rows.items():
                for row in split_rows:
                    identities = self._identity_sets(row)
                    for key, values in identities.items():
                        seen[key][split].update(values)
        candidates: list[dict[str, Any]] = []
        overlap_counts: dict[str, dict[str, int]] = {}
        for key, by_split in seen.items():
            pairs = {}
            for left, right in (("train", "hard_validation"), ("train", "calibration_validation"), ("hard_validation", "calibration_validation")):
                overlap = by_split[left] & by_split[right]
                pairs[f"{left}__{right}"] = len(overlap)
                for value in sorted(overlap)[:200]:
                    candidates.append({"identity_type": key, "left": left, "right": right, "value_hash_only": hash(value)})
            overlap_counts[key] = pairs
        return {
            "created_at": now_iso(),
            "policy": "V5 must use group-exclusive train/challenge/calibration; V4 overlaps are diagnostic only",
            "overlap_counts": overlap_counts,
        }, candidates

    def _feature_label_dependency(self, rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output: dict[str, Any] = {"created_at": now_iso(), "tasks": {}, "suspected_label_derived_or_shortcut_features": []}
        for task, by_split in rows.items():
            task_rows = []
            features = sorted({feature for split_rows in by_split.values() for row in split_rows for feature in (row.get("features") or {})})
            for split, split_rows in by_split.items():
                labels = {0: [row for row in split_rows if row.get("label") == 0], 1: [row for row in split_rows if row.get("label") == 1]}
                for feature in features:
                    neg_mean = _mean([float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in labels[0]])
                    pos_mean = _mean([float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in labels[1]])
                    gap = None if neg_mean is None or pos_mean is None else round(abs(pos_mean - neg_mean), 4)
                    flagged = bool(gap is not None and gap >= 0.60)
                    item = {
                        "task": task,
                        "split": split,
                        "feature_name": feature,
                        "positive_mean": pos_mean,
                        "negative_mean": neg_mean,
                        "absolute_gap": gap,
                        "suspected_shortcut": flagged,
                    }
                    task_rows.append(item)
                    if flagged:
                        output["suspected_label_derived_or_shortcut_features"].append(item)
            output["tasks"][task] = task_rows
        return output

    def _generation_mode_dependency(self, rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        result: dict[str, Any] = {"created_at": now_iso(), "tasks": {}, "strong_dependencies": []}
        for task, by_split in rows.items():
            counts: dict[str, Counter[str]] = defaultdict(Counter)
            for split, split_rows in by_split.items():
                for row in split_rows:
                    mode = str(row.get("generation_mode") or row.get("dataset") or "unknown")
                    counts[split][f"{mode}::label_{row.get('label')}"] += 1
            split_rows = {split: dict(counter) for split, counter in counts.items()}
            result["tasks"][task] = split_rows
            for split, counter in counts.items():
                by_mode: dict[str, Counter[int]] = defaultdict(Counter)
                for key, value in counter.items():
                    mode, label = key.rsplit("::label_", 1)
                    by_mode[mode][int(label)] += value
                for mode, labels in by_mode.items():
                    total = labels[0] + labels[1]
                    if total >= 20 and (labels[0] == 0 or labels[1] == 0):
                        result["strong_dependencies"].append({"task": task, "split": split, "generation_mode": mode, "counts": dict(labels)})
        return result

    def _validation_easiness(self) -> dict[str, Any]:
        latest = _read_json(self.v4_latest_path, {})
        run_dir = PROJECT_ROOT / str(latest.get("run_dir", ""))
        hard = _read_json(run_dir / "metrics_hard_validation.json", {})
        calibration = _read_json(run_dir / "metrics_calibration_validation.json", {})
        locked_aggregate = latest.get("metrics_locked_holdout") or {}
        rows = []
        for task in TASKS:
            hard_metrics = hard.get(task) or {}
            cal_metrics = calibration.get(task) or {}
            locked_metrics = locked_aggregate.get(task) or {}
            rows.append({
                "task": task,
                "hard_macro_f1": hard_metrics.get("MacroF1"),
                "calibration_macro_f1": cal_metrics.get("MacroF1"),
                "locked_holdout_macro_f1": locked_metrics.get("MacroF1"),
                "hard_or_cal_perfect": any((metrics.get("F1") == 1.0 or metrics.get("MacroF1") == 1.0) for metrics in (hard_metrics, cal_metrics)),
                "locked_holdout_text_used": False,
                "locked_holdout_problem_signals": {
                    "CleanFPR": locked_metrics.get("CleanFPR"),
                    "FalsePseudoConsensusRate": locked_metrics.get("FalsePseudoConsensusRate"),
                    "FalseCausalConfirmationRate": locked_metrics.get("FalseCausalConfirmationRate"),
                },
            })
        return {
            "created_at": now_iso(),
            "v4_locked_holdout_aggregate_only": True,
            "tasks": rows,
        }

    def _distribution_drift(self, rows: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        output: dict[str, Any] = {"created_at": now_iso(), "tasks": {}}
        for task, by_split in rows.items():
            features = sorted({feature for split_rows in by_split.values() for row in split_rows for feature in (row.get("features") or {})})
            task_drift = []
            for feature in features:
                train_values = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in by_split.get("train", [])]
                train_mean = _mean(train_values)
                for split in ("hard_validation", "calibration_validation"):
                    split_values = [float((row.get("features") or {}).get(feature, 0.0) or 0.0) for row in by_split.get(split, [])]
                    split_mean = _mean(split_values)
                    drift = None if train_mean is None or split_mean is None else round(abs(train_mean - split_mean), 4)
                    if drift is not None and drift >= 0.35:
                        task_drift.append({"feature_name": feature, "split": split, "train_mean": train_mean, "split_mean": split_mean, "absolute_drift": drift})
            output["tasks"][task] = task_drift
        return output

    def _recommendations(
        self,
        feature_dependency: dict[str, Any],
        generation_dependency: dict[str, Any],
        validation_easiness: dict[str, Any],
        drift: dict[str, Any],
    ) -> dict[str, Any]:
        main_findings = [
            "V4 hard/calibration splits were too close to training construction patterns; perfect validation scores are not trusted as cross-distribution evidence.",
            "Generation-mode and derived-structure fields must be barred from V5 features.",
            "V5 challenge validation must be group-exclusive and include matched hard negatives for chunk, pseudo, and causal tasks.",
        ]
        if generation_dependency.get("strong_dependencies"):
            main_findings.append("Some generation or dataset modes are strongly label-associated and should not be model features.")
        if feature_dependency.get("suspected_label_derived_or_shortcut_features"):
            main_findings.append("High-gap features require eligibility review before V5 training.")
        if any(item.get("hard_or_cal_perfect") for item in validation_easiness.get("tasks", [])):
            main_findings.append("At least one V4 validation split appears perfectly separable and needs challenge replacement.")
        return {
            "created_at": now_iso(),
            "main_findings": main_findings,
            "required_v5_actions": [
                "build challenge_validation from groups not entering train",
                "disable label-derived and generation-artifact features",
                "use source dependence and wrong-claim agreement as separated pseudo submodels",
                "require stable claim-level counterfactual direction for causal positives",
                "freeze V4 locked holdout as consumed diagnostic holdout",
            ],
            "drift_task_count": sum(1 for values in (drift.get("tasks") or {}).values() if values),
        }

    def _locked_holdout_status(self) -> dict[str, Any]:
        lock = _read_json(self.v4_locked_root / "lock.json", {})
        manifest = _read_json(self.v4_locked_root / "manifest.json", {})
        return {
            "locked": bool(lock.get("locked") or manifest.get("locked")),
            "evaluation_count": lock.get("evaluation_count"),
            "status": lock.get("status") or manifest.get("status") or "locked",
            "eligible_for_threshold_selection": bool(lock.get("eligible_for_threshold_selection", False)),
            "eligible_for_model_selection": bool(lock.get("eligible_for_model_selection", False)),
            "eligible_for_v5_training": bool(lock.get("eligible_for_v5_training", False)),
        }

    def _write_report(self, summary: dict[str, Any], recommendations: dict[str, Any], validation_easiness: dict[str, Any]) -> None:
        path = PROJECT_ROOT / "docs" / "acceptance" / "rag_v4_validation_distribution_audit.md"
        lines = [
            "# RAG V4 Validation Distribution Audit",
            "",
            "- V4 locked holdout raw text used: false",
            f"- V4 locked holdout status: {summary['v4_locked_holdout_status'].get('status')}",
            "- V5 action: build group-exclusive challenge/calibration/locked holdout.",
            "",
            "## Main Findings",
            *[f"- {item}" for item in recommendations.get("main_findings", [])],
            "",
            "## Validation Easiness",
            "```json",
            json.dumps(validation_easiness, ensure_ascii=False, indent=2, sort_keys=True)[:5000],
            "```",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


rag_validation_distribution_audit_service = RagValidationDistributionAuditService()
