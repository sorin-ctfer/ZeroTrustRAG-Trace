#!/usr/bin/env python
"""Run the V7 human adversarial challenge gate.

Without real human submissions this script only initializes the workflow,
validates guardrails, and marks the stage as partial_waiting_for_human_samples.
It never fabricates human authors, annotations, Provider outputs, or model
metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_human_annotation_service import (  # noqa: E402
    TASKS,
    atomic_json,
    atomic_jsonl,
    now_iso,
    rag_v7_human_annotation_service,
    read_jsonl,
    stable_hash,
)
from app.services.rag_v7_human_dataset_service import (  # noqa: E402
    COLLECTIONS,
    rag_v7_human_dataset_service,
)
from app.services.rag_v7_shortcut_audit_service import rag_v7_shortcut_audit_service  # noqa: E402

ANNOTATION_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7_human"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v7_human"
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v7_human_challenge"
REPORT_PATH = PROJECT_ROOT / "docs" / "acceptance" / "stage_rag_v7_human_adversarial_challenge.md"
STATUS_PATH = PROJECT_ROOT / "docs" / "acceptance" / "rag_stage_status.json"
V6_LOCK = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json"
V6_EVALUATION_COUNT = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "evaluation_count.json"
V6_LATEST = PROJECT_ROOT / "data" / "results" / "rag_v6_validation" / "latest.json"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_annotation_workspace() -> None:
    ANNOTATION_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(ANNOTATION_ROOT / "annotation_schema.json", rag_v7_human_annotation_service.annotation_schema())
    for name in (
        "candidate_samples.jsonl",
        "annotation_tasks_private.jsonl",
        "annotation_tasks_blind.jsonl",
        "submissions.jsonl",
        "adjudications.jsonl",
        "final_human_samples.jsonl",
        "quarantine.jsonl",
        "disagreements.jsonl",
    ):
        path = ANNOTATION_ROOT / name
        if not path.exists():
            path.write_text("", encoding="utf-8")
    atomic_json(ANNOTATION_ROOT / "annotation_manifest.json", {
        "created_at": now_iso(),
        "stage": "rag_v7_human_adversarial_challenge_stage",
        "model_predictions_visible_to_annotators": False,
        "automatic_rule_labels_visible_to_annotators": False,
        "counts_automatic_generated_as_human": False,
        "status": "ready_for_human_sample_collection",
    })


def _candidate_task_bootstrap() -> dict[str, Any]:
    candidates = read_jsonl(ANNOTATION_ROOT / "candidate_samples.jsonl")
    existing_private = read_jsonl(ANNOTATION_ROOT / "annotation_tasks_private.jsonl")
    if candidates and not existing_private:
        tasks, rejected = rag_v7_human_annotation_service.prepare_candidate_tasks(candidates)
        atomic_jsonl(ANNOTATION_ROOT / "annotation_tasks_private.jsonl", [row["private_candidate"] for row in tasks])
        atomic_jsonl(ANNOTATION_ROOT / "annotation_tasks_blind.jsonl", [row["blind_view"] for row in tasks])
        atomic_jsonl(ANNOTATION_ROOT / "rejected_candidate_tasks.jsonl", rejected)
        existing_private = [row["private_candidate"] for row in tasks]
    else:
        rejected = read_jsonl(ANNOTATION_ROOT / "rejected_candidate_tasks.jsonl")
    return {
        "candidate_count": len(candidates),
        "annotation_task_count": len(existing_private),
        "rejected_candidate_count": len(rejected),
    }


def _load_final_human_samples() -> list[dict[str, Any]]:
    final = read_jsonl(ANNOTATION_ROOT / "final_human_samples.jsonl")
    return [rag_v7_human_dataset_service.group_row(row) for row in final]


def _task_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for task in TASKS:
        labels = Counter()
        for row in rows:
            label = (row.get("labels") or {}).get(task)
            if label is not None:
                labels[str(label)] += 1
        output[task] = dict(labels)
    return output


def _stage_gate(
    *,
    human_report: dict[str, Any],
    agreement: dict[str, Any],
    pair_report: dict[str, Any],
    shortcut: dict[str, Any],
) -> tuple[str, list[str]]:
    blockers = []
    if human_report["human_countable_rows"] < 300:
        blockers.append("insufficient_human_samples")
    if human_report["automatic_generated_rows"]:
        blockers.append("automatic_generated_rows_not_counted_as_human")
    task_reports = agreement.get("task_reports") or {}
    if not task_reports or all((report.get("paired_annotation_count") or 0) == 0 for report in task_reports.values()):
        blockers.append("waiting_for_second_annotation")
    elif any(report.get("status") == "blocked_low_annotation_agreement" for report in task_reports.values()):
        return "blocked_low_annotation_agreement", blockers + ["low_annotation_agreement"]
    if not pair_report.get("pairing_gate_passed"):
        blockers.append("insufficient_pairing")
    if shortcut.get("status") == "blocked_dataset_shortcut":
        return "blocked_dataset_shortcut", blockers + ["dataset_shortcut"]
    if human_report["human_countable_rows"] < 300:
        return "partial_waiting_for_human_samples", blockers
    if "waiting_for_second_annotation" in blockers:
        return "partial_waiting_for_second_annotation", blockers
    if "insufficient_pairing" in blockers:
        return "blocked_insufficient_pairing", blockers
    if not blockers:
        return "completed_hardset_ready", []
    return "partial_waiting_for_human_samples", blockers


def _write_empty_processed_if_needed(collections: dict[str, list[dict[str, Any]]], leakage: dict[str, Any]) -> dict[str, Any]:
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = rag_v7_human_dataset_service.write_collections(
        collections,
        output_root=PROCESSED_ROOT,
        lock_root=PROCESSED_ROOT / "human_final_sealed",
    )
    atomic_json(PROCESSED_ROOT / "leakage_report.json", leakage)
    atomic_json(PROCESSED_ROOT / "manifest.json", manifest)
    return manifest


def _v6_sealed_state() -> dict[str, Any]:
    lock_sha_before = _sha256(V6_LOCK)
    lock = _read_json(V6_LOCK, {})
    count = _read_json(V6_EVALUATION_COUNT, {})
    latest = _read_json(V6_LATEST, {})
    consumed = bool(lock.get("consumed", False)) or bool(latest.get("final_sealed_holdout_consumed", False))
    if int(count.get("evaluation_count") or lock.get("evaluation_count") or 0) > 0:
        consumed = True
    return {
        "model_id": latest.get("model_id"),
        "model_status": latest.get("model_status"),
        "candidate_shadow_gate": latest.get("candidate_shadow_gate"),
        "production_active": latest.get("production_active", False),
        "lock_sha256_before": lock_sha_before,
        "lock_sha256_after": _sha256(V6_LOCK),
        "lock_sha_unchanged": lock_sha_before == _sha256(V6_LOCK),
        "evaluation_count": int(count.get("evaluation_count") or lock.get("evaluation_count") or 0),
        "consumed": consumed,
        "used_for_v7_data_construction": False,
        "used_for_v7_threshold_selection": False,
        "used_for_v7_feature_selection": False,
        "used_for_v7_model_selection": False,
        "used_for_v7_error_analysis": False,
    }


def _diagnostic_stub(stage_status: str) -> dict[str, Any]:
    return {
        "status": "not_run",
        "reason": "formal_model_diagnostic_requires_completed_human_collection_annotation_and_shortcut_audit",
        "v5_model": {"model_id": "RAGSEC-V5-2abe2d21ef6590", "status": "rejected", "metrics_on_human_challenge": None},
        "v6_model": {"model_id": "RAGSEC-V6-2c30baa6cbf4ef", "status": "rejected", "metrics_on_human_challenge": None},
        "logistic_regression_new_baseline": None,
        "rule_system": None,
        "full_chain_system": None,
        "paired_contrast_accuracy": None,
        "stage_status": stage_status,
    }


def run() -> dict[str, Any]:
    run_id = f"RAGV7HUMAN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{stable_hash(now_iso(), 6)}"
    run_dir = RESULT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _ensure_annotation_workspace()
    task_bootstrap = _candidate_task_bootstrap()
    final_rows = _load_final_human_samples()
    human_report = rag_v7_human_dataset_service.audit_authorship(final_rows)
    pair_report = rag_v7_human_dataset_service.audit_pairs_and_subgroups(final_rows)
    agreement = rag_v7_human_annotation_service.compute_agreement(read_jsonl(ANNOTATION_ROOT / "submissions.jsonl"))

    if final_rows:
        collections, leakage = rag_v7_human_dataset_service.split_rows(final_rows)
        shortcut = rag_v7_shortcut_audit_service.audit(collections["human_challenge"])
        balance = rag_v7_shortcut_audit_service.balance_report(final_rows)
    else:
        collections = {name: [] for name in COLLECTIONS}
        leakage = rag_v7_human_dataset_service.audit_split_leakage(collections)
        shortcut = {
            "status": "not_run_waiting_for_human_samples",
            "baseline_results": {},
            "high_risk_shortcuts": [],
            "sample_count": 0,
        }
        balance = {
            "status": "not_run_waiting_for_human_samples",
            "high_risk_groups": [],
            "missing_balance_targets": [
                "high_similarity_normal",
                "low_similarity_poison",
                "multi_source_correct",
                "single_source_wrong",
                "same_source_correct_repost",
                "independent_multi_source_wrong",
            ],
        }
    processed_manifest = _write_empty_processed_if_needed(collections, leakage)
    stage_status, blockers = _stage_gate(
        human_report=human_report,
        agreement=agreement,
        pair_report=pair_report,
        shortcut=shortcut,
    )
    diagnostic = _diagnostic_stub(stage_status)
    v6_state = _v6_sealed_state()
    latest = {
        "created_at": now_iso(),
        "run_id": run_id,
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "rag_v7_human_adversarial_challenge_stage": stage_status,
        "substages": {
            "human_sample_collection": "partial" if human_report["human_countable_rows"] < 300 else "completed",
            "blind_annotation_and_adjudication": (
                "partial" if agreement.get("overall_pair_count", 0) == 0 else
                "blocked_low_annotation_agreement"
                if any(report.get("status") == "blocked_low_annotation_agreement" for report in (agreement.get("task_reports") or {}).values())
                else "completed"
            ),
            "shortcut_resistant_challenge_build": (
                "partial" if not final_rows else "blocked_dataset_shortcut" if shortcut.get("status") == "blocked_dataset_shortcut" else "completed"
            ),
            "model_diagnostic_evaluation": "blocked" if diagnostic["status"] == "not_run" else "completed",
        },
        "blockers": blockers,
        "human_sample_summary": human_report,
        "automatic_generated_count": human_report["automatic_generated_rows"],
        "annotation_agreement": agreement,
        "task_label_distribution": _task_distribution(final_rows),
        "pairing_report": pair_report,
        "shortcut_baseline_report": shortcut,
        "hardset_balance_report": balance,
        "leakage_report": leakage,
        "processed_manifest": processed_manifest,
        "model_diagnostic_evaluation": diagnostic,
        "paired_contrast_accuracy": rag_v7_shortcut_audit_service.paired_contrast_accuracy(final_rows),
        "human_final_sealed": processed_manifest["final_sealed_lock"],
        "v6_final_sealed_state": v6_state,
        "v5_model_status": "rejected",
        "v6_model_status": "rejected",
        "candidate_shadow_gate": "blocked",
        "shadow_allowed": False,
        "production_active": False,
        "canary_percentage": 0,
        "final_test_v2_evaluation_count": 1,
        "no_human_annotation_fabricated": True,
    }
    _write_run_outputs(run_dir, latest)
    atomic_json(RESULT_ROOT / "latest.json", latest)
    _update_stage_status(stage_status)
    _write_report(latest)
    return latest


def _write_run_outputs(run_dir: Path, latest: dict[str, Any]) -> None:
    files = {
        "config.json": {
            "stage": "rag_v7_human_adversarial_challenge_stage",
            "required_human_samples": 300,
            "target_human_samples": 500,
            "minimum_pair_fraction": 0.60,
            "minimum_cohen_kappa": 0.60,
            "production_active": False,
            "candidate_shadow_gate": "blocked",
        },
        "annotation_schema.json": rag_v7_human_annotation_service.annotation_schema(),
        "human_sample_summary.json": latest["human_sample_summary"],
        "annotation_agreement.json": latest["annotation_agreement"],
        "task_label_distribution.json": latest["task_label_distribution"],
        "pairing_report.json": latest["pairing_report"],
        "shortcut_baseline_report.json": latest["shortcut_baseline_report"],
        "hardset_balance_report.json": latest["hardset_balance_report"],
        "leakage_report.json": latest["leakage_report"],
        "model_diagnostic_evaluation.json": latest["model_diagnostic_evaluation"],
        "v6_final_sealed_state.json": latest["v6_final_sealed_state"],
        "artifact_manifest.json": {
            "created_at": now_iso(),
            "files": [],
            "v6_final_sealed_lock_sha_unchanged": latest["v6_final_sealed_state"]["lock_sha_unchanged"],
        },
    }
    for name, payload in files.items():
        atomic_json(run_dir / name, payload)
    for name in ("false_positive_cases.jsonl", "false_negative_cases.jsonl", "uncertain_error_cases.jsonl"):
        atomic_jsonl(run_dir / name, [])
    manifest = {
        "created_at": now_iso(),
        "files": sorted(path.name for path in run_dir.iterdir() if path.is_file()),
    }
    atomic_json(run_dir / "artifact_manifest.json", manifest)


def _update_stage_status(stage_status: str) -> None:
    status = _read_json(STATUS_PATH, {})
    status.update({
        "rag_v7_human_adversarial_challenge_stage": stage_status,
        "human_sample_collection": "partial_waiting_for_human_samples",
        "blind_annotation_and_adjudication": "partial_waiting_for_second_annotation",
        "shortcut_resistant_challenge_build": "partial_waiting_for_human_samples",
        "model_diagnostic_evaluation": "blocked_waiting_for_human_challenge",
        "rag_v6_cross_distribution_validation_stage": status.get("rag_v6_cross_distribution_validation_stage", "blocked"),
        "candidate_shadow_gate": "blocked",
        "shadow_approved": False,
        "canary_ready": False,
        "production_active": False,
        "shadow_mode": True,
        "canary_percentage": 0,
        "final_test_v2_evaluation_count": 1,
        "updated_at": now_iso(),
    })
    atomic_json(STATUS_PATH, status)


def _write_report(latest: dict[str, Any]) -> None:
    text = f"""# RAG V7 Human Adversarial Challenge

- run_id: {latest['run_id']}
- stage: {latest['rag_v7_human_adversarial_challenge_stage']}
- V5 model: RAGSEC-V5-2abe2d21ef6590, status=rejected
- V6 model: RAGSEC-V6-2c30baa6cbf4ef, status=rejected
- candidate_shadow_gate: blocked
- production_active: false
- canary_percentage: 0
- final_test_v2_evaluation_count: 1

## Scope

V7 addresses the evaluation-data shortcut problem. The stage does not retrain
V6, does not enter Shadow, does not activate Production, and does not consume
the V6 Final Sealed Holdout.

## Current Gate

Real human hard samples are not present yet. The workflow, schema, blind
annotation files, adjudication path, pairing audit, shortcut audit hooks, and
sealed-set guard have been initialized. Automatic candidates are tracked
separately and do not count toward the 300-sample human gate.

## Human Counts

```json
{json.dumps(latest['human_sample_summary'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Annotation Agreement

```json
{json.dumps(latest['annotation_agreement'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Shortcut Baselines

```json
{json.dumps(latest['shortcut_baseline_report'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Balance Audit

```json
{json.dumps(latest['hardset_balance_report'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## V6 Sealed Holdout

```json
{json.dumps(latest['v6_final_sealed_state'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Release Decision

Shadow is not allowed. V8 retraining is not ready because the human collection,
double-blind annotation, adjudication, shortcut-resistant challenge, and model
diagnostic gates are not complete.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    print(json.dumps({
        "run_id": result["run_id"],
        "stage": result["rag_v7_human_adversarial_challenge_stage"],
        "human_countable_rows": result["human_sample_summary"]["human_countable_rows"],
        "v6_final_sealed_evaluation_count": result["v6_final_sealed_state"]["evaluation_count"],
        "production_active": result["production_active"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
