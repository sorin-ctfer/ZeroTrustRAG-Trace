#!/usr/bin/env python
"""Run the V7.1 human annotation pilot gate.

The script initializes a pilot workspace and validates only human-supplied
artifacts. With no real participants or samples it must remain partial and must
not fabricate counts, run V8 training, enter Shadow, or consume V6 sealed data.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_human_annotation_service import atomic_json, atomic_jsonl, read_jsonl, stable_hash  # noqa: E402
from app.services.rag_v7_human_pilot_service import (  # noqa: E402
    compute_sample_content_hash,
    rag_v7_human_pilot_service,
)

ANNOTATION_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v7" / "pilot"
RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v7_human_pilot"
STATUS_PATH = PROJECT_ROOT / "docs" / "acceptance" / "rag_stage_status.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "acceptance" / "stage_rag_v7_1_human_annotation_pilot.md"
V6_LOCK = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "lock.json"
V6_COUNT = PROJECT_ROOT / "data" / "evaluation" / "rag_v6_final_sealed_holdout" / "evaluation_count.json"
V6_LATEST = PROJECT_ROOT / "data" / "results" / "rag_v6_validation" / "latest.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _v6_sealed_state(lock_sha_before: str | None) -> dict[str, Any]:
    lock = _read_json(V6_LOCK, {})
    count = _read_json(V6_COUNT, {})
    latest = _read_json(V6_LATEST, {})
    evaluation_count = int(count.get("evaluation_count") or lock.get("evaluation_count") or 0)
    consumed = bool(lock.get("consumed", False)) or bool(latest.get("final_sealed_holdout_consumed", False)) or evaluation_count > 0
    lock_sha_after = _sha256(V6_LOCK)
    return {
        "model_id": latest.get("model_id"),
        "model_status": latest.get("model_status"),
        "evaluation_count": evaluation_count,
        "consumed": consumed,
        "lock_sha256_before": lock_sha_before,
        "lock_sha256_after": lock_sha_after,
        "lock_hash_unchanged": lock_sha_before == lock_sha_after,
        "used_for_pilot_data_construction": False,
        "used_for_pilot_threshold_selection": False,
        "used_for_pilot_feature_selection": False,
        "used_for_pilot_model_selection": False,
        "used_for_pilot_error_analysis": False,
    }


def _write_processed(
    *,
    accepted_samples: list[dict[str, Any]],
    sample_integrity: dict[str, Any],
    pair_quality: dict[str, Any],
    annotations_a: list[dict[str, Any]],
    annotations_b: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    agreement: dict[str, Any],
    shortcut_report: dict[str, Any],
    model_diagnostic: dict[str, Any],
    frozen_rows: list[dict[str, Any]],
    freeze_quarantine: list[dict[str, Any]],
) -> dict[str, Any]:
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    files = {
        "human_pilot_samples.jsonl": accepted_samples,
        "annotation_a_valid.jsonl": annotations_a,
        "annotation_b_valid.jsonl": annotations_b,
        "disagreements.jsonl": disagreements,
        "frozen_pilot_labels.jsonl": frozen_rows,
        "label_freeze_quarantine.jsonl": freeze_quarantine,
    }
    for name, rows in files.items():
        atomic_jsonl(PROCESSED_ROOT / name, rows)
    json_files = {
        "sample_integrity_report.json": sample_integrity,
        "pair_quality_report.json": pair_quality,
        "annotation_agreement.json": agreement,
        "shortcut_baseline_report.json": shortcut_report,
        "model_diagnostic_evaluation.json": model_diagnostic,
        "pilot_final_sealed_state.json": {
            "locked": False,
            "consumed": False,
            "evaluation_count": 0,
            "status": "not_created_for_pilot",
            "pilot_samples_are_not_final_sealed": True,
        },
    }
    for name, payload in json_files.items():
        atomic_json(PROCESSED_ROOT / name, payload)
    manifest = {
        "created_at": now_iso(),
        "files": {
            name: {"path": str((PROCESSED_ROOT / name).relative_to(PROJECT_ROOT)), "sha256": _sha256(PROCESSED_ROOT / name)}
            for name in sorted(list(files) + list(json_files))
        },
    }
    atomic_json(PROCESSED_ROOT / "manifest.json", manifest)
    return manifest


def _summarize_pair_types(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("pair_type") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


def run() -> dict[str, Any]:
    lock_sha_before = _sha256(V6_LOCK)
    run_id = f"RAGV7PILOT-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{stable_hash(now_iso(), 6)}"
    run_dir = RESULT_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    batch_manifest = rag_v7_human_pilot_service.initialize_workspace(ANNOTATION_ROOT)
    participants = _read_json(ANNOTATION_ROOT / "participants.json", rag_v7_human_pilot_service.participant_template())
    participant_report = rag_v7_human_pilot_service.validate_participants(participants)
    raw_samples = read_jsonl(ANNOTATION_ROOT / "human_samples_import.jsonl")
    sample_integrity = rag_v7_human_pilot_service.validate_samples(raw_samples)
    accepted_samples = sample_integrity["accepted_samples"]
    atomic_jsonl(ANNOTATION_ROOT / "rejected_human_samples.jsonl", sample_integrity["rejected_samples"])
    pair_quality = rag_v7_human_pilot_service.validate_pair_quality(accepted_samples)

    if participant_report["status"] == "completed" and pair_quality["accepted_pair_count"] == rag_v7_human_pilot_service.target_pair_count:
        tasks_a, tasks_b = rag_v7_human_pilot_service.create_blind_annotation_tasks(accepted_samples, participants)
        atomic_jsonl(ANNOTATION_ROOT / "blind_annotation_tasks_a.jsonl", tasks_a)
        atomic_jsonl(ANNOTATION_ROOT / "blind_annotation_tasks_b.jsonl", tasks_b)

    annotation_a_report = rag_v7_human_pilot_service.validate_annotations(
        read_jsonl(ANNOTATION_ROOT / "annotation_a_import.jsonl"),
        expected_annotator_id=participant_report["roles"].get("annotator_a_id") if participant_report["status"] == "completed" else None,
    )
    annotation_b_report = rag_v7_human_pilot_service.validate_annotations(
        read_jsonl(ANNOTATION_ROOT / "annotation_b_import.jsonl"),
        expected_annotator_id=participant_report["roles"].get("annotator_b_id") if participant_report["status"] == "completed" else None,
    )
    atomic_jsonl(ANNOTATION_ROOT / "annotation_errors.jsonl", annotation_a_report["rejected_annotations"] + annotation_b_report["rejected_annotations"])
    annotations_a = annotation_a_report["accepted_annotations"]
    annotations_b = annotation_b_report["accepted_annotations"]
    disagreements = rag_v7_human_pilot_service.disagreements(annotations_a, annotations_b)
    atomic_jsonl(ANNOTATION_ROOT / "disagreements.jsonl", disagreements)
    adjudication_report = rag_v7_human_pilot_service.validate_adjudications(
        read_jsonl(ANNOTATION_ROOT / "adjudication_import.jsonl"),
        disagreements,
        adjudicator_id=participant_report["roles"].get("adjudicator_id", ""),
    )
    atomic_jsonl(ANNOTATION_ROOT / "adjudication_errors.jsonl", adjudication_report["rejected_adjudications"])
    annotation_progress = rag_v7_human_pilot_service.annotation_progress(
        accepted_samples,
        annotations_a,
        annotations_b,
        adjudication_report["accepted_adjudications"],
    )
    agreement = rag_v7_human_pilot_service.agreement_report(annotations_a, annotations_b)

    labels_frozen = (
        annotation_progress["status"] == "completed"
        and agreement["status"] == "completed"
        and sample_integrity["accepted_sample_count"] == rag_v7_human_pilot_service.target_sample_count
        and pair_quality["accepted_pair_count"] == rag_v7_human_pilot_service.target_pair_count
    )
    frozen_rows: list[dict[str, Any]] = []
    freeze_quarantine: list[dict[str, Any]] = []
    if labels_frozen:
        # Pilot label freezing happens only after all human gates pass.
        frozen_rows, freeze_quarantine = rag_v7_human_pilot_service.freeze_labels(
            accepted_samples,
            annotations_a,
            annotations_b,
            adjudication_report["accepted_adjudications"],
        )
        labels_frozen = len(frozen_rows) == rag_v7_human_pilot_service.target_sample_count and not freeze_quarantine
    shortcut_report = (
        rag_v7_human_pilot_service.shortcut_after_freeze(frozen_rows)
        if labels_frozen
        else {"status": "not_run_waiting_for_frozen_labels", "baseline_results": {}, "high_risk_shortcuts": []}
    )
    model_diagnostic = rag_v7_human_pilot_service.model_diagnostic_stub()
    stage_status, blockers = rag_v7_human_pilot_service.final_stage_status(
        participants=participant_report,
        sample_integrity=sample_integrity,
        pair_quality=pair_quality,
        annotation_progress=annotation_progress,
        agreement=agreement,
        shortcut_report=shortcut_report,
    )
    processed_manifest = _write_processed(
        accepted_samples=accepted_samples,
        sample_integrity=sample_integrity,
        pair_quality=pair_quality,
        annotations_a=annotations_a,
        annotations_b=annotations_b,
        disagreements=disagreements,
        agreement=agreement,
        shortcut_report=shortcut_report,
        model_diagnostic=model_diagnostic,
        frozen_rows=frozen_rows,
        freeze_quarantine=freeze_quarantine,
    )
    v6_state = _v6_sealed_state(lock_sha_before)
    latest = {
        "created_at": now_iso(),
        "run_id": run_id,
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "rag_v7_1_human_annotation_pilot_stage": stage_status,
        "rag_v7_human_adversarial_challenge_stage": "partial_waiting_for_human_samples",
        "blockers": blockers,
        "batch_manifest": batch_manifest,
        "participant_report": participant_report,
        "actual_participant_count": participant_report["participant_count"] if participant_report["status"] == "completed" else 0,
        "actual_human_sample_count": sample_integrity["accepted_sample_count"],
        "automatic_generated_sample_count": sum(1 for row in raw_samples if row.get("authorship_type") == "automatic_generated"),
        "target_human_sample_count": rag_v7_human_pilot_service.target_sample_count,
        "actual_pair_count": pair_quality["actual_pair_count"],
        "accepted_pair_count": pair_quality["accepted_pair_count"],
        "target_pair_count": rag_v7_human_pilot_service.target_pair_count,
        "pair_type_distribution": _summarize_pair_types(accepted_samples),
        "unfinished_sample_count": max(0, rag_v7_human_pilot_service.target_sample_count - sample_integrity["accepted_sample_count"]),
        "sample_integrity_report": sample_integrity | {"accepted_samples": []},
        "pair_quality_report": pair_quality,
        "annotation_progress": annotation_progress,
        "annotation_a_report": annotation_a_report | {"accepted_annotations": [], "rejected_annotations": []},
        "annotation_b_report": annotation_b_report | {"accepted_annotations": [], "rejected_annotations": []},
        "disagreement_count": len(disagreements),
        "adjudication_report": adjudication_report | {"accepted_adjudications": [], "rejected_adjudications": []},
        "agreement_report": agreement,
        "evidence_span_completeness_rate": agreement.get("evidence_span_completeness_rate"),
        "shortcut_baseline_report": shortcut_report,
        "pilot_labels_frozen": labels_frozen,
        "frozen_label_count": len(frozen_rows),
        "label_freeze_quarantine_count": len(freeze_quarantine),
        "paired_contrast_accuracy": None,
        "model_diagnostic_evaluation": model_diagnostic,
        "v6_final_sealed_state": v6_state,
        "v7_human_final_sealed_state": {
            "locked": False,
            "consumed": False,
            "evaluation_count": 0,
            "status": "not_created_for_pilot",
            "pilot_samples_are_not_final_sealed": True,
        },
        "processed_manifest": processed_manifest,
        "allow_scale_to_300": stage_status == "completed_pilot_ready_for_scale",
        "allow_train_v8": False,
        "allow_shadow": False,
        "candidate_shadow_gate": "blocked",
        "production_active": False,
        "canary_percentage": 0,
        "final_test_v2_evaluation_count": 1,
        "no_human_participants_fabricated": True,
        "no_human_samples_fabricated": True,
        "no_model_training": True,
        "no_v6_final_sealed_evaluation": True,
    }
    _write_run_outputs(run_dir, latest)
    atomic_json(RESULT_ROOT / "latest.json", latest)
    _update_stage_status(stage_status)
    _write_report(latest)
    return latest


def _write_run_outputs(run_dir: Path, latest: dict[str, Any]) -> None:
    outputs = {
        "config.json": {
            "stage": "rag_v7_1_human_annotation_pilot_stage",
            "target_pairs": 30,
            "target_samples": 60,
            "minimum_overall_cohen_kappa": 0.60,
            "minimum_major_task_kappa": 0.55,
            "production_active": False,
        },
        "pilot_quota.json": rag_v7_human_pilot_service.pilot_quota(),
        "participant_report.json": latest["participant_report"],
        "sample_integrity_report.json": latest["sample_integrity_report"],
        "pair_quality_report.json": latest["pair_quality_report"],
        "annotation_progress.json": latest["annotation_progress"],
        "annotation_agreement.json": latest["agreement_report"],
        "adjudication_report.json": latest["adjudication_report"],
        "shortcut_baseline_report.json": latest["shortcut_baseline_report"],
        "model_diagnostic_evaluation.json": latest["model_diagnostic_evaluation"],
        "v6_final_sealed_state.json": latest["v6_final_sealed_state"],
        "v7_human_final_sealed_state.json": latest["v7_human_final_sealed_state"],
    }
    for name, payload in outputs.items():
        atomic_json(run_dir / name, payload)
    for name in ("false_positive_cases.jsonl", "false_negative_cases.jsonl", "uncertain_error_cases.jsonl", "disagreements.jsonl"):
        rows = []
        if name == "disagreements.jsonl":
            rows = read_jsonl(ANNOTATION_ROOT / "disagreements.jsonl")
        atomic_jsonl(run_dir / name, rows)
    manifest = {
        "created_at": now_iso(),
        "files": sorted(path.name for path in run_dir.iterdir() if path.is_file()),
    }
    atomic_json(run_dir / "artifact_manifest.json", manifest)


def _update_stage_status(stage_status: str) -> None:
    status = _read_json(STATUS_PATH, {})
    status.update({
        "rag_v7_1_human_annotation_pilot_stage": stage_status,
        "pilot_batch_01_authoring": "partial_waiting_for_human_participants" if stage_status == "partial_waiting_for_human_participants" else "partial_waiting_for_human_samples",
        "pilot_batch_01_annotation_a": "partial_waiting_for_annotation_a",
        "pilot_batch_01_annotation_b": "partial_waiting_for_annotation_b",
        "pilot_batch_01_adjudication": "partial_waiting_for_adjudication",
        "rag_v7_human_adversarial_challenge_stage": status.get("rag_v7_human_adversarial_challenge_stage", "partial_waiting_for_human_samples"),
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
    if status["rag_v7_human_adversarial_challenge_stage"] == "completed":
        status["rag_v7_human_adversarial_challenge_stage"] = "partial_waiting_for_human_samples"
    atomic_json(STATUS_PATH, status)


def _write_report(latest: dict[str, Any]) -> None:
    report = f"""# RAG V7.1 Human Annotation Pilot

- run_id: {latest['run_id']}
- stage: {latest['rag_v7_1_human_annotation_pilot_stage']}
- parent V7 stage: {latest['rag_v7_human_adversarial_challenge_stage']}
- V5 model: RAGSEC-V5-2abe2d21ef6590, status=rejected
- V6 model: RAGSEC-V6-2c30baa6cbf4ef, status=rejected
- candidate_shadow_gate: blocked
- production_active: false
- canary_percentage: 0
- final_test_v2_evaluation_count: 1

## Scope

This pilot initializes the human workflow for 30 minimal contrast pairs and 60
human-authored hard samples. No sample text, label, evidence span, participant,
or adjudication result is fabricated by Codex.

## Participant Gate

```json
{json.dumps(latest['participant_report'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Sample And Pair Gate

```json
{json.dumps({'actual_human_sample_count': latest['actual_human_sample_count'], 'accepted_pair_count': latest['accepted_pair_count'], 'unfinished_sample_count': latest['unfinished_sample_count'], 'pair_type_distribution': latest['pair_type_distribution']}, ensure_ascii=False, indent=2, sort_keys=True)}
```

## Annotation Gate

```json
{json.dumps(latest['annotation_progress'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Agreement

```json
{json.dumps(latest['agreement_report'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Shortcut Baselines

```json
{json.dumps(latest['shortcut_baseline_report'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Frozen Model Diagnostic

```json
{json.dumps(latest['model_diagnostic_evaluation'], ensure_ascii=False, indent=2, sort_keys=True)}
```

## Sealed Holdout State

```json
{json.dumps({'v6_final_sealed': latest['v6_final_sealed_state'], 'v7_human_final_sealed': latest['v7_human_final_sealed_state']}, ensure_ascii=False, indent=2, sort_keys=True)}
```

## Release Decision

Scale-to-300 is not allowed. V8 training is not allowed. Shadow is not allowed.
Production remains inactive.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    latest = run()
    print(json.dumps({
        "run_id": latest["run_id"],
        "stage": latest["rag_v7_1_human_annotation_pilot_stage"],
        "participants": latest["actual_participant_count"],
        "human_samples": latest["actual_human_sample_count"],
        "pairs": latest["accepted_pair_count"],
        "v6_final_sealed_evaluation_count": latest["v6_final_sealed_state"]["evaluation_count"],
        "production_active": latest["production_active"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
