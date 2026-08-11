#!/usr/bin/env python
"""Run an isolated RAG V7 AI-Assisted Pilot engineering pipeline.

This pipeline is not a Human Pilot. It generates automatic A/B annotations and
exercises validation, disagreement, adjudication, label freeze, agreement, and
shortcut-audit code paths under data/annotations/rag_v7/assisted_pilot/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_human_annotation_service import (  # noqa: E402
    atomic_json,
    atomic_jsonl,
    now_iso,
    read_jsonl,
)
from app.services.rag_v7_human_pilot_service import (  # noqa: E402
    LABEL_FIELDS,
    compute_annotation_hash,
    rag_v7_human_pilot_service,
)
from rag_v7_auto_label_debug import deterministic_labels, pick_evidence, stable_int  # noqa: E402

PILOT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
ASSISTED_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "assisted_pilot"

ANNOTATOR_A = "AUTO_ASSISTED_A"
ANNOTATOR_B = "AUTO_ASSISTED_B"
ADJUDICATOR_ID = "AUTO_ASSISTED_ADJUDICATOR"

FIXED_MANIFEST_FLAGS: dict[str, Any] = {
    "pilot_type": "ai_assisted_pilot",
    "human_pilot": False,
    "independent_human_double_annotation": False,
    "automatic_annotations": True,
    "automatic_annotations_counted_as_human": False,
    "production_ground_truth": False,
    "may_unlock_human_pilot_gate": False,
    "engineering_evaluation_only": True,
}

FORBIDDEN_HUMAN_PILOT_OUTPUTS = (
    PILOT_ROOT / "annotation_a_import.jsonl",
    PILOT_ROOT / "annotation_b_import.jsonl",
    PILOT_ROOT / "adjudication_import.jsonl",
    PILOT_ROOT / "frozen_pilot_labels.jsonl",
)


def normalize_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def assert_safe_output_path(path: Path) -> None:
    normalized = normalize_path(path)
    forbidden = [normalize_path(item) for item in FORBIDDEN_HUMAN_PILOT_OUTPUTS]
    if normalized in forbidden or any(item in normalized for item in forbidden):
        raise RuntimeError(f"refusing to write Human Pilot artifact: {path}")
    if "/rag_v7/pilot/" in normalized:
        raise RuntimeError(f"refusing to write inside Human Pilot directory: {path}")


def assisted_path(name: str) -> Path:
    path = ASSISTED_ROOT / name
    assert_safe_output_path(path)
    return path


def assert_all_outputs_safe() -> None:
    for name in (
        "annotation_a_import.jsonl",
        "annotation_b_import.jsonl",
        "disagreements.jsonl",
        "adjudication_import.jsonl",
        "frozen_assisted_labels.jsonl",
        "agreement_report.json",
        "shortcut_report.json",
        "assisted_pilot_manifest.json",
    ):
        assisted_path(name)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    assert_safe_output_path(path)
    atomic_json(path, payload)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    assert_safe_output_path(path)
    atomic_jsonl(path, rows)


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_adjudication_hash(row: dict[str, Any]) -> str:
    payload = dict(row)
    payload.pop("adjudication_hash", None)
    return canonical_hash(payload)


def fixed_manifest(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = dict(extra or {})
    manifest.update(FIXED_MANIFEST_FLAGS)
    manifest.update({
        "generated_at": now_iso(),
        "assisted_pilot_status": manifest.get("assisted_pilot_status", "in_progress"),
        "human_pilot_status": "waiting_for_real_human_annotations",
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "shadow_gate_unlocked": False,
    })
    for key, expected in FIXED_MANIFEST_FLAGS.items():
        if manifest.get(key) != expected:
            raise RuntimeError(f"unsafe assisted manifest flag: {key}")
    if manifest["human_pilot_status"] != "waiting_for_real_human_annotations":
        raise RuntimeError("assisted pilot may not change Human Pilot status")
    if manifest["candidate_shadow_gate"] != "blocked_missing_human_pilot":
        raise RuntimeError("assisted pilot may not unlock shadow gate")
    return manifest


def write_manifest(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = fixed_manifest(extra)
    write_json(assisted_path("assisted_pilot_manifest.json"), manifest)
    return manifest


def task_path(lane: str) -> Path:
    return PILOT_ROOT / f"blind_annotation_tasks_{lane}.jsonl"


def output_path(lane: str) -> Path:
    return assisted_path(f"annotation_{lane}_import.jsonl")


def annotator_id(lane: str) -> str:
    if lane == "a":
        return ANNOTATOR_A
    if lane == "b":
        return ANNOTATOR_B
    raise ValueError("lane must be a or b")


def read_tasks(lane: str) -> list[dict[str, Any]]:
    rows = read_jsonl(task_path(lane))
    if len(rows) != rag_v7_human_pilot_service.target_sample_count:
        raise RuntimeError(f"expected 60 blind tasks for lane {lane}, got {len(rows)}")
    return rows


def read_accepted_samples() -> list[dict[str, Any]]:
    rows = read_jsonl(PILOT_ROOT / "human_samples_import.jsonl")
    report = rag_v7_human_pilot_service.validate_samples(rows)
    if report["accepted_sample_count"] != rag_v7_human_pilot_service.target_sample_count or report["rejected_sample_count"]:
        raise RuntimeError(
            "Human sample integrity must be 60 accepted / 0 rejected before assisted pilot"
        )
    return report["accepted_samples"]


def build_annotation(task: dict[str, Any], lane: str) -> dict[str, Any]:
    sample_id = str(task.get("sample_id") or "").strip()
    if not sample_id:
        raise ValueError("task missing sample_id")
    row: dict[str, Any] = {
        "annotation_id": f"AUTO-ASSISTED-{lane.upper()}-{sample_id}",
        "sample_id": sample_id,
        "annotator_id": annotator_id(lane),
        **deterministic_labels(sample_id, lane),
        "evidence_spans": pick_evidence(task),
        "label_rationale": (
            "Automatic AI-assisted engineering annotation for pipeline smoke testing only; "
            "not a human judgment, not production ground truth, and not a Human Pilot label."
        ),
        "confidence_level": "confident",
        "uncertain_reason": "",
        "submitted_at": now_iso(),
        "annotation_hash": "",
    }
    row["annotation_hash"] = compute_annotation_hash(row)
    return row


def validate_annotations_for_lane(lane: str) -> dict[str, Any]:
    rows = read_jsonl(output_path(lane))
    report = rag_v7_human_pilot_service.validate_annotations(
        rows,
        expected_annotator_id=annotator_id(lane),
    )
    return {
        "lane": lane,
        "accepted_count": report["accepted_count"],
        "rejected_count": report["rejected_count"],
        "accepted_annotations": report["accepted_annotations"],
        "rejected_annotations": report["rejected_annotations"],
    }


def require_valid_annotations(lane: str) -> list[dict[str, Any]]:
    report = validate_annotations_for_lane(lane)
    if report["accepted_count"] != rag_v7_human_pilot_service.target_sample_count or report["rejected_count"]:
        raise RuntimeError(
            f"lane {lane} annotations invalid: accepted={report['accepted_count']} rejected={report['rejected_count']}"
        )
    return report["accepted_annotations"]


def cmd_generate(_: argparse.Namespace) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for lane in ("a", "b"):
        rows = [build_annotation(task, lane) for task in read_tasks(lane)]
        report = rag_v7_human_pilot_service.validate_annotations(
            rows,
            expected_annotator_id=annotator_id(lane),
        )
        if report["accepted_count"] != 60 or report["rejected_count"]:
            raise RuntimeError(
                f"generated lane {lane} annotations failed validation: "
                f"accepted={report['accepted_count']} rejected={report['rejected_count']}"
            )
        write_jsonl(output_path(lane), rows)
        reports[lane] = {
            "annotator_id": annotator_id(lane),
            "task_file": str(task_path(lane)),
            "output_file": str(output_path(lane)),
            "generated_count": len(rows),
            "accepted_count": report["accepted_count"],
            "rejected_count": report["rejected_count"],
        }
    manifest = write_manifest({
        "assisted_pilot_status": "annotations_generated",
        "annotation_reports": reports,
    })
    output = {"status": "generated", "manifest": str(assisted_path("assisted_pilot_manifest.json")), **reports}
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def cmd_validate(_: argparse.Namespace) -> dict[str, Any]:
    raw_reports = {lane: validate_annotations_for_lane(lane) for lane in ("a", "b")}
    reports = {
        lane: {
            "accepted_count": report["accepted_count"],
            "rejected_count": report["rejected_count"],
            "rejected_annotations": [
                {
                    "annotation_id": item.get("annotation_id"),
                    "sample_id": item.get("sample_id"),
                    "errors": item.get("errors"),
                }
                for item in report["rejected_annotations"][:10]
            ],
            "rejected_annotations_truncated": max(0, report["rejected_count"] - 10),
        }
        for lane, report in raw_reports.items()
    }
    status = "validated" if all(report["accepted_count"] == 60 and report["rejected_count"] == 0 for report in reports.values()) else "invalid"
    manifest = write_manifest({
        "assisted_pilot_status": "annotations_validated" if status == "validated" else "annotations_invalid",
        "validation_reports": reports,
    })
    print(json.dumps({"status": status, **reports}, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def build_disagreements() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    annotations_a = require_valid_annotations("a")
    annotations_b = require_valid_annotations("b")
    disagreements = rag_v7_human_pilot_service.disagreements(annotations_a, annotations_b)
    summary = {
        "annotation_a_count": len(annotations_a),
        "annotation_b_count": len(annotations_b),
        "disagreement_sample_count": len(disagreements),
        "disagreement_field_count": sum(len(item.get("disagreed_fields") or []) for item in disagreements),
    }
    return disagreements, summary


def cmd_disagreements(_: argparse.Namespace) -> dict[str, Any]:
    disagreements, summary = build_disagreements()
    write_jsonl(assisted_path("disagreements.jsonl"), disagreements)
    manifest = write_manifest({
        "assisted_pilot_status": "disagreements_generated",
        "disagreement_report": summary,
    })
    print(json.dumps(summary | {"file": str(assisted_path("disagreements.jsonl"))}, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def pick_resolution(sample_id: str, field: str, left: Any, right: Any) -> Any:
    # This is deliberately mechanical and flagged as smoke-test adjudication.
    return left if stable_int(sample_id, field, "assisted-adjudication") % 2 == 0 else right


def merge_evidence(left: dict[str, Any], right: dict[str, Any]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in (left, right):
        for span in row.get("evidence_spans") or []:
            document_id = str(span.get("document_id") or "").strip()
            text = str(span.get("text") or "").strip()
            if not document_id or not text:
                continue
            key = (document_id, text)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"document_id": document_id, "text": text})
    return merged[:4]


def build_adjudication(
    disagreement: dict[str, Any],
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any]:
    sample_id = str(disagreement.get("sample_id") or "")
    disagreed_fields = set(disagreement.get("disagreed_fields") or [])
    resolved_labels: dict[str, Any] = {}
    for field in LABEL_FIELDS:
        if field in disagreed_fields:
            resolved_labels[field] = pick_resolution(sample_id, field, left.get(field), right.get(field))
        else:
            if left.get(field) != right.get(field):
                raise RuntimeError(f"field {field} differs but is absent from disagreements for {sample_id}")
            resolved_labels[field] = left.get(field)
    row: dict[str, Any] = {
        "adjudication_id": f"AUTO-ASSISTED-ADJ-{sample_id}",
        "sample_id": sample_id,
        "adjudicator_id": ADJUDICATOR_ID,
        "resolved_labels": resolved_labels,
        "evidence_spans": merge_evidence(left, right),
        "label_rationale": (
            "Automatic engineering smoke-test adjudication for the AI-assisted pilot. "
            "It resolves only fields listed in disagreements.jsonl and is not black human adjudication."
        ),
        "uncertain_reason": "Automatic smoke-test row; uncertainty is not a human adjudication decision.",
        "submitted_at": now_iso(),
        "adjudication_type": "automatic_engineering_smoke_test",
        "adjudication_hash": "",
    }
    row["adjudication_hash"] = compute_adjudication_hash(row)
    return row


def cmd_adjudicate(_: argparse.Namespace) -> dict[str, Any]:
    disagreements = read_jsonl(assisted_path("disagreements.jsonl"))
    annotations_a = require_valid_annotations("a")
    annotations_b = require_valid_annotations("b")
    a_by_sample = {str(row.get("sample_id")): row for row in annotations_a}
    b_by_sample = {str(row.get("sample_id")): row for row in annotations_b}
    rows: list[dict[str, Any]] = []
    for disagreement in disagreements:
        sample_id = str(disagreement.get("sample_id") or "")
        if sample_id not in a_by_sample or sample_id not in b_by_sample:
            raise RuntimeError(f"disagreement sample missing annotation: {sample_id}")
        rows.append(build_adjudication(disagreement, a_by_sample[sample_id], b_by_sample[sample_id]))
    if len(rows) != len({str(item.get("sample_id")) for item in disagreements}):
        raise RuntimeError("adjudication row count must equal disagreement sample count")
    report = rag_v7_human_pilot_service.validate_adjudications(
        rows,
        disagreements,
        adjudicator_id=ADJUDICATOR_ID,
    )
    if report["rejected_count"]:
        raise RuntimeError(
            f"assisted adjudication validation failed: accepted={report['accepted_count']} rejected={report['rejected_count']}"
        )
    write_jsonl(assisted_path("adjudication_import.jsonl"), rows)
    summary = {
        "disagreement_sample_count": len(disagreements),
        "adjudication_count": len(rows),
        "accepted_count": report["accepted_count"],
        "rejected_count": report["rejected_count"],
        "adjudicator_id": ADJUDICATOR_ID,
        "adjudication_type": "automatic_engineering_smoke_test",
    }
    manifest = write_manifest({
        "assisted_pilot_status": "auto_adjudicated",
        "adjudication_report": summary,
    })
    print(json.dumps(summary | {"file": str(assisted_path("adjudication_import.jsonl"))}, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def read_valid_adjudications(disagreements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = read_jsonl(assisted_path("adjudication_import.jsonl"))
    report = rag_v7_human_pilot_service.validate_adjudications(
        rows,
        disagreements,
        adjudicator_id=ADJUDICATOR_ID,
    )
    if report["rejected_count"]:
        raise RuntimeError(
            f"adjudications invalid: accepted={report['accepted_count']} rejected={report['rejected_count']}"
        )
    if report["accepted_count"] != len(disagreements):
        raise RuntimeError(
            f"adjudication count must equal disagreements: accepted={report['accepted_count']} disagreements={len(disagreements)}"
        )
    return report["accepted_adjudications"]


def cmd_freeze(_: argparse.Namespace) -> dict[str, Any]:
    samples = read_accepted_samples()
    annotations_a = require_valid_annotations("a")
    annotations_b = require_valid_annotations("b")
    disagreements = read_jsonl(assisted_path("disagreements.jsonl"))
    adjudications = read_valid_adjudications(disagreements)
    frozen, quarantine = rag_v7_human_pilot_service.freeze_labels(
        samples,
        annotations_a,
        annotations_b,
        adjudications,
    )
    if quarantine or len(frozen) != rag_v7_human_pilot_service.target_sample_count:
        raise RuntimeError(f"assisted freeze incomplete: frozen={len(frozen)} quarantine={len(quarantine)}")
    assisted_frozen = []
    for row in frozen:
        assisted_frozen.append({
            **row,
            "label_origin": "ai_assisted",
            "human_pilot_label": False,
            "production_ground_truth": False,
            "pilot_label_frozen": False,
            "assisted_label_frozen": True,
            "label_freeze_type": "ai_assisted_engineering_evaluation",
        })
    write_jsonl(assisted_path("frozen_assisted_labels.jsonl"), assisted_frozen)
    summary = {
        "frozen_count": len(assisted_frozen),
        "target_count": rag_v7_human_pilot_service.target_sample_count,
        "quarantine_count": len(quarantine),
        "label_origin": "ai_assisted",
        "human_pilot_label": False,
        "production_ground_truth": False,
    }
    manifest = write_manifest({
        "assisted_pilot_status": "labels_frozen",
        "freeze_report": summary,
    })
    print(json.dumps(summary | {"file": str(assisted_path("frozen_assisted_labels.jsonl"))}, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def cmd_report(_: argparse.Namespace) -> dict[str, Any]:
    annotations_a = require_valid_annotations("a")
    annotations_b = require_valid_annotations("b")
    agreement = rag_v7_human_pilot_service.agreement_report(annotations_a, annotations_b)
    agreement_report = {
        "title": "RAG V7 AI-Assisted Pilot Agreement Report",
        "evaluation_origin": "ai_assisted",
        "human_pilot": False,
        "production_ground_truth": False,
        "human_pilot_gate_effect": "none",
        **agreement,
    }
    write_json(assisted_path("agreement_report.json"), agreement_report)

    frozen = read_jsonl(assisted_path("frozen_assisted_labels.jsonl"))
    if len(frozen) != rag_v7_human_pilot_service.target_sample_count:
        raise RuntimeError(f"expected 60 frozen assisted labels, got {len(frozen)}")
    shortcut = rag_v7_human_pilot_service.shortcut_after_freeze(frozen)
    shortcut_report = {
        "evaluation_origin": "ai_assisted",
        "human_pilot": False,
        "production_ground_truth": False,
        "human_pilot_gate_effect": "none",
        **shortcut,
    }
    write_json(assisted_path("shortcut_report.json"), shortcut_report)
    summary = {
        "agreement_status": agreement_report["status"],
        "overall_raw_agreement": agreement_report["overall_raw_agreement"],
        "overall_cohen_kappa": agreement_report["overall_cohen_kappa"],
        "disagreement_rate": agreement_report["disagreement_rate"],
        "evidence_span_completeness_rate": agreement_report["evidence_span_completeness_rate"],
        "label_rationale_completeness_rate": agreement_report["label_rationale_completeness_rate"],
        "shortcut_status": shortcut_report["status"],
    }
    manifest = write_manifest({
        "assisted_pilot_status": "completed",
        "agreement_summary": summary,
        "shortcut_summary": {
            "status": shortcut_report["status"],
            "high_risk_shortcut_count": len(shortcut_report.get("high_risk_shortcuts") or []),
        },
    })
    print(json.dumps(summary | {
        "agreement_report": str(assisted_path("agreement_report.json")),
        "shortcut_report": str(assisted_path("shortcut_report.json")),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return manifest


def cmd_run_all(args: argparse.Namespace) -> dict[str, Any]:
    cmd_generate(args)
    cmd_validate(args)
    disagreements, disagreement_summary = build_disagreements()
    write_jsonl(assisted_path("disagreements.jsonl"), disagreements)
    cmd_adjudicate(args)
    cmd_freeze(args)
    cmd_report(args)

    val_a = validate_annotations_for_lane("a")
    val_b = validate_annotations_for_lane("b")
    adjudications = read_jsonl(assisted_path("adjudication_import.jsonl"))
    frozen = read_jsonl(assisted_path("frozen_assisted_labels.jsonl"))
    agreement = json.loads(assisted_path("agreement_report.json").read_text(encoding="utf-8"))
    shortcut = json.loads(assisted_path("shortcut_report.json").read_text(encoding="utf-8"))
    completed = (
        val_a["accepted_count"] == 60
        and val_b["accepted_count"] == 60
        and val_a["rejected_count"] == 0
        and val_b["rejected_count"] == 0
        and len(adjudications) == disagreement_summary["disagreement_sample_count"]
        and len(frozen) == 60
    )
    final_status = {
        "assisted_pilot_status": "completed" if completed else "incomplete",
        "run_all_summary": {
            "annotation_a": {"accepted": val_a["accepted_count"], "target": 60},
            "annotation_b": {"accepted": val_b["accepted_count"], "target": 60},
            "disagreements": disagreement_summary,
            "auto_adjudicated": {"accepted": len(adjudications), "target": disagreement_summary["disagreement_sample_count"]},
            "frozen_assisted_labels": {"accepted": len(frozen), "target": 60},
            "agreement_status": agreement.get("status"),
            "overall_kappa": agreement.get("overall_cohen_kappa"),
            "shortcut_status": shortcut.get("status"),
        },
    }
    manifest = write_manifest(final_status)

    print()
    print(f"A annotations             {val_a['accepted_count']}/60")
    print(f"B annotations             {val_b['accepted_count']}/60")
    print(f"Disagreements             {disagreement_summary['disagreement_sample_count']}")
    print(f"Auto adjudicated          {len(adjudications)}/{disagreement_summary['disagreement_sample_count']}")
    print(f"Frozen assisted labels    {len(frozen)}/60")
    print(f"Agreement                 {agreement.get('status')}")
    print(f"Overall Kappa             {agreement.get('overall_cohen_kappa')}")
    print(f"Shortcut audit            {shortcut.get('status')}")
    print(f"Assisted Pilot            {'COMPLETED' if completed else 'INCOMPLETE'}")
    print("Human Pilot               NOT COMPLETED")
    print("Shadow Gate               BLOCKED")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate").set_defaults(func=cmd_generate)
    sub.add_parser("validate").set_defaults(func=cmd_validate)
    sub.add_parser("disagreements").set_defaults(func=cmd_disagreements)
    sub.add_parser("adjudicate").set_defaults(func=cmd_adjudicate)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    sub.add_parser("report").set_defaults(func=cmd_report)
    sub.add_parser("run-all").set_defaults(func=cmd_run_all)
    return parser


def main() -> None:
    assert_all_outputs_safe()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
