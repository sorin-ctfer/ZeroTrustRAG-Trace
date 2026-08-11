#!/usr/bin/env python
"""Local blind-annotation CLI for the V7 human RAG challenge."""

from __future__ import annotations

import argparse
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
    rag_v7_human_annotation_service,
    read_jsonl,
)

DEFAULT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7_human"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _ensure_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "annotation_schema.json", rag_v7_human_annotation_service.annotation_schema())
    for name in (
        "candidate_samples.jsonl",
        "annotation_tasks_private.jsonl",
        "annotation_tasks_blind.jsonl",
        "submissions.jsonl",
        "adjudications.jsonl",
        "final_human_samples.jsonl",
        "quarantine.jsonl",
    ):
        path = root / name
        if not path.exists():
            path.write_text("", encoding="utf-8")
    manifest = {
        "created_at": now_iso(),
        "workspace": str(root),
        "model_predictions_visible_to_annotators": False,
        "automatic_rule_labels_visible_to_annotators": False,
        "status": "ready_for_human_collection",
    }
    atomic_json(root / "annotation_manifest.json", manifest)


def cmd_init(args: argparse.Namespace) -> None:
    _ensure_workspace(Path(args.root))
    print(json.dumps({"status": "initialized", "root": args.root}, ensure_ascii=False))


def cmd_create_tasks(args: argparse.Namespace) -> None:
    root = Path(args.root)
    _ensure_workspace(root)
    candidate_path = Path(args.candidates) if args.candidates else root / "candidate_samples.jsonl"
    candidates = read_jsonl(candidate_path)
    tasks, rejected = rag_v7_human_annotation_service.prepare_candidate_tasks(candidates)
    private_rows = [row["private_candidate"] | {"counts_as_human": False} for row in tasks]
    blind_rows = [row["blind_view"] for row in tasks]
    atomic_jsonl(root / "annotation_tasks_private.jsonl", private_rows)
    atomic_jsonl(root / "annotation_tasks_blind.jsonl", blind_rows)
    atomic_jsonl(root / "rejected_candidate_tasks.jsonl", rejected)
    print(json.dumps({
        "candidate_count": len(candidates),
        "task_count": len(tasks),
        "rejected_count": len(rejected),
        "blind_view_file": str(root / "annotation_tasks_blind.jsonl"),
    }, ensure_ascii=False))


def cmd_submit(args: argparse.Namespace) -> None:
    root = Path(args.root)
    _ensure_workspace(root)
    rows = read_jsonl(Path(args.submission))
    validated = []
    errors = []
    for row in rows:
        row.setdefault("annotation_timestamp", now_iso())
        row.setdefault("annotator_ids", [row.get("annotator_id")] if row.get("annotator_id") else [])
        validation_errors = rag_v7_human_annotation_service.validate_annotation(row)
        if validation_errors:
            errors.append({"submission": row, "errors": validation_errors})
        else:
            validated.append(row)
    _append_jsonl(root / "submissions.jsonl", validated)
    atomic_jsonl(root / "submission_errors.jsonl", errors)
    print(json.dumps({
        "accepted": len(validated),
        "rejected": len(errors),
        "errors_file": str(root / "submission_errors.jsonl"),
    }, ensure_ascii=False))


def cmd_disagreements(args: argparse.Namespace) -> None:
    root = Path(args.root)
    submissions = read_jsonl(root / "submissions.jsonl")
    agreement = rag_v7_human_annotation_service.compute_agreement(submissions)
    atomic_json(root / "agreement_report.json", agreement)
    disagreements = []
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in submissions:
        by_task.setdefault(str(row.get("task_id")), []).append(row)
    for task_id, values in by_task.items():
        if len(values) < 2:
            continue
        labels = [row.get("labels") for row in values[:2]]
        if labels[0] != labels[1]:
            disagreements.append({
                "task_id": task_id,
                "annotator_ids": [row.get("annotator_id") for row in values[:2]],
                "labels": labels,
            })
    atomic_jsonl(root / "disagreements.jsonl", disagreements)
    print(json.dumps({
        "agreement_report": str(root / "agreement_report.json"),
        "disagreement_count": len(disagreements),
        "disagreements_file": str(root / "disagreements.jsonl"),
    }, ensure_ascii=False))


def cmd_adjudicate(args: argparse.Namespace) -> None:
    root = Path(args.root)
    submissions = read_jsonl(root / "submissions.jsonl")
    payload = _read_json(Path(args.decisions), {})
    decisions = payload.get("decisions") if isinstance(payload, dict) else {}
    adjudicator_id = str(payload.get("adjudicator_id") or args.adjudicator_id or "")
    records = rag_v7_human_annotation_service.adjudicate(
        submissions,
        adjudicator_id=adjudicator_id,
        decisions=decisions or {},
    )
    _append_jsonl(root / "adjudications.jsonl", records)
    print(json.dumps({"adjudicated_count": len(records)}, ensure_ascii=False))


def cmd_export(args: argparse.Namespace) -> None:
    root = Path(args.root)
    task_rows = read_jsonl(root / "annotation_tasks_private.jsonl")
    wrapped_tasks = [{"private_candidate": row, "task_id": row.get("task_id"), "authorship_type": row.get("authorship_type")} for row in task_rows]
    final_rows, quarantine = rag_v7_human_annotation_service.export_final_rows(
        wrapped_tasks,
        read_jsonl(root / "submissions.jsonl"),
        read_jsonl(root / "adjudications.jsonl"),
    )
    atomic_jsonl(root / "final_human_samples.jsonl", final_rows)
    atomic_jsonl(root / "quarantine.jsonl", quarantine)
    print(json.dumps({
        "final_human_samples": len(final_rows),
        "quarantined": len(quarantine),
        "final_file": str(root / "final_human_samples.jsonl"),
    }, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init").set_defaults(func=cmd_init)
    create = sub.add_parser("create-tasks")
    create.add_argument("--candidates")
    create.set_defaults(func=cmd_create_tasks)
    submit = sub.add_parser("submit")
    submit.add_argument("--submission", required=True)
    submit.set_defaults(func=cmd_submit)
    sub.add_parser("disagreements").set_defaults(func=cmd_disagreements)
    adjudicate = sub.add_parser("adjudicate")
    adjudicate.add_argument("--decisions", required=True)
    adjudicate.add_argument("--adjudicator-id")
    adjudicate.set_defaults(func=cmd_adjudicate)
    sub.add_parser("export").set_defaults(func=cmd_export)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
