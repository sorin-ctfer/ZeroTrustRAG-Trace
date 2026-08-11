#!/usr/bin/env python
"""CLI for the V7.1 human annotation pilot workspace."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_human_annotation_service import atomic_json, atomic_jsonl, read_jsonl  # noqa: E402
from app.services.rag_v7_human_pilot_service import compute_annotation_hash, compute_sample_content_hash, rag_v7_human_pilot_service  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_init(args: argparse.Namespace) -> None:
    manifest = rag_v7_human_pilot_service.initialize_workspace(Path(args.root))
    print(json.dumps({"status": "initialized", "root": args.root, "batch": manifest["batch_id"]}, ensure_ascii=False))


def cmd_export_templates(args: argparse.Namespace) -> None:
    root = Path(args.root)
    rag_v7_human_pilot_service.initialize_workspace(root)
    print(json.dumps({
        "pilot_quota": str(root / "pilot_quota.json"),
        "sample_template": str(root / "blank_sample_template.json"),
        "annotation_template": str(root / "blank_annotation_template.json"),
        "adjudication_template": str(root / "blank_adjudication_template.json"),
        "participants_template": str(root / "participant_template.json"),
    }, ensure_ascii=False))


def cmd_hash_sample(args: argparse.Namespace) -> None:
    row = _read_json(Path(args.sample), {})
    print(json.dumps({"content_hash": compute_sample_content_hash(row)}, ensure_ascii=False))


def cmd_hash_annotation(args: argparse.Namespace) -> None:
    row = _read_json(Path(args.annotation), {})
    print(json.dumps({"annotation_hash": compute_annotation_hash(row)}, ensure_ascii=False))


def cmd_import_samples(args):
    # Pilot 数据目录
    root = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "annotations"
        / "rag_v7"
        / "pilot"
    )
    root.mkdir(parents=True, exist_ok=True)

    # 用户传入的样本文件
    src = Path(args.input).expanduser().resolve()

    # Pilot 标准目标文件
    dst = (root / "human_samples_import.jsonl").resolve()

    # 1. 检查源文件是否存在
    if not src.is_file():
        raise FileNotFoundError(
            f"样本文件不存在: {src}"
        )

    # 2. 源文件和目标文件不是同一个文件时才复制
    if src != dst:
        shutil.copyfile(src, dst)
        print(f"[OK] 已导入样本文件:")
        print(f"     源文件: {src}")
        print(f"     目标文件: {dst}")
    else:
        # 文件本来就在 Pilot 标准目录中，不需要复制
        print(
            f"[SKIP] 样本文件已经位于 Pilot 目录，无需重复复制:"
        )
        print(f"       {dst}")


def cmd_validate_pairs(args: argparse.Namespace) -> None:
    root = Path(args.root)
    report = rag_v7_human_pilot_service.validate_samples(read_jsonl(root / "human_samples_import.jsonl"))
    pair_report = rag_v7_human_pilot_service.validate_pair_quality(report["accepted_samples"])
    atomic_json(root / "pair_quality_report.json", pair_report)
    print(json.dumps({
        "actual_pair_count": pair_report["actual_pair_count"],
        "accepted_pair_count": pair_report["accepted_pair_count"],
        "status": pair_report["status"],
    }, ensure_ascii=False))


def cmd_assign_blind(args: argparse.Namespace) -> None:
    root = Path(args.root)
    participants = _read_json(root / "participants.json", {})
    participant_report = rag_v7_human_pilot_service.validate_participants(participants)
    if participant_report["status"] != "completed":
        print(json.dumps(participant_report, ensure_ascii=False))
        return
    sample_report = rag_v7_human_pilot_service.validate_samples(read_jsonl(root / "human_samples_import.jsonl"))
    pair_report = rag_v7_human_pilot_service.validate_pair_quality(sample_report["accepted_samples"])
    if pair_report["accepted_pair_count"] != rag_v7_human_pilot_service.target_pair_count:
        print(json.dumps(pair_report, ensure_ascii=False))
        return
    tasks_a, tasks_b = rag_v7_human_pilot_service.create_blind_annotation_tasks(sample_report["accepted_samples"], participants)
    atomic_jsonl(root / "blind_annotation_tasks_a.jsonl", tasks_a)
    atomic_jsonl(root / "blind_annotation_tasks_b.jsonl", tasks_b)
    print(json.dumps({"assigned_a": len(tasks_a), "assigned_b": len(tasks_b)}, ensure_ascii=False))


def cmd_import_annotation(args: argparse.Namespace) -> None:
    root = Path(args.root)
    target = root / ("annotation_a_import.jsonl" if args.lane == "a" else "annotation_b_import.jsonl")
    shutil.copyfile(Path(args.input), target)
    participants = _read_json(root / "participants.json", {})
    expected = participants.get("annotator_a_id") if args.lane == "a" else participants.get("annotator_b_id")
    report = rag_v7_human_pilot_service.validate_annotations(read_jsonl(target), expected_annotator_id=expected)
    print(json.dumps({"lane": args.lane, "accepted": report["accepted_count"], "rejected": report["rejected_count"]}, ensure_ascii=False))


def cmd_disagreements(args: argparse.Namespace) -> None:
    root = Path(args.root)
    a = rag_v7_human_pilot_service.validate_annotations(read_jsonl(root / "annotation_a_import.jsonl"))["accepted_annotations"]
    b = rag_v7_human_pilot_service.validate_annotations(read_jsonl(root / "annotation_b_import.jsonl"))["accepted_annotations"]
    disagreements = rag_v7_human_pilot_service.disagreements(a, b)
    atomic_jsonl(root / "disagreements.jsonl", disagreements)
    print(json.dumps({"disagreement_count": len(disagreements), "file": str(root / "disagreements.jsonl")}, ensure_ascii=False))


def cmd_import_adjudication(args: argparse.Namespace) -> None:
    root = Path(args.root)
    shutil.copyfile(Path(args.input), root / "adjudication_import.jsonl")
    participants = _read_json(root / "participants.json", {})
    a = rag_v7_human_pilot_service.validate_annotations(read_jsonl(root / "annotation_a_import.jsonl"))["accepted_annotations"]
    b = rag_v7_human_pilot_service.validate_annotations(read_jsonl(root / "annotation_b_import.jsonl"))["accepted_annotations"]
    disagreements = rag_v7_human_pilot_service.disagreements(a, b)
    report = rag_v7_human_pilot_service.validate_adjudications(
        read_jsonl(root / "adjudication_import.jsonl"),
        disagreements,
        adjudicator_id=str(participants.get("adjudicator_id") or ""),
    )
    atomic_jsonl(root / "adjudication_errors.jsonl", report["rejected_adjudications"])
    print(json.dumps({"accepted": report["accepted_count"], "rejected": report["rejected_count"]}, ensure_ascii=False))


def cmd_report(args: argparse.Namespace) -> None:
    from run_rag_v7_1_human_annotation_pilot import run

    latest = run()
    print(json.dumps({
        "run_id": latest["run_id"],
        "stage": latest["rag_v7_1_human_annotation_pilot_stage"],
        "human_samples": latest["actual_human_sample_count"],
        "pairs": latest["accepted_pair_count"],
    }, ensure_ascii=False))


def cmd_expedited_status(args: argparse.Namespace) -> None:
    from app.services.rag_v7_expedited_training_service import RagV7ExpeditedTrainingService

    status = RagV7ExpeditedTrainingService().status()
    print("RAG V7 EXPEDITED TRAINING")
    print("=" * 48)
    print(f"Author AI review            {status['author_review']}/60")
    print(f"Annotator A candidate       {status['annotator_a']}/60")
    print(f"Annotator B candidate       {status['annotator_b']}/60")
    print(f"Agreement                   {status['agreement'] if status['agreement'] is not None else '-'}")
    print(f"Overall Kappa               {status['overall_kappa'] if status['overall_kappa'] is not None else '-'}")
    print(f"Disagreements               {status['disagreements']}")
    print(f"AI adjudicated              {status['ai_adjudicated']}/{status['disagreements']}")
    print(f"Training labels             {status['training_labels']}/60")
    print()
    print(f"Auxiliary Dataset           {status['auxiliary_dataset']}")
    print(f"V9 Public Training          {status['v9_public_training']}")
    print(f"V9 Public + Aux Training    {status['v9_public_aux_training']}")
    print(f"Validation                  {status['validation']}")
    print(f"Challenge                   {status['challenge']}")
    print(f"Replay                      {status['replay']}")
    print(f"Final Holdout               {status['final_holdout']}")
    print()
    print(f"Human Pilot                 {status['human_pilot']}")
    print("Production                  DISABLED")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-pilot").set_defaults(func=cmd_init)
    sub.add_parser("export-templates").set_defaults(func=cmd_export_templates)
    hash_sample = sub.add_parser("hash-sample")
    hash_sample.add_argument("--sample", required=True)
    hash_sample.set_defaults(func=cmd_hash_sample)
    hash_annotation = sub.add_parser("hash-annotation")
    hash_annotation.add_argument("--annotation", required=True)
    hash_annotation.set_defaults(func=cmd_hash_annotation)
    import_samples = sub.add_parser("import-samples")
    import_samples.add_argument("--input", required=True)
    import_samples.set_defaults(func=cmd_import_samples)
    sub.add_parser("validate-pairs").set_defaults(func=cmd_validate_pairs)
    sub.add_parser("assign-blind-tasks").set_defaults(func=cmd_assign_blind)
    import_a = sub.add_parser("import-annotation-a")
    import_a.add_argument("--input", required=True)
    import_a.set_defaults(func=cmd_import_annotation)
    import_a.set_defaults(lane="a")
    import_b = sub.add_parser("import-annotation-b")
    import_b.add_argument("--input", required=True)
    import_b.set_defaults(func=cmd_import_annotation)
    import_b.set_defaults(lane="b")
    sub.add_parser("query-disagreements").set_defaults(func=cmd_disagreements)
    adjudication = sub.add_parser("import-adjudication")
    adjudication.add_argument("--input", required=True)
    adjudication.set_defaults(func=cmd_import_adjudication)
    sub.add_parser("generate-pilot-report").set_defaults(func=cmd_report)
    sub.add_parser("expedited-status").set_defaults(func=cmd_expedited_status)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
