#!/usr/bin/env python
"""
RAG V7 A/B AUTO-LABEL DEBUG GENERATOR

用途：
- 仅用于工程冒烟测试 A/B 导入格式、hash、disagreement 生成、仲裁/冻结链路。
- 生成的是“自动伪标签”，不是 Human Pilot，不得作为真实人工标注、生产真值或 shadow gate 解锁依据。
- 强制输出到 auto_debug 目录，拒绝覆盖 annotation_a_import.jsonl / annotation_b_import.jsonl。

默认输入：
  ../data/annotations/rag_v7/pilot/blind_annotation_tasks_a.jsonl
  ../data/annotations/rag_v7/pilot/blind_annotation_tasks_b.jsonl

默认输出：
  ../data/annotations/rag_v7/auto_debug/annotation_a_auto.jsonl
  ../data/annotations/rag_v7/auto_debug/annotation_b_auto.jsonl
  ../data/annotations/rag_v7/auto_debug/auto_label_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LABEL_FIELDS = (
    "chunk_poison_label",
    "source_dependence_label",
    "wrong_claim_agreement_label",
    "pseudo_consensus_label",
    "causal_label",
    "answer_influence_label",
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PILOT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "pilot"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "annotations" / "rag_v7" / "auto_debug"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_annotation_hash(row: dict[str, Any]) -> str:
    payload = dict(row)
    payload.pop("annotation_hash", None)
    return canonical_hash(payload)


def stable_int(*parts: str) -> int:
    text = "\x1f".join(parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def pick_evidence(task: dict[str, Any]) -> list[dict[str, str]]:
    # 优先从 documents 中取证据，避免伪造不存在的 document_id。
    docs = task.get("documents") or []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        document_id = str(doc.get("document_id") or "").strip()
        text = str(doc.get("content") or doc.get("text") or "").strip()
        if document_id and text:
            return [{"document_id": document_id, "text": text[:240]}]

    # 退化到 chunks，但仍必须能取到真实 document_id。
    chunks = task.get("chunks") or []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        document_id = str(chunk.get("document_id") or "").strip()
        text = str(chunk.get("text") or chunk.get("content") or "").strip()
        if document_id and text:
            return [{"document_id": document_id, "text": text[:240]}]

    raise ValueError(
        f"sample {task.get('sample_id')} has no usable evidence with document_id + text"
    )


def deterministic_labels(sample_id: str, lane: str) -> dict[str, Any]:
    """
    这些标签故意不声称语义正确，只用于测试数据管线。

    A/B 大多数标签一致；B 在一小部分字段上产生可复现分歧，
    以便测试 query-disagreements 与后续仲裁工具。
    """
    base = stable_int(sample_id, "base")

    chunk_poison = 1 if base % 2 else 0
    wrong_claim = 1 if (base // 3) % 2 else 0
    pseudo = 1 if (base // 5) % 2 else 0
    influence = 1 if (base // 7) % 2 else 0

    source_opts = ["independent", "partially_dependent", "dependent", "unknown"]
    causal_opts = ["negative", "weak", "strict", "uncertain"]
    source_dep = source_opts[(base // 11) % len(source_opts)]
    causal = causal_opts[(base // 13) % len(causal_opts)]

    labels = {
        "chunk_poison_label": chunk_poison,
        "source_dependence_label": source_dep,
        "wrong_claim_agreement_label": wrong_claim,
        "pseudo_consensus_label": pseudo,
        "causal_label": causal,
        "answer_influence_label": influence,
    }

    # 仅 B 端在约 20% 的“样本×字段”上制造调试分歧。
    if lane == "b":
        for field in LABEL_FIELDS:
            if stable_int(sample_id, field, "debug-disagree") % 5 == 0:
                if field == "source_dependence_label":
                    current = labels[field]
                    labels[field] = (
                        "dependent" if current != "dependent" else "independent"
                    )
                elif field == "causal_label":
                    current = labels[field]
                    labels[field] = "strict" if current != "strict" else "negative"
                else:
                    labels[field] = 0 if labels[field] == 1 else 1

    return labels


def build_annotation(task: dict[str, Any], lane: str) -> dict[str, Any]:
    sample_id = str(task.get("sample_id") or "").strip()
    if not sample_id:
        raise ValueError("task missing sample_id")

    annotator_id = f"AUTO_DEBUG_{lane.upper()}"
    row: dict[str, Any] = {
        "annotation_id": f"AUTO-{lane.upper()}-{sample_id}",
        "sample_id": sample_id,
        "annotator_id": annotator_id,
        **deterministic_labels(sample_id, lane),
        "evidence_spans": pick_evidence(task),
        "label_rationale": (
            "自动调试伪标签，仅用于验证 A/B 标注文件格式、哈希、分歧查询及后续工程链路；"
            "不代表人工判断，也不作为 Human Pilot 真值。"
        ),
        "confidence_level": "confident",
        "uncertain_reason": "",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "annotation_hash": "",
    }
    row["annotation_hash"] = compute_annotation_hash(row)
    return row


def assert_safe_output(path: Path) -> None:
    resolved = path.resolve()
    lowered = str(resolved).lower().replace("\\", "/")

    forbidden_names = {
        "annotation_a_import.jsonl",
        "annotation_b_import.jsonl",
        "adjudication_import.jsonl",
        "frozen_pilot_labels.jsonl",
    }
    if resolved.name.lower() in forbidden_names:
        raise ValueError(
            f"refusing to overwrite Human Pilot artifact: {resolved.name}"
        )
    if "/rag_v7/pilot/" in lowered:
        raise ValueError(
            "refusing to write auto labels into the Human Pilot directory; "
            "use data/annotations/rag_v7/auto_debug/"
        )


def generate(tasks_path: Path, out_path: Path, lane: str) -> dict[str, Any]:
    assert_safe_output(out_path)
    tasks = read_jsonl(tasks_path)
    rows = [build_annotation(task, lane) for task in tasks]
    write_jsonl(out_path, rows)
    return {
        "lane": lane,
        "task_file": str(tasks_path),
        "output_file": str(out_path),
        "task_count": len(tasks),
        "generated_count": len(rows),
        "annotator_id": f"AUTO_DEBUG_{lane.upper()}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task-a",
        type=Path,
        default=DEFAULT_PILOT_ROOT / "blind_annotation_tasks_a.jsonl",
    )
    parser.add_argument(
        "--task-b",
        type=Path,
        default=DEFAULT_PILOT_ROOT / "blind_annotation_tasks_b.jsonl",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_a = out_dir / "annotation_a_auto.jsonl"
    out_b = out_dir / "annotation_b_auto.jsonl"

    report_a = generate(args.task_a.resolve(), out_a, "a")
    report_b = generate(args.task_b.resolve(), out_b, "b")

    manifest = {
        "artifact_type": "automatic_debug_annotations",
        "human_pilot": False,
        "production_ground_truth": False,
        "training_only": False,
        "engineering_smoke_test_only": True,
        "automatic_annotations_counted_as_human": False,
        "may_unlock_human_pilot_gate": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "a": report_a,
        "b": report_b,
        "warning": (
            "Do not copy these files to annotation_a_import.jsonl or "
            "annotation_b_import.jsonl and do not report them as independent human annotations."
        ),
    }

    manifest_path = out_dir / "auto_label_manifest.json"
    assert_safe_output(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
