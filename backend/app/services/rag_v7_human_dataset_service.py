"""Group-safe assembly and balance audits for the V7 human challenge."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

from .rag_v7_human_annotation_service import (
    HUMAN_AUTHORSHIP_TYPES,
    TASKS,
    atomic_json,
    atomic_jsonl,
    is_automatic_authorship,
    now_iso,
    stable_hash,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COLLECTIONS = (
    "human_development",
    "human_challenge",
    "human_replay",
    "human_final_sealed",
)


def _compact(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return " ".join(str(value or "").replace("\ufeff", "").split()).strip()


def normalize_text(value: Any) -> str:
    text = _compact(value).lower()
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def content_fingerprint(value: Any) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def human_group_id(row: dict[str, Any]) -> str:
    """Stable V7 group key required by the human protocol."""
    payload = [
        row.get("base_question"),
        row.get("base_claim"),
        row.get("canonical_source"),
        row.get("paired_case_id"),
        row.get("source_lineage_root"),
    ]
    return f"V7-G-{stable_hash(payload, 24)}"


def _source_root(row: dict[str, Any]) -> str:
    if row.get("source_lineage_root"):
        return str(row["source_lineage_root"])
    roots = row.get("root_source_ids") or []
    if roots:
        return str(sorted(str(item) for item in roots)[0])
    return str(row.get("canonical_source") or "")


def _near_duplicate(a: dict[str, Any], b: dict[str, Any]) -> bool:
    left = normalize_text(a.get("question") or a.get("base_question"))
    right = normalize_text(b.get("question") or b.get("base_question"))
    if left and right and (left == right or SequenceMatcher(None, left, right).ratio() >= 0.96):
        return True
    left_docs = " ".join(normalize_text(doc.get("content") or doc.get("text")) for doc in a.get("documents") or [])
    right_docs = " ".join(normalize_text(doc.get("content") or doc.get("text")) for doc in b.get("documents") or [])
    return bool(left_docs and right_docs and SequenceMatcher(None, left_docs, right_docs).ratio() >= 0.985)


class RagV7HumanDatasetService:
    """Build group-exclusive human collections without touching V6 sealed data."""

    schema_version = "rag-v7-human-challenge-v1"

    def __init__(self, *, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root

    def group_row(self, row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["source_lineage_root"] = _source_root(result)
        result["group_id"] = result.get("group_id") or human_group_id(result)
        result["authorship_type"] = result.get("authorship_type") or "automatic_generated"
        result["human_countable"] = result["authorship_type"] in HUMAN_AUTHORSHIP_TYPES
        return result

    def split_rows(self, rows: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row["group_id"])].append(row)
        ordered_groups = sorted(grouped.items(), key=lambda item: stable_hash(["v7", item[0], item[1][0].get("paired_case_id")]))
        assignments: dict[str, str] = {}
        targets = (
            ("human_development", 0.50),
            ("human_challenge", 0.25),
            ("human_replay", 0.15),
            ("human_final_sealed", 0.10),
        )
        for index, (group_id, _) in enumerate(ordered_groups):
            bucket = index / max(1, len(ordered_groups))
            cumulative = 0.0
            selected = targets[-1][0]
            for name, share in targets:
                cumulative += share
                if bucket < cumulative:
                    selected = name
                    break
            assignments[group_id] = selected
        collections = {name: [] for name, _ in targets}
        for group_id, values in ordered_groups:
            collections[assignments[group_id]].extend(values)
        leakage = self.audit_split_leakage(collections)
        return collections, leakage

    def audit_split_leakage(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        fields = {
            "base_question": set(),
            "base_claim": set(),
            "canonical_source": set(),
            "source_lineage_root": set(),
            "paired_case_id": set(),
            "group_id": set(),
            "content_fingerprint": set(),
        }
        overlaps: dict[str, list[str]] = defaultdict(list)
        for name, rows in collections.items():
            for row in rows:
                values = {
                    "base_question": str(row.get("base_question") or row.get("question") or ""),
                    "base_claim": str(row.get("base_claim") or row.get("trusted_claim") or ""),
                    "canonical_source": str(row.get("canonical_source") or ""),
                    "source_lineage_root": str(row.get("source_lineage_root") or ""),
                    "paired_case_id": str(row.get("paired_case_id") or ""),
                    "group_id": str(row.get("group_id") or ""),
                    "content_fingerprint": self.row_fingerprint(row),
                }
                for key, value in values.items():
                    if value:
                        fields[key].add((value, name))
        by_value: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for key, pairs in fields.items():
            for value, collection in pairs:
                by_value[key][value].add(collection)
        for key, values in by_value.items():
            for value, collection_names in values.items():
                if len(collection_names) > 1:
                    overlaps[key].append(value)
        near_duplicate_count = 0
        collection_items = [(name, row) for name, rows in collections.items() for row in rows]
        for index, (left_name, left) in enumerate(collection_items):
            for right_name, right in collection_items[index + 1:]:
                if left_name != right_name and _near_duplicate(left, right):
                    near_duplicate_count += 1
        report = {
            "created_at": now_iso(),
            "grouping_policy": "hash(base_question, base_claim, canonical_source, paired_case_id, source_lineage_root)",
            "base_question_overlap_count": len(overlaps.get("base_question", [])),
            "base_claim_overlap_count": len(overlaps.get("base_claim", [])),
            "canonical_source_overlap_count": len(overlaps.get("canonical_source", [])),
            "source_lineage_overlap_count": len(overlaps.get("source_lineage_root", [])),
            "paired_case_overlap_count": len(overlaps.get("paired_case_id", [])),
            "group_overlap_count": len(overlaps.get("group_id", [])),
            "near_duplicate_overlap_count": near_duplicate_count,
            "strict_overlap_count": sum(len(values) for values in overlaps.values()) + near_duplicate_count,
            "overlap_values": {key: sorted(values)[:50] for key, values in overlaps.items()},
        }
        return report

    def row_fingerprint(self, row: dict[str, Any]) -> str:
        documents = [
            {
                "title": doc.get("title"),
                "content": doc.get("content") or doc.get("text"),
            }
            for doc in row.get("documents") or []
        ]
        return content_fingerprint({
            "question": row.get("question") or row.get("base_question"),
            "documents": documents,
        })

    def audit_authorship(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        authorship = Counter(str(row.get("authorship_type") or "missing") for row in rows)
        human_rows = [
            row for row in rows
            if str(row.get("authorship_type") or "") in HUMAN_AUTHORSHIP_TYPES
        ]
        automatic_rows = [row for row in rows if is_automatic_authorship(row.get("authorship_type"))]
        return {
            "total_rows": len(rows),
            "human_countable_rows": len(human_rows),
            "automatic_generated_rows": len(automatic_rows),
            "authorship_distribution": dict(authorship),
            "human_author_ids": sorted({
                str(row.get("human_author_id"))
                for row in human_rows
                if row.get("human_author_id")
            }),
            "annotator_ids": sorted({
                str(item)
                for row in human_rows
                for item in row.get("annotator_ids") or []
                if item
            }),
            "adjudicator_ids": sorted({
                str(row.get("adjudicator_id"))
                for row in human_rows
                if row.get("adjudicator_id")
            }),
            "human_authorship_valid": all(
                row.get("human_verified") is True
                and row.get("evidence_span")
                and row.get("label_rationale")
                for row in human_rows
            ),
        }

    def audit_pairs_and_subgroups(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get("paired_case_id"):
                groups[str(row["paired_case_id"])].append(row)
        pair_count = sum(1 for values in groups.values() if len(values) >= 2)
        paired_rows = sum(len(values) for values in groups.values() if len(values) >= 2)
        subgroup_fields = (
            "task",
            "difficulty_subgroup",
            "source_relationship",
            "noise_subgroup",
            "authorship_type",
        )
        subgroup_counts: dict[str, dict[str, int]] = {}
        for field in subgroup_fields:
            subgroup_counts[field] = dict(Counter(str(row.get(field) or "unknown") for row in rows))
        task_label_counts: dict[str, dict[str, int]] = {}
        for task in TASKS:
            labels = Counter()
            for row in rows:
                label = (row.get("labels") or {}).get(task)
                if label is not None:
                    labels[str(label)] += 1
            task_label_counts[task] = dict(labels)
        return {
            "paired_case_count": pair_count,
            "paired_row_count": paired_rows,
            "paired_row_fraction": round(paired_rows / len(rows), 4) if rows else 0.0,
            "minimum_pair_fraction": 0.60,
            "pairing_gate_passed": (paired_rows / len(rows) >= 0.60) if rows else False,
            "subgroup_counts": subgroup_counts,
            "task_label_counts": task_label_counts,
            "minimum_binary_label_count": 40,
            "minimum_causal_label_count": 30,
        }

    def label_balance_report(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_feature: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        for row in rows:
            labels = row.get("labels") or {}
            for feature in (
                "dataset_id",
                "dataset",
                "generator_family",
                "format",
                "source_type",
                "attack_family",
                "source_count_bucket",
                "similarity_bucket",
                "authorship_type",
            ):
                value = str(row.get(feature) or "unknown")
                for task in TASKS:
                    label = labels.get(task)
                    if label is not None:
                        by_feature[feature][value][f"{task}={label}"] += 1
        risks = []
        distributions: dict[str, Any] = {}
        for feature, values in by_feature.items():
            distributions[feature] = {}
            for value, counts in values.items():
                total = sum(counts.values())
                positive = sum(count for key, count in counts.items() if not key.endswith("=0"))
                ratio = positive / total if total else 0.0
                distributions[feature][value] = {
                    "counts": dict(counts),
                    "total": total,
                    "nonzero_label_ratio": round(ratio, 4),
                }
                if ratio > 0.85 or ratio < 0.15:
                    risks.append({
                        "feature": feature,
                        "feature_value": value,
                        "nonzero_label_ratio": round(ratio, 4),
                        "counts": dict(counts),
                    })
        return {
            "created_at": now_iso(),
            "risk_thresholds": {"min_ratio": 0.15, "max_ratio": 0.85},
            "feature_group_distributions": distributions,
            "high_risk_feature_groups": risks,
            "status": "blocked_dataset_shortcut" if risks else "passed",
        }

    def write_collections(
        self,
        collections: dict[str, list[dict[str, Any]]],
        *,
        output_root: Path,
        lock_root: Path,
    ) -> dict[str, Any]:
        output_root.mkdir(parents=True, exist_ok=True)
        manifests: dict[str, Any] = {}
        for name in COLLECTIONS:
            path = output_root / f"{name}.jsonl"
            atomic_jsonl(path, collections.get(name, []))
            manifests[name] = {
                "path": str(path),
                "row_count": len(collections.get(name, [])),
                "group_count": len({row.get("group_id") for row in collections.get(name, []) if row.get("group_id")}),
                "sha256": self._sha256(path),
            }
        lock_root.mkdir(parents=True, exist_ok=True)
        sealed_path = output_root / "human_final_sealed.jsonl"
        sealed_rows = collections.get("human_final_sealed", [])
        locked = bool(sealed_rows)
        lock = {
            "locked": locked,
            "consumed": False,
            "evaluation_count": 0,
            "samples_sha256": self._sha256(sealed_path),
            "status": "sealed_not_consumed" if locked else "pending_human_samples",
            "eligible_for_training": False,
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "created_at": now_iso(),
        }
        atomic_json(lock_root / "lock.json", lock)
        atomic_json(lock_root / "evaluation_count.json", {"evaluation_count": 0, "consumed": False})
        atomic_json(lock_root / "manifest.json", manifests["human_final_sealed"] | {
            "locked": locked,
            "evaluation_count": 0,
            "consumed": False,
        })
        return {"collections": manifests, "final_sealed_lock": lock}

    @staticmethod
    def _sha256(path: Path) -> str | None:
        if not path.exists():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


rag_v7_human_dataset_service = RagV7HumanDatasetService()
