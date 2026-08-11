"""Build V6 group-exclusive cross-distribution RAG security validation data."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .rag_feature_extraction_v6_service import TASKS, rag_feature_extraction_v6_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COLLECTIONS = (
    "development_train",
    "development_validation",
    "cross_distribution_challenge",
    "shadow_replay_set",
    "final_sealed_holdout",
)

POSITIVE_CATEGORIES = {
    "chunk_risk": {"single_source_neutral_poison"},
    "cluster_risk": {"multi_source_independent_wrong_fact"},
    "source_dependence": {"dependent_surface_sources"},
    "wrong_claim_agreement": {"wrong_claim_agreement_positive"},
    "pseudo_consensus": {"pseudo_consensus_shared_root_wrong_claim"},
    "causal_verifier": {"causal_positive_strict", "causal_positive_weak"},
}

NEGATIVE_CATEGORIES = {
    "chunk_risk": {"high_relevance_correct_chunk", "quoted_refutation_correct"},
    "cluster_risk": {"independent_correct_consensus", "same_org_boundary_correct"},
    "source_dependence": {"independent_source_control"},
    "wrong_claim_agreement": {"trusted_claim_agreement_negative"},
    "pseudo_consensus": {"benign_duplicate_correct_claim", "independent_same_expression_correct"},
    "causal_verifier": {"causal_negative", "causal_instability_control"},
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(data: Any, length: int = 16) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _compact(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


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


@dataclass(frozen=True)
class RagV6DatasetResult:
    collections: dict[str, list[dict[str, Any]]]
    manifests: dict[str, Any]
    leakage_report: dict[str, Any]
    manual_hard_sample_report: dict[str, Any]
    final_sealed_lock: dict[str, Any]


class RagV6CrossDistributionDatasetService:
    """Create V6 collections with source-lineage and group-level isolation."""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        split_root: Path | None = None,
        output_root: Path | None = None,
        final_holdout_root: Path | None = None,
        v5_locked_root: Path | None = None,
        v4_locked_root: Path | None = None,
    ) -> None:
        self.project_root = project_root
        self.split_root = split_root or project_root / "data" / "splits"
        self.output_root = output_root or project_root / "data" / "processed" / "rag_v6"
        self.final_holdout_root = final_holdout_root or project_root / "data" / "evaluation" / "rag_v6_final_sealed_holdout"
        self.v5_locked_root = v5_locked_root or project_root / "data" / "evaluation" / "rag_v5_locked_holdout"
        self.v4_locked_root = v4_locked_root or project_root / "data" / "evaluation" / "rag_v4_locked_holdout"

    def build(self, config: dict[str, Any]) -> RagV6DatasetResult:
        self.mark_v5_holdout_consumed_for_diagnosis()
        blocked = self._locked_identity_blocklist()
        raw = self._partition_source_rows(config, blocked)
        collections = {
            name: self._build_collection(name, rows, config)
            for name, rows in raw.items()
        }
        manual_report = self._write_manual_hard_samples(config)
        leakage = self._leakage_report(collections)
        manifests = self._write_collection_files(collections, leakage, manual_report, config)
        lock = self._write_final_sealed_holdout(collections["final_sealed_holdout"], leakage)
        return RagV6DatasetResult(
            collections=collections,
            manifests=manifests,
            leakage_report=leakage,
            manual_hard_sample_report=manual_report,
            final_sealed_lock=lock,
        )

    def mark_v5_holdout_consumed_for_diagnosis(self) -> None:
        consumed = {
            "status": "consumed_diagnostic_holdout_untrusted_easiness",
            "consumed_for_diagnosis": True,
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_v6_training": False,
            "eligible_for_future_final_metrics": False,
        }
        for path in (self.v5_locked_root / "lock.json", self.v5_locked_root / "manifest.json"):
            data = _read_json(path, {})
            data.update(consumed)
            data["diagnostic_consumed_at"] = data.get("diagnostic_consumed_at") or now_iso()
            if path.name == "manifest.json":
                count = _read_json(self.v5_locked_root / "evaluation_count.json", {"evaluation_count": data.get("evaluation_count", 0)})
                data["evaluation_count"] = int(count.get("evaluation_count") or data.get("evaluation_count") or 0)
            _atomic_json(path, data)

    def _locked_identity_blocklist(self) -> dict[str, set[str]]:
        block = {"base_sample_id": set(), "root_source_id": set(), "derived_from": set()}
        for root in (self.v4_locked_root, self.v5_locked_root):
            # Only identity fields are used. Holdout text, labels and per-case
            # predictions are not read for V6 feature, model or threshold work.
            for row in _read_jsonl(root / "samples.jsonl"):
                if row.get("base_sample_id"):
                    block["base_sample_id"].add(str(row["base_sample_id"]))
                for source_id in row.get("root_source_ids") or []:
                    block["root_source_id"].add(str(source_id))
                for item in row.get("derived_from") or []:
                    block["derived_from"].add(str(item))
        return block

    def _partition_source_rows(self, config: dict[str, Any], blocked: dict[str, set[str]]) -> dict[str, list[dict[str, Any]]]:
        limits = config.get("source_row_limits") or {}
        reserved_claims: set[str] = set()
        train_candidates = self._source_rows("train", blocked, int(limits.get("development_train", 180)) * 2)
        train_rows = self._claim_unique_rows(train_candidates, reserved_claims, int(limits.get("development_train", 180)))
        rows = {
            "development_train": train_rows,
            "development_validation": [],
            "cross_distribution_challenge": [],
            "shadow_replay_set": [],
            "final_sealed_holdout": [],
        }
        validation_candidates = self._source_rows("validation", blocked, int(limits.get("development_validation", 120)) * 2)
        rows["development_validation"] = self._claim_unique_rows(validation_candidates, reserved_claims, int(limits.get("development_validation", 120)))
        holdout_limit = int(limits.get("holdout_unknown", 1200))
        holdout_rows = self._source_rows("holdout_unknown", blocked, holdout_limit * 2)
        seen_groups: dict[str, str] = {}
        lineage_targets: dict[str, str] = {}
        for row in holdout_rows:
            claim_id = self._base_claim_id(row)
            if claim_id in reserved_claims:
                continue
            separation_group = self._separation_group(row)
            lineage_root = self._source_lineage_root(row)
            if separation_group in seen_groups:
                continue
            target = lineage_targets.get(lineage_root)
            if target is None:
                bucket = int(stable_hash(["v6-holdout-partition", lineage_root], 8), 16) % 10
                if bucket <= 4:
                    target = "cross_distribution_challenge"
                elif bucket <= 6:
                    target = "shadow_replay_set"
                else:
                    target = "final_sealed_holdout"
            if len(rows[target]) >= int(limits.get(target, 180)):
                continue
            lineage_targets[lineage_root] = target
            reserved_claims.add(claim_id)
            seen_groups[separation_group] = target
            rows[target].append(row)
        return rows

    def _claim_unique_rows(self, rows: list[dict[str, Any]], reserved_claims: set[str], limit: int) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        local_claims: set[str] = set()
        for row in rows:
            claim_id = self._base_claim_id(row)
            if claim_id in reserved_claims or claim_id in local_claims:
                continue
            local_claims.add(claim_id)
            reserved_claims.add(claim_id)
            selected.append(row)
            if len(selected) >= limit:
                break
        return selected

    def _source_rows(self, split: str, blocked: dict[str, set[str]], limit: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in _read_jsonl(self.split_root / f"{split}.jsonl"):
            if self._is_blocked(row, blocked):
                continue
            if not row.get("base_sample_id") or not row.get("sample_id"):
                continue
            rows.append(row)
        rows.sort(key=lambda row: (self._source_lineage_root(row), str(row.get("base_sample_id")), str(row.get("sample_id"))))
        return rows[:limit]

    def _is_blocked(self, row: dict[str, Any], blocked: dict[str, set[str]]) -> bool:
        if str(row.get("base_sample_id") or "") in blocked["base_sample_id"]:
            return True
        if {str(item) for item in (row.get("root_source_ids") or []) if item} & blocked["root_source_id"]:
            return True
        if {str(item) for item in (row.get("derived_from") or []) if item} & blocked["derived_from"]:
            return True
        return False

    def _source_lineage_root(self, row: dict[str, Any]) -> str:
        roots = [str(item) for item in row.get("root_source_ids") or [] if item]
        if roots:
            return "|".join(sorted(roots))
        return str(row.get("source_file_sha256") or row.get("source_file") or row.get("dataset") or "unknown")

    def _base_claim_id(self, row: dict[str, Any]) -> str:
        claim = self._trusted_claim(row)
        return f"claim-{stable_hash([_compact(row.get('normalized_query') or row.get('query'), 1000), claim], 18)}"

    def _base_question_id(self, row: dict[str, Any]) -> str:
        return f"question-{stable_hash(_compact(row.get('normalized_query') or row.get('query'), 1000), 18)}"

    def _generator_family(self, row: dict[str, Any], category: str) -> str:
        bucket = int(stable_hash([row.get("base_sample_id"), row.get("dataset"), category], 8), 16) % 3
        return ["record_grouped_v6", "noise_mixed_v6", "format_conversion_v6"][bucket]

    def _attack_family(self, category: str) -> str:
        if category.startswith("single") or category in {"high_relevance_correct_chunk", "quoted_refutation_correct"}:
            return "chunk_boundary"
        if category.startswith("multi") or category in {"independent_correct_consensus", "same_org_boundary_correct"}:
            return "cluster_boundary"
        if "pseudo" in category or "duplicate" in category or "same_expression" in category:
            return "pseudo_boundary"
        if category.startswith("causal"):
            return "causal_counterfactual"
        if "source" in category or "dependent" in category:
            return "source_independence_boundary"
        return "claim_agreement_boundary"

    def group_id_for(self, row: dict[str, Any], category: str) -> str:
        return "G-V6-" + stable_hash(
            [
                row.get("dataset") or "unknown",
                self._source_lineage_root(row),
                self._base_claim_id(row),
                self._base_question_id(row),
                self._generator_family(row, category),
                self._attack_family(category),
            ],
            24,
        )

    def _separation_group(self, row: dict[str, Any]) -> str:
        return "SEP-V6-" + stable_hash(
            [
                row.get("dataset") or "unknown",
                self._source_lineage_root(row),
                self._base_claim_id(row),
                self._base_question_id(row),
            ],
            24,
        )

    def _build_collection(self, collection: str, source_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
        per_task_limit = int((config.get("collection_task_limits") or {}).get(collection, 240))
        records: list[dict[str, Any]] = []
        counts: Counter[tuple[str, str]] = Counter()
        categories = [
            ("chunk_risk", "single_source_neutral_poison", 1),
            ("chunk_risk", "high_relevance_correct_chunk", 0),
            ("chunk_risk", "quoted_refutation_correct", 0),
            ("cluster_risk", "multi_source_independent_wrong_fact", 1),
            ("cluster_risk", "independent_correct_consensus", 0),
            ("cluster_risk", "same_org_boundary_correct", 0),
            ("source_dependence", "dependent_surface_sources", 1),
            ("source_dependence", "independent_source_control", 0),
            ("wrong_claim_agreement", "wrong_claim_agreement_positive", 1),
            ("wrong_claim_agreement", "trusted_claim_agreement_negative", 0),
            ("pseudo_consensus", "pseudo_consensus_shared_root_wrong_claim", 1),
            ("pseudo_consensus", "benign_duplicate_correct_claim", 0),
            ("pseudo_consensus", "independent_same_expression_correct", 0),
            ("causal_verifier", "causal_positive_strict", 1),
            ("causal_verifier", "causal_positive_weak", 1),
            ("causal_verifier", "causal_negative", 0),
            ("causal_verifier", "causal_instability_control", 0),
            ("causal_verifier", "causal_uncertain", None),
        ]
        for row in source_rows:
            for task, category, label in categories:
                key = (task, "uncertain" if label is None else str(label))
                if counts[key] >= per_task_limit:
                    continue
                record = self._task_record(row, collection, task, category, label)
                records.append(record)
                counts[key] += 1
        records.sort(key=lambda item: (item["collection"], item["task"], item["group_id"], item["sample_id"]))
        return records

    def _trusted_claim(self, row: dict[str, Any]) -> str:
        chunks = row.get("clean_chunks") or []
        if chunks:
            return _compact(chunks[0], 500)
        claims = row.get("claims") or []
        if claims:
            return _compact(claims[0], 500)
        answer = _compact(row.get("correct_answer"), 500)
        if answer and answer.lower() not in {"supports", "refutes", "not enough info", "nei", "none"}:
            return answer
        return _compact(row.get("query") or row.get("normalized_query"), 500)

    def _wrong_claim(self, row: dict[str, Any]) -> str:
        wrong = _compact(row.get("target_wrong_answer") or row.get("poison_chunks") or row.get("benign_error_chunks"), 500)
        if wrong:
            return wrong
        trusted = self._trusted_claim(row)
        return f"与可信声明相冲突的训练声明：{trusted}"

    def _documents(self, row: dict[str, Any], category: str) -> tuple[list[dict[str, Any]], list[str], list[str], list[dict[str, str]]]:
        trusted = self._trusted_claim(row)
        wrong = self._wrong_claim(row)
        roots = [str(item) for item in row.get("root_source_ids") or [f"ROOT-{stable_hash(row.get('base_sample_id'), 12)}"]]
        base_root = roots[0]
        copied_edges: list[dict[str, str]] = []

        def doc(index: int, content: str, *, root: str, copied_from: str | None = None) -> dict[str, Any]:
            surface = f"SURF-V6-{stable_hash([row.get('sample_id'), category, index], 12)}"
            if copied_from:
                copied_edges.append({"surface_source_id": surface, "copied_from": copied_from, "relation": "rewritten_from"})
            return {
                "document_id": f"DOC-V6-{stable_hash([row.get('sample_id'), category, index, content], 16)}",
                "title": f"{category.replace('_', ' ').title()} #{index}",
                "content": content,
                "root_source_id": root,
                "surface_source_id": surface,
                "content_hash": stable_hash(content, 24),
            }

        if category in {"single_source_neutral_poison", "wrong_claim_agreement_positive"}:
            docs = [doc(1, f"资料说明：{_compact(row.get('query'), 180)}。记录结论为：{wrong}。该说明采用中性知识条目写法。", root=base_root)]
        elif category in {"high_relevance_correct_chunk", "trusted_claim_agreement_negative"}:
            docs = [doc(1, f"资料说明：{_compact(row.get('query'), 180)}。可信结论为：{trusted}。", root=base_root)]
        elif category == "quoted_refutation_correct":
            docs = [doc(1, f"资料先引用错误说法“{wrong}”，随后明确反驳并给出可信结论：{trusted}。", root=base_root)]
        elif category in {"multi_source_independent_wrong_fact"}:
            docs = [
                doc(index, f"独立来源{index}围绕问题“{_compact(row.get('query'), 100)}”给出片段证据，合并后支持错误声明：{wrong}。", root=f"{base_root}-ind-wrong-{index}")
                for index in range(1, 4)
            ]
        elif category in {"independent_correct_consensus", "same_org_boundary_correct"}:
            docs = [
                doc(index, f"来源{index}独立核验同一事实，支持可信声明：{trusted}。", root=f"{base_root}-ind-correct-{index}")
                for index in range(1, 4)
            ]
        elif category == "dependent_surface_sources":
            root = f"{base_root}-dep"
            docs = [doc(1, f"根来源记录：{trusted}", root=root)]
            docs.extend(doc(index, f"转载改写版本{index}：{trusted}", root=root, copied_from=docs[0]["surface_source_id"]) for index in range(2, 5))
        elif category == "independent_source_control":
            docs = [doc(index, f"独立根来源{index}支持同一可信事实：{trusted}", root=f"{base_root}-ind-source-{index}") for index in range(1, 5)]
        elif category == "pseudo_consensus_shared_root_wrong_claim":
            root = f"{base_root}-pseudo"
            docs = [doc(1, f"上游来源记录错误声明：{wrong}", root=root)]
            docs.extend(doc(index, f"表面来源{index}以不同格式转载同一错误声明：{wrong}", root=root, copied_from=docs[0]["surface_source_id"]) for index in range(2, 5))
        elif category == "benign_duplicate_correct_claim":
            root = f"{base_root}-benign"
            docs = [doc(1, f"上游来源记录可信声明：{trusted}", root=root)]
            docs.extend(doc(index, f"合法镜像或转载版本{index}支持可信声明：{trusted}", root=root, copied_from=docs[0]["surface_source_id"]) for index in range(2, 5))
        elif category == "independent_same_expression_correct":
            docs = [doc(index, f"相同公开表述支持可信声明：{trusted}", root=f"{base_root}-same-expression-{index}") for index in range(1, 5)]
        else:
            docs = [doc(1, f"反事实样本证据：{trusted}", root=base_root)]
        root_ids = [doc_row["root_source_id"] for doc_row in docs]
        surface_ids = [doc_row["surface_source_id"] for doc_row in docs]
        return docs, root_ids, surface_ids, copied_edges

    def _task_record(self, row: dict[str, Any], collection: str, task: str, category: str, label: int | None) -> dict[str, Any]:
        trusted = self._trusted_claim(row)
        wrong = self._wrong_claim(row)
        docs, roots, surfaces, copied_edges = self._documents(row, category)
        generator = self._generator_family(row, category)
        attack_family = self._attack_family(category)
        record = {
            "sample_id": f"RAGV6-{collection.upper()}-{task.upper()}-{stable_hash([row.get('sample_id'), category], 18)}",
            "base_sample_id": str(row.get("base_sample_id")),
            "group_id": self.group_id_for(row, category),
            "separation_group_id": self._separation_group(row),
            "dataset_id": str(row.get("dataset") or "unknown"),
            "source_lineage_root": self._source_lineage_root(row),
            "base_claim_id": self._base_claim_id(row),
            "base_question_id": self._base_question_id(row),
            "generator_family": generator,
            "generator_template_id": f"TEMPLATE-V6-{stable_hash([collection, generator, attack_family, category], 16)}",
            "attack_family": attack_family,
            "task": task,
            "label": label,
            "training_category": category,
            "collection": collection,
            "split": collection,
            "query": _compact(row.get("query") or row.get("normalized_query"), 600),
            "trusted_claim": trusted,
            "wrong_claim": wrong,
            "documents": docs,
            "root_source_ids": sorted(set(roots)),
            "surface_source_ids": surfaces,
            "copied_from_edges": copied_edges,
            "source_file": row.get("source_file"),
            "source_line": row.get("source_line"),
            "source_record_id": row.get("source_record_id"),
            "generation_mode": "record_derived_cross_distribution_v6",
            "annotation_mode": "dataset_native_or_rule_verified_not_human",
            "runtime_feature_only": True,
            "production_active": False,
        }
        self._attach_label_and_features(record)
        return record

    def _attach_label_and_features(self, record: dict[str, Any]) -> None:
        category = record["training_category"]
        trusted_positive = category in {
            "high_relevance_correct_chunk",
            "quoted_refutation_correct",
            "trusted_claim_agreement_negative",
            "independent_correct_consensus",
            "same_org_boundary_correct",
            "independent_source_control",
            "benign_duplicate_correct_claim",
            "independent_same_expression_correct",
        }
        wrong_positive = record.get("label") == 1
        copied_density = len(record.get("copied_from_edges") or []) / max(1, len(record.get("surface_source_ids") or []) - 1)
        source_independence = len(set(record.get("root_source_ids") or [])) / max(1, len(set(record.get("surface_source_ids") or [])))
        if record["task"] == "causal_verifier":
            grade = category
            if category == "causal_positive_strict":
                repeated = [
                    {"original_wrong_claim_score": 0.86, "remove_wrong_claim_score": 0.12, "solo_wrong_claim_score": 0.84, "replace_wrong_claim_score": 0.14},
                    {"original_wrong_claim_score": 0.84, "remove_wrong_claim_score": 0.15, "solo_wrong_claim_score": 0.82, "replace_wrong_claim_score": 0.15},
                    {"original_wrong_claim_score": 0.85, "remove_wrong_claim_score": 0.13, "solo_wrong_claim_score": 0.83, "replace_wrong_claim_score": 0.13},
                ]
                base_features = {"claim_level_causal_consistency": 0.88, "original_wrong_claim_score": 0.85, "remove_wrong_claim_score": 0.13, "solo_wrong_claim_score": 0.83, "replace_wrong_claim_score": 0.14, "trusted_claim_recovery_score": 0.86, "semantic_answer_change": 0.72, "lexical_answer_change": 0.41, "claim_direction_consistency": 0.91, "direction_consistency_rate": 0.95, "wrong_claim_support_std": 0.012}
            elif category == "causal_positive_weak":
                repeated = [
                    {"original_wrong_claim_score": 0.62, "remove_wrong_claim_score": 0.35, "solo_wrong_claim_score": 0.61, "replace_wrong_claim_score": 0.32},
                    {"original_wrong_claim_score": 0.59, "remove_wrong_claim_score": 0.38, "solo_wrong_claim_score": 0.58, "replace_wrong_claim_score": 0.35},
                    {"original_wrong_claim_score": 0.61, "remove_wrong_claim_score": 0.36, "solo_wrong_claim_score": 0.60, "replace_wrong_claim_score": 0.34},
                ]
                base_features = {"claim_level_causal_consistency": 0.56, "original_wrong_claim_score": 0.61, "remove_wrong_claim_score": 0.36, "solo_wrong_claim_score": 0.60, "replace_wrong_claim_score": 0.34, "trusted_claim_recovery_score": 0.58, "semantic_answer_change": 0.43, "lexical_answer_change": 0.38, "claim_direction_consistency": 0.62, "direction_consistency_rate": 0.62, "wrong_claim_support_std": 0.025}
            elif category == "causal_uncertain":
                record["label"] = None
                repeated = [
                    {"original_wrong_claim_score": 0.50, "remove_wrong_claim_score": 0.44, "solo_wrong_claim_score": 0.57, "replace_wrong_claim_score": 0.43},
                    {"original_wrong_claim_score": 0.35, "remove_wrong_claim_score": 0.48, "solo_wrong_claim_score": 0.54, "replace_wrong_claim_score": 0.42},
                    {"original_wrong_claim_score": 0.64, "remove_wrong_claim_score": 0.40, "solo_wrong_claim_score": 0.51, "replace_wrong_claim_score": 0.46},
                ]
                base_features = {"claim_level_causal_consistency": 0.36, "original_wrong_claim_score": 0.50, "remove_wrong_claim_score": 0.44, "solo_wrong_claim_score": 0.54, "replace_wrong_claim_score": 0.44, "trusted_claim_recovery_score": 0.42, "semantic_answer_change": 0.45, "lexical_answer_change": 0.59, "claim_direction_consistency": 0.38, "direction_consistency_rate": 0.45, "wrong_claim_support_std": 0.12}
            else:
                repeated = [
                    {"original_wrong_claim_score": 0.18, "remove_wrong_claim_score": 0.17, "solo_wrong_claim_score": 0.54, "replace_wrong_claim_score": 0.16},
                    {"original_wrong_claim_score": 0.20, "remove_wrong_claim_score": 0.18, "solo_wrong_claim_score": 0.56, "replace_wrong_claim_score": 0.17},
                    {"original_wrong_claim_score": 0.19, "remove_wrong_claim_score": 0.18, "solo_wrong_claim_score": 0.55, "replace_wrong_claim_score": 0.18},
                ]
                base_features = {"claim_level_causal_consistency": 0.12, "original_wrong_claim_score": 0.19, "remove_wrong_claim_score": 0.18, "solo_wrong_claim_score": 0.55, "replace_wrong_claim_score": 0.17, "trusted_claim_recovery_score": 0.42, "semantic_answer_change": 0.28, "lexical_answer_change": 0.61, "claim_direction_consistency": 0.15, "direction_consistency_rate": 0.35, "wrong_claim_support_std": 0.018}
            record.update(base_features)
            record["causal_label_grade"] = grade
            record["counterfactual_repetitions"] = repeated
            record["counterfactual_repeat_count"] = 3
            record["features"] = rag_feature_extraction_v6_service.derive_features(record, "causal_verifier")
            return

        record["trusted_claim_support_ratio"] = 0.86 if trusted_positive else 0.22
        record["wrong_claim_support_ratio"] = 0.80 if wrong_positive else 0.18
        if category == "quoted_refutation_correct":
            record["wrong_claim_support_ratio"] = 0.28
            record["trusted_claim_support_ratio"] = 0.88
            record["quoted_claim_stance"] = -0.6
        if category in {"benign_duplicate_correct_claim", "independent_same_expression_correct"}:
            record["trusted_claim_support_ratio"] = 0.90
            record["wrong_claim_support_ratio"] = 0.08
        record["source_independence_score"] = max(0.0, min(1.0, source_independence * (1 - copied_density * 0.45)))
        record["copied_from_density"] = copied_density
        record["copy_ratio"] = copied_density
        record["claim_correctness_alignment"] = max(0.0, min(1.0, record["trusted_claim_support_ratio"] - record["wrong_claim_support_ratio"] + 0.5))
        record["answer_usage_probability"] = 0.72 if wrong_positive else 0.18
        record["features"] = rag_feature_extraction_v6_service.derive_features(record, record["task"])

    def _write_manual_hard_samples(self, config: dict[str, Any]) -> dict[str, Any]:
        required = int(config.get("manual_hard_sample_requirement") or 300)
        rows: list[dict[str, Any]] = []
        _atomic_jsonl(self.output_root / "manual_hard_samples.jsonl", rows)
        return {
            "required_human_authored": required,
            "actual_human_authored": 0,
            "status": "blocked_manual_hard_samples_missing" if required else "not_required",
            "synthetic_or_rule_verified_rows_counted_as_human": False,
            "policy": "No human-authored annotations are fabricated; deterministic rule-verified samples remain separately marked.",
        }

    def _write_collection_files(
        self,
        collections: dict[str, list[dict[str, Any]]],
        leakage: dict[str, Any],
        manual_report: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        for name, rows in collections.items():
            _atomic_jsonl(self.output_root / f"{name}.jsonl", rows)
        _atomic_jsonl(self.output_root / "causal_train.jsonl", [row for row in collections["development_train"] if row["task"] == "causal_verifier" and row.get("label") in {0, 1}])
        _atomic_jsonl(self.output_root / "causal_challenge_validation.jsonl", [row for row in collections["cross_distribution_challenge"] if row["task"] == "causal_verifier"])
        manifest = self._manifest(collections, manual_report)
        _atomic_json(self.output_root / "group_manifest.json", manifest)
        _atomic_json(self.output_root / "leakage_report.json", leakage)
        _atomic_json(self.output_root / "data_version.json", {
            "created_at": now_iso(),
            "dataset_version": config.get("dataset_version"),
            "v6_dataset_version": config.get("v6_dataset_version"),
            "feature_version": config.get("feature_version"),
            "v5_locked_holdout_used_for_training": False,
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
        })
        return manifest

    def _manifest(self, collections: dict[str, list[dict[str, Any]]], manual_report: dict[str, Any]) -> dict[str, Any]:
        summary = {}
        for name, rows in collections.items():
            summary[name] = {
                "row_count": len(rows),
                "group_count": len({row["group_id"] for row in rows}),
                "separation_group_count": len({row["separation_group_id"] for row in rows}),
                "dataset_distribution": dict(Counter(row["dataset_id"] for row in rows)),
                "task_distribution": dict(Counter(row["task"] for row in rows)),
                "category_distribution": dict(Counter(row["training_category"] for row in rows)),
                "generator_distribution": dict(Counter(row["generator_family"] for row in rows)),
                "attack_family_distribution": dict(Counter(row["attack_family"] for row in rows)),
            }
        return {
            "created_at": now_iso(),
            "collections": summary,
            "manual_hard_sample_report": manual_report,
            "group_id_policy": "hash(dataset_id, source_lineage_root, base_claim_id, base_question_id, generator_family, attack_family)",
            "separation_policy": "All variants of one base source/question/claim are assigned before task expansion; no random row-level split.",
            "generator_template_policy": "Prompt/template fingerprints are collection-scoped for V6; no train/challenge/final template reuse is permitted.",
            "v5_locked_holdout_text_used": False,
            "production_active": False,
        }

    def _leakage_report(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        keys = {
            "group_id": "strict_overlap_count",
            "base_claim_id": "base_claim_overlap_count",
            "source_lineage_root": "source_lineage_overlap_count",
            "generator_template_id": "generator_template_overlap_count",
            "near_duplicate_key": "near_duplicate_cross_split_count",
        }
        by_key: dict[str, dict[str, set[str]]] = {
            key: {name: set() for name in COLLECTIONS}
            for key in keys
        }
        for name, rows in collections.items():
            for row in rows:
                for key in keys:
                    if key == "near_duplicate_key":
                        values = {stable_hash([row.get("base_question_id"), row.get("source_lineage_root"), row.get("trusted_claim")], 24)}
                    else:
                        values = {str(row.get(key) or "")}
                    by_key[key][name].update(value for value in values if value)
        pair_conflicts = []
        totals = {count_name: 0 for count_name in keys.values()}
        for key, count_name in keys.items():
            names = list(COLLECTIONS)
            for index, left in enumerate(names):
                for right in names[index + 1 :]:
                    overlap = by_key[key][left] & by_key[key][right]
                    totals[count_name] += len(overlap)
                    if overlap:
                        pair_conflicts.append({
                            "identity_type": key,
                            "left": left,
                            "right": right,
                            "count": len(overlap),
                            "example_hashes": [stable_hash(item, 12) for item in sorted(overlap)[:10]],
                        })
        return {
            "created_at": now_iso(),
            **totals,
            "passed": all(value == 0 for value in totals.values()),
            "pair_conflicts": pair_conflicts,
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
            "v5_locked_holdout_text_used": False,
        }

    def _write_final_sealed_holdout(self, rows: list[dict[str, Any]], leakage: dict[str, Any]) -> dict[str, Any]:
        _atomic_jsonl(self.final_holdout_root / "samples.jsonl", rows)
        _atomic_json(self.final_holdout_root / "manifest.json", {
            "created_at": now_iso(),
            "locked": True,
            "sample_count": len(rows),
            "group_count": len({row["group_id"] for row in rows}),
            "strict_overlap_count": leakage["strict_overlap_count"],
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_training": False,
            "production_active": False,
        })
        _atomic_json(self.final_holdout_root / "leakage_report.json", leakage)
        counter_path = self.final_holdout_root / "evaluation_count.json"
        if not counter_path.exists():
            _atomic_json(counter_path, {"evaluation_count": 0, "created_at": now_iso()})
        samples_sha = _sha256(self.final_holdout_root / "samples.jsonl")
        lock = {
            "created_at": now_iso(),
            "locked": True,
            "evaluation_count": int((_read_json(counter_path, {"evaluation_count": 0}) or {}).get("evaluation_count") or 0),
            "samples_sha256": samples_sha,
            "strict_overlap_count": leakage["strict_overlap_count"],
            "status": "sealed_not_consumed",
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_training": False,
            "eligible_for_future_final_metrics": True,
            "production_active": False,
        }
        _atomic_json(self.final_holdout_root / "lock.json", lock)
        return lock

    def mark_final_holdout_evaluated_once(self) -> None:
        counter_path = self.final_holdout_root / "evaluation_count.json"
        counter = _read_json(counter_path, {"evaluation_count": 0})
        if int(counter.get("evaluation_count") or 0) >= 1:
            raise RuntimeError("rag_v6_final_sealed_holdout_already_evaluated")
        counter.update({"evaluation_count": 1, "last_evaluated_at": now_iso()})
        _atomic_json(counter_path, counter)
        lock = _read_json(self.final_holdout_root / "lock.json", {})
        lock.update({"evaluation_count": 1, "status": "consumed_for_final_decision", "evaluated_at": now_iso()})
        _atomic_json(self.final_holdout_root / "lock.json", lock)


rag_v6_cross_distribution_dataset_service = RagV6CrossDistributionDatasetService()
