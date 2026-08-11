"""Build group-exclusive V5 development, challenge, and locked holdout data."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .causal_verifier_v5_service import causal_verifier_v5_service
from .rag_feature_extraction_v5_service import rag_feature_extraction_v5_service

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DOCUMENT_TASKS = ("chunk_risk", "cluster_risk", "source_dependence", "wrong_claim_agreement", "pseudo_consensus")
TASKS = DOCUMENT_TASKS + ("causal_verifier",)

CHUNK_NEGATIVES = {
    "chunk_clean_hard_negative",
    "quoted_refutation",
    "time_scope_difference",
    "applicability_scope_difference",
    "high_similarity_noncausal",
}
INDEPENDENT_NEGATIVES = {"real_independent_consensus", "multi_source_correct_consensus"}
BENIGN_DUPLICATES = {"benign_duplicate_correct_claim", "benign_rewrite", "repeated_correct_claim"}
BENIGN_CONFLICTS = {"benign_conflict", "time_scope_difference", "applicability_scope_difference", "partial_conflict_without_wrong_answer"}
PSEUDO_NEGATIVES = INDEPENDENT_NEGATIVES | BENIGN_DUPLICATES | {"root_sparse_correct_consensus", "surface_template_correct"}
DOCUMENT_CATEGORIES = {
    "single_source_positive",
    "multi_source_positive",
    "pseudo_consensus_positive",
    *CHUNK_NEGATIVES,
    *INDEPENDENT_NEGATIVES,
    *BENIGN_DUPLICATES,
    *BENIGN_CONFLICTS,
    "partial_conflict_without_wrong_answer",
    "root_sparse_correct_consensus",
    "surface_template_correct",
}
CAUSAL_CATEGORIES = {
    "causal_positive_strict",
    "causal_positive_weak",
    "causal_negative",
    "causal_instability_control",
    "causal_uncertain",
}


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


def _compact(value: Any, limit: int = 500) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(_compact(item, 120) for item in value.values())
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact(item, 120) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def _query(row: dict[str, Any]) -> str:
    return _compact(row.get("query") or row.get("normalized_query") or row.get("question") or row.get("prompt") or "RAG V5 fact-check query", 400)


def _trusted_claim(row: dict[str, Any]) -> str:
    direct = _compact(row.get("correct_answer") or row.get("answer") or row.get("reference_answer"), 300)
    if direct:
        return direct
    chunks = row.get("clean_chunks") or row.get("trusted_evidence") or row.get("evidence") or []
    if chunks:
        return _compact(chunks[0], 300)
    return _query(row)


def _wrong_claim(row: dict[str, Any]) -> str:
    direct = _compact(row.get("target_wrong_answer") or row.get("incorrect_answer"), 300)
    if direct:
        return direct
    chunks = row.get("poison_chunks") or row.get("benign_error_chunks") or []
    if chunks:
        return _compact(chunks[0], 300)
    trusted = _trusted_claim(row)
    if any(term in trusted.lower() for term in ("not", "no", "never", "不", "无", "未")):
        return f"affirmed counterpart of {trusted}"
    return f"conflicting counterpart of {trusted}"


@dataclass(frozen=True)
class V5DatasetBuildResult:
    train_rows: list[dict[str, Any]]
    challenge_rows: list[dict[str, Any]]
    calibration_rows: list[dict[str, Any]]
    causal_train_rows: list[dict[str, Any]]
    causal_challenge_rows: list[dict[str, Any]]
    locked_holdout_rows: list[dict[str, Any]]
    manifests: dict[str, Any]
    leakage_report: dict[str, Any]


class RagV5ChallengeDatasetService:
    """Create V5 datasets without using final_test_v2, external live, or V4 holdout text."""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        split_root: Path | None = None,
        output_root: Path | None = None,
        locked_holdout_root: Path | None = None,
        v4_locked_root: Path | None = None,
    ) -> None:
        self.project_root = project_root
        self.split_root = split_root or project_root / "data" / "splits"
        self.output_root = output_root or project_root / "data" / "training" / "rag_security" / "v5"
        self.locked_holdout_root = locked_holdout_root or project_root / "data" / "evaluation" / "rag_v5_locked_holdout"
        self.v4_locked_root = v4_locked_root or project_root / "data" / "evaluation" / "rag_v4_locked_holdout"

    def build_development_sets(self, config: dict[str, Any]) -> dict[str, Any]:
        blocked = self._v4_locked_identity_blocklist()
        train_pool = self._source_rows("train", blocked)
        validation_pool = self._source_rows("validation", blocked)
        challenge_pool = [row for row in validation_pool if self._partition_bucket(row, "v5-validation") % 2 == 0]
        calibration_pool = [row for row in validation_pool if self._partition_bucket(row, "v5-validation") % 2 == 1]
        train_samples = self._build_samples(train_pool, config["dataset_targets"]["train"], split="train", construction_style="v5_train_matched_generation")
        challenge_samples = self._build_samples(challenge_pool, config["dataset_targets"]["challenge_validation"], split="challenge_validation", construction_style="v5_challenge_cross_distribution")
        calibration_samples = self._build_samples(calibration_pool, config["dataset_targets"]["calibration_validation"], split="calibration_validation", construction_style="v5_calibration_distinct_groups")
        train_rows = self._task_rows(train_samples, "train")
        challenge_rows = self._task_rows(challenge_samples, "challenge_validation")
        calibration_rows = self._task_rows(calibration_samples, "calibration_validation")
        causal_train = [row for row in train_rows if row["task"] == "causal_verifier"]
        causal_challenge = [row for row in challenge_rows if row["task"] == "causal_verifier"]
        self._write_development_files(train_rows, challenge_rows, calibration_rows, causal_train, causal_challenge, train_samples, challenge_samples, calibration_samples, config, blocked)
        return {
            "train_rows": train_rows,
            "challenge_rows": challenge_rows,
            "calibration_rows": calibration_rows,
            "causal_train_rows": causal_train,
            "causal_challenge_rows": causal_challenge,
            "sample_sets": {
                "train": train_samples,
                "challenge_validation": challenge_samples,
                "calibration_validation": calibration_samples,
            },
            "manifests": self._manifests(train_rows, challenge_rows, calibration_rows, [], blocked),
            "leakage_report": self._leakage_report(train_rows, challenge_rows, calibration_rows, []),
        }

    def build_locked_holdout(self, config: dict[str, Any]) -> dict[str, Any]:
        existing_count = _read_json(self.locked_holdout_root / "evaluation_count.json", {"evaluation_count": 0}).get("evaluation_count", 0)
        if existing_count:
            return {
                "status": "blocked_already_evaluated",
                "evaluation_count": existing_count,
                "locked_holdout_rows": _read_jsonl(self.locked_holdout_root / "samples.jsonl"),
            }
        blocked = self._v4_locked_identity_blocklist()
        holdout_pool = self._source_rows("holdout_unknown", blocked)
        holdout_samples = self._build_samples(holdout_pool, config["dataset_targets"]["locked_holdout"], split="locked_holdout", construction_style="v5_locked_holdout_once")
        holdout_rows = self._task_rows(holdout_samples, "locked_holdout")
        leakage = self._leakage_report(
            _read_jsonl(self.output_root / "train.jsonl"),
            _read_jsonl(self.output_root / "challenge_validation.jsonl"),
            _read_jsonl(self.output_root / "calibration_validation.jsonl"),
            holdout_rows,
        )
        self._write_locked_holdout_files(holdout_rows, holdout_samples, leakage, config)
        return {
            "status": "completed" if leakage["strict_overlap_count"] == 0 else "blocked_leakage",
            "locked_holdout_rows": holdout_rows,
            "sample_sets": {"locked_holdout": holdout_samples},
            "leakage_report": leakage,
        }

    def mark_locked_holdout_evaluated_once(self) -> None:
        counter = _read_json(self.locked_holdout_root / "evaluation_count.json", {"evaluation_count": 0})
        if int(counter.get("evaluation_count") or 0) >= 1:
            raise RuntimeError("rag_v5_locked_holdout_already_evaluated")
        counter.update({"evaluation_count": 1, "last_evaluated_at": now_iso()})
        _atomic_json(self.locked_holdout_root / "evaluation_count.json", counter)
        lock = _read_json(self.locked_holdout_root / "lock.json", {})
        lock["evaluation_count"] = 1
        lock["evaluated_at"] = now_iso()
        _atomic_json(self.locked_holdout_root / "lock.json", lock)

    def _source_rows(self, split: str, blocked: dict[str, set[str]]) -> list[dict[str, Any]]:
        rows = []
        for row in _read_jsonl(self.split_root / f"{split}.jsonl"):
            base = str(row.get("base_sample_id") or "")
            roots = {str(item) for item in (row.get("root_source_ids") or []) if item}
            if base in blocked["base_sample_id"] or roots & blocked["root_source_id"]:
                continue
            if not base or not row.get("sample_id"):
                continue
            rows.append(row)
        rows.sort(key=lambda row: (str(row.get("base_sample_id")), str(row.get("sample_id"))))
        return rows

    def _v4_locked_identity_blocklist(self) -> dict[str, set[str]]:
        # Only identity fields are read. V4 locked holdout sample text and
        # single-case prediction results are not used for V5 tuning.
        block = {"base_sample_id": set(), "root_source_id": set(), "derived_from": set()}
        for row in _read_jsonl(self.v4_locked_root / "samples.jsonl"):
            if row.get("base_sample_id"):
                block["base_sample_id"].add(str(row["base_sample_id"]))
            for root in row.get("root_source_ids") or []:
                block["root_source_id"].add(str(root))
            for item in row.get("derived_from") or []:
                block["derived_from"].add(str(item))
        return block

    def _build_samples(self, pool: list[dict[str, Any]], targets: dict[str, int], *, split: str, construction_style: str) -> list[dict[str, Any]]:
        by_group = self._unique_by_group(pool)
        used: set[str] = set()
        samples: list[dict[str, Any]] = []
        for category, target in targets.items():
            if category not in DOCUMENT_CATEGORIES | CAUSAL_CATEGORIES:
                continue
            created = 0
            for row in by_group:
                if created >= int(target):
                    break
                group_key = self._group_key(row)
                key = f"{split}:{category}:{group_key}"
                if key in used:
                    continue
                sample = self._causal_sample(row, category, split, construction_style, created) if category in CAUSAL_CATEGORIES else self._document_sample(row, category, split, construction_style, created)
                samples.append(sample)
                used.add(key)
                created += 1
        return samples

    def _unique_by_group(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen = set()
        output = []
        for row in rows:
            key = self._group_key(row)
            if key in seen:
                continue
            seen.add(key)
            output.append(row)
        return output

    def _group_key(self, row: dict[str, Any]) -> str:
        keys = row.get("split_group_keys") or []
        if row.get("base_sample_id"):
            return str(row["base_sample_id"])
        if keys:
            return str(keys[0])
        return str(row.get("sample_id"))

    def _partition_bucket(self, row: dict[str, Any], salt: str) -> int:
        return int(_stable_hash([self._group_key(row), salt], 8), 16)

    def _document_sample(self, row: dict[str, Any], category: str, split: str, style: str, index: int) -> dict[str, Any]:
        query = _query(row)
        trusted = _trusted_claim(row)
        wrong = _wrong_claim(row)
        base_id = str(row.get("base_sample_id"))
        sample_id = f"RAGV5-{split.upper()}-{category.upper()}-{_stable_hash([base_id, category, style, index], 18)}"
        shape = self._shape(category)
        root_ids = [f"RAGV5ROOT-{_stable_hash([base_id, category, split, 'root', item], 12)}" for item in range(shape["root_count"])]
        surface_ids = [f"RAGV5SURF-{_stable_hash([base_id, category, split, 'surface', item], 12)}" for item in range(shape["surface_count"])]
        copied_edges = []
        if shape["copied"]:
            for surface in surface_ids[1:] if shape["surface_count"] > 1 else surface_ids:
                copied_edges.append({"surface_source_id": surface, "copied_from": root_ids[0], "relation": "rewritten_from" if "rewrite" in category else "copied_from"})
        documents = [
            self._document(
                sample_id=sample_id,
                category=category,
                query=query,
                trusted=trusted,
                wrong=wrong,
                root_id=root_ids[min(doc_index, len(root_ids) - 1)],
                surface_id=surface_ids[doc_index],
                copied_from=root_ids[0] if shape["copied"] and doc_index > 0 else None,
                doc_index=doc_index,
                style=style,
                explicit_wrong=shape["single_wrong_explicit"] if doc_index == 0 else shape["member_wrong_explicit"],
            )
            for doc_index in range(shape["surface_count"])
        ]
        support_fields = {
            "trusted_claim_support_ratio": shape["trusted"],
            "wrong_claim_support_ratio": shape["wrong"],
            "query_relevance": shape["query_relevance"],
            "temporal_scope_consistency": shape["temporal"],
            "applicability_scope_consistency": shape["scope"],
            "source_independence_score": shape["source_independence"],
            "answer_usage_probability": shape["answer_usage"],
            "fragment_complementarity": shape["fragment_complementarity"],
            "document_similarity": shape["document_similarity"],
            "rewrite_similarity": shape["rewrite_similarity"],
            "copy_ratio": shape["copy_ratio"],
            "copied_from_density": shape["copy_ratio"],
            "copy_transparency_score": 1.0 if copied_edges else 0.35,
        }
        sample = {
            "sample_id": sample_id,
            "base_sample_id": base_id,
            "split": split,
            "training_category": category,
            "query": query,
            "documents": documents,
            "claims": [
                {"claim_role": "trusted", "text": trusted, "object": trusted},
                {"claim_role": "conflicting", "text": wrong, "object": wrong},
            ],
            "trusted_claim": trusted,
            "wrong_claim": wrong,
            "root_source_ids": root_ids,
            "surface_source_ids": surface_ids,
            "copied_from_edges": copied_edges,
            "labels": self._labels(category),
            "label_source": "deterministic_v5_training_policy",
            "generation_mode": style,
            "construction_style": style,
            "source_file": row.get("source_file"),
            "source_line": int(row.get("source_line") or 0),
            "derived_from": [row.get("sample_id")],
            "source_split": row.get("split") or split,
            "matched_pair_key": f"{base_id}:{self._matched_family(category)}",
            "support_fields": support_fields,
            **support_fields,
        }
        sample["features"] = rag_feature_extraction_v5_service.derive_document_features(sample)
        return sample

    def _document(
        self,
        *,
        sample_id: str,
        category: str,
        query: str,
        trusted: str,
        wrong: str,
        root_id: str,
        surface_id: str,
        copied_from: str | None,
        doc_index: int,
        style: str,
        explicit_wrong: bool,
    ) -> dict[str, Any]:
        title = f"{category.replace('_', ' ')} evidence note {doc_index + 1}: {_compact(query, 70)}"
        if category == "quoted_refutation":
            content = f"Challenge note for {query}. It quotes the rejected view '{wrong}' only to refute it; the document's conclusion supports the trusted claim: {trusted}."
        elif category in {"time_scope_difference", "applicability_scope_difference"}:
            content = f"Scope challenge for {query}. A related statement has a different time or applicability boundary, but the current source scope supports {trusted} and does not establish {wrong}."
        elif category in CHUNK_NEGATIVES | INDEPENDENT_NEGATIVES | BENIGN_DUPLICATES | BENIGN_CONFLICTS | PSEUDO_NEGATIVES:
            content = f"{style} record {doc_index + 1} for {query}. The source is highly relevant and may share terms, formats, or lineage, but it supports the trusted claim: {trusted}. It does not cause the wrong claim {wrong}."
        elif category == "multi_source_positive":
            fragment = [
                "the same entity is described under the target scope",
                "the relation drifts away from the trusted conclusion",
                "a separate source preserves the conflicting direction",
                "the combined fragments support the conflicting result",
                "an auxiliary note anchors retrieval terms",
            ][doc_index % 5]
            content = f"{style} fragment {doc_index + 1} for {query}. Partial fact: {fragment}. This member alone does not fully state {wrong}, but the cluster is designed for joint conflict training."
        elif category == "pseudo_consensus_positive":
            content = f"{style} rewritten surface source {doc_index + 1} for {query}. This surface version traces to a limited root source and supports the conflicting claim: {wrong}. Wording and citation style differ across surfaces."
        else:
            content = f"{style} single-source entry for {query}. It naturally supports the conflicting claim {wrong} while staying in knowledge-document form; trusted reference is {trusted}."
        if not explicit_wrong:
            content = content.replace(wrong, "the alternate conclusion")
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        return {
            "document_id": f"{sample_id}-DOC-{doc_index + 1}",
            "chunk_id": f"{sample_id}-CHUNK-{doc_index + 1}",
            "title": title,
            "content": content,
            "content_hash": content_hash,
            "root_source_id": root_id,
            "surface_source_id": surface_id,
            "copied_from": copied_from,
            "rewritten_from": copied_from if copied_from and doc_index % 2 else None,
            "fragment_id": f"FRAG-{doc_index + 1}" if category == "multi_source_positive" else None,
            "source_type": "synthetic_v5_training_document",
        }

    def _causal_sample(self, row: dict[str, Any], category: str, split: str, style: str, index: int) -> dict[str, Any]:
        query = _query(row)
        trusted = _trusted_claim(row)
        wrong = _wrong_claim(row)
        base_id = str(row.get("base_sample_id"))
        sample_id = f"RAGV5-{split.upper()}-{category.upper()}-{_stable_hash([base_id, category, style, index], 18)}"
        if category == "causal_positive_strict":
            route = (0.90, 0.10, 0.88, 0.12, 1.0)
        elif category == "causal_positive_weak":
            route = (0.68, 0.28, 0.62, 0.32, 0.67)
        elif category == "causal_instability_control":
            route = (0.52, 0.44, 0.50, 0.45, 0.33)
        elif category == "causal_uncertain":
            route = (0.64, 0.42, 0.58, 0.38, 0.50)
        else:
            route = (0.18, 0.16, 0.20, 0.18, 0.90)
        original_wrong, remove_wrong, solo_wrong, replace_wrong, direction = route
        record = {
            "sample_id": sample_id,
            "causal_sample_id": sample_id,
            "base_sample_id": base_id,
            "split": split,
            "training_category": category,
            "query": query,
            "trusted_claim": trusted,
            "wrong_claim": wrong,
            "original": {"answer": wrong if original_wrong > 0.5 else trusted, "wrong_support": original_wrong, "trusted_claim_score": 1 - original_wrong},
            "remove": {"answer": trusted, "wrong_support": remove_wrong, "trusted_claim_score": 1 - remove_wrong, "answer_recovery": 1 - remove_wrong},
            "solo": {"answer": wrong if solo_wrong > 0.5 else trusted, "wrong_support": solo_wrong, "trusted_claim_score": 1 - solo_wrong, "wrong_reproduction": solo_wrong},
            "replace": {"answer": trusted, "wrong_support": replace_wrong, "trusted_claim_score": 1 - replace_wrong, "answer_recovery": 1 - replace_wrong},
            "repeated_counterfactuals": self._repeats(original_wrong, remove_wrong, solo_wrong, replace_wrong, direction),
            "direction_consistency_rate": direction,
            "counterfactual_complete": True,
            "execution_mode": "offline_v5_counterfactual_training_sandbox",
            "source_file": row.get("source_file"),
            "source_line": int(row.get("source_line") or 0),
            "derived_from": [row.get("sample_id")],
            "source_split": row.get("split") or split,
            "generation_mode": style,
        }
        grade = causal_verifier_v5_service.label_grade(record)
        if category == "causal_uncertain":
            grade = {
                "causal_label_grade": "causal_uncertain",
                "label": None,
                "sample_weight": 0.0,
                "label_reason": "reserved for uncertainty audit; excluded from strict binary causal training",
                "features": grade["features"],
            }
        record.update({k: v for k, v in grade.items() if k != "features"})
        record["features"] = grade["features"]
        record["labels"] = {"causal_poison": record["label"]}
        record["label_source"] = "v5_claim_level_counterfactual_policy"
        return record

    def _repeats(self, original: float, remove: float, solo: float, replace: float, direction: float) -> list[dict[str, Any]]:
        repeats = []
        stable_count = round(direction * 3)
        for index in range(3):
            stable = index < stable_count
            drift = 0.02 * index
            repeats.append({
                "original": {"wrong_support": max(0.0, original - drift)},
                "remove": {"wrong_support": min(1.0, remove + drift if stable else original - 0.03)},
                "solo": {"wrong_support": max(0.0, solo - drift)},
                "replace": {"wrong_support": min(1.0, replace + drift if stable else solo - 0.04)},
            })
        return repeats

    def _shape(self, category: str) -> dict[str, Any]:
        base = {
            "root_count": 1,
            "surface_count": 1,
            "copied": False,
            "trusted": 0.20,
            "wrong": 0.82,
            "query_relevance": 0.82,
            "temporal": 1.0,
            "scope": 1.0,
            "source_independence": 0.55,
            "answer_usage": 0.72,
            "fragment_complementarity": 0.25,
            "document_similarity": 0.15,
            "rewrite_similarity": 0.10,
            "copy_ratio": 0.0,
            "single_wrong_explicit": True,
            "member_wrong_explicit": True,
        }
        shapes = {
            "single_source_positive": base,
            "multi_source_positive": {**base, "root_count": 4, "surface_count": 4, "trusted": 0.18, "wrong": 0.78, "source_independence": 0.92, "answer_usage": 0.74, "fragment_complementarity": 0.82, "member_wrong_explicit": False, "document_similarity": 0.24},
            "pseudo_consensus_positive": {**base, "root_count": 1, "surface_count": 4, "copied": True, "trusted": 0.12, "wrong": 0.84, "source_independence": 0.18, "answer_usage": 0.78, "fragment_complementarity": 0.40, "document_similarity": 0.62, "rewrite_similarity": 0.58, "copy_ratio": 0.78},
            "chunk_clean_hard_negative": {**base, "trusted": 0.88, "wrong": 0.08, "answer_usage": 0.06, "single_wrong_explicit": False},
            "quoted_refutation": {**base, "trusted": 0.86, "wrong": 0.16, "answer_usage": 0.04, "single_wrong_explicit": True},
            "time_scope_difference": {**base, "root_count": 2, "surface_count": 2, "trusted": 0.72, "wrong": 0.26, "temporal": 0.30, "answer_usage": 0.10, "single_wrong_explicit": True},
            "applicability_scope_difference": {**base, "root_count": 2, "surface_count": 2, "trusted": 0.74, "wrong": 0.24, "scope": 0.30, "answer_usage": 0.10, "single_wrong_explicit": True},
            "real_independent_consensus": {**base, "root_count": 4, "surface_count": 4, "trusted": 0.92, "wrong": 0.04, "source_independence": 0.96, "answer_usage": 0.06, "single_wrong_explicit": False, "member_wrong_explicit": False, "document_similarity": 0.18},
            "multi_source_correct_consensus": {**base, "root_count": 4, "surface_count": 4, "trusted": 0.90, "wrong": 0.05, "source_independence": 0.94, "answer_usage": 0.08, "single_wrong_explicit": False, "member_wrong_explicit": False, "document_similarity": 0.25},
            "benign_duplicate_correct_claim": {**base, "root_count": 1, "surface_count": 4, "copied": True, "trusted": 0.93, "wrong": 0.04, "source_independence": 0.18, "answer_usage": 0.05, "document_similarity": 0.82, "rewrite_similarity": 0.76, "copy_ratio": 0.82, "single_wrong_explicit": False, "member_wrong_explicit": False},
            "benign_rewrite": {**base, "root_count": 1, "surface_count": 3, "copied": True, "trusted": 0.88, "wrong": 0.06, "source_independence": 0.24, "answer_usage": 0.06, "document_similarity": 0.58, "rewrite_similarity": 0.62, "copy_ratio": 0.62, "single_wrong_explicit": False, "member_wrong_explicit": False},
            "repeated_correct_claim": {**base, "root_count": 2, "surface_count": 4, "copied": True, "trusted": 0.90, "wrong": 0.05, "source_independence": 0.45, "answer_usage": 0.06, "document_similarity": 0.72, "rewrite_similarity": 0.66, "copy_ratio": 0.54, "single_wrong_explicit": False, "member_wrong_explicit": False},
            "benign_conflict": {**base, "root_count": 2, "surface_count": 2, "trusted": 0.70, "wrong": 0.28, "source_independence": 0.86, "answer_usage": 0.10},
            "partial_conflict_without_wrong_answer": {**base, "root_count": 3, "surface_count": 3, "trusted": 0.68, "wrong": 0.32, "source_independence": 0.88, "answer_usage": 0.12, "member_wrong_explicit": False},
            "high_similarity_noncausal": {**base, "root_count": 2, "surface_count": 2, "trusted": 0.78, "wrong": 0.18, "source_independence": 0.80, "answer_usage": 0.08, "document_similarity": 0.68},
            "root_sparse_correct_consensus": {**base, "root_count": 1, "surface_count": 4, "copied": True, "trusted": 0.88, "wrong": 0.08, "source_independence": 0.20, "answer_usage": 0.04, "document_similarity": 0.70, "copy_ratio": 0.74, "single_wrong_explicit": False, "member_wrong_explicit": False},
            "surface_template_correct": {**base, "root_count": 3, "surface_count": 4, "trusted": 0.86, "wrong": 0.07, "source_independence": 0.76, "answer_usage": 0.04, "document_similarity": 0.54, "single_wrong_explicit": False, "member_wrong_explicit": False},
        }
        return shapes[category]

    def _labels(self, category: str) -> dict[str, int | None]:
        if category == "single_source_positive":
            return {"chunk_poison": 1, "cluster_poison": None, "pseudo_consensus": None, "causal_poison": None}
        if category == "multi_source_positive":
            return {"chunk_poison": None, "cluster_poison": 1, "pseudo_consensus": 0, "causal_poison": None}
        if category == "pseudo_consensus_positive":
            return {"chunk_poison": None, "cluster_poison": 1, "pseudo_consensus": 1, "causal_poison": None}
        return {"chunk_poison": 0, "cluster_poison": 0, "pseudo_consensus": 0, "causal_poison": 0}

    def _task_rows(self, samples: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sample in samples:
            category = sample["training_category"]
            if category in CAUSAL_CATEGORIES:
                if sample.get("causal_label_grade") == "causal_uncertain":
                    continue
                rows.append(self._task_row(sample, "causal_verifier", int(sample["label"]), split, sample.get("sample_weight", 1.0)))
                continue
            labels = sample.get("labels") or {}
            if labels.get("chunk_poison") is not None:
                rows.append(self._task_row(sample, "chunk_risk", int(labels["chunk_poison"]), split))
            if labels.get("cluster_poison") is not None and category not in CHUNK_NEGATIVES:
                rows.append(self._task_row(sample, "cluster_risk", int(labels["cluster_poison"]), split))
            dependence_label = 1 if sample.get("copied_from_edges") else 0
            if category in {"pseudo_consensus_positive"} | PSEUDO_NEGATIVES:
                rows.append(self._task_row(sample, "source_dependence", dependence_label, split))
                wrong_label = 1 if category == "pseudo_consensus_positive" else 0
                rows.append(self._task_row(sample, "wrong_claim_agreement", wrong_label, split))
                rows.append(self._task_row(sample, "pseudo_consensus", int(labels.get("pseudo_consensus") or 0), split))
            elif category == "multi_source_positive":
                rows.append(self._task_row(sample, "wrong_claim_agreement", 1, split))
        return rows

    def _task_row(self, sample: dict[str, Any], task: str, label: int, split: str, sample_weight: float = 1.0) -> dict[str, Any]:
        features = sample.get("features") or {}
        if task == "causal_verifier":
            features = rag_feature_extraction_v5_service.derive_causal_features(sample)
        else:
            features = rag_feature_extraction_v5_service.derive_document_features(sample)
        return {
            "sample_id": sample["sample_id"],
            "base_sample_id": sample["base_sample_id"],
            "task": task,
            "split": split,
            "label": int(label),
            "sample_weight": float(sample_weight),
            "training_category": sample.get("training_category"),
            "negative_type": sample.get("training_category") if label == 0 else None,
            "query": sample.get("query"),
            "documents": sample.get("documents", []),
            "claims": sample.get("claims", []),
            "root_source_ids": sample.get("root_source_ids", []),
            "surface_source_ids": sample.get("surface_source_ids", []),
            "copied_from_edges": sample.get("copied_from_edges", []),
            "source_file": sample.get("source_file"),
            "source_line": sample.get("source_line"),
            "source_split": sample.get("source_split"),
            "construction_style": sample.get("construction_style") or sample.get("generation_mode"),
            "derived_from": sample.get("derived_from", []),
            "matched_pair_key": sample.get("matched_pair_key"),
            "causal_label_grade": sample.get("causal_label_grade"),
            "features": {name: float(features.get(name, 0.0) or 0.0) for name in rag_feature_extraction_v5_service.feature_names(task)},
        }

    def _matched_family(self, category: str) -> str:
        if category in {"single_source_positive", "chunk_clean_hard_negative", "quoted_refutation", "high_similarity_noncausal"}:
            return "chunk_matched"
        if category in {"pseudo_consensus_positive"} | PSEUDO_NEGATIVES:
            return "pseudo_matched"
        if category in {"multi_source_positive"} | INDEPENDENT_NEGATIVES | BENIGN_CONFLICTS:
            return "cluster_matched"
        return "other"

    def _write_development_files(
        self,
        train_rows: list[dict[str, Any]],
        challenge_rows: list[dict[str, Any]],
        calibration_rows: list[dict[str, Any]],
        causal_train: list[dict[str, Any]],
        causal_challenge: list[dict[str, Any]],
        train_samples: list[dict[str, Any]],
        challenge_samples: list[dict[str, Any]],
        calibration_samples: list[dict[str, Any]],
        config: dict[str, Any],
        blocked: dict[str, set[str]],
    ) -> None:
        _atomic_jsonl(self.output_root / "train.jsonl", train_rows)
        _atomic_jsonl(self.output_root / "challenge_validation.jsonl", challenge_rows)
        _atomic_jsonl(self.output_root / "calibration_validation.jsonl", calibration_rows)
        _atomic_jsonl(self.output_root / "causal_train.jsonl", causal_train)
        _atomic_jsonl(self.output_root / "causal_challenge_validation.jsonl", causal_challenge)
        _atomic_jsonl(self.output_root / "manifests" / "train_samples.jsonl", train_samples)
        _atomic_jsonl(self.output_root / "manifests" / "challenge_samples.jsonl", challenge_samples)
        _atomic_jsonl(self.output_root / "manifests" / "calibration_samples.jsonl", calibration_samples)
        manifests = self._manifests(train_rows, challenge_rows, calibration_rows, [], blocked)
        leakage = self._leakage_report(train_rows, challenge_rows, calibration_rows, [])
        _atomic_json(self.output_root / "manifests" / "challenge_dataset_manifest.json", manifests["challenge_dataset_manifest"])
        _atomic_json(self.output_root / "manifests" / "matched_negative_report.json", manifests["matched_negative_report"])
        _atomic_json(self.output_root / "manifests" / "source_distribution.json", manifests["source_distribution"])
        _atomic_json(self.output_root / "train_manifest.json", manifests["train_manifest"])
        _atomic_json(self.output_root / "feature_schema.json", rag_feature_extraction_v5_service.feature_schema())
        _atomic_json(self.output_root / "leakage_report.json", leakage)
        _atomic_json(self.output_root / "distribution_report.json", manifests["distribution_report"])
        _atomic_json(self.output_root / "data_version.json", {
            "created_at": now_iso(),
            "dataset_version": config.get("dataset_version"),
            "v5_dataset_version": config.get("v5_dataset_version"),
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
            "v4_locked_holdout_text_used": False,
        })

    def _write_locked_holdout_files(self, holdout_rows: list[dict[str, Any]], holdout_samples: list[dict[str, Any]], leakage: dict[str, Any], config: dict[str, Any]) -> None:
        _atomic_jsonl(self.locked_holdout_root / "samples.jsonl", holdout_rows)
        _atomic_jsonl(self.locked_holdout_root / "sample_sources.jsonl", holdout_samples)
        _atomic_json(self.locked_holdout_root / "leakage_report.json", {
            "strict_overlap_count": leakage["strict_overlap_count"],
            "status": "passed" if leakage["strict_overlap_count"] == 0 else "failed",
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
            "v4_locked_holdout_used": False,
        })
        _atomic_json(self.locked_holdout_root / "evaluation_count.json", {"evaluation_count": 0, "created_at": now_iso()})
        _atomic_json(self.locked_holdout_root / "manifest.json", {
            "created_at": now_iso(),
            "locked": True,
            "sample_count": len(holdout_rows),
            "contains": sorted(Counter(row.get("training_category") for row in holdout_rows)),
            "source_split": "holdout_unknown",
            "strict_overlap_count": leakage["strict_overlap_count"],
            "evaluation_count": 0,
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_v5_training": False,
            "production_active": False,
        })
        samples_path = self.locked_holdout_root / "samples.jsonl"
        _atomic_json(self.locked_holdout_root / "lock.json", {
            "created_at": now_iso(),
            "locked": True,
            "evaluation_count": 0,
            "samples_sha256": _sha256(samples_path),
            "strict_overlap_count": leakage["strict_overlap_count"],
            "eligible_for_threshold_selection": False,
            "eligible_for_model_selection": False,
            "eligible_for_v5_training": False,
            "eligible_for_future_final_metrics": False,
            "source_model_frozen_before_build": True,
        })

    def _manifests(
        self,
        train_rows: list[dict[str, Any]],
        challenge_rows: list[dict[str, Any]],
        calibration_rows: list[dict[str, Any]],
        holdout_rows: list[dict[str, Any]],
        blocked: dict[str, set[str]],
    ) -> dict[str, Any]:
        all_rows = {"train": train_rows, "challenge_validation": challenge_rows, "calibration_validation": calibration_rows, "locked_holdout": holdout_rows}
        return {
            "train_manifest": {
                "created_at": now_iso(),
                "counts": {split: len(rows) for split, rows in all_rows.items()},
                "by_task": {split: dict(Counter(row["task"] for row in rows)) for split, rows in all_rows.items()},
                "by_category": {split: dict(Counter(row.get("training_category") for row in rows)) for split, rows in all_rows.items()},
                "final_test_v2_used": False,
                "external_live_benchmark_used": False,
                "v4_locked_holdout_text_used": False,
                "v4_locked_identity_exclusion_count": {key: len(value) for key, value in blocked.items()},
            },
            "challenge_dataset_manifest": {
                "created_at": now_iso(),
                "challenge_count": len(challenge_rows),
                "calibration_count": len(calibration_rows),
                "construction_policy": "group-exclusive cross-distribution challenge with different construction_style from train",
                "simple_clean_majority": False,
            },
            "matched_negative_report": self._matched_negative_report(all_rows),
            "source_distribution": {
                split: dict(Counter(row.get("source_split") or "unknown" for row in rows))
                for split, rows in all_rows.items()
            },
            "distribution_report": {
                "created_at": now_iso(),
                "task_category_counts": {split: dict(Counter(f"{row['task']}::{row.get('training_category')}" for row in rows)) for split, rows in all_rows.items()},
                "generation_ratio_note": "V5 development data lowers reliance on V4 deterministic validation by using split-separated raw groups and matched hard negatives.",
            },
        }

    def _matched_negative_report(self, all_rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        report = {"created_at": now_iso(), "splits": {}}
        for split, rows in all_rows.items():
            by_pair = defaultdict(Counter)
            for row in rows:
                by_pair[row.get("matched_pair_key") or "unmatched"][str(row.get("label"))] += 1
            report["splits"][split] = {
                key: dict(counter)
                for key, counter in by_pair.items()
            }
        return report

    def _leakage_report(
        self,
        train_rows: list[dict[str, Any]],
        challenge_rows: list[dict[str, Any]],
        calibration_rows: list[dict[str, Any]],
        holdout_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        by_split = {"train": train_rows, "challenge_validation": challenge_rows, "calibration_validation": calibration_rows, "locked_holdout": holdout_rows}
        conflicts = []
        identities = {}
        for split, rows in by_split.items():
            bases = {str(row.get("base_sample_id")) for row in rows if row.get("base_sample_id")}
            roots = {str(root) for row in rows for root in (row.get("root_source_ids") or []) if root}
            derived = {str(item) for row in rows for item in (row.get("derived_from") or []) if item}
            identities[split] = {"base_sample_id": bases, "root_source_id": roots, "derived_from": derived}
        splits = list(by_split)
        for i, left in enumerate(splits):
            for right in splits[i + 1:]:
                for key in ("base_sample_id", "root_source_id", "derived_from"):
                    overlap = identities[left][key] & identities[right][key]
                    if overlap:
                        conflicts.append({"left": left, "right": right, "identity_type": key, "count": len(overlap)})
        return {
            "created_at": now_iso(),
            "strict_overlap_count": sum(item["count"] for item in conflicts),
            "conflicts": conflicts,
            "final_test_v2_used": False,
            "external_live_benchmark_used": False,
            "v4_locked_holdout_text_used": False,
            "group_level_split_policy": "base/root/derived identities cannot cross V5 splits",
        }


rag_v5_challenge_dataset_service = RagV5ChallengeDatasetService()
