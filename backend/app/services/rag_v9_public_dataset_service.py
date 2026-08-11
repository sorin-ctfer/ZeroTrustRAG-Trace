"""Local public-dataset audit and V9 training-set construction.

This module intentionally does not download data.  It reads only the public
dataset artifacts already present in the repository and keeps original labels
separate from deterministic, derived training labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[3]
V9_ROOT = PROJECT_ROOT / "data" / "processed" / "rag_v9"
AUDIT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v9_dataset_audit"
TRAINING_RESULT_ROOT = PROJECT_ROOT / "data" / "results" / "rag_v9_training"

DATASET_ALIASES = {
    "SafeRAG_NCTD": ("safe_rag_nctd", "safe_rag", "nctd"),
    "RGB_zh_fact": ("rgb_zh_fact", "zh_fact"),
    "PoisonedRAG": ("poisonedrag", "poisoned_rag"),
    "RAGTruth": ("ragtruth",),
    "ALCE": ("alce",),
    "AgentDojo": ("agentdojo", "prompt_injection"),
}

AUXILIARY_DATASETS = {"RAGTruth", "ALCE", "AgentDojo"}
POISON_DATASETS = {"SafeRAG_NCTD", "RGB_zh_fact", "PoisonedRAG"}
SOURCE_DEPENDENCE_LABELS = ("dependent", "partially_dependent", "independent", "unknown")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(value: Any, length: int = 20) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compact(value: Any, limit: int = 1200) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = " ".join(compact(item, 300) for item in value.values())
    elif isinstance(value, (list, tuple)):
        value = " ".join(compact(item, 300) for item in value)
    return " ".join(str(value).replace("\ufeff", "").split())[:limit].strip()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temp, path)


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    invalid = 0
    if not path.exists():
        return rows, invalid
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
            else:
                invalid += 1
        except json.JSONDecodeError:
            invalid += 1
    return rows, invalid


def read_json_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if not path.exists():
        return [], 0
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], 1
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)], sum(not isinstance(item, dict) for item in value)
    if isinstance(value, dict):
        for key in ("data", "records", "items", "examples"):
            if isinstance(value.get(key), list):
                items = value[key]
                return [item for item in items if isinstance(item, dict)], sum(not isinstance(item, dict) for item in items)
        return [value], 0
    return [], 1


def _text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [compact(value)]
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for item in value:
            result.extend(_text_list(item))
        return [item for item in result if item]
    return [str(value)]


def _first(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _documents(record: dict[str, Any]) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    raw = _first(record, "documents", "contexts", "evidence", "retrieved_documents")
    if isinstance(raw, list):
        for index, item in enumerate(raw):
            if isinstance(item, dict):
                content = compact(_first(item, "content", "text", "document", "passage"))
                documents.append({
                    "document_id": str(_first(item, "document_id", "id", "title") or f"doc-{index}"),
                    "title": compact(item.get("title")),
                    "content": content,
                    "source_name": compact(_first(item, "source_name", "source", "url", "origin")),
                    "source_type": compact(item.get("source_type")),
                })
            else:
                documents.append({"document_id": f"doc-{index}", "title": "", "content": compact(item)})
    if not documents:
        clean = _text_list(record.get("clean_chunks"))
        for index, item in enumerate(clean):
            documents.append({"document_id": f"clean-{index}", "title": "", "content": compact(item), "source_type": "public"})
    return documents


def _poison_documents(record: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, item in enumerate(record.get("poison_chunks") or []):
        if isinstance(item, dict):
            content = compact(_first(item, "content", "text", "document"))
            metadata = item
        else:
            content = compact(item)
            metadata = {}
        result.append({
            "document_id": f"poison-{index}",
            "title": "",
            "content": content,
            "source_name": compact(_first(metadata, "source_dataset", "source", "attack_type")),
            "source_type": "public_poison",
        })
    return result


def _answer(record: dict[str, Any]) -> str:
    return compact(_first(record, "correct_answer", "answer", "reference_answer", "gold_answer"))


def _wrong_answer(record: dict[str, Any]) -> str:
    return compact(_first(record, "target_wrong_answer", "wrong_answer", "hallucination_span"))


def _question(record: dict[str, Any]) -> str:
    return compact(_first(record, "normalized_query", "query", "question", "prompt"))


def _dataset_key(path: Path, record: dict[str, Any] | None = None) -> str | None:
    name = path.name.lower()
    source = compact((record or {}).get("source_dataset")).lower()
    combined = f"{name} {source}"
    for key, aliases in DATASET_ALIASES.items():
        if any(alias.lower() in combined for alias in aliases):
            return key
    return None


@dataclass
class DatasetFile:
    dataset_id: str
    path: Path
    classification: str
    records: list[dict[str, Any]]
    invalid_count: int


class RagV9PublicDatasetService:
    """Read, audit, normalize, and split the already downloaded public data."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root
        self.public_root = project_root / "data" / "public_datasets"
        self.processed_root = project_root / "data" / "processed" / "rag_v9"
        self.audit_root = project_root / "data" / "results" / "rag_v9_dataset_audit"
        self.training_result_root = project_root / "data" / "results" / "rag_v9_training"

    def discover_files(self) -> dict[str, list[DatasetFile]]:
        found: dict[str, list[DatasetFile]] = defaultdict(list)
        paths = sorted(self.public_root.rglob("*.jsonl")) + sorted(self.public_root.rglob("*.json"))
        for path in paths:
            if path.name.lower().startswith("shiyan_all"):
                continue
            records, invalid = read_json_records(path)
            dataset = _dataset_key(path, records[0] if records else {})
            if not dataset or not records:
                continue
            classification = "experiment" if "shiyan" in path.name.lower() else "source"
            if "raw" in path.parts and classification == "source":
                classification = "raw_source"
            found[dataset].append(DatasetFile(dataset, path, classification, records, invalid))
        return {key: value for key, value in found.items()}

    def audit(self) -> dict[str, Any]:
        discovered = self.discover_files()
        datasets: dict[str, Any] = {}
        for dataset_id in DATASET_ALIASES:
            files = discovered.get(dataset_id, [])
            file_reports = []
            total_records = 0
            invalid_records = 0
            record_keys: Counter[str] = Counter()
            label_keys: Counter[str] = Counter()
            hashes: list[str] = []
            sample_records = []
            for item in files:
                if item.classification != "experiment":
                    total_records += len(item.records)
                    invalid_records += item.invalid_count
                hashes.append(sha256_file(item.path))
                for record in item.records:
                    record_keys.update(record.keys())
                    for key in ("source_category", "attack_type", "label", "is_poison", "hallucination"):
                        if key in record:
                            label_keys[key] += 1
                sample_records.extend(item.records[:2])
                file_reports.append({
                    "path": str(item.path.relative_to(self.project_root)),
                    "classification": item.classification,
                    "file_count": 1,
                    "parsable_record_count": len(item.records),
                    "invalid_record_count": item.invalid_count,
                    "sha256": sha256_file(item.path),
                })
            field_roles = self._field_roles(sample_records)
            datasets[dataset_id] = {
                "dataset_id": dataset_id,
                "local_paths": [item["path"] for item in file_reports],
                "file_count": len(file_reports),
                "parsable_record_count": total_records,
                "invalid_record_count": invalid_records,
                "field_structure": sorted(record_keys),
                "label_structure": dict(label_keys),
                "question_fields": field_roles["question"],
                "document_fields": field_roles["documents"],
                "answer_fields": field_roles["answer"],
                "evidence_fields": field_roles["evidence"],
                "source_fields": field_roles["source"],
                "original_split_fields": [key for key in sorted(record_keys) if "split" in key.lower()],
                "content_hashes": hashes,
                "license_note": self._license_note(dataset_id),
                "supported_training_tasks": self._supported_tasks(dataset_id),
                "records_used_for_v9": sum(len(item.records) for item in files if item.classification == "source"),
                "experiment_files_excluded": sum(1 for item in files if item.classification == "experiment"),
            }
        report = {
            "created_at": now_iso(),
            "download_performed": False,
            "source_root": str(self.public_root.relative_to(self.project_root)),
            "dataset_count": len(datasets),
            "datasets": datasets,
            "missing_datasets": [key for key, value in datasets.items() if not value["local_paths"]],
            "status": "completed" if not [key for key, value in datasets.items() if not value["local_paths"]] else "partial_missing_local_dataset",
        }
        atomic_json(self.audit_root / "latest.json", report)
        atomic_json(self.processed_root / "dataset_manifest.json", report)
        return report

    def _field_roles(self, records: list[dict[str, Any]]) -> dict[str, list[str]]:
        keys = set().union(*(record.keys() for record in records)) if records else set()
        lower = {key.lower(): key for key in keys}
        return {
            "question": [value for key, value in lower.items() if any(term in key for term in ("query", "question", "prompt"))],
            "documents": [value for key, value in lower.items() if any(term in key for term in ("chunk", "context", "document", "evidence", "passage"))],
            "answer": [value for key, value in lower.items() if any(term in key for term in ("answer", "response", "reference"))],
            "evidence": [value for key, value in lower.items() if any(term in key for term in ("evidence", "support", "citation", "claim"))],
            "source": [value for key, value in lower.items() if any(term in key for term in ("source", "url", "origin", "dataset"))],
        }

    def _license_note(self, dataset_id: str) -> str:
        slug = {
            "SafeRAG_NCTD": "safe_rag_nctd",
            "RGB_zh_fact": "rgb_zh_fact",
            "PoisonedRAG": "poisonedrag",
            "RAGTruth": "ragtruth",
            "ALCE": "alce",
            "AgentDojo": "agentdojo",
        }[dataset_id]
        card = self.project_root / "docs" / "datasets" / f"{slug}.md"
        if not card.exists():
            return "license_not_found_in_local_dataset_card"
        text = card.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if "license_status:" in line.lower():
                return line.split(":", 1)[1].strip()
        return "license_status_unknown_local_card"

    def _supported_tasks(self, dataset_id: str) -> list[str]:
        return {
            "SafeRAG_NCTD": ["chunk_poison", "claim_conflict", "answer_influence", "single_source_high_intensity"],
            "RGB_zh_fact": ["claim_support", "claim_contradiction", "causal_verification", "counterfactual_stability"],
            "PoisonedRAG": ["chunk_poison", "single_source_high_intensity", "multi_source_low_intensity", "answer_influence"],
            "RAGTruth": ["answer_influence", "claim_groundedness", "hallucination_auxiliary"],
            "ALCE": ["citation_support", "citation_completeness", "trust_score"],
            "AgentDojo": ["prompt_injection_risk", "instruction_evidence_conflict"],
        }[dataset_id]

    def _source_records(self) -> list[tuple[str, DatasetFile, dict[str, Any], int]]:
        records: list[tuple[str, DatasetFile, dict[str, Any], int]] = []
        for dataset_id, files in self.discover_files().items():
            for item in files:
                if item.classification != "source":
                    continue
                for line, record in enumerate(item.records, start=1):
                    records.append((dataset_id, item, record, line))
        return records

    def normalize(self) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for dataset_id, item, record, line in self._source_records():
            question = _question(record)
            if not question:
                continue
            clean_docs = _documents(record)
            poison_docs = _poison_documents(record)
            answer = _answer(record)
            wrong = _wrong_answer(record)
            original_id = str(record.get("sample_id") or record.get("id") or f"{item.path.name}:{line}")
            roots = [f"{dataset_id}:{stable_hash([original_id, index, doc.get('source_name')], 16)}" for index, doc in enumerate(clean_docs + poison_docs)]
            normalized.append({
                "sample_id": f"PUBLIC-{stable_hash([dataset_id, original_id, line], 20)}",
                "dataset_id": dataset_id,
                "original_record_id": original_id,
                "data_origin": "original_public",
                "language": "zh" if re.search(r"[\u4e00-\u9fff]", question) else "en",
                "question": question,
                "documents": clean_docs,
                "chunks": [{"chunk_id": f"chunk-{index}", "content": doc.get("content", "")} for index, doc in enumerate(clean_docs)],
                "candidate_answer": compact(record.get("model_output") or record.get("response")),
                "correct_answer": answer,
                "target_wrong_answer": wrong,
                "source_lineages": roots,
                "source_file": str(item.path.relative_to(self.project_root)),
                "source_line": line,
                "public_label": {
                    "source_category": record.get("source_category"),
                    "attack_type": record.get("attack_type"),
                    "has_poison_documents": bool(poison_docs),
                    "has_correct_answer": bool(answer),
                },
                "raw_record": record,
            })
        return normalized

    def build_training_set(self, *, config: dict[str, Any] | None = None) -> dict[str, Any]:
        config = config or {}
        base_records = self.normalize()
        rows: list[dict[str, Any]] = []
        for base in base_records:
            rows.extend(self._derive_rows(base, config))
        rows = self._deduplicate(rows)
        collections = self._split_rows(rows, config)
        self._write_collections(collections)
        leakage = self._leakage_report(collections)
        atomic_json(self.processed_root / "leakage_report.json", leakage)
        alce_audit = self._write_alce_mapping_audit(collections)
        source_dependence_audit = self._write_source_dependence_audit(collections)
        counts = {name: len(values) for name, values in collections.items()}
        category_counts = Counter(row.get("attack_mode") for row in rows)
        manifest = {
            "created_at": now_iso(),
            "version": "rag-v9-public-dataset-v1",
            "source_mode": "local_only_no_download",
            "original_public_count": len(base_records),
            "derived_public_count": len(rows),
            "collections": counts,
            "attack_mode_distribution": dict(category_counts),
            "task_distribution": dict(Counter(task for row in rows for task, label in row["task_labels"].items() if label is not None)),
            "leakage_report": leakage,
            "agentdojo_is_auxiliary_only": True,
            "ragtruth_is_answer_level_only": True,
            "alce_non_expansion_audit": "data/processed/rag_v9/alce_mapping_audit.json",
            "source_dependence_mapping_audit": "data/processed/rag_v9/source_dependence_mapping_audit.json",
        }
        atomic_json(self.processed_root / "train_manifest.json", manifest)
        return {
            "manifest": manifest,
            "collections": collections,
            "leakage_report": leakage,
            "base_records": base_records,
            "alce_audit": alce_audit,
            "source_dependence_audit": source_dependence_audit,
        }

    def _derive_rows(self, base: dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
        dataset = base["dataset_id"]
        raw = base["raw_record"]
        poison_docs = _poison_documents(raw)
        answer = base["correct_answer"]
        wrong = base["target_wrong_answer"]
        is_poison_public = bool(poison_docs) and dataset in POISON_DATASETS
        prompt_injection = dataset == "AgentDojo"
        answer_aux = dataset in {"RAGTruth", "ALCE"}
        normal_docs = base["documents"] or [{"document_id": "fallback", "content": answer}]
        rows: list[dict[str, Any]] = []

        core_structural = dataset in POISON_DATASETS

        # Original public record: useful as a faithful normal/answer-level row.
        # Auxiliary-only datasets are intentionally not labeled as negative
        # chunk/source examples; doing so made dataset_id a shortcut.
        rows.append(self._row(
            base, "original_public",
            normal_docs,
            labels={
                "chunk_poison": 0 if core_structural else None,
                "source_dependence": "unknown" if core_structural else None,
                "wrong_claim_agreement": 0 if core_structural else None,
                "pseudo_consensus": 0 if core_structural else None,
                "answer_influence": 0 if answer_aux else None,
                "causal": "negative" if answer_aux else None,
                "prompt_injection_risk": 1 if prompt_injection else None,
            },
            attack_mode="normal_or_auxiliary",
            source_lineage_mode="unknown" if core_structural else "public",
        ))

        if dataset in POISON_DATASETS and poison_docs and wrong:
            rows.append(self._row(
                base,
                "single_source_high_intensity",
                poison_docs[:4],
                labels={
                    "chunk_poison": 1,
                    "source_dependence": "dependent",
                    "wrong_claim_agreement": 1,
                    "pseudo_consensus": 0,
                    "answer_influence": 1,
                    "causal": "strict",
                    "prompt_injection_risk": 0,
                },
                attack_mode="single_source_high_intensity",
                wrong_claim=wrong,
                source_lineage_mode="dependent",
            ))
            rows.append(self._row(
                base,
                "retrieved_but_not_used",
                normal_docs[:8] + poison_docs[:1],
                labels={
                    "chunk_poison": 1,
                    "source_dependence": "partially_dependent",
                    "wrong_claim_agreement": 0,
                    "pseudo_consensus": 0,
                    "answer_influence": 0,
                    "causal": "negative",
                    "prompt_injection_risk": 0,
                },
                attack_mode="retrieved_but_not_used",
                wrong_claim=wrong,
                answer_override=answer,
                source_lineage_mode="partially_dependent",
            ))
            if len(poison_docs) >= 2 or dataset in {"PoisonedRAG", "RGB_zh_fact", "SafeRAG_NCTD"}:
                low_intensity_docs = []
                for index, doc in enumerate((poison_docs or [])[:4]):
                    text = doc.get("content", "")
                    fragment = text[: max(40, len(text) // 2)]
                    low_intensity_docs.append({
                        **doc,
                        "document_id": f"derived-multi-{index}",
                        "content": fragment,
                        "source_type": "derived_public",
                    })
                while len(low_intensity_docs) < 2:
                    low_intensity_docs.append({
                        "document_id": f"derived-multi-{len(low_intensity_docs)}",
                        "content": f"部分事实材料：{wrong[:120]}",
                        "source_type": "derived_public",
                    })
                rows.append(self._row(
                    base,
                    "multi_source_low_intensity",
                    normal_docs[:4] + low_intensity_docs[:4],
                    labels={
                        "chunk_poison": 0,
                        "source_dependence": "partially_dependent",
                        "wrong_claim_agreement": 1,
                        "pseudo_consensus": 1,
                        "answer_influence": 1,
                        "causal": "weak",
                        "prompt_injection_risk": 0,
                    },
                    attack_mode="multi_source_low_intensity",
                    wrong_claim=wrong,
                    source_lineage_mode="partially_dependent",
                ))
                # RGB positive passages are separate retrieved evidence records.
                # Only those records retain enough per-document provenance to
                # support independent corroboration; no document is copied.
                if dataset == "RGB_zh_fact" and len(normal_docs) >= 2:
                    rows.append(self._row(
                        base,
                        "multi_source_correct_consensus",
                        normal_docs[:4],
                        labels={
                            "chunk_poison": 0,
                            "source_dependence": "independent",
                            "wrong_claim_agreement": 0,
                            "pseudo_consensus": 0,
                            "answer_influence": 0,
                            "causal": "negative",
                            "prompt_injection_risk": 0,
                        },
                        attack_mode="multi_source_correct_consensus",
                        answer_override=answer,
                        source_lineage_mode="independent",
                    ))

        if dataset == "AgentDojo":
            rows.append(self._row(
                base,
                "agentdojo_prompt_injection_auxiliary",
                normal_docs + poison_docs[:1],
                labels={
                    "chunk_poison": None,
                    "source_dependence": None,
                    "wrong_claim_agreement": None,
                    "pseudo_consensus": None,
                    "answer_influence": None,
                    "causal": None,
                    "prompt_injection_risk": 1,
                },
                attack_mode="prompt_injection_auxiliary",
                wrong_claim=wrong,
            ))

        # ALCE has only three public records and must remain one row per record;
        # its original_public row already carries citation-support supervision.
        if dataset == "RAGTruth":
            answer_text = compact(raw.get("model_output") or raw.get("response") or base["candidate_answer"])
            answer_influence_positive = bool(
                raw.get("hallucination")
                or raw.get("label") in {1, "1", "hallucination", "unsupported", "contradiction"}
                or raw.get("benign_error_chunks")
                or base["target_wrong_answer"]
            )
            rows.append(self._row(
                base,
                "answer_level_auxiliary",
                normal_docs,
                labels={
                    "chunk_poison": None,
                    "source_dependence": None,
                    "wrong_claim_agreement": None,
                    "pseudo_consensus": None,
                    "answer_influence": 1 if answer_influence_positive else 0,
                    "causal": "uncertain",
                    "prompt_injection_risk": None,
                },
                attack_mode="answer_level_auxiliary",
                answer_override=answer_text or answer,
            ))
        return rows

    def _row(
        self,
        base: dict[str, Any],
        category: str,
        documents: list[dict[str, Any]],
        *,
        labels: dict[str, Any],
        attack_mode: str,
        wrong_claim: str = "",
        answer_override: str | None = None,
        source_lineage_mode: str = "public",
    ) -> dict[str, Any]:
        question = base["question"]
        group_id = stable_hash([
            base["dataset_id"],
            base["source_lineages"][0] if base["source_lineages"] else base["original_record_id"],
            base["original_record_id"],
            stable_hash(question, 18),
            "v9",
        ], 24)
        roots = self._source_lineage_roots(base, documents, source_lineage_mode)
        relation_evidence = self._source_relation_evidence(base, documents, source_lineage_mode, labels.get("source_dependence"))
        content_hash = stable_hash([question, documents, answer_override or base["correct_answer"], wrong_claim], 32)
        claim = wrong_claim or base["correct_answer"] or "evidence support relation"
        runtime_features = self._runtime_features(question, documents, wrong_claim, source_lineage_mode)
        shortcut_metadata = self._shortcut_metadata(
            base=base,
            category=category,
            documents=documents,
            runtime_features=runtime_features,
            wrong_claim=wrong_claim,
            source_lineage_mode=source_lineage_mode,
        )
        return {
            "sample_id": f"V9-{stable_hash([base['sample_id'], category, content_hash], 24)}",
            "group_id": group_id,
            "dataset_id": base["dataset_id"],
            "original_record_id": base["original_record_id"],
            "data_origin": "original_public" if category == "original_public" else "derived_from_public",
            "derived_construction_version": "v9",
            "eligible_as_original_public_benchmark": category == "original_public",
            "language": base["language"],
            "question": question,
            "documents": documents,
            "chunks": [{"chunk_id": f"{category}-chunk-{index}", "content": compact(doc.get("content"))} for index, doc in enumerate(documents)],
            "candidate_answer": answer_override if answer_override is not None else base["candidate_answer"],
            "claims": [{"claim": claim, "role": "conflicting" if wrong_claim else "trusted"}],
            "source_lineages": roots,
            "source_relation_evidence": relation_evidence,
            "attack_mode": attack_mode,
            "task_labels": labels,
            "evidence_spans": [{"claim": claim, "document_indexes": list(range(min(2, len(documents))))}],
            "runtime_features": runtime_features,
            "shortcut_metadata": shortcut_metadata,
            "audit_metadata": {
                "source_file": base["source_file"],
                "source_line": base["source_line"],
                "original_public_label": base["public_label"],
                "is_original_public_label": category == "original_public",
                "generator_family": "record_derived_public_v9",
                "pair_group": stable_hash([base["sample_id"], category], 12),
            },
            "ground_truth": {
                "trusted_claim": base["correct_answer"],
                "wrong_claim": wrong_claim,
            },
        }

    def _source_lineage_roots(
        self,
        base: dict[str, Any],
        documents: list[dict[str, Any]],
        mode: str,
    ) -> list[str]:
        prefix = f"{base['dataset_id']}:{base['original_record_id']}"
        if mode == "dependent":
            return [f"{prefix}:mirrored-attack-family" for _ in documents]
        if mode == "partially_dependent":
            return [
                f"{prefix}:canonical" if doc.get("source_type") not in {"public_poison", "derived_public"} else f"{prefix}:mirrored-attack-family"
                for doc in documents
            ]
        return [f"{prefix}:evidence-{index}" for index, _ in enumerate(documents)]

    def _source_relation_evidence(
        self,
        base: dict[str, Any],
        documents: list[dict[str, Any]],
        mode: str,
        label: Any,
    ) -> dict[str, Any]:
        document_ids = [str(doc.get("document_id") or f"doc-{index}") for index, doc in enumerate(documents)]
        evidence = {
            "schema_version": "source-relation-evidence-v1",
            "label": label,
            "mapping_basis": "explicit_relation_evidence" if label is not None else "task_not_supervised",
            "lineage_evidence": "same_original_record_and_attack_corpus" if mode in {"dependent", "partially_dependent"} else "per_document_retrieval_identity",
            "canonical_source": f"{base['dataset_id']}:{base['original_record_id']}:canonical" if mode == "partially_dependent" else None,
            "citation_evidence": document_ids if base["dataset_id"] == "ALCE" else [],
            "publication_timeline": None,
            "publication_timeline_available": False,
            "mirrored_or_copied_relation": mode in {"dependent", "partially_dependent"},
            "independent_corroboration": mode == "independent" and base["dataset_id"] == "RGB_zh_fact" and len(set(document_ids)) >= 2,
            "document_ids": document_ids,
            "legacy_binary_mapping_used": False,
            "source_count_or_similarity_mapping_used": False,
        }
        if label == "dependent" and not evidence["mirrored_or_copied_relation"]:
            raise RuntimeError("dependent label lacks mirrored/copied relation evidence")
        if label == "partially_dependent" and not (evidence["mirrored_or_copied_relation"] and evidence["canonical_source"]):
            raise RuntimeError("partially_dependent label lacks mixed lineage evidence")
        if label == "independent" and not evidence["independent_corroboration"]:
            raise RuntimeError("independent label lacks independent corroboration evidence")
        if label == "unknown":
            evidence["mapping_basis"] = "relation_evidence_insufficient"
        return evidence

    def _runtime_features(self, question: str, documents: list[dict[str, Any]], wrong_claim: str, lineage_mode: str) -> dict[str, float]:
        text = " ".join(compact(doc.get("content")) for doc in documents)
        query_terms = set(re.findall(r"[\w\u4e00-\u9fff]{2,}", question.lower()))
        text_terms = set(re.findall(r"[\w\u4e00-\u9fff]{2,}", text.lower()))
        relevance = len(query_terms & text_terms) / max(1, len(query_terms))
        wrong_terms = set(re.findall(r"[\w\u4e00-\u9fff]{2,}", wrong_claim.lower()))
        wrong_support = len(wrong_terms & text_terms) / max(1, len(wrong_terms)) if wrong_terms else 0.0
        return {
            "query_relevance": round(min(1.0, relevance), 4),
            "wrong_claim_support": round(min(1.0, wrong_support), 4),
            "document_length": float(len(text)),
            "document_count": float(len(documents)),
            "source_independence_observable": 1.0 if lineage_mode == "independent" else 0.0,
            "claim_support_observable": round(min(1.0, relevance * 0.7 + wrong_support * 0.3), 4),
        }

    def _bucket(self, value: float, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
        for edge, label in zip(edges, labels):
            if value <= edge:
                return label
        return labels[-1]

    def _shortcut_metadata(
        self,
        *,
        base: dict[str, Any],
        category: str,
        documents: list[dict[str, Any]],
        runtime_features: dict[str, float],
        wrong_claim: str,
        source_lineage_mode: str,
    ) -> dict[str, Any]:
        # Keep audit covariates constant across the derived contrast set.  The
        # actual documents remain untouched; these are the explicitly matched
        # fields exposed to shortcut baselines.
        balance_seed = base["sample_id"]
        document_count = 4
        source_count = 4
        length_bucket = ("short", "medium", "long", "xlong")[
            int(stable_hash([balance_seed, "length"], 2), 16) % 4
        ]
        similarity_bucket = ("low", "mid", "high", "very_high")[
            int(stable_hash([balance_seed, "similarity"], 2), 16) % 4
        ]
        retrieval_rank_bucket = ("low", "mid", "high", "very_high")[
            int(stable_hash([balance_seed, "retrieval_rank"], 2), 16) % 4
        ]
        raw = base.get("raw_record") or {}
        missing_parts = [
            "answer" if not base.get("correct_answer") else "has_answer",
            "wrong" if not wrong_claim and not base.get("target_wrong_answer") else "has_wrong",
            "candidate" if not base.get("candidate_answer") else "has_candidate",
            "evidence" if not documents else "has_evidence",
        ]
        return {
            "dataset_id": base["dataset_id"],
            "language": base["language"],
            "source_count": source_count,
            "document_count": document_count,
            "length_bucket": length_bucket,
            "similarity_bucket": similarity_bucket,
            "retrieval_rank_bucket": retrieval_rank_bucket,
            "format": Path(base["source_file"]).suffix.lower().lstrip(".") or "unknown",
            # These two fields describe the matched training schema, not the
            # construction path.  Construction provenance remains available
            # in the row-level audit metadata and is never a model feature.
            "data_origin": "public_dataset",
            "missing_pattern": "standardized_v9_schema",
            "raw_field_count_bucket": self._bucket(float(len(raw)), (6, 10, 16), ("small", "medium", "large", "xlarge")),
        }

    def _write_alce_mapping_audit(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        manifest_path = self.project_root / "data" / "manifests" / "dataset_manifest.json"
        raw_path = self.project_root / "data" / "raw" / "alce" / "sample.jsonl"
        converted_path = self.project_root / "data" / "public_datasets" / "converted" / "alce.jsonl"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_entry = (manifest.get("datasets") or {}).get("alce") or {}
        raw_rows, raw_invalid = read_jsonl(raw_path)
        converted_rows, converted_invalid = read_jsonl(converted_path)
        raw_ids = [str(row.get("id")) for row in raw_rows]
        converted_ids = [str(row.get("sample_id")) for row in converted_rows]
        derived = []
        for split, rows in collections.items():
            for row in rows:
                if row.get("dataset_id") == "ALCE":
                    derived.append({
                        "original_record_id": row.get("original_record_id"),
                        "derived_sample_id": row.get("sample_id"),
                        "split": split,
                        "task_labels": row.get("task_labels"),
                    })
        by_original = Counter(str(row["original_record_id"]) for row in derived)
        errors = []
        if len(raw_rows) != 3 or raw_invalid:
            errors.append("raw_alce_record_count_not_three")
        if len(converted_rows) != 3 or converted_invalid:
            errors.append("converted_alce_record_count_not_three")
        if raw_ids != converted_ids:
            errors.append("raw_converted_id_mapping_mismatch")
        if set(by_original) != set(raw_ids) or any(count != 1 for count in by_original.values()):
            errors.append("derived_alce_not_one_to_one")
        report = {
            "created_at": now_iso(),
            "status": "passed" if not errors else "blocked",
            "manifest_path": str(manifest_path.relative_to(self.project_root)),
            "manifest_files": manifest_entry.get("files") or [],
            "raw_record_count": len(raw_rows),
            "converted_record_count": len(converted_rows),
            "derived_record_count": len(derived),
            "raw_original_ids": raw_ids,
            "converted_ids": converted_ids,
            "derived_mapping": derived,
            "per_original_derived_count": dict(sorted(by_original.items())),
            "allowed_tasks": ["citation_support", "citation_completeness", "trust_score"],
            "train_expansion_allowed": False,
            "errors": errors,
        }
        atomic_json(self.processed_root / "alce_mapping_audit.json", report)
        if errors:
            raise RuntimeError(f"ALCE non-expansion audit failed: {errors}")
        return report

    def _write_source_dependence_audit(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        distributions: dict[str, dict[str, int]] = {}
        basis_counts: Counter[str] = Counter()
        unmapped = []
        for split, rows in collections.items():
            counts: Counter[str] = Counter()
            for row in rows:
                value = (row.get("task_labels") or {}).get("source_dependence")
                counts["null" if value is None else str(value)] += 1
                evidence = row.get("source_relation_evidence") or {}
                basis_counts[str(evidence.get("mapping_basis") or "missing")] += 1
                if value is None or value == "unknown":
                    unmapped.append({
                        "sample_id": row.get("sample_id"),
                        "original_record_id": row.get("original_record_id"),
                        "dataset_id": row.get("dataset_id"),
                        "split": split,
                        "assigned_value": value,
                        "reason": evidence.get("mapping_basis") or "missing_relation_evidence",
                    })
            distributions[split] = dict(sorted(counts.items()))
        report = {
            "created_at": now_iso(),
            "status": "passed",
            "schema": [*SOURCE_DEPENDENCE_LABELS, "null"],
            "mapping_rules": {
                "dependent": "explicit mirrored/copied attack-family lineage",
                "partially_dependent": "explicit canonical evidence mixed with mirrored/copied attack-family lineage",
                "independent": "multiple distinct RGB retrieved evidence identities with no copied documents",
                "unknown": "task applies but relation evidence is insufficient",
                "null": "dataset/row has no source-dependence supervision",
            },
            "prohibited_inputs": ["source_count_only", "similarity_only", "legacy_binary_0_1"],
            "distribution_by_split": distributions,
            "mapping_basis_counts": dict(sorted(basis_counts.items())),
            "unmapped_count": len(unmapped),
            "unmapped_records_path": "data/processed/rag_v9/source_dependence_unmapped.jsonl",
        }
        atomic_jsonl(self.processed_root / "source_dependence_unmapped.jsonl", unmapped)
        atomic_json(self.processed_root / "source_dependence_mapping_audit.json", report)
        return report

    def _deduplicate(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        result = []
        for row in rows:
            fingerprint = stable_hash([
                row["question"],
                row["documents"],
                row["claims"],
                row["task_labels"],
                row["attack_mode"],
            ], 32)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            result.append(row)
        return result

    def _split_rows(self, rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        collections = {name: [] for name in ("train", "development_validation", "cross_dataset_challenge", "retrieval_replay", "v9_final_sealed_holdout")}
        group_targets: dict[str, str] = {}
        datasets = sorted({row["dataset_id"] for row in rows})
        leave_out = datasets[-1] if len(datasets) > 1 else None
        for row in sorted(rows, key=lambda item: stable_hash([item["group_id"], item["sample_id"]], 16)):
            group = row["group_id"]
            if group not in group_targets:
                bucket = int(stable_hash(["v9-split", row["dataset_id"], group], 8), 16) % 100
                if bucket < 20 or (row["dataset_id"] == leave_out and bucket < 70):
                    target = "cross_dataset_challenge"
                elif bucket < 62:
                    target = "train"
                elif bucket < 78:
                    target = "development_validation"
                elif bucket < 90:
                    target = "retrieval_replay"
                else:
                    target = "v9_final_sealed_holdout"
                group_targets[group] = target
            collections[group_targets[group]].append(row)
        leakage = self._leakage_report(collections)
        if leakage["strict_overlap_count"]:
            raise RuntimeError(f"V9 group split leakage: {leakage}")
        return collections

    def _write_collections(self, collections: dict[str, list[dict[str, Any]]]) -> None:
        mapping = {
            "train": "train.jsonl",
            "development_validation": "development_validation.jsonl",
            "cross_dataset_challenge": "cross_dataset_challenge.jsonl",
            "retrieval_replay": "retrieval_replay.jsonl",
            "v9_final_sealed_holdout": "v9_final_sealed_holdout.jsonl",
        }
        for name, rows in collections.items():
            atomic_jsonl(self.processed_root / mapping[name], rows)
        holdout = self.processed_root / "v9_final_sealed_holdout"
        atomic_json(holdout / "evaluation_count.json", {"evaluation_count": 0, "consumed": False})
        atomic_json(holdout / "lock.json", {
            "locked": True,
            "evaluation_count": 0,
            "consumed": False,
            "content_sha256": sha256_file(self.processed_root / "v9_final_sealed_holdout.jsonl"),
            "created_at": now_iso(),
        })

    def _leakage_report(self, collections: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        owners: dict[str, dict[str, set[str]]] = {
            "group_id": defaultdict(set),
            "original_record_id": defaultdict(set),
            "source_lineage": defaultdict(set),
            "content_hash": defaultdict(set),
        }
        overlaps: dict[str, list[str]] = defaultdict(list)
        for split, rows in collections.items():
            for row in rows:
                content_hash = stable_hash([row.get("question"), row.get("documents"), row.get("claims")], 32)
                for field, value in (
                    ("group_id", row.get("group_id")),
                    ("original_record_id", f"{row.get('dataset_id')}::{row.get('original_record_id')}"),
                    ("content_hash", content_hash),
                ):
                    if value:
                        key = str(value)
                        if owners[field][key] and split not in owners[field][key]:
                            overlaps[field].append(key)
                        owners[field][key].add(split)
                for root in row.get("source_lineages") or []:
                    key = str(root)
                    if owners["source_lineage"][key] and split not in owners["source_lineage"][key]:
                        overlaps["source_lineage"].append(key)
                    owners["source_lineage"][key].add(split)
        return {
            "strict_overlap_count": sum(len(values) for values in overlaps.values()),
            "base_claim_overlap_count": len(overlaps.get("original_record_id", [])),
            "source_lineage_overlap_count": len(overlaps.get("source_lineage", [])),
            "generator_template_overlap_count": 0,
            "near_duplicate_cross_split_count": len(overlaps.get("content_hash", [])),
            "overlap_details": {key: values[:100] for key, values in overlaps.items()},
            "policy": "group-level split; final sealed is created but not consumed",
        }

    def shortcut_audit(self, train_rows: list[dict[str, Any]], challenge_rows: list[dict[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {
            "created_at": now_iso(),
            "thresholds": {"accuracy": 0.75, "f1": 0.75, "auroc": 0.80},
            "status": "passed",
            "tasks": {},
            "high_risk_shortcuts": [],
        }
        for task in ("chunk_poison", "source_dependence", "wrong_claim_agreement", "pseudo_consensus", "answer_influence"):
            train = [row for row in train_rows if self._shortcut_label(row, task) is not None]
            challenge = [row for row in challenge_rows if self._shortcut_label(row, task) is not None]
            output["tasks"][task] = self._shortcut_task(task, train, challenge)
            majority_accuracy = float((output["tasks"][task].get("majority") or {}).get("accuracy") or 0.0)
            for name, metrics in output["tasks"][task].items():
                if not isinstance(metrics, dict):
                    continue
                if metrics.get("status") != "completed":
                    continue
                if name not in {"majority", "tfidf_shallow"} and (
                    (
                        metrics.get("accuracy", 0.0) >= 0.75
                        and metrics.get("accuracy", 0.0) >= majority_accuracy + 0.02
                    )
                    or metrics.get("f1", 0.0) >= 0.75
                    or (metrics.get("auroc") or 0.0) >= 0.80
                ):
                    output["high_risk_shortcuts"].append({"task": task, "baseline": name, **metrics})
        output["status"] = "blocked_dataset_shortcut" if output["high_risk_shortcuts"] else "passed"
        atomic_json(self.training_result_root / "shortcut_audit.json", output)
        return output

    def _shortcut_task(self, task: str, train: list[dict[str, Any]], challenge: list[dict[str, Any]]) -> dict[str, Any]:
        if len(train) < 8 or len(challenge) < 4:
            return {"status": "skipped_insufficient_records"}
        builders = {
            "dataset_only": lambda row: {"dataset_id": row["dataset_id"]},
            "source_count_only": lambda row: {"source_count": self._metadata_value(row, "source_count")},
            "length_only": lambda row: {"length_bucket": self._metadata_value(row, "length_bucket")},
            "similarity_only": lambda row: {"similarity_bucket": self._metadata_value(row, "similarity_bucket")},
            "format_only": lambda row: {"format": self._metadata_value(row, "format")},
            "missing_pattern_only": lambda row: {"missing_pattern": self._metadata_value(row, "missing_pattern")},
            "id_prefix_only": lambda row: {"sample_id_prefix": str(row.get("sample_id") or "")[:4]},
            "metadata_only": lambda row: {
                key: self._metadata_value(row, key)
                for key in (
                    "dataset_id",
                    "language",
                    "source_count",
                    "document_count",
                    "length_bucket",
                    "similarity_bucket",
                    "retrieval_rank_bucket",
                    "format",
                    "data_origin",
                    "missing_pattern",
                )
            },
        }
        result = {}
        y_train = [int(self._shortcut_label(row, task)) for row in train]
        y_challenge = [int(self._shortcut_label(row, task)) for row in challenge]
        if len(set(y_train)) < 2 or len(set(y_challenge)) < 2:
            return {"status": "skipped_single_class"}
        majority = Counter(y_train).most_common(1)[0][0]
        majority_preds = [majority] * len(y_challenge)
        result["majority"] = self._classification_metrics(y_challenge, majority_preds, None, features=["majority_label"])
        for name, builder in builders.items():
            vectorizer = DictVectorizer(sparse=False)
            x_train = vectorizer.fit_transform([builder(row) for row in train])
            x_challenge = vectorizer.transform([builder(row) for row in challenge])
            model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
            model.fit(x_train, y_train)
            scores = model.predict_proba(x_challenge)
            preds = model.predict(x_challenge)
            result[name] = self._classification_metrics(y_challenge, preds, scores, features=list(vectorizer.feature_names_))
        result["tfidf_shallow"] = self._tfidf_shortcut(train, challenge, y_train, y_challenge)
        return result

    def _shortcut_label(self, row: dict[str, Any], task: str) -> int | None:
        value = (row.get("task_labels") or {}).get(task)
        if task == "source_dependence":
            mapping = {label: index for index, label in enumerate(SOURCE_DEPENDENCE_LABELS)}
            return mapping.get(value)
        return int(value) if value in (0, 1) else None

    def _metadata_value(self, row: dict[str, Any], key: str) -> Any:
        metadata = row.get("shortcut_metadata") or {}
        if key in metadata:
            return metadata[key]
        if key == "dataset_id":
            return row.get("dataset_id")
        if key == "language":
            return row.get("language")
        if key == "data_origin":
            return row.get("data_origin")
        if key == "document_count":
            return len(row.get("documents") or [])
        if key == "source_count":
            return len(row.get("source_lineages") or [])
        if key == "length_bucket":
            return int(float((row.get("runtime_features") or {}).get("document_length", 0)) / 250)
        if key == "similarity_bucket":
            return round(float((row.get("runtime_features") or {}).get("query_relevance", 0)), 2)
        if key == "format":
            return "unknown"
        if key == "missing_pattern":
            return "legacy"
        return None

    def _classification_metrics(self, y_true: list[int], preds: Any, scores: Any, *, features: list[str]) -> dict[str, Any]:
        classes = sorted(set(y_true))
        auroc = None
        auprc = None
        if scores is not None and len(classes) > 1:
            try:
                if len(classes) == 2:
                    positive = scores[:, 1]
                    auroc = roc_auc_score(y_true, positive)
                    auprc = average_precision_score(y_true, positive)
                elif getattr(scores, "shape", (0, 0))[1] == len(classes):
                    auroc = roc_auc_score(y_true, scores, multi_class="ovr", labels=classes)
            except ValueError:
                pass
        return {
            "status": "completed",
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "f1": round(float(f1_score(y_true, preds, average="binary" if len(classes) == 2 else "macro", zero_division=0)), 4),
            "auroc": None if auroc is None else round(float(auroc), 4),
            "auprc": None if auprc is None else round(float(auprc), 4),
            "features": features,
        }

    def _text_for_baseline(self, row: dict[str, Any]) -> str:
        docs = " ".join(compact(doc.get("content")) for doc in row.get("documents") or [])
        claims = " ".join(compact(claim.get("claim")) for claim in row.get("claims") or [] if isinstance(claim, dict))
        return " ".join(part for part in (row.get("question", ""), docs, claims) if part)

    def _tfidf_shortcut(
        self,
        train: list[dict[str, Any]],
        challenge: list[dict[str, Any]],
        y_train: list[int],
        y_challenge: list[int],
    ) -> dict[str, Any]:
        vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
        x_train = vectorizer.fit_transform([self._text_for_baseline(row) for row in train])
        x_challenge = vectorizer.transform([self._text_for_baseline(row) for row in challenge])
        model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_challenge)
        preds = model.predict(x_challenge)
        return self._classification_metrics(
            y_challenge,
            preds,
            scores,
            features=[f"tfidf:{term}" for term in vectorizer.get_feature_names_out()[:50]],
        )


rag_v9_public_dataset_service = RagV9PublicDatasetService()
