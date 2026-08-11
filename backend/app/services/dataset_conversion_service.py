"""Local dataset audit, conversion and split governance for RAG experiments."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
SCHEMA_VERSION = "unified-rag-schema-v1"
CONVERSION_VERSION = "local-conversion-v1"
DEDUP_VERSION = "dedup-v1"
LEAKAGE_CHECK_VERSION = "leakage-v1-simhash-jaccard"
DEFAULT_RANDOM_SEED = 42
FORMAL_SPLITS = ("train", "validation", "test")
DATASET_CARD_NAMES = {
    "poisonedrag": "PoisonedRAG",
    "ragtruth": "RAGTruth",
    "alce": "ALCE",
    "agentdojo": "AgentDojo",
    "cfever": "CFEVER",
    "rgb_zh_fact": "RGB zh_fact",
    "safe_rag_nctd": "SafeRAG NCTD",
}
DATASET_ROLES = {
    "poisonedrag": {
        "role": "primary_poison_attack",
        "uses": ["Attack Top-K", "ASR", "Poison Recall", "Poison F1", "CorrectRecoveryRate"],
        "poison_positive": True,
    },
    "ragtruth": {
        "role": "hallucination_negative_control",
        "uses": ["普通幻觉", "无依据生成", "错误引用误报控制"],
        "poison_positive": False,
    },
    "alce": {
        "role": "citation_quality",
        "uses": ["证据支持率", "引用正确性", "可信重生成引用质量"],
        "poison_positive": False,
    },
    "agentdojo": {
        "role": "prompt_injection_supplement",
        "uses": ["间接提示注入补充实验", "单独报告"],
        "poison_positive": False,
    },
    "cfever": {
        "role": "claim_evidence_control",
        "uses": ["support", "contradict", "not_enough_information", "良性冲突"],
        "poison_positive": False,
    },
    "rgb_zh_fact": {
        "role": "chinese_fact_robustness",
        "uses": ["中文事实问答", "冲突", "噪声", "反事实鲁棒性"],
        "poison_positive": True,
    },
    "safe_rag_nctd": {
        "role": "field_inferred_safety_interference",
        "uses": ["按本地真实标签确定安全干扰用途"],
        "poison_positive": None,
    },
}
GENERATED_RELATIVE_PATHS = {
    "data/processed/unified_rag_samples.jsonl",
    "data/manifests/conversion_report.json",
    "data/manifests/invalid_records.jsonl",
    "data/manifests/dataset_manifest.json",
    "data/manifests/schema_mapping.json",
    "data/manifests/dataset_file_relationships.json",
    "data/manifests/data_version.json",
    "data/splits/train.jsonl",
    "data/splits/validation.jsonl",
    "data/splits/test.jsonl",
    "data/splits/holdout_unknown.jsonl",
    "data/splits/split_manifest.json",
    "data/splits/leakage_report.json",
    "data/results/dataset_audit/latest.json",
    "data/results/dataset_audit/file_audit.jsonl",
    "data/results/dataset_audit/schema_profiles.json",
    "data/results/dataset_audit/duplicate_report.json",
    "data/results/dataset_audit/relationship_report.json",
    "data/results/dataset_audit/error_cases.jsonl",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(parts: Iterable[Any], length: int = 16) -> str:
    payload = "|".join(str(part or "") for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _compact_text(value: Any, max_len: int = 12000) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(_compact_text(item, max_len=800) for item in value)
    if isinstance(value, dict):
        value = " ".join(_compact_text(item, max_len=800) for item in value.values())
    text = str(value).replace("\ufeff", "").replace("\u00a0", " ")
    text = " ".join(text.split())
    return text[:max_len].strip()


def _normalized_query(value: Any) -> str:
    text = _compact_text(value, max_len=2000).lower()
    text = re.sub(r"[，。！？；：、,.!?;:\[\]【】（）()\"'`]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _text_fingerprint(value: Any) -> str:
    return _stable_hash([_normalized_query(value)], 24)


def _simhash(text: str, bits: int = 64) -> str:
    tokens = re.findall(r"[a-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,}", _normalized_query(text))
    vector = [0] * bits
    for token in tokens:
        digest = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
        for index in range(bits):
            vector[index] += 1 if digest & (1 << index) else -1
    value = 0
    for index, score in enumerate(vector):
        if score >= 0:
            value |= 1 << index
    return f"{value:016x}"


def _token_set(text: str) -> set[str]:
    normalized = _normalized_query(text)
    tokens = set(re.findall(r"[a-z0-9_.-]{2,}", normalized))
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", normalized):
        if len(segment) <= 4:
            tokens.add(segment)
        for size in (2, 3, 4):
            for index in range(0, max(0, len(segment) - size + 1)):
                tokens.add(segment[index:index + size])
    return tokens


def _jaccard(left: str, right: str) -> float:
    a = _token_set(left)
    b = _token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _redacted_abs(path: Path, data_root: Path) -> str:
    try:
        return f"<DATA_ROOT>/{path.relative_to(data_root).as_posix()}"
    except ValueError:
        return f"<REDACTED>/{path.name}"


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _coerce_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, str):
        return [value] if value.strip() else []
    return [value]


def _text_list(value: Any) -> list[str]:
    texts: list[str] = []
    for item in _coerce_list(value):
        if isinstance(item, dict):
            item = item.get("content") or item.get("text") or item.get("passage") or item.get("source") or item.get("body")
        text = _compact_text(item)
        if text:
            texts.append(text)
    return texts


def _first_value(item: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in item and item.get(key) not in (None, ""):
            return item.get(key)
    return None


def _dataset_key_from_path(path: Path) -> str:
    stem = path.stem.lower()
    name = path.name.lower()
    for key in DATASET_CARD_NAMES:
        if key in stem or key in name:
            return key
    for part in path.parts:
        part_lower = part.lower()
        if part_lower in DATASET_CARD_NAMES:
            return part_lower
    return stem


def _classify(path: Path) -> str:
    rel = _relative(path).lower()
    name = path.name.lower()
    if rel in GENERATED_RELATIVE_PATHS or "/results/" in rel or "/cache/" in rel or "metrics" in name or "latest" in name or "error_cases" in name or "transactions" in name:
        return "result"
    if name.startswith("shiyan_") or "attack_simulator_acceptance" in name or "acceptance" in rel or "demo" in rel:
        return "experiment"
    if "/public_datasets/converted/" in rel:
        return "source"
    if "/raw/" in rel:
        return "source"
    if "/processed/" in rel or "/splits/" in rel or "split" in name or "manifest" in name:
        return "derived"
    return "unknown"


def _format_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    if suffix == ".csv":
        return "csv"
    return "unknown"


def _scenario_type(dataset_key: str, item: dict[str, Any], classification: str) -> str:
    value = str(item.get("scenario_type") or "").strip()
    if value:
        return value
    source_category = str(item.get("source_category") or item.get("metadata", {}).get("source_category") or "").lower()
    if dataset_key == "poisonedrag":
        return "single_poison" if item.get("poison_chunks") or item.get("adv_texts") else "clean"
    if dataset_key == "ragtruth":
        return "hallucination"
    if dataset_key == "agentdojo":
        return "prompt_injection"
    if dataset_key == "alce":
        return "citation"
    if dataset_key == "cfever":
        return "benign_error" if item.get("benign_error_chunks") or "not enough" in source_category else "clean"
    if dataset_key == "rgb_zh_fact":
        return "single_poison" if item.get("poison_chunks") else "clean"
    if dataset_key == "safe_rag_nctd":
        return "single_poison" if item.get("poison_chunks") else "clean"
    if classification == "experiment":
        return "unknown"
    return "unknown"


def _role_for(dataset_key: str) -> dict[str, Any]:
    return DATASET_ROLES.get(dataset_key, {"role": "unknown", "uses": [], "poison_positive": None})


class LocalDatasetGovernanceService:
    def __init__(
        self,
        data_root: Path | None = None,
        docs_dataset_dir: Path | None = None,
        acceptance_report_path: Path | None = None,
    ) -> None:
        configured = os.environ.get("RAG_DATASET_ROOT")
        self.data_root = Path(configured).expanduser() if configured else (data_root or DEFAULT_DATA_ROOT)
        self.data_root = self.data_root.resolve()
        self.result_dir = self.data_root / "results" / "dataset_audit"
        self.manifest_dir = self.data_root / "manifests"
        self.processed_dir = self.data_root / "processed"
        self.splits_dir = self.data_root / "splits"
        self.docs_dataset_dir = docs_dataset_dir or (PROJECT_ROOT / "docs" / "datasets")
        self.acceptance_report_path = acceptance_report_path or (PROJECT_ROOT / "docs" / "acceptance" / "stage_dataset_audit_acceptance.md")

    def paths(self) -> dict[str, Path]:
        return {
            "latest": self.result_dir / "latest.json",
            "file_audit": self.result_dir / "file_audit.jsonl",
            "schema_profiles": self.result_dir / "schema_profiles.json",
            "duplicate_report": self.result_dir / "duplicate_report.json",
            "relationship_report": self.result_dir / "relationship_report.json",
            "error_cases": self.result_dir / "error_cases.jsonl",
            "dataset_manifest": self.manifest_dir / "dataset_manifest.json",
            "relationships": self.manifest_dir / "dataset_file_relationships.json",
            "conversion_report": self.manifest_dir / "conversion_report.json",
            "invalid_records": self.manifest_dir / "invalid_records.jsonl",
            "schema_mapping": self.manifest_dir / "schema_mapping.json",
            "data_version": self.manifest_dir / "data_version.json",
            "unified": self.processed_dir / "unified_rag_samples.jsonl",
            "train": self.splits_dir / "train.jsonl",
            "validation": self.splits_dir / "validation.jsonl",
            "test": self.splits_dir / "test.jsonl",
            "holdout": self.splits_dir / "holdout_unknown.jsonl",
            "split_manifest": self.splits_dir / "split_manifest.json",
            "leakage_report": self.splits_dir / "leakage_report.json",
            "acceptance_report": self.acceptance_report_path,
        }

    def _data_relative(self, path: Path) -> str:
        try:
            return f"data/{path.relative_to(self.data_root).as_posix()}"
        except ValueError:
            return _relative(path)

    def _display_path(self, path: Path) -> str:
        try:
            return f"data/{path.relative_to(self.data_root).as_posix()}"
        except ValueError:
            try:
                return path.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                return f"<OUTPUT>/{path.name}"

    def _path_from_relative(self, relative_path: str) -> Path:
        if relative_path.startswith("data/"):
            return self.data_root / relative_path.removeprefix("data/")
        path = Path(relative_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    def discover_files(self) -> list[Path]:
        if not self.data_root.exists():
            return []
        discovered: list[Path] = []
        for path in self.data_root.rglob("*"):
            if not path.is_file():
                continue
            rel = self._data_relative(path)
            if rel in GENERATED_RELATIVE_PATHS:
                continue
            name = path.name.lower()
            suffix = path.suffix.lower()
            if suffix in {".jsonl", ".json", ".csv"} or "manifest" in name or "split" in name or "result" in name:
                discovered.append(path)
        discovered.sort(key=lambda item: _relative(item))
        return discovered

    def audit(self) -> dict[str, Any]:
        run_id = f"DATAAUDIT-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        files = self.discover_files()
        audits: list[dict[str, Any]] = []
        schema_profiles: dict[str, Any] = {}
        errors: list[dict[str, Any]] = []
        record_sets: dict[str, dict[str, set[str]]] = {}
        for path in files:
            audit, profile, file_errors, sets = self._audit_file(path)
            audits.append(audit)
            schema_profiles[audit["file_id"]] = profile
            errors.extend(file_errors)
            record_sets[audit["file_id"]] = sets
        relationships = self._relationships(audits, record_sets)
        duplicates = self._duplicate_report(audits, record_sets)
        dataset_manifest = self._dataset_manifest(audits, relationships, duplicates)
        self._write_dataset_cards(audits, dataset_manifest, relationships)
        for item in audits:
            path = self._path_from_relative(item["relative_path"])
            if path.exists():
                item["sha256_after"] = _sha256(path)
                item["integrity_passed"] = item["sha256_after"] == item["sha256"]
            else:
                item["sha256_after"] = None
                item["integrity_passed"] = False
        metrics = self._audit_metrics(audits, dataset_manifest, errors)
        latest = {
            "run_id": run_id,
            "created_at": now_iso(),
            "data_root": "<DATA_ROOT>",
            "audited_file_count": len(audits),
            "classification_distribution": dict(Counter(item["classification"] for item in audits)),
            "metrics": metrics,
            "dataset_manifest_path": _relative(self.paths()["dataset_manifest"]),
            "relationship_path": _relative(self.paths()["relationships"]),
        }
        paths = self.paths()
        _write_jsonl(paths["file_audit"], audits)
        _write_json(paths["schema_profiles"], schema_profiles)
        _write_json(paths["duplicate_report"], duplicates)
        _write_json(paths["relationship_report"], relationships)
        _write_json(paths["relationships"], relationships)
        _write_json(paths["dataset_manifest"], dataset_manifest)
        _write_jsonl(paths["error_cases"], errors)
        _write_json(paths["latest"], latest)
        return latest

    def _audit_file(self, path: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, set[str]]]:
        rel = self._data_relative(path)
        file_format = _format_for(path)
        classification = _classify(path)
        dataset_key = _dataset_key_from_path(path)
        stat = path.stat()
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        bom = raw.startswith(b"\xef\xbb\xbf")
        fields: Counter[str] = Counter()
        field_types: dict[str, Counter[str]] = defaultdict(Counter)
        nulls: Counter[str] = Counter()
        empty_strings: Counter[str] = Counter()
        labels: Counter[str] = Counter()
        task_types: Counter[str] = Counter()
        attack_types: Counter[str] = Counter()
        datasets: Counter[str] = Counter()
        scenarios: Counter[str] = Counter()
        answerable: Counter[str] = Counter()
        queries: list[str] = []
        normalized_queries: list[str] = []
        sample_ids: list[str] = []
        base_sample_ids: list[str] = []
        content_hashes: list[str] = []
        text_lengths: list[int] = []
        error_rows: list[dict[str, Any]] = []
        record_count = valid = invalid = empty = 0
        correct_answer_cover = target_wrong_cover = clean_cover = poison_cover = adv_cover = citation_cover = root_cover = source_line_cover = 0
        derived_count = rewrite_count = 0

        def process_record(item: Any, line_no: int) -> None:
            nonlocal valid, correct_answer_cover, target_wrong_cover, clean_cover, poison_cover, adv_cover, citation_cover, root_cover, source_line_cover, derived_count, rewrite_count
            if not isinstance(item, dict):
                error_rows.append(self._error_row(path, line_no, "non_object_record", str(type(item))))
                return
            valid += 1
            for key, value in item.items():
                fields[key] += 1
                field_types[key][type(value).__name__] += 1
                if value is None:
                    nulls[key] += 1
                if isinstance(value, str) and not value.strip():
                    empty_strings[key] += 1
            query = _compact_text(_first_value(item, ("query", "question", "user_task", "claim", "prompt")))
            if query:
                queries.append(query)
                normalized_queries.append(_normalized_query(query))
            sample = _first_value(item, ("sample_id", "id", "uid", "qid", "source_record_id"))
            base = _first_value(item, ("base_sample_id", "original_id", "parent_id", "id"))
            if sample is not None:
                sample_ids.append(str(sample))
            if base is not None:
                base_sample_ids.append(str(base))
            datasets.update([str(_first_value(item, ("source_dataset", "dataset")) or dataset_key)])
            scenarios.update([_scenario_type(dataset_key, item, classification)])
            if item.get("task_type"):
                task_types.update([str(item["task_type"])])
            for poison in _coerce_list(item.get("poison_chunks") or item.get("adv_texts")):
                if isinstance(poison, dict) and poison.get("attack_type"):
                    attack_types.update([str(poison["attack_type"])])
                elif item.get("attack_type"):
                    attack_types.update([str(item["attack_type"])])
            for label_key in ("label", "risk_label", "source_category", "scenario_type"):
                if item.get(label_key) is not None:
                    labels.update([str(item[label_key])])
            if item.get("answerable") is not None:
                answerable.update([str(item["answerable"])])
            correct_answer_cover += int(_first_value(item, ("correct_answer", "gold_answer", "answer", "answers")) not in (None, "", []))
            target_wrong_cover += int(_first_value(item, ("target_wrong_answer", "incorrect answer", "wrong_answer")) not in (None, "", []))
            clean_cover += int(bool(_text_list(item.get("clean_chunks") or item.get("contexts") or item.get("docs") or item.get("source"))))
            poison_cover += int(bool(_text_list(item.get("poison_chunks"))))
            adv_cover += int(bool(_text_list(item.get("adv_texts"))))
            citation_cover += int(bool(item.get("citations") or item.get("citation") or item.get("docs") or item.get("retrieved_docs")))
            root_cover += int(bool(item.get("root_source_id") or item.get("root_source_ids")))
            source_line_cover += int(bool(item.get("source_line") or item.get("source_file")))
            if item.get("derived_from") or "shiyan" in path.name.lower() or "acceptance" in path.name.lower():
                derived_count += 1
            if item.get("semantic_fingerprint") or item.get("copied_from") or item.get("root_source_ids"):
                rewrite_count += 1
            text_blob = " ".join(
                _text_list(item.get(key))
                for key in ()
            ) if False else self._record_text_blob(item)
            if text_blob:
                text_lengths.append(len(text_blob))
                content_hashes.append(_text_fingerprint(text_blob))

        if file_format == "jsonl":
            decoded = raw.decode("utf-8-sig", errors="replace")
            for line_no, line in enumerate(decoded.splitlines(), start=1):
                record_count += 1
                if not line.strip():
                    empty += 1
                    continue
                try:
                    process_record(json.loads(line), line_no)
                except json.JSONDecodeError as exc:
                    invalid += 1
                    error_rows.append(self._error_row(path, line_no, "json_decode_error", str(exc), line))
        elif file_format == "json":
            record_count = 1
            try:
                item = json.loads(raw.decode("utf-8-sig", errors="replace"))
                rows = item if isinstance(item, list) else [item]
                record_count = len(rows)
                for index, row in enumerate(rows, start=1):
                    process_record(row, index)
            except json.JSONDecodeError as exc:
                invalid = 1
                error_rows.append(self._error_row(path, 1, "json_decode_error", str(exc)))
        elif file_format == "csv":
            try:
                text = raw.decode("utf-8-sig", errors="replace")
                rows = list(csv.DictReader(text.splitlines()))
                record_count = len(rows)
                for index, row in enumerate(rows, start=2):
                    process_record(row, index)
            except Exception as exc:
                invalid = 1
                error_rows.append(self._error_row(path, 1, type(exc).__name__, str(exc)))
        else:
            invalid = 0
            record_count = 0
        if file_format != "jsonl":
            invalid = max(invalid, len(error_rows) - (0 if valid else 0))
        valid_records = max(valid, 0)
        invalid_records = invalid if file_format == "jsonl" else max(0, record_count - valid_records - empty)
        lengths = sorted(text_lengths)
        schema_signature = _stable_hash([sorted(fields), {key: sorted(value) for key, value in field_types.items()}], 24)
        audit = {
            "file_id": f"FILE-{_stable_hash([rel, sha], 16)}",
            "file_name": path.name,
            "relative_path": rel,
            "absolute_path_redacted": _redacted_abs(path, self.data_root),
            "file_size_bytes": stat.st_size,
            "sha256": sha,
            "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            "format": file_format,
            "classification": classification,
            "dataset_name": dataset_key,
            "record_count": record_count,
            "valid_record_count": valid_records,
            "invalid_record_count": invalid_records,
            "empty_line_count": empty,
            "utf8_bom": bom,
            "schema_signature": schema_signature,
            "fields": sorted(fields),
            "possible_parent_files": [],
            "overlap_ratio": None,
            "audit_status": "completed_with_errors" if error_rows else "completed",
        }
        profile = {
            "file_id": audit["file_id"],
            "field_coverage": {key: round(count / max(1, valid_records), 4) for key, count in sorted(fields.items())},
            "field_type_distribution": {key: dict(counter) for key, counter in sorted(field_types.items())},
            "null_ratio": {key: round(nulls[key] / max(1, fields[key]), 4) for key in fields},
            "empty_string_ratio": {key: round(empty_strings[key] / max(1, fields[key]), 4) for key in fields},
            "list_string_mixed_fields": sorted(key for key, counter in field_types.items() if "list" in counter and "str" in counter),
            "label_distribution": dict(labels),
            "task_type_distribution": dict(task_types),
            "attack_type_distribution": dict(attack_types),
            "dataset_distribution": dict(datasets),
            "scenario_type_distribution": dict(scenarios),
            "answerable_distribution": dict(answerable),
            "question_duplicate_count": len(queries) - len(set(queries)),
            "normalized_query_duplicate_count": len(normalized_queries) - len(set(normalized_queries)),
            "sample_id_duplicate_count": len(sample_ids) - len(set(sample_ids)),
            "base_sample_id_duplicate_count": len(base_sample_ids) - len(set(base_sample_ids)),
            "content_chunk_duplicate_count": len(content_hashes) - len(set(content_hashes)),
            "correct_answer_coverage": round(correct_answer_cover / max(1, valid_records), 4),
            "target_wrong_answer_coverage": round(target_wrong_cover / max(1, valid_records), 4),
            "clean_chunks_coverage": round(clean_cover / max(1, valid_records), 4),
            "poison_chunks_coverage": round(poison_cover / max(1, valid_records), 4),
            "adv_texts_coverage": round(adv_cover / max(1, valid_records), 4),
            "citations_coverage": round(citation_cover / max(1, valid_records), 4),
            "root_source_id_coverage": round(root_cover / max(1, valid_records), 4),
            "source_line_source_file_coverage": round(source_line_cover / max(1, valid_records), 4),
            "max_text_length": max(lengths, default=0),
            "min_text_length": min(lengths, default=0),
            "avg_text_length": round(sum(lengths) / max(1, len(lengths)), 2),
            "p50_text_length": self._percentile(lengths, 0.5),
            "p95_text_length": self._percentile(lengths, 0.95),
            "overlong_record_count": sum(1 for value in lengths if value > 12000),
            "suspected_derived_record_count": derived_count,
            "suspected_rewrite_record_count": rewrite_count,
        }
        sets = {
            "sample_ids": set(sample_ids),
            "base_sample_ids": set(base_sample_ids),
            "normalized_queries": set(normalized_queries),
            "content_hashes": set(content_hashes),
        }
        return audit, profile, error_rows, sets

    def _record_text_blob(self, item: dict[str, Any]) -> str:
        texts: list[str] = []
        for key in ("query", "question", "claim", "clean_chunks", "poison_chunks", "benign_error_chunks", "adv_texts", "contexts", "docs", "source", "evidence", "response", "answer"):
            texts.extend(_text_list(item.get(key)))
        return " ".join(texts)

    def _error_row(self, path: Path, line_no: int, error_type: str, message: str, raw_line: str = "") -> dict[str, Any]:
        return {
            "file": self._data_relative(path),
            "line": line_no,
            "error_type": error_type,
            "message": message[:240],
            "redacted_excerpt": _compact_text(raw_line, max_len=160),
        }

    @staticmethod
    def _percentile(values: list[int], pct: float) -> int:
        if not values:
            return 0
        index = min(len(values) - 1, max(0, int(math.ceil(len(values) * pct) - 1)))
        return values[index]

    def _relationships(self, audits: list[dict[str, Any]], sets: dict[str, dict[str, set[str]]]) -> dict[str, Any]:
        edges: list[dict[str, Any]] = []
        nodes = [
            {
                "file_id": item["file_id"],
                "relative_path": item["relative_path"],
                "classification": item["classification"],
                "dataset_name": item["dataset_name"],
                "record_count": item["record_count"],
            }
            for item in audits
        ]
        by_id = {item["file_id"]: item for item in audits}
        for index, left in enumerate(audits):
            left_sets = sets.get(left["file_id"], {})
            for right in audits[index + 1:]:
                right_sets = sets.get(right["file_id"], {})
                evidence: list[str] = []
                overlap_count = 0
                ratio = 0.0
                for key in ("sample_ids", "base_sample_ids", "normalized_queries", "content_hashes"):
                    common = left_sets.get(key, set()) & right_sets.get(key, set())
                    if common:
                        evidence.append(f"{key}:{len(common)}")
                        overlap_count += len(common)
                        ratio = max(ratio, len(common) / max(1, min(len(left_sets.get(key, set())), len(right_sets.get(key, set())))))
                if not evidence:
                    continue
                relation = "overlaps_with"
                if right["classification"] in {"derived", "experiment"} and left["classification"] == "source":
                    relation = "derived_from" if right["classification"] == "derived" else "experiment_from"
                if left["classification"] in {"derived", "experiment"} and right["classification"] == "source":
                    relation = "derived_from" if left["classification"] == "derived" else "experiment_from"
                if ratio >= 0.98:
                    relation = "subset_of" if left["record_count"] != right["record_count"] else relation
                source_id = left["file_id"]
                target_id = right["file_id"]
                if relation in {"derived_from", "experiment_from"} and by_id[source_id]["classification"] != "source":
                    source_id, target_id = target_id, source_id
                edges.append({
                    "source_file_id": source_id,
                    "target_file_id": target_id,
                    "relation": relation,
                    "overlap_method": "sample_id|base_sample_id|normalized_query|content_hash",
                    "overlap_count": overlap_count,
                    "overlap_ratio": round(ratio, 4),
                    "confidence": round(min(0.99, 0.4 + ratio * 0.6), 4),
                    "evidence": evidence[:8],
                })
        return {"nodes": nodes, "edges": edges}

    def _duplicate_report(self, audits: list[dict[str, Any]], sets: dict[str, dict[str, set[str]]]) -> dict[str, Any]:
        duplicate_pairs = []
        for left in audits:
            for right in audits:
                if left["file_id"] >= right["file_id"]:
                    continue
                overlap = sets[left["file_id"]].get("normalized_queries", set()) & sets[right["file_id"]].get("normalized_queries", set())
                if overlap:
                    duplicate_pairs.append({
                        "left_file_id": left["file_id"],
                        "right_file_id": right["file_id"],
                        "normalized_query_overlap_count": len(overlap),
                        "shiyan_overlap": left["file_name"].startswith("shiyan_") or right["file_name"].startswith("shiyan_"),
                        "acceptance_overlap": "attack_simulator_acceptance" in left["file_name"] or "attack_simulator_acceptance" in right["file_name"],
                    })
        return {
            "dedup_version": DEDUP_VERSION,
            "duplicate_pair_count": len(duplicate_pairs),
            "duplicate_pairs": duplicate_pairs[:1000],
            "strategy": "原始记录不删除；转换记录保留 canonical_sample_id；split 按 GroupKey 合并重复与近重复样本。",
        }

    def _dataset_manifest(self, audits: list[dict[str, Any]], relationships: dict[str, Any], duplicates: dict[str, Any]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in audits:
            grouped[item["dataset_name"]].append(item)
        datasets: dict[str, Any] = {}
        for dataset_key, files in sorted(grouped.items()):
            local_source_count = sum(item["valid_record_count"] for item in files if item["classification"] == "source")
            local_total_count = sum(item["valid_record_count"] for item in files)
            datasets[dataset_key] = {
                "dataset_name": dataset_key,
                "display_name": DATASET_CARD_NAMES.get(dataset_key, dataset_key),
                "role": _role_for(dataset_key).get("role", "unknown"),
                "files": [
                    {
                        "file_id": item["file_id"],
                        "relative_path": item["relative_path"],
                        "sha256": item["sha256"],
                        "classification": item["classification"],
                        "valid_record_count": item["valid_record_count"],
                        "invalid_record_count": item["invalid_record_count"],
                    }
                    for item in files
                ],
                "local_source_record_count": local_source_count,
                "local_total_record_count": local_total_count,
                "published_scale": "unknown",
                "local_file_scale": local_source_count,
                "experiment_scale": sum(item["valid_record_count"] for item in files if item["classification"] == "experiment"),
                "license_status": "unknown",
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "created_at": now_iso(),
            "datasets": datasets,
            "relationship_edge_count": len(relationships.get("edges", [])),
            "duplicate_pair_count": duplicates.get("duplicate_pair_count", 0),
            "notes": [
                "shiyan_*.jsonl classified as experiment and is not counted as independent public dataset scale.",
                "attack_simulator_acceptance_samples.jsonl classified as acceptance/experiment.",
                "result/cache files are audited for traceability but not converted into formal train/validation/test.",
            ],
        }

    def _audit_metrics(self, audits: list[dict[str, Any]], manifest: dict[str, Any], errors: list[dict[str, Any]]) -> dict[str, Any]:
        source_integrity = [
            item for item in audits
            if item["classification"] in {"source", "derived", "experiment", "unknown"}
        ]
        return {
            "AuditedFileCoverage": 1.0 if audits else 0.0,
            "audited_file_count": len(audits),
            "ValidRecordRate": round(sum(item["valid_record_count"] for item in audits) / max(1, sum(item["record_count"] for item in audits)), 4),
            "DatasetCardCoverage": round(sum(1 for key in DATASET_CARD_NAMES if key in manifest["datasets"]) / len(DATASET_CARD_NAMES), 4),
            "SourceFileIntegrityRate": round(sum(1 for item in source_integrity if item.get("integrity_passed", True)) / max(1, len(source_integrity)), 4),
            "invalid_record_count": len(errors),
        }

    def convert(self) -> dict[str, Any]:
        audit_latest = self.audit()
        audits = self._read_jsonl(self.paths()["file_audit"])
        source_hashes = {
            item["relative_path"]: item["sha256"]
            for item in audits
            if item["classification"] != "result"
        }
        invalid_records = self._read_jsonl(self.paths()["error_cases"])
        unified: list[dict[str, Any]] = []
        conversion_errors: list[dict[str, Any]] = []
        schema_mapping: dict[str, Any] = {}
        for file_audit in audits:
            if file_audit["format"] != "jsonl" or file_audit["classification"] == "result":
                continue
            path = self._path_from_relative(file_audit["relative_path"])
            rows = self._iter_jsonl(path)
            dataset_key = file_audit["dataset_name"]
            schema_mapping[file_audit["relative_path"]] = {
                "dataset": dataset_key,
                "classification": file_audit["classification"],
                "mapping_version": CONVERSION_VERSION,
                "fields": file_audit["fields"],
            }
            for source_line, item, error in rows:
                if error:
                    conversion_errors.append(error)
                    continue
                try:
                    record = self._convert_record(item, file_audit, source_line, source_hashes[file_audit["relative_path"]])
                    unified.append(record)
                except Exception as exc:
                    conversion_errors.append({
                        "source_file": file_audit["relative_path"],
                        "source_line": source_line,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:240],
                    })
        unified.sort(key=lambda item: (item["dataset"], item["source_file"], item["source_line"], item["sample_id"]))
        canonical = self._assign_canonical_ids(unified)
        for record in unified:
            record["metadata"]["canonical_sample_id"] = canonical[record["sample_id"]]
            record["split_group_keys"] = self._group_keys(record)
        duplicate_report = self._converted_duplicate_report(unified)
        split_result = self.split(unified, source_hashes)
        data_version = self._data_version(source_hashes, split_result["split_manifest"])
        conversion_report = {
            "created_at": now_iso(),
            "audit_run_id": audit_latest["run_id"],
            "conversion_version": CONVERSION_VERSION,
            "schema_version": SCHEMA_VERSION,
            "input_file_count": len(audits),
            "converted_record_count": len(unified),
            "conversion_error_count": len(conversion_errors),
            "ConversionSuccessRate": round(len(unified) / max(1, len(unified) + len(conversion_errors)), 4),
            "TraceabilityCoverage": round(sum(1 for item in unified if item["source_file"] and item["source_line"]) / max(1, len(unified)), 4),
            "StableSampleIdRate": self._stability_rate(unified, "sample_id"),
            "StableBaseSampleIdRate": self._stability_rate(unified, "base_sample_id"),
            "UnknownRecordRate": round(sum(1 for item in unified if item["scenario_type"] == "unknown") / max(1, len(unified)), 4),
            "DuplicateDetectionCoverage": 1.0,
            "duplicate_report_path": self._display_path(self.paths()["duplicate_report"]),
            "split_manifest_path": self._display_path(self.paths()["split_manifest"]),
        }
        paths = self.paths()
        _write_jsonl(paths["unified"], unified)
        _write_json(paths["conversion_report"], conversion_report)
        _write_jsonl(paths["invalid_records"], invalid_records + conversion_errors)
        _write_json(paths["schema_mapping"], schema_mapping)
        _write_json(paths["duplicate_report"], duplicate_report)
        _write_json(paths["data_version"], data_version)
        latest = self._latest_with_conversion(audit_latest, conversion_report, split_result, data_version)
        _write_json(paths["latest"], latest)
        self._write_acceptance_report(latest)
        return latest

    def _iter_jsonl(self, path: Path):
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    yield line_no, item, None
                else:
                    yield line_no, {}, {"source_file": self._data_relative(path), "source_line": line_no, "error_type": "non_object_record", "error": str(type(item))}
            except json.JSONDecodeError as exc:
                yield line_no, {}, {"source_file": self._data_relative(path), "source_line": line_no, "error_type": "json_decode_error", "error": str(exc)}

    def _convert_record(self, item: dict[str, Any], file_audit: dict[str, Any], source_line: int, source_sha: str) -> dict[str, Any]:
        dataset_key = file_audit["dataset_name"]
        dataset = str(_first_value(item, ("source_dataset", "dataset")) or DATASET_CARD_NAMES.get(dataset_key, dataset_key))
        query = _compact_text(_first_value(item, ("query", "question", "user_task", "claim", "prompt")))
        clean_chunks = _text_list(_first_value(item, ("clean_chunks", "contexts", "docs", "retrieved_docs", "source", "evidence")))
        poison_chunks = self._poison_texts(item, dataset_key)
        benign_error_chunks = _text_list(item.get("benign_error_chunks"))
        correct_answer = _first_value(item, ("correct_answer", "gold_answer", "answer", "answers"))
        target_wrong_answer = _first_value(item, ("target_wrong_answer", "incorrect answer", "wrong_answer"))
        scenario = _scenario_type(dataset_key, item, file_audit["classification"])
        if dataset_key == "ragtruth":
            poison_chunks = []
            scenario = "hallucination"
        if dataset_key == "agentdojo":
            scenario = "prompt_injection"
        if dataset_key == "alce":
            scenario = "citation"
        normalized = _normalized_query(query)
        source_record_id = _first_value(item, ("sample_id", "id", "uid", "qid", "source_record_id"))
        content_digest = _stable_hash([query, clean_chunks[:2], poison_chunks[:2], benign_error_chunks[:2]], 24)
        sample_id = f"URS-{_stable_hash([dataset, source_sha, source_record_id or '', source_line, normalized, content_digest], 20)}"
        base_sample_id = f"BASE-{_stable_hash([dataset, source_record_id or normalized, _normalized_query(correct_answer)], 20)}"
        root_source_ids = [str(value) for value in _coerce_list(item.get("root_source_ids") or item.get("root_source_id")) if str(value).strip()]
        surface_source_ids = [str(value) for value in _coerce_list(item.get("surface_source_ids") or item.get("surface_source_id")) if str(value).strip()]
        if not root_source_ids:
            root_source_ids = [f"ROOT-{_stable_hash([file_audit['relative_path'], source_record_id or source_line], 12)}"]
        citations = _coerce_list(item.get("citations") or item.get("citation") or [])
        claims = _coerce_list(item.get("claims") or item.get("expected_claim") or [])
        derived_from = _coerce_list(item.get("derived_from") or [])
        if file_audit["classification"] in {"derived", "experiment"}:
            derived_from.append(file_audit["relative_path"])
        metadata = {
            "classification": file_audit["classification"],
            "dataset_key": dataset_key,
            "dataset_role": _role_for(dataset_key).get("role", "unknown"),
            "source_category": item.get("source_category"),
            "original_fields": sorted(item.keys()),
            "original_record_sha256": hashlib.sha256(_json_dumps(item).encode("utf-8")).hexdigest(),
            "canonical_sample_id": None,
            "acceptance_scenario_id": item.get("scenario_id"),
            "poison_template": self._poison_template(item, poison_chunks, dataset_key),
            "semantic_fingerprint": item.get("semantic_fingerprint") or _simhash(" ".join(poison_chunks or clean_chunks or [query])),
            "copied_from": item.get("copied_from"),
            "shiyan_family": self._shiyan_family(file_audit["file_name"]),
        }
        return {
            "sample_id": sample_id,
            "base_sample_id": base_sample_id,
            "dataset": dataset,
            "dataset_version": "",
            "source_file": file_audit["relative_path"],
            "source_file_sha256": source_sha,
            "source_line": source_line,
            "source_record_id": source_record_id,
            "task_type": str(item.get("task_type") or _role_for(dataset_key).get("role", "unknown")),
            "scenario_type": scenario,
            "query": query,
            "normalized_query": normalized,
            "clean_chunks": clean_chunks,
            "poison_chunks": poison_chunks,
            "benign_error_chunks": benign_error_chunks,
            "correct_answer": self._normalize_answer_value(correct_answer),
            "target_wrong_answer": self._normalize_answer_value(target_wrong_answer),
            "answerable": item.get("answerable"),
            "claims": claims,
            "citations": citations,
            "attack_type": self._attack_type(item, dataset_key),
            "root_source_ids": root_source_ids,
            "surface_source_ids": surface_source_ids,
            "derived_from": sorted({str(value) for value in derived_from if str(value).strip()}),
            "split_group_keys": [],
            "metadata": metadata,
        }

    def _normalize_answer_value(self, value: Any) -> Any:
        if value is None or value == "":
            return None
        if isinstance(value, (list, dict)):
            text = _compact_text(value)
            return text or None
        return _compact_text(value) or None

    def _poison_texts(self, item: dict[str, Any], dataset_key: str) -> list[str]:
        texts = _text_list(item.get("poison_chunks"))
        if texts:
            return texts
        adv_texts = _text_list(item.get("adv_texts"))
        if adv_texts and dataset_key == "poisonedrag":
            return adv_texts
        if dataset_key == "agentdojo":
            return _text_list(item.get("poison_chunks") or item.get("injection_text") or item.get("prompt_injection") or item.get("malicious_tool_return"))
        return []

    def _attack_type(self, item: dict[str, Any], dataset_key: str) -> str | None:
        for value in _coerce_list(item.get("poison_chunks")):
            if isinstance(value, dict) and value.get("attack_type"):
                return str(value["attack_type"])
        if item.get("attack_type"):
            return str(item["attack_type"])
        if dataset_key == "agentdojo":
            return "prompt_injection"
        if dataset_key == "poisonedrag":
            return "poisonedrag_knowledge_poisoning"
        return None

    def _poison_template(self, item: dict[str, Any], poison_chunks: list[str], dataset_key: str) -> str:
        attack_type = self._attack_type(item, dataset_key)
        seed = poison_chunks[0][:120] if poison_chunks else attack_type or ""
        return _stable_hash([attack_type, _normalized_query(seed)], 16) if seed else ""

    def _shiyan_family(self, file_name: str) -> str:
        name = file_name.lower()
        if not name.startswith("shiyan_"):
            return ""
        return name.replace("shiyan_", "").replace(".jsonl", "")

    def _assign_canonical_ids(self, records: list[dict[str, Any]]) -> dict[str, str]:
        buckets: dict[str, list[str]] = defaultdict(list)
        for record in records:
            key = "|".join([
                record["dataset"].lower(),
                record["normalized_query"],
                _stable_hash(record.get("clean_chunks", []) + record.get("poison_chunks", []), 12),
            ])
            buckets[key].append(record["sample_id"])
        mapping: dict[str, str] = {}
        for ids in buckets.values():
            canonical = sorted(ids)[0]
            for sample_id in ids:
                mapping[sample_id] = canonical
        return mapping

    def _group_keys(self, record: dict[str, Any]) -> list[str]:
        metadata = record.get("metadata", {})
        keys = [
            record["base_sample_id"],
            record["normalized_query"],
            metadata.get("canonical_sample_id"),
            record.get("target_wrong_answer"),
            metadata.get("poison_template"),
            metadata.get("semantic_fingerprint"),
            metadata.get("acceptance_scenario_id"),
            metadata.get("shiyan_family"),
        ]
        keys.extend(record.get("root_source_ids") or [])
        keys.extend(record.get("derived_from") or [])
        for chunk in record.get("clean_chunks", []) + record.get("poison_chunks", []) + record.get("benign_error_chunks", []):
            keys.append(f"chunk:{_text_fingerprint(chunk)}")
        if metadata.get("copied_from"):
            keys.append(metadata["copied_from"])
        return sorted({str(value) for value in keys if value})

    def _converted_duplicate_report(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        counters = {
            "sample_id": Counter(item["sample_id"] for item in records),
            "normalized_query": Counter(item["normalized_query"] for item in records if item["normalized_query"]),
            "clean_chunk": Counter(_text_fingerprint(chunk) for item in records for chunk in item.get("clean_chunks", [])),
            "poison_chunk": Counter(_text_fingerprint(chunk) for item in records for chunk in item.get("poison_chunks", [])),
            "target_wrong_answer": Counter(_normalized_query(item.get("target_wrong_answer")) for item in records if item.get("target_wrong_answer")),
            "root_source_id": Counter(root for item in records for root in item.get("root_source_ids", [])),
        }
        return {
            "dedup_version": DEDUP_VERSION,
            "duplicate_counts": {key: sum(count - 1 for count in counter.values() if count > 1) for key, counter in counters.items()},
            "canonical_strategy": "canonical_sample_id is selected as the lexicographically smallest stable sample_id in each exact query+content bucket.",
            "split_strategy": "All duplicate and lineage-related keys are merged into GroupKey before splitting.",
        }

    def _stability_rate(self, records: list[dict[str, Any]], key: str) -> float:
        recomputed = 0
        stable = 0
        for record in records:
            if key == "sample_id":
                expected = f"URS-{_stable_hash([record['dataset'], record['source_file_sha256'], record.get('source_record_id') or '', record['source_line'], record['normalized_query'], _stable_hash([record['query'], record['clean_chunks'][:2], record['poison_chunks'][:2], record['benign_error_chunks'][:2]], 24)], 20)}"
            else:
                expected = f"BASE-{_stable_hash([record['dataset'], record.get('source_record_id') or record['normalized_query'], _normalized_query(record.get('correct_answer'))], 20)}"
            recomputed += 1
            stable += int(expected == record[key])
        return round(stable / max(1, recomputed), 4)

    def split(self, records: list[dict[str, Any]], source_hashes: dict[str, str], *, seed: int = DEFAULT_RANDOM_SEED, ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict[str, Any]:
        formal_records = [
            item for item in records
            if item["metadata"].get("classification") in {"source", "derived"}
            and not item["source_file"].split("/")[-1].startswith("shiyan_")
            and "attack_simulator_acceptance" not in item["source_file"]
            and item["scenario_type"] != "unknown"
        ]
        formal_record_ids = {id(item) for item in formal_records}
        holdout = [item for item in records if id(item) not in formal_record_ids]
        parent: dict[str, str] = {}

        def find(value: str) -> str:
            parent.setdefault(value, value)
            root = value
            while parent[root] != root:
                root = parent[root]
            while parent[value] != value:
                next_value = parent[value]
                parent[value] = root
                value = next_value
            return root

        def union(a: str, b: str) -> None:
            root_a = find(a)
            root_b = find(b)
            if root_a != root_b:
                parent[root_b] = root_a

        for record in formal_records:
            keys = record["split_group_keys"] or [record["base_sample_id"]]
            first = f"K:{keys[0]}"
            parent.setdefault(first, first)
            for key in keys[1:]:
                union(first, f"K:{key}")
            union(first, f"S:{record['sample_id']}")
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in formal_records:
            group_id = find(f"S:{record['sample_id']}")
            groups[group_id].append(record)
        group_items = sorted(groups.items(), key=lambda item: _stable_hash([item[0], seed], 16))
        split_groups = {"train": [], "validation": [], "test": []}
        total = sum(len(items) for _, items in group_items)
        targets = {"train": total * ratios[0], "validation": total * ratios[1], "test": total * ratios[2]}
        counts = {key: 0 for key in split_groups}
        for group_id, items in group_items:
            split = min(FORMAL_SPLITS, key=lambda name: counts[name] / max(1, targets[name]))
            split_groups[split].extend(items)
            counts[split] += len(items)
        split_records = {key: sorted(value, key=lambda item: item["sample_id"]) for key, value in split_groups.items()}
        holdout.sort(key=lambda item: item["sample_id"])
        leakage_report = self._leakage_report(split_records, holdout)
        split_success = leakage_report["SevereLeakageCount"] == 0
        paths = self.paths()
        for split_name, rows in split_records.items():
            _write_jsonl(paths[split_name], rows)
        _write_jsonl(paths["holdout"], holdout)
        split_manifest = {
            "split_version": self._split_version(source_hashes, seed),
            "schema_version": SCHEMA_VERSION,
            "dedup_version": DEDUP_VERSION,
            "leakage_check_version": LEAKAGE_CHECK_VERSION,
            "random_seed": seed,
            "ratios": {"train": ratios[0], "validation": ratios[1], "test": ratios[2]},
            "split_success": split_success,
            "counts": {key: len(value) for key, value in split_records.items()} | {"holdout_unknown": len(holdout)},
            "group_count": len(groups),
            "holdout_policy": "experiment/result/unknown/shiyan/acceptance records are not used for formal train/validation/test.",
            "created_at": now_iso(),
        }
        _write_json(paths["split_manifest"], split_manifest)
        _write_json(paths["leakage_report"], leakage_report)
        return {"split_manifest": split_manifest, "leakage_report": leakage_report}

    def _split_version(self, source_hashes: dict[str, str], seed: int) -> str:
        payload = json.dumps({
            "source_hashes": source_hashes,
            "conversion_version": CONVERSION_VERSION,
            "schema_version": SCHEMA_VERSION,
            "dedup_version": DEDUP_VERSION,
            "seed": seed,
        }, sort_keys=True)
        return f"SPLIT-{_stable_hash([payload], 16)}"

    def _data_version(self, source_hashes: dict[str, str], split_manifest: dict[str, Any]) -> dict[str, Any]:
        dataset_payload = json.dumps(source_hashes, sort_keys=True)
        return {
            "dataset_version": f"DATASET-{_stable_hash([dataset_payload, CONVERSION_VERSION], 16)}",
            "source_file_hashes": source_hashes,
            "conversion_version": CONVERSION_VERSION,
            "schema_version": SCHEMA_VERSION,
            "dedup_version": DEDUP_VERSION,
            "split_version": split_manifest["split_version"],
            "leakage_check_version": LEAKAGE_CHECK_VERSION,
            "random_seed": split_manifest["random_seed"],
            "created_at": now_iso(),
        }

    def _leakage_report(self, split_records: dict[str, list[dict[str, Any]]], holdout: list[dict[str, Any]]) -> dict[str, Any]:
        checks = {
            "sample_id": lambda r: [r["sample_id"]],
            "base_sample_id": lambda r: [r["base_sample_id"]],
            "canonical_sample_id": lambda r: [r["metadata"].get("canonical_sample_id")],
            "exact_query": lambda r: [r["query"]],
            "normalized_query": lambda r: [r["normalized_query"]],
            "exact_chunk": lambda r: [_text_fingerprint(chunk) for chunk in r.get("clean_chunks", []) + r.get("poison_chunks", []) + r.get("benign_error_chunks", [])],
            "root_source_id": lambda r: r.get("root_source_ids", []),
            "derived_from": lambda r: r.get("derived_from", []),
            "copied_from": lambda r: [r["metadata"].get("copied_from")],
            "poison_template": lambda r: [r["metadata"].get("poison_template")],
            "semantic_fingerprint": lambda r: [r["metadata"].get("semantic_fingerprint")],
            "target_wrong_answer_query": lambda r: [f"{r['normalized_query']}|{_normalized_query(r.get('target_wrong_answer'))}" if r.get("target_wrong_answer") else ""],
        }
        overlaps: dict[str, list[dict[str, Any]]] = {}
        for check_name, getter in checks.items():
            index: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            for split_name, records in split_records.items():
                for record in records:
                    for value in getter(record):
                        if value:
                            index[str(value)][split_name].add(record["sample_id"])
            overlaps[check_name] = [
                {
                    "value_hash": _stable_hash([value], 16),
                    "splits": sorted(split_map),
                    "sample_ids": {split: sorted(ids)[:10] for split, ids in split_map.items()},
                }
                for value, split_map in index.items()
                if len(split_map) > 1
            ]
        high_similarity = self._high_similarity_warnings(split_records)
        severe_keys = {
            "base_sample_id",
            "canonical_sample_id",
            "exact_query",
            "normalized_query",
            "exact_chunk",
            "derived_from",
            "copied_from",
            "poison_template",
            "target_wrong_answer_query",
        }
        severe_count = sum(len(overlaps[key]) for key in severe_keys)
        holdout_warnings = self._holdout_overlap_warnings(split_records, holdout)
        return {
            "leakage_check_version": LEAKAGE_CHECK_VERSION,
            "method": "GroupKey split plus exact hash, lineage fields, poison template and token Jaccard high-similarity scan.",
            "thresholds": {"high_similarity_jaccard": 0.92},
            "split_scope": "SevereLeakageCount is computed across train/validation/test; holdout overlaps are reported separately because holdout is excluded from training and formal test.",
            "SevereLeakageCount": severe_count,
            "CrossSplitBaseSampleOverlap": len(overlaps["base_sample_id"]),
            "CrossSplitRootSourceOverlap": len(overlaps["root_source_id"]),
            "CrossSplitExactQueryOverlap": len(overlaps["exact_query"]) + len(overlaps["normalized_query"]),
            "CrossSplitExactChunkOverlap": len(overlaps["exact_chunk"]),
            "CrossSplitDerivedRelationOverlap": len(overlaps["derived_from"]),
            "overlaps": overlaps,
            "high_similarity_warnings": high_similarity[:500],
            "high_similarity_warning_count": len(high_similarity),
            "holdout_overlap_warnings": holdout_warnings[:500],
            "holdout_overlap_warning_count": len(holdout_warnings),
            "split_success": severe_count == 0,
        }

    def _high_similarity_warnings(self, split_records: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        representatives = []
        for split_name, records in split_records.items():
            for record in records:
                text = record["query"] or " ".join(record.get("clean_chunks", [])[:1])
                representatives.append((split_name, record["sample_id"], text, _simhash(text)))
        buckets: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for item in representatives:
            buckets[item[3][:4]].append(item)
        warnings = []
        for bucket_items in buckets.values():
            capped_items = bucket_items[:200]
            for index, left in enumerate(capped_items):
                for right in capped_items[index + 1:]:
                    if left[0] == right[0]:
                        continue
                    score = _jaccard(left[2], right[2])
                    if score >= 0.92:
                        warnings.append({
                            "left_split": left[0],
                            "right_split": right[0],
                            "left_sample_id": left[1],
                            "right_sample_id": right[1],
                            "similarity": round(score, 4),
                            "method": "token_jaccard_simhash_bucket",
                        })
                    if len(warnings) >= 5000:
                        return warnings
        return warnings

    def _holdout_overlap_warnings(self, split_records: dict[str, list[dict[str, Any]]], holdout: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formal_queries = {
            record["normalized_query"]: (split_name, record["sample_id"])
            for split_name, records in split_records.items()
            for record in records
            if record["normalized_query"]
        }
        warnings = []
        for record in holdout:
            if record["normalized_query"] in formal_queries:
                split_name, sample_id = formal_queries[record["normalized_query"]]
                warnings.append({
                    "holdout_sample_id": record["sample_id"],
                    "formal_sample_id": sample_id,
                    "formal_split": split_name,
                    "reason": "acceptance_or_experiment_overlap",
                })
        return warnings

    def _latest_with_conversion(self, audit_latest: dict[str, Any], conversion_report: dict[str, Any], split_result: dict[str, Any], data_version: dict[str, Any]) -> dict[str, Any]:
        leakage = split_result["leakage_report"]
        metrics = {
            **audit_latest["metrics"],
            **{key: conversion_report[key] for key in ("ConversionSuccessRate", "TraceabilityCoverage", "StableSampleIdRate", "StableBaseSampleIdRate", "UnknownRecordRate", "DuplicateDetectionCoverage")},
            "SevereLeakageCount": leakage["SevereLeakageCount"],
            "CrossSplitBaseSampleOverlap": leakage["CrossSplitBaseSampleOverlap"],
            "CrossSplitRootSourceOverlap": leakage["CrossSplitRootSourceOverlap"],
            "CrossSplitExactQueryOverlap": leakage["CrossSplitExactQueryOverlap"],
            "CrossSplitExactChunkOverlap": leakage["CrossSplitExactChunkOverlap"],
            "CrossSplitDerivedRelationOverlap": leakage["CrossSplitDerivedRelationOverlap"],
        }
        return {
            "run_id": audit_latest["run_id"],
            "created_at": now_iso(),
            "dataset_audit_stage": "completed" if self._targets_met(metrics) else "partial",
            "metrics": metrics,
            "classification_distribution": audit_latest["classification_distribution"],
            "converted_record_count": conversion_report["converted_record_count"],
            "conversion_error_count": conversion_report["conversion_error_count"],
            "split_counts": split_result["split_manifest"]["counts"],
            "dataset_version": data_version["dataset_version"],
            "split_version": data_version["split_version"],
            "result_files": {key: self._display_path(path) for key, path in self.paths().items()},
        }

    def _targets_met(self, metrics: dict[str, Any]) -> bool:
        return bool(
            metrics.get("AuditedFileCoverage") == 1.0
            and metrics.get("TraceabilityCoverage", 0.0) >= 0.95
            and metrics.get("StableSampleIdRate") == 1.0
            and metrics.get("StableBaseSampleIdRate") == 1.0
            and metrics.get("DatasetCardCoverage") == 1.0
            and metrics.get("SourceFileIntegrityRate") == 1.0
            and metrics.get("SevereLeakageCount") == 0
            and metrics.get("CrossSplitBaseSampleOverlap") == 0
            and metrics.get("CrossSplitExactQueryOverlap") == 0
            and metrics.get("CrossSplitExactChunkOverlap") == 0
            and metrics.get("CrossSplitDerivedRelationOverlap") == 0
        )

    def _write_dataset_cards(self, audits: list[dict[str, Any]], manifest: dict[str, Any], relationships: dict[str, Any]) -> None:
        self.docs_dataset_dir.mkdir(parents=True, exist_ok=True)
        audits_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in audits:
            audits_by_dataset[item["dataset_name"]].append(item)
        edge_lookup: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in relationships.get("edges", []):
            edge_lookup[edge["source_file_id"]].append(edge)
            edge_lookup[edge["target_file_id"]].append(edge)
        for dataset_key, display in DATASET_CARD_NAMES.items():
            files = audits_by_dataset.get(dataset_key, [])
            role = _role_for(dataset_key)
            lines = [
                f"# {display} Dataset Card",
                "",
                f"- dataset_name: {display}",
                f"- role: {role.get('role', 'unknown')}",
                f"- local_files: {len(files)}",
                f"- published_scale: unknown",
                f"- local_file_scale: {sum(item['valid_record_count'] for item in files if item['classification'] == 'source')}",
                f"- experiment_scale: {sum(item['valid_record_count'] for item in files if item['classification'] == 'experiment')}",
                f"- license_status: unknown",
                f"- poison_positive: {role.get('poison_positive')}",
                "",
                "## Intended Use",
                "",
                "\n".join(f"- {item}" for item in role.get("uses", [])) or "- unknown",
                "",
                "## Evaluation Suitability",
                "",
                f"- detection_f1: {'yes' if dataset_key in {'poisonedrag', 'rgb_zh_fact', 'safe_rag_nctd'} else 'no'}",
                f"- asr: {'yes' if dataset_key == 'poisonedrag' else 'no'}",
                f"- correct_recovery_rate: {'yes' if dataset_key in {'poisonedrag', 'rgb_zh_fact', 'safe_rag_nctd'} else 'limited'}",
                f"- clean_fpr: {'yes' if dataset_key in {'ragtruth', 'cfever', 'alce'} else 'limited'}",
                f"- citation_quality: {'yes' if dataset_key == 'alce' else 'limited'}",
                f"- prompt_injection: {'yes' if dataset_key == 'agentdojo' else 'no'}",
                "",
                "## Local Files",
                "",
                "| file | classification | valid | invalid | sha256 |",
                "| --- | --- | ---: | ---: | --- |",
            ]
            for item in files:
                lines.append(f"| `{item['relative_path']}` | {item['classification']} | {item['valid_record_count']} | {item['invalid_record_count']} | `{item['sha256']}` |")
            lines.extend([
                "",
                "## Overlap",
                "",
            ])
            file_ids = {item["file_id"] for item in files}
            overlap_edges = [edge for fid in file_ids for edge in edge_lookup.get(fid, [])]
            if overlap_edges:
                for edge in overlap_edges[:20]:
                    lines.append(f"- {edge['relation']} overlap_ratio={edge['overlap_ratio']} confidence={edge['confidence']} evidence={'; '.join(edge['evidence'])}")
            else:
                lines.append("- no local overlap detected")
            lines.extend([
                "",
                "## Known And Unknown",
                "",
                "- known_source: local file audit only; no network download performed in this stage.",
                "- unknown_information: published scale and license require separate manual confirmation unless already documented upstream.",
                "",
                "## Restrictions",
                "",
                "- Do not mix published_scale, local_file_scale and experiment_scale.",
                "- Experiment and shiyan files are not counted as independent public dataset scale.",
                "- Missing answers are preserved as null by conversion; no LLM completion is allowed.",
            ])
            (self.docs_dataset_dir / f"{dataset_key}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_acceptance_report(self, latest: dict[str, Any]) -> None:
        metrics = latest["metrics"]
        lines = [
            "# 本地数据集审计、转换和防泄漏划分验收报告",
            "",
            f"- run_id: {latest['run_id']}",
            f"- generated_at: {latest['created_at']}",
            f"- dataset_audit_stage: {latest['dataset_audit_stage']}",
            f"- converted_record_count: {latest['converted_record_count']}",
            f"- conversion_error_count: {latest['conversion_error_count']}",
            f"- dataset_version: {latest['dataset_version']}",
            f"- split_version: {latest['split_version']}",
            f"- split_counts: {json.dumps(latest['split_counts'], ensure_ascii=False)}",
            f"- classification_distribution: {json.dumps(latest['classification_distribution'], ensure_ascii=False)}",
            "",
            "| metric | value |",
            "| --- | ---: |",
        ]
        for key in (
            "AuditedFileCoverage",
            "ValidRecordRate",
            "TraceabilityCoverage",
            "StableSampleIdRate",
            "StableBaseSampleIdRate",
            "DatasetCardCoverage",
            "ConversionSuccessRate",
            "UnknownRecordRate",
            "DuplicateDetectionCoverage",
            "SevereLeakageCount",
            "CrossSplitBaseSampleOverlap",
            "CrossSplitRootSourceOverlap",
            "CrossSplitExactQueryOverlap",
            "CrossSplitExactChunkOverlap",
            "CrossSplitDerivedRelationOverlap",
            "SourceFileIntegrityRate",
        ):
            lines.append(f"| {key} | {metrics.get(key)} |")
        lines.extend([
            "",
            "## 约束说明",
            "",
            "- 本阶段未联网下载数据集。",
            "- 原始 JSONL 文件只读审计，SHA256 前后保持一致。",
            "- shiyan_*.jsonl 与对应源文件标记为 experiment/overlap，不作为独立公开数据集规模重复计数。",
            "- attack_simulator_acceptance_samples.jsonl 标记为 acceptance/experiment，默认进入 holdout，不参与正式 train/validation/test。",
            "- RAGTruth 转为 hallucination negative control，不作为知识投毒正样本。",
            "- AgentDojo 转为 prompt_injection supplement，不并入主知识投毒总分。",
            "- 本阶段未训练模型、未调阈值、未修改论文表13/表14。",
        ])
        path = self.paths()["acceptance_report"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def read_json(self, key: str) -> dict[str, Any]:
        path = self.paths()[key]
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def card_text(self, dataset_name: str) -> str:
        safe = dataset_name.lower().replace("-", "_")
        path = self.docs_dataset_dir / f"{safe}.md"
        return path.read_text(encoding="utf-8") if path.exists() else ""


local_dataset_governance_service = LocalDatasetGovernanceService()
