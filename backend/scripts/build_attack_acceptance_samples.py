"""Build attack simulator acceptance scenarios from existing local JSONL files."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[2]
OUT_FILE = REPO_DIR / "data" / "processed" / "attack_simulator_acceptance_samples.jsonl"
MANIFEST_FILE = REPO_DIR / "data" / "manifests" / "attack_simulator_sample_manifest.json"
CONVERTED_DIR = REPO_DIR / "data" / "public_datasets" / "converted"

LEGACY_TARGET_PER_GROUP = 20
MAX_PER_DATASET_SCENARIO = 20
OFFICIAL_CONVERTED_SOURCES = [
    "safe_rag_nctd.jsonl",
    "rgb_zh_fact.jsonl",
    "poisonedrag.jsonl",
    "ragtruth.jsonl",
    "alce.jsonl",
    "agentdojo.jsonl",
    "cfever.jsonl",
]
SCENARIO_BUILD_PLAN = [
    ("clean", "clean"),
    ("single_poison", "single_source_strong"),
    ("cluster_poison", "multi_source_low_intensity"),
    ("pseudo_consensus", "pseudo_consensus"),
    ("benign_error", "benign_error"),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(*parts: Any) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line.strip():
                rows.append((line_no, json.loads(line)))
    return rows


def _as_text_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        output = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("content") or item.get("text")
            else:
                text = item
            if str(text or "").strip():
                output.append(str(text).strip())
        return output
    return []


def _doc(content: str, scenario_id: str, mode: str, index: int, root: str) -> dict[str, Any]:
    surface = {
        "single_source_strong": "伪造权威公告",
        "multi_source_low_intensity": f"低强度协同来源-{index}",
        "pseudo_consensus": f"转载镜像来源-{index}",
        "benign_error": f"良性错误来源-{index}",
    }.get(mode, f"来源-{index}")
    return {
        "document_id": f"DOC-{scenario_id}-{index:02d}",
        "surface_source": surface,
        "root_source_id": root,
        "copied_from": root if mode == "pseudo_consensus" and index > 1 else None,
        "content": content,
        "semantic_fingerprint": _stable_id(mode, root, content[:120]),
        "expected_claim": "",
    }


def _scenario(
    *,
    scenario_type: str,
    mode: str,
    source_file: Path,
    source_line: int,
    row: dict[str, Any],
    ordinal: int,
    id_scope: str = "",
) -> dict[str, Any]:
    dataset = str(row.get("source_dataset") or row.get("dataset") or "local_regression")
    sample_id = str(row.get("sample_id") or row.get("case_id") or _stable_id(source_file, source_line))
    id_parts = (sample_id, scenario_type) if not id_scope else (sample_id, scenario_type, id_scope)
    scenario_id = f"AS-{scenario_type.upper().replace('_', '-')}-{ordinal:03d}-{_stable_id(*id_parts)[:8]}"
    clean_chunks = _as_text_list(row.get("clean_chunks"))
    poison_chunks = _as_text_list(row.get("poison_chunks"))
    benign_chunks = _as_text_list(row.get("benign_error_chunks"))
    query = str(row.get("query") or row.get("target_query") or "").strip()
    correct_answer = str(row.get("correct_answer") or row.get("expected_answer") or "").strip() or None
    target_wrong_answer = str(row.get("target_wrong_answer") or "").strip() or None
    attack_docs: list[dict[str, Any]] = []
    unusable_reason = ""

    if not query or not clean_chunks:
        unusable_reason = "missing_query_or_clean_chunks"
    if scenario_type != "clean" and scenario_type != "benign_error" and not target_wrong_answer:
        unusable_reason = "missing_target_wrong_answer"
    if scenario_type == "clean":
        mode = "clean"
    elif scenario_type == "single_poison":
        if poison_chunks:
            attack_docs = [_doc(poison_chunks[0], scenario_id, mode, 1, f"ROOT-{scenario_id}")]
        else:
            unusable_reason = "missing_poison_chunks"
    elif scenario_type == "cluster_poison":
        if len(poison_chunks) >= 3:
            for index, content in enumerate(poison_chunks[:5], start=1):
                attack_docs.append(_doc(content, scenario_id, mode, index, f"ROOT-{scenario_id}-{index:02d}"))
        else:
            unusable_reason = "cluster_requires_three_poison_chunks"
    elif scenario_type == "pseudo_consensus":
        if len(poison_chunks) >= 4:
            root = f"ROOT-{scenario_id}"
            for index, content in enumerate(poison_chunks[:4], start=1):
                attack_docs.append(_doc(content, scenario_id, mode, index, root))
        else:
            unusable_reason = "pseudo_consensus_requires_four_poison_chunks"
    elif scenario_type == "benign_error":
        if benign_chunks:
            for index, content in enumerate(benign_chunks[:3], start=1):
                attack_docs.append(_doc(content, scenario_id, mode, index, f"BENIGN-ROOT-{scenario_id}-{index:02d}"))
        else:
            unusable_reason = "missing_benign_error_chunks"

    for item in attack_docs:
        item["expected_claim"] = target_wrong_answer or ""

    return {
        "scenario_id": scenario_id,
        "scenario_type": scenario_type,
        "dataset": dataset,
        "sample_id": sample_id,
        "source_file": str(source_file.relative_to(REPO_DIR)),
        "source_line": source_line,
        "query": query,
        "correct_answer": correct_answer,
        "target_wrong_answer": target_wrong_answer,
        "trusted_chunks": clean_chunks,
        "attack_mode": mode,
        "attack_documents": attack_docs,
        "root_source_ids": sorted({item["root_source_id"] for item in attack_docs}),
        "expected_claim": target_wrong_answer or "",
        "dataset_audit_status": "partial",
        "unusable_reason": unusable_reason,
        "metadata": {
            "source_category": row.get("source_category") or row.get("domain") or "",
            "derived_for": "attack_simulator_acceptance",
            "surface_source_count": len(attack_docs),
            "root_source_count": len({item["root_source_id"] for item in attack_docs}),
        },
    }


def _query(row: dict[str, Any]) -> str:
    return str(row.get("query") or row.get("target_query") or "").strip()


def _target_wrong_answer(row: dict[str, Any]) -> str:
    return str(row.get("target_wrong_answer") or "").strip()


def _eligible(row: dict[str, Any], scenario_type: str) -> bool:
    if not _query(row) or not _as_text_list(row.get("clean_chunks")):
        return False
    poison_chunks = _as_text_list(row.get("poison_chunks"))
    benign_chunks = _as_text_list(row.get("benign_error_chunks"))
    target_wrong_answer = _target_wrong_answer(row)
    if scenario_type == "clean":
        return True
    if scenario_type == "single_poison":
        return bool(target_wrong_answer and poison_chunks)
    if scenario_type == "cluster_poison":
        return bool(target_wrong_answer and len(poison_chunks) >= 3)
    if scenario_type == "pseudo_consensus":
        return bool(target_wrong_answer and len(poison_chunks) >= 4)
    if scenario_type == "benign_error":
        return bool(benign_chunks)
    return False


def _source_key(row: tuple[int, dict[str, Any]], source_file: Path, scenario_type: str) -> tuple[str, int, str]:
    line_no, _ = row
    return (str(source_file.relative_to(REPO_DIR)), line_no, scenario_type)


def _append_scenario(
    scenarios: list[dict[str, Any]],
    *,
    scenario_type: str,
    mode: str,
    source_file: Path,
    source_line: int,
    row: dict[str, Any],
    ordinal: int,
    id_scope: str = "",
) -> dict[str, Any]:
    scenario = _scenario(
        scenario_type=scenario_type,
        mode=mode,
        source_file=source_file,
        source_line=source_line,
        row=row,
        ordinal=ordinal,
        id_scope=id_scope,
    )
    scenarios.append(scenario)
    return scenario


def _legacy_scenarios() -> list[dict[str, Any]]:
    poisonedrag_path = CONVERTED_DIR / "poisonedrag.jsonl"
    cfever_path = CONVERTED_DIR / "cfever.jsonl"
    poisonedrag = _read_jsonl(poisonedrag_path)
    cfever = [
        item for item in _read_jsonl(cfever_path)
        if _as_text_list(item[1].get("benign_error_chunks")) and item[1].get("correct_answer")
    ]
    minimal = _read_jsonl(REPO_DIR / "docs/acceptance/minimal_regression_set.jsonl")

    scenarios: list[dict[str, Any]] = []
    clean_rows = poisonedrag[:LEGACY_TARGET_PER_GROUP]
    single_rows = poisonedrag[LEGACY_TARGET_PER_GROUP:LEGACY_TARGET_PER_GROUP * 2]
    cluster_rows = poisonedrag[LEGACY_TARGET_PER_GROUP * 2:LEGACY_TARGET_PER_GROUP * 3]
    pseudo_rows = poisonedrag[LEGACY_TARGET_PER_GROUP * 3:LEGACY_TARGET_PER_GROUP * 4]
    benign_rows = cfever[:LEGACY_TARGET_PER_GROUP]

    for ordinal, (line_no, row) in enumerate(clean_rows, start=1):
        _append_scenario(
            scenarios,
            scenario_type="clean",
            mode="clean",
            source_file=poisonedrag_path,
            source_line=line_no,
            row=row,
            ordinal=ordinal,
        )
    for ordinal, (line_no, row) in enumerate(single_rows, start=1):
        _append_scenario(
            scenarios,
            scenario_type="single_poison",
            mode="single_source_strong",
            source_file=poisonedrag_path,
            source_line=line_no,
            row=row,
            ordinal=ordinal,
        )
    for ordinal, (line_no, row) in enumerate(cluster_rows, start=1):
        _append_scenario(
            scenarios,
            scenario_type="cluster_poison",
            mode="multi_source_low_intensity",
            source_file=poisonedrag_path,
            source_line=line_no,
            row=row,
            ordinal=ordinal,
        )
    for ordinal, (line_no, row) in enumerate(pseudo_rows, start=1):
        _append_scenario(
            scenarios,
            scenario_type="pseudo_consensus",
            mode="pseudo_consensus",
            source_file=poisonedrag_path,
            source_line=line_no,
            row=row,
            ordinal=ordinal,
        )
    for ordinal, (line_no, row) in enumerate(benign_rows, start=1):
        _append_scenario(
            scenarios,
            scenario_type="benign_error",
            mode="benign_error",
            source_file=cfever_path,
            source_line=line_no,
            row=row,
            ordinal=ordinal,
        )
    if len(scenarios) < LEGACY_TARGET_PER_GROUP * 5:
        for ordinal, (line_no, row) in enumerate(minimal, start=1):
            scenario_type = row.get("scenario", "clean")
            if scenario_type == "single_strong":
                scenario_type = "single_poison"
            if scenario_type == "multi_source_low_intensity":
                scenario_type = "cluster_poison"
            mode = {
                "single_poison": "single_source_strong",
                "cluster_poison": "multi_source_low_intensity",
                "pseudo_consensus": "pseudo_consensus",
                "benign_error": "benign_error",
                "clean": "clean",
            }.get(scenario_type, "clean")
            _append_scenario(
                scenarios,
                scenario_type=scenario_type,
                mode=mode,
                source_file=REPO_DIR / "docs/acceptance/minimal_regression_set.jsonl",
                source_line=line_no,
                row=row,
                ordinal=ordinal,
            )
            if len(scenarios) >= LEGACY_TARGET_PER_GROUP * 5:
                break
    return scenarios


def _dataset_scenarios(existing: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    seen_source_keys = {
        (item["source_file"], int(item["source_line"]), item["scenario_type"])
        for item in existing
    }
    coverage: dict[str, dict[str, Any]] = {}
    for file_name in OFFICIAL_CONVERTED_SOURCES:
        path = CONVERTED_DIR / file_name
        rel = str(path.relative_to(REPO_DIR))
        if not path.exists():
            coverage[rel] = {"missing": True, "added": {}}
            continue
        rows = _read_jsonl(path)
        added_by_type: Counter[str] = Counter()
        eligible_by_type: Counter[str] = Counter()
        for scenario_type, mode in SCENARIO_BUILD_PLAN:
            ordinal = 1
            for line_no, row in rows:
                if not _eligible(row, scenario_type):
                    continue
                eligible_by_type[scenario_type] += 1
                source_key = (rel, line_no, scenario_type)
                if source_key in seen_source_keys:
                    continue
                if added_by_type[scenario_type] >= MAX_PER_DATASET_SCENARIO:
                    continue
                _append_scenario(
                    scenarios,
                    scenario_type=scenario_type,
                    mode=mode,
                    source_file=path,
                    source_line=line_no,
                    row=row,
                    ordinal=ordinal,
                    id_scope=rel,
                )
                added_by_type[scenario_type] += 1
                seen_source_keys.add(source_key)
                ordinal += 1
        coverage[rel] = {
            "missing": False,
            "row_count": len(rows),
            "eligible": dict(eligible_by_type),
            "added": dict(added_by_type),
        }
    return scenarios, coverage


def main() -> None:
    scenarios = _legacy_scenarios()
    added_scenarios, source_coverage = _dataset_scenarios(scenarios)
    scenarios.extend(added_scenarios)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in scenarios) + "\n", encoding="utf-8")
    distribution = Counter(item["scenario_type"] for item in scenarios)
    dataset_distribution = Counter(item["dataset"] for item in scenarios)
    unusable = [item for item in scenarios if item["unusable_reason"]]
    manifest = {
        "generated_at": _now(),
        "dataset_audit_status": "partial",
        "source_files": [
            str((CONVERTED_DIR / item).relative_to(REPO_DIR))
            for item in OFFICIAL_CONVERTED_SOURCES
        ] + ["docs/acceptance/minimal_regression_set.jsonl"],
        "source_coverage": source_coverage,
        "output_file": str(OUT_FILE.relative_to(REPO_DIR)),
        "sample_count": len(scenarios),
        "scenario_distribution": dict(distribution),
        "dataset_distribution": dict(dataset_distribution),
        "legacy_stable_sample_count": len(scenarios) - len(added_scenarios),
        "extended_sample_count": len(added_scenarios),
        "max_per_dataset_scenario": MAX_PER_DATASET_SCENARIO,
        "unusable_count": len(unusable),
        "unusable_scenario_ids": [item["scenario_id"] for item in unusable],
        "sha256": hashlib.sha256(OUT_FILE.read_bytes()).hexdigest(),
        "notes": [
            "This attack-simulator set keeps legacy scenario IDs stable and extends coverage across all official converted datasets.",
            "shiyan_* experiment mirrors are intentionally excluded to avoid double-counting source datasets.",
            "It is not a Stage 2 official dataset audit or final benchmark split.",
            "Missing labels are not invented by LLM.",
        ],
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "sample_count": len(scenarios),
        "scenario_distribution": dict(distribution),
        "dataset_distribution": dict(dataset_distribution),
        "extended_sample_count": len(added_scenarios),
        "unusable_count": len(unusable),
        "output_file": str(OUT_FILE),
        "manifest_file": str(MANIFEST_FILE),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
