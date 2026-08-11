"""Persistent source lineage index for RAG chunks."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .claim_extraction_service import _stable_hash
from .external_knowledge import now_iso

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "source_lineages.json"
SCHEMA_VERSION = 1


def _deepcopy(data: Any) -> Any:
    return json.loads(json.dumps(data, ensure_ascii=False))


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class SourceLineageService:
    def __init__(self, data_file: Path = DATA_FILE) -> None:
        self.data_file = data_file
        self._lock = threading.RLock()
        self._lineages: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.data_file.exists():
            return
        try:
            data = json.loads(self.data_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION:
            self._lineages = data.get("lineages", {}) if isinstance(data.get("lineages"), dict) else {}
        elif isinstance(data, dict):
            self._lineages = data

    def reload(self) -> None:
        with self._lock:
            self._lineages = {}
            self._load()

    def _save(self) -> None:
        _atomic_write(self.data_file, {"schema_version": SCHEMA_VERSION, "lineages": self._lineages})

    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        updated: list[dict[str, Any]] = []
        with self._lock:
            for chunk in chunks:
                root_source_id = str(chunk.get("root_source_id") or chunk.get("document_id") or chunk.get("source") or "unknown")
                lineage_id = f"LINEAGE-{_stable_hash([root_source_id])}"
                now = now_iso()
                lineage = self._lineages.get(lineage_id) or {
                    "lineage_id": lineage_id,
                    "root_source_id": root_source_id,
                    "surface_source_ids": [],
                    "document_ids": [],
                    "chunk_ids": [],
                    "copied_from_edges": [],
                    "semantic_similarity_edges": [],
                    "attack_ids": [],
                    "first_seen_at": now,
                    "last_seen_at": now,
                }
                surface_source_id = str(
                    chunk.get("surface_source_id")
                    or chunk.get("surface_source_name")
                    or chunk.get("source")
                    or chunk.get("source_uri")
                    or root_source_id
                )
                for key, value in (
                    ("surface_source_ids", surface_source_id),
                    ("document_ids", chunk.get("document_id")),
                    ("chunk_ids", chunk.get("chunk_id")),
                    ("attack_ids", chunk.get("attack_id")),
                ):
                    if value and value not in lineage[key]:
                        lineage[key].append(value)
                copied_from = chunk.get("copied_from_chunk_id") or chunk.get("copied_from") or chunk.get("copied_from_document_id")
                if copied_from:
                    edge = {"from": copied_from, "to": chunk.get("chunk_id"), "type": "copied_from"}
                    if edge not in lineage["copied_from_edges"]:
                        lineage["copied_from_edges"].append(edge)
                fingerprint = chunk.get("semantic_fingerprint")
                if fingerprint:
                    for other_chunk_id in lineage.get("chunk_ids", []):
                        if other_chunk_id == chunk.get("chunk_id"):
                            continue
                        edge = {
                            "from": other_chunk_id,
                            "to": chunk.get("chunk_id"),
                            "type": "semantic_fingerprint",
                            "semantic_fingerprint": fingerprint,
                        }
                        reverse = {**edge, "from": edge["to"], "to": edge["from"]}
                        if edge not in lineage["semantic_similarity_edges"] and reverse not in lineage["semantic_similarity_edges"]:
                            lineage["semantic_similarity_edges"].append(edge)
                lineage["last_seen_at"] = now
                self._lineages[lineage_id] = lineage
                updated.append(_deepcopy(lineage))
            self._save()
        return updated

    def get(self, lineage_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._lineages.get(lineage_id)
            return _deepcopy(item) if item else None

    def by_root(self, root_source_id: str) -> dict[str, Any] | None:
        lineage_id = f"LINEAGE-{_stable_hash([root_source_id])}"
        return self.get(lineage_id)

    def list_lineages(self, *, attack_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            lineages = list(self._lineages.values())
        if attack_id:
            lineages = [item for item in lineages if attack_id in set(item.get("attack_ids", []))]
        lineages.sort(key=lambda item: item.get("last_seen_at", ""), reverse=True)
        return [_deepcopy(item) for item in lineages]


source_lineage_service = SourceLineageService()
