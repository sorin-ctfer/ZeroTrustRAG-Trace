"""Document parsing helpers for uploaded knowledge-base files."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from ..core.exceptions import RagSecurityError


class DocumentParser:
    supported_suffixes = {"txt", "md", "json", "jsonl", "csv", "pdf", "docx"}

    def parse(self, filename: str, raw: bytes) -> dict[str, Any]:
        suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else "txt"
        if suffix not in self.supported_suffixes:
            raise RagSecurityError("DOCUMENT_PARSE_UNSUPPORTED", f"暂不支持 {suffix} 文件", filename)
        try:
            if suffix in {"txt", "md"}:
                text = raw.decode("utf-8", errors="ignore")
            elif suffix == "json":
                data = json.loads(raw.decode("utf-8", errors="ignore"))
                text = self._json_to_text(data)
            elif suffix == "jsonl":
                text = self._jsonl_to_text(raw.decode("utf-8", errors="ignore"))
            elif suffix == "csv":
                text = self._csv_to_text(raw.decode("utf-8", errors="ignore"))
            elif suffix == "pdf":
                text = self._pdf_to_text(raw)
            elif suffix == "docx":
                text = self._docx_to_text(raw)
            else:
                text = ""
        except RagSecurityError:
            raise
        except Exception as exc:
            raise RagSecurityError("DOCUMENT_PARSE_ERROR", "文件解析失败", f"{type(exc).__name__}: {exc}") from exc
        if not text.strip():
            raise RagSecurityError("DOCUMENT_PARSE_EMPTY", "文件解析结果为空", filename)
        return {
            "filename": filename,
            "suffix": suffix,
            "text": text,
            "parse_status": "parsed",
        }

    def _json_to_text(self, data: Any) -> str:
        if isinstance(data, str):
            return data
        if isinstance(data, list):
            return "\n\n".join(self._json_to_text(item) for item in data)
        if isinstance(data, dict):
            preferred = [data.get(key) for key in ("content", "text", "body", "answer", "question")]
            parts = [str(item) for item in preferred if item]
            if parts:
                return "\n".join(parts)
            return json.dumps(data, ensure_ascii=False, indent=2)
        return str(data)

    def _jsonl_to_text(self, raw: str) -> str:
        parts = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            parts.append(self._json_to_text(json.loads(line)))
        return "\n\n".join(parts)

    def _csv_to_text(self, raw: str) -> str:
        reader = csv.DictReader(io.StringIO(raw))
        rows = []
        for row in reader:
            rows.append("；".join(f"{key}: {value}" for key, value in row.items() if value))
        if rows:
            return "\n".join(rows)
        return raw

    def _pdf_to_text(self, raw: bytes) -> str:
        try:
            from pypdf import PdfReader
        except Exception as exc:
            raise RagSecurityError("DOCUMENT_PARSE_DEPENDENCY_MISSING", "缺少 PDF 解析依赖 pypdf", str(exc)) from exc
        reader = PdfReader(io.BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _docx_to_text(self, raw: bytes) -> str:
        try:
            from docx import Document
        except Exception as exc:
            raise RagSecurityError("DOCUMENT_PARSE_DEPENDENCY_MISSING", "缺少 DOCX 解析依赖 python-docx", str(exc)) from exc
        document = Document(io.BytesIO(raw))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)


document_parser = DocumentParser()
