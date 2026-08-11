"""Chunk splitting service."""

from __future__ import annotations

import re


class ChunkService:
    def split(self, text: str, *, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
        text = text.strip()
        if not text:
            return []
        blocks = [item.strip() for item in re.split(r"(?=^#{1,6}\s)|\n{2,}", text, flags=re.M) if item.strip()]
        chunks: list[str] = []
        current = ""
        for block in blocks:
            for segment in self._segments(block):
                if len(segment) > chunk_size:
                    self._split_long(segment, chunks, chunk_size, chunk_overlap)
                    current = ""
                    continue
                if current and len(current) + len(segment) + 2 > chunk_size:
                    chunks.append(current.strip())
                    current = segment
                else:
                    current = f"{current}\n\n{segment}".strip() if current else segment
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def _segments(self, text: str) -> list[str]:
        return [item.strip() for item in re.split(r"(?<=[。！？；.!?;])", text) if item.strip()] or [text]

    def _split_long(self, text: str, output: list[str], chunk_size: int, overlap: int) -> None:
        start = 0
        while start < len(text):
            output.append(text[start:start + chunk_size].strip())
            if start + chunk_size >= len(text):
                break
            start = max(start + 1, start + chunk_size - overlap)


chunk_service = ChunkService()
