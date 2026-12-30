"""Heading-aware document loading and overlapping chunking."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    source: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _chunk_id(doc_id: str, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc_id}\0{index}\0{text}".encode()).hexdigest()[:10]
    return f"{doc_id}#{index}-{digest}"


def split_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    """Split on paragraph/sentence boundaries, then hard-wrap long pieces."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    overlap = max(0, min(overlap, max_chars // 2))
    pieces: list[str] = []
    buf = ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        # Hard-wrap paragraphs longer than the budget.
        while len(para) > max_chars:
            head, para = para[:max_chars], para[max_chars - overlap :]
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(head)
        if buf and len(buf) + 2 + len(para) > max_chars:
            pieces.append(buf)
            tail = buf[-overlap:] if overlap else ""
            buf = (tail + "\n\n" + para).strip() if tail else para
        else:
            buf = (buf + "\n\n" + para).strip() if buf else para
    if buf:
        pieces.append(buf)
    return pieces


def chunk_document(
    doc_id: str,
    title: str,
    text: str,
    source: str = "",
    max_chars: int = 800,
    overlap: int = 120,
) -> list[Chunk]:
    """Split a Markdown/plain document, tracking the nearest heading."""
    sections: list[tuple[str, str]] = []
    heading, lines = "", []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            if lines:
                sections.append((heading, "\n".join(lines)))
            heading = line.lstrip("# ").strip()
            lines = []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))

    chunks: list[Chunk] = []
    for heading, body in sections:
        for piece in split_text(body, max_chars, overlap):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(doc_id, idx, piece),
                    doc_id=doc_id,
                    title=title,
                    heading=heading,
                    text=piece,
                    source=source,
                )
            )
    return chunks


def load_corpus(path: str | Path, max_chars: int = 800, overlap: int = 120) -> list[Chunk]:
    """Load .md/.txt files from a directory, or a .jsonl file of documents.

    JSONL rows: {"id": ..., "title": ..., "text": ...} (id/title optional).
    """
    path = Path(path)
    chunks: list[Chunk] = []
    if path.is_file() and path.suffix == ".jsonl":
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            chunks.extend(
                chunk_document(
                    doc_id=str(row.get("id", f"doc{i}")),
                    title=str(row.get("title", row.get("id", f"doc{i}"))),
                    text=str(row["text"]),
                    source=str(path),
                    max_chars=max_chars,
                    overlap=overlap,
                )
            )
        return chunks
    files = [path] if path.is_file() else sorted(
        p for p in path.rglob("*") if p.suffix.lower() in {".md", ".txt"}
    )
    for f in files:
        text = f.read_text(encoding="utf-8")
        title = next(
            (ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")),
            f.stem,
        )
        chunks.extend(
            chunk_document(f.stem, title, text, str(f), max_chars, overlap)
        )
    return chunks
