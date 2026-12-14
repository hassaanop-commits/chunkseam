"""Load documents, chunks and evidence, and place them on character offsets.

Chunkers usually return strings, not offsets, and they often strip or
collapse whitespace. ``locate`` finds a string in a document exactly when
it can and falls back to a whitespace-insensitive match when it can't.
"""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".mdx"}
_WS = re.compile(r"\s+")


@dataclass
class Chunk:
    doc_id: str
    start: int
    end: int

    def __len__(self) -> int:
        return self.end - self.start


@dataclass
class Evidence:
    qid: str
    doc_id: str
    start: int
    end: int
    text: str = ""
    kind: str = ""  # optional label such as "table_row" or "code", reported separately

    def __len__(self) -> int:
        return self.end - self.start


@dataclass
class LoadIssues:
    unlocated_chunks: list[str] = field(default_factory=list)
    unlocated_evidence: list[str] = field(default_factory=list)
    ambiguous_evidence: list[str] = field(default_factory=list)
    unknown_docs: list[str] = field(default_factory=list)


class _Normalized:
    """Whitespace-collapsed view of a text with a map back to the original."""

    def __init__(self, text: str) -> None:
        out, idx = [], []
        prev_space = True
        for i, ch in enumerate(text):
            if ch.isspace():
                if not prev_space:
                    out.append(" ")
                    idx.append(i)
                prev_space = True
            else:
                out.append(ch)
                idx.append(i)
                prev_space = False
        self.text = "".join(out)
        self.idx = idx


_norm_cache: dict[int, tuple[str, _Normalized]] = {}


def _normalized(text: str) -> _Normalized:
    key = id(text)
    hit = _norm_cache.get(key)
    if hit is not None and hit[0] is text:
        return hit[1]
    n = _Normalized(text)
    _norm_cache[key] = (text, n)
    return n


def locate(doc: str, needle: str, start_hint: int = 0) -> tuple[int, int, int] | None:
    """Return (start, end, n_matches) of ``needle`` in ``doc`` or None.

    Searches from ``start_hint`` first so that overlapping, in-order chunks
    resolve to the right occurrence.
    """
    needle_s = needle.strip()
    if not needle_s:
        return None
    i = doc.find(needle_s, start_hint)
    if i == -1:
        i = doc.find(needle_s)
    if i != -1:
        count = 1 if doc.find(needle_s, i + 1) == -1 else 2
        return i, i + len(needle_s), count
    nd = _normalized(doc)
    nn = _WS.sub(" ", needle_s)
    hint_n = bisect.bisect_left(nd.idx, start_hint)
    j = nd.text.find(nn, hint_n)
    if j == -1:
        j = nd.text.find(nn)
    if j == -1:
        return None
    count = 1 if nd.text.find(nn, j + 1) == -1 else 2
    return nd.idx[j], nd.idx[j + len(nn) - 1] + 1, count


# ---------------------------------------------------------------- loading


def _read_jsonl(path: str | Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e.msg})") from None


def load_docs(path: str | Path) -> dict[str, str]:
    """A directory of text files (doc_id = relative path) or a JSONL file
    of ``{"doc_id": ..., "text": ...}`` records."""
    p = Path(path)
    docs: dict[str, str] = {}
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES:
                docs[f.relative_to(p).as_posix()] = f.read_text(encoding="utf-8")
    elif p.suffix.lower() in {".jsonl", ".json"}:
        for r in _read_jsonl(p):
            doc_id = r.get("doc_id") or r.get("id") or r.get("source")
            text = r.get("text") or r.get("content") or r.get("page_content")
            if doc_id is None or text is None:
                raise ValueError(f"{p}: each record needs doc_id and text")
            docs[str(doc_id)] = text
    elif p.is_file():
        docs[p.name] = p.read_text(encoding="utf-8")
    else:
        raise FileNotFoundError(path)
    if not docs:
        raise ValueError(f"no documents found in {path}")
    return docs


def _field(r: dict, *names: str):
    for name in names:
        if name in r and r[name] is not None:
            return r[name]
    meta = r.get("metadata") or {}
    for name in names:
        if name in meta and meta[name] is not None:
            return meta[name]
    return None


def _resolve_doc(doc_id, docs: dict[str, str]) -> str | None:
    if doc_id is None:
        return None
    doc_id = str(doc_id)
    if doc_id in docs:
        return doc_id
    # allow absolute or differently-rooted paths: match on suffix
    norm = doc_id.replace("\\", "/")
    hits = [d for d in docs if norm.endswith("/" + d) or norm == d or d.endswith("/" + norm)]
    return hits[0] if len(hits) == 1 else None


def load_chunks(path: str | Path, docs: dict[str, str], issues: LoadIssues | None = None) -> list[Chunk]:
    """Chunks as JSONL. Each record names its document (``doc_id``,
    ``source`` or ``metadata.source``) and gives either ``start``/``end``
    offsets or its text (``text``, ``page_content`` or ``content``).
    LangChain ``Document`` dumps work as they are."""
    issues = issues if issues is not None else LoadIssues()
    out: list[Chunk] = []
    cursor: dict[str, int] = {}
    for n, r in enumerate(_read_jsonl(path), 1):
        raw_id = _field(r, "doc_id", "source", "document_id", "file", "path")
        doc_id = _resolve_doc(raw_id, docs)
        if doc_id is None:
            issues.unknown_docs.append(str(raw_id))
            continue
        start, end = _field(r, "start", "start_index", "char_start"), _field(r, "end", "end_index", "char_end")
        text = _field(r, "text", "page_content", "content")
        if start is not None and end is None and text is not None:
            end = int(start) + len(text)
        if start is not None and end is not None:
            out.append(Chunk(doc_id, int(start), int(end)))
            continue
        if text is None:
            raise ValueError(f"{path}:{n}: chunk needs start/end or text")
        hit = locate(docs[doc_id], text, cursor.get(doc_id, 0))
        if hit is None:
            issues.unlocated_chunks.append(f"{doc_id}#{n}")
            continue
        out.append(Chunk(doc_id, hit[0], hit[1]))
        cursor[doc_id] = hit[0]
    return out


def load_evidence(path: str | Path, docs: dict[str, str], issues: LoadIssues | None = None) -> list[Evidence]:
    """Evidence spans as JSONL: ``qid`` (optional), ``doc_id`` (optional
    when the text is unique in the corpus) and ``start``/``end`` or ``text``."""
    issues = issues if issues is not None else LoadIssues()
    out: list[Evidence] = []
    for n, r in enumerate(_read_jsonl(path), 1):
        qid = str(_field(r, "qid", "id", "question_id") or f"q{n}")
        kind = str(_field(r, "kind", "type") or "")
        text = _field(r, "evidence", "text", "answer_span", "context_span")
        raw_id = _field(r, "doc_id", "source", "document_id", "file", "path")
        start, end = _field(r, "start"), _field(r, "end")
        candidates = [_resolve_doc(raw_id, docs)] if raw_id is not None else list(docs)
        candidates = [c for c in candidates if c is not None]
        if raw_id is not None and not candidates:
            issues.unknown_docs.append(str(raw_id))
            continue
        if start is not None and end is not None and len(candidates) == 1:
            d = candidates[0]
            out.append(Evidence(qid, d, int(start), int(end), docs[d][int(start) : int(end)], kind))
            continue
        if text is None:
            raise ValueError(f"{path}:{n}: evidence needs text, or start/end with doc_id")
        found = []
        for d in candidates:
            hit = locate(docs[d], text)
            if hit:
                found.append((d, hit))
        if not found:
            issues.unlocated_evidence.append(qid)
            continue
        d, (s, e, count) = found[0]
        if count > 1 or len(found) > 1:
            issues.ambiguous_evidence.append(qid)
        out.append(Evidence(qid, d, s, e, docs[d][s:e], kind))
    return out
