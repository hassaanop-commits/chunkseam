"""Measure what a set of chunks does to evidence spans and document structure."""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from .align import Chunk, Evidence, LoadIssues
from .structure import KINDS, Block, find_blocks

CUT = "┃"  # marker drawn where a chunk boundary falls


@dataclass
class SpanResult:
    qid: str
    doc_id: str
    start: int
    end: int
    contained: bool
    fragments: int | None      # fewest chunks that together cover the span; None = gap
    best_share: float          # largest fraction of the span inside a single chunk
    missing_chars: int         # span characters that are in no chunk at all
    dilution: float | None     # span length / length of the smallest chunk that contains it
    cut_at: list[int] = field(default_factory=list)  # chunk boundaries inside the span
    kind: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BlockStats:
    total: int = 0
    split: int = 0
    oversize: int = 0  # longer than the longest chunk: no chunker could keep it whole

    @property
    def split_rate(self) -> float:
        n = self.total - self.oversize
        return self.split / n if n else 0.0


@dataclass
class Report:
    n_docs: int
    n_chunks: int
    n_evidence: int
    containment: float           # share of evidence spans fully inside one chunk
    mean_best_share: float
    mean_fragments: float | None
    uncovered: float             # share of evidence spans with characters in no chunk
    median_dilution: float | None
    chunk_len_median: float
    chunk_len_max: int
    redundancy: float            # chunk characters / distinct document characters covered
    doc_coverage: float          # non-space document characters inside some chunk
    blocks: dict[str, BlockStats]
    orphan_headings: int
    headings: int
    spans: list[SpanResult]
    issues: LoadIssues

    @property
    def structural_split_rate(self) -> float:
        tot = sum(b.total - b.oversize for k, b in self.blocks.items() if k != "sentence")
        spl = sum(b.split for k, b in self.blocks.items() if k != "sentence")
        return spl / tot if tot else 0.0

    def containment_by_kind(self) -> dict[str, tuple[int, int]]:
        """kind -> (contained, total) for evidence that carries a kind label."""
        out: dict[str, list[int]] = {}
        for s in self.spans:
            if s.kind:
                c = out.setdefault(s.kind, [0, 0])
                c[0] += s.contained
                c[1] += 1
        return {k: (v[0], v[1]) for k, v in out.items()}

    def failures(self) -> list[SpanResult]:
        return [s for s in self.spans if not s.contained]

    def to_dict(self) -> dict:
        d = {
            k: getattr(self, k)
            for k in (
                "n_docs", "n_chunks", "n_evidence", "containment", "mean_best_share",
                "mean_fragments", "uncovered", "median_dilution", "chunk_len_median",
                "chunk_len_max", "redundancy", "doc_coverage", "orphan_headings", "headings",
            )
        }
        d["structural_split_rate"] = self.structural_split_rate
        d["blocks"] = {
            k: {"total": v.total, "split": v.split, "oversize": v.oversize, "split_rate": v.split_rate}
            for k, v in self.blocks.items()
        }
        d["containment_by_kind"] = {k: {"contained": c, "total": t} for k, (c, t) in self.containment_by_kind().items()}
        d["spans"] = [s.to_dict() for s in self.spans]
        d["issues"] = asdict(self.issues)
        return d


def _min_cover(s: int, e: int, chunks: list[Chunk], text: str) -> int | None:
    """Fewest chunks whose union covers the non-space characters of [s, e)
    (greedy interval cover). None if some character is in no chunk."""
    cand = sorted((c for c in chunks if c.end > s and c.start < e), key=lambda c: c.start)
    pos, used, i = s, 0, 0
    while pos < e:
        if text[pos].isspace():  # chunkers strip whitespace at their edges
            pos += 1
            continue
        reach = pos
        while i < len(cand) and cand[i].start <= pos:
            reach = max(reach, cand[i].end)
            i += 1
        if reach <= pos:
            return None
        pos, used = reach, used + 1
    return used


def _covered_mask(n: int, chunks: list[Chunk]) -> bytearray:
    diff = [0] * (n + 1)
    for c in chunks:
        a, b = max(0, c.start), min(n, c.end)
        if b > a:
            diff[a] += 1
            diff[b] -= 1
    mask = bytearray(n)
    run = 0
    for i in range(n):
        run += diff[i]
        mask[i] = 1 if run > 0 else 0
    return mask


def score_span(ev: Evidence, chunks: list[Chunk], text: str, mask: bytearray | None = None) -> SpanResult:
    s, e = ev.start, ev.end
    length = max(1, e - s)
    containing = [c for c in chunks if c.start <= s and c.end >= e]
    best = 0
    for c in chunks:
        ov = min(e, c.end) - max(s, c.start)
        if ov > best:
            best = ov
    if mask is not None:
        missing = sum(1 for i in range(s, e) if not mask[i] and not text[i].isspace())
    else:
        missing = 0
    cuts = sorted({b for c in chunks for b in (c.start, c.end) if s < b < e})
    dil = (length / min(len(c) for c in containing)) if containing else None
    return SpanResult(
        qid=ev.qid,
        doc_id=ev.doc_id,
        start=s,
        end=e,
        contained=bool(containing),
        fragments=1 if containing else _min_cover(s, e, chunks, text),
        best_share=min(1.0, best / length),
        missing_chars=missing,
        dilution=dil,
        cut_at=cuts,
        kind=ev.kind,
    )


def block_status(block: Block, chunks: list[Chunk], longest: int) -> str:
    """'whole', 'split', 'oversize' or 'untouched' (no chunk overlaps it)."""
    if len(block) > longest:
        return "oversize"
    touching = [c for c in chunks if c.end > block.start and c.start < block.end]
    if not touching:
        return "untouched"
    if any(c.start <= block.start and c.end >= block.end for c in touching):
        return "whole"
    return "split"


def audit(
    docs: dict[str, str],
    chunks: list[Chunk],
    evidence: list[Evidence] | None = None,
    issues: LoadIssues | None = None,
    *,
    sentences: bool = True,
) -> Report:
    evidence = evidence or []
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_doc[c.doc_id].append(c)
    for lst in by_doc.values():
        lst.sort(key=lambda c: (c.start, c.end))

    lengths = [len(c) for c in chunks]
    longest = max(lengths) if lengths else 0

    masks: dict[str, bytearray] = {}
    covered = nonspace = 0
    for doc_id, text in docs.items():
        m = _covered_mask(len(text), by_doc.get(doc_id, []))
        masks[doc_id] = m
        for i, ch in enumerate(text):
            if not ch.isspace():
                nonspace += 1
                covered += m[i]
    distinct = sum(sum(m) for m in masks.values())

    spans = [score_span(ev, by_doc.get(ev.doc_id, []), docs[ev.doc_id], masks.get(ev.doc_id)) for ev in evidence]

    blocks = {k: BlockStats() for k in KINDS}
    orphans = headings = 0
    for doc_id, text in docs.items():
        dchunks = by_doc.get(doc_id, [])
        if not dchunks:
            continue
        found = find_blocks(text, with_sentences=sentences)
        for idx, b in enumerate(found):
            st = block_status(b, dchunks, longest)
            if st == "untouched":
                continue
            bs = blocks[b.kind]
            bs.total += 1
            if st == "oversize":
                bs.oversize += 1
            elif st == "split":
                bs.split += 1
            if b.kind == "heading":
                headings += 1
                nxt = next((x for x in found[idx + 1 :] if x.start >= b.end and x.kind != "sentence"), None)
                if nxt is not None and nxt.kind != "heading":
                    # orphaned: no chunk holds the heading together with the start of its body
                    if not any(c.start <= b.start and c.end > nxt.start for c in dchunks):
                        orphans += 1

    frags = [s.fragments for s in spans if s.fragments is not None]
    dils = [s.dilution for s in spans if s.dilution is not None]
    n = len(spans)
    return Report(
        n_docs=len(docs),
        n_chunks=len(chunks),
        n_evidence=n,
        containment=sum(s.contained for s in spans) / n if n else 0.0,
        mean_best_share=sum(s.best_share for s in spans) / n if n else 0.0,
        mean_fragments=sum(frags) / len(frags) if frags else None,
        uncovered=sum(1 for s in spans if s.missing_chars) / n if n else 0.0,
        median_dilution=statistics.median(dils) if dils else None,
        chunk_len_median=statistics.median(lengths) if lengths else 0.0,
        chunk_len_max=longest,
        redundancy=(sum(lengths) / distinct) if distinct else 0.0,
        doc_coverage=covered / nonspace if nonspace else 0.0,
        blocks=blocks,
        orphan_headings=orphans,
        headings=headings,
        spans=spans,
        issues=issues or LoadIssues(),
    )


def show_cut(doc: str, span: SpanResult, context: int = 40, around: int = 45) -> str:
    """One line showing the evidence span in ``[...]`` with each chunk
    boundary inside it drawn as a bar. Long spans are shortened around
    the cuts so the bars always stay visible."""
    s, e = span.start, span.end
    marks = [b for b in span.cut_at if s < b < e]

    def flat(t: str) -> str:
        return " ".join(t.split())

    pieces, pos = [], s
    for b in marks:
        seg = doc[pos:b]
        if pos == s:
            seg = seg if len(seg) <= 2 * around else seg[:around] + " … " + seg[-around:]
        elif len(seg) > 2 * around:
            seg = seg[:around] + " … " + seg[-around:]
        seg = flat(seg)
        if seg or not pieces or pieces[-1] != CUT:  # a whitespace gap between two chunks is one cut
            pieces.append(seg)
            pieces.append(CUT)
        pos = b
    tail = doc[pos:e]
    if len(tail) > 2 * around:
        tail = tail[:around] + " … " + tail[-around:]
    pieces.append(flat(tail))
    pre = flat(doc[max(0, s - context) : s])
    post = flat(doc[e : e + context])
    return f"{'…' if s > context else ''}{pre} [{''.join(pieces)}] {post}{'…' if e + context < len(doc) else ''}"
