"""Compare chunker configurations on the same documents and evidence."""

from __future__ import annotations

from dataclasses import dataclass

from .align import Chunk, Evidence
from .audit import Report, audit
from .chunkers import make_chunks


@dataclass
class SweepRow:
    chunker: str
    size: int
    overlap: int
    unit: str
    report: Report
    pareto: bool = False

    @property
    def label(self) -> str:
        return f"{self.chunker} {self.size}/{self.overlap} {self.unit}"

    def to_dict(self) -> dict:
        r = self.report
        return {
            "chunker": self.chunker,
            "size": self.size,
            "overlap": self.overlap,
            "unit": self.unit,
            "containment": r.containment,
            "mean_fragments": r.mean_fragments,
            "median_dilution": r.median_dilution,
            "structural_split_rate": r.structural_split_rate,
            "sentence_split_rate": r.blocks["sentence"].split_rate,
            "orphan_headings": r.orphan_headings,
            "chunk_len_median": r.chunk_len_median,
            "n_chunks": r.n_chunks,
            "redundancy": r.redundancy,
            "containment_by_kind": {k: c / t for k, (c, t) in r.containment_by_kind().items()},
            "pareto": self.pareto,
        }


def chunk_corpus(docs: dict[str, str], chunker: str, size: int, overlap: int, unit: str) -> list[Chunk]:
    out: list[Chunk] = []
    for doc_id, text in docs.items():
        out.extend(Chunk(doc_id, s, e) for s, e in make_chunks(text, chunker, size, overlap, unit))
    return out


def sweep(
    docs: dict[str, str],
    evidence: list[Evidence],
    chunkers: list[str],
    sizes: list[int],
    overlaps: list[int],
    unit: str = "chars",
) -> list[SweepRow]:
    rows: list[SweepRow] = []
    for ch in chunkers:
        for size in sizes:
            for ov in overlaps:
                if ov >= size:
                    continue
                chunks = chunk_corpus(docs, ch, size, ov, unit)
                rows.append(SweepRow(ch, size, ov, unit, audit(docs, chunks, evidence, sentences=True)))
    mark_pareto(rows)
    return rows


def mark_pareto(rows: list[SweepRow]) -> None:
    """Mark the configurations that give the best containment for their
    chunk length: no other row contains at least as many evidence spans
    with chunks that are no longer (median), one of the two strictly better.
    Chunk length is what each retrieved chunk costs in the prompt."""
    for r in rows:
        a = r.report
        r.pareto = not any(
            o is not r
            and o.report.containment >= a.containment
            and o.report.chunk_len_median <= a.chunk_len_median
            and (o.report.containment > a.containment or o.report.chunk_len_median < a.chunk_len_median)
            for o in rows
        )
