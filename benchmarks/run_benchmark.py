"""Reproduce the README tables.

    python benchmarks/run_benchmark.py                 # example corpus, with evidence
    python benchmarks/run_benchmark.py path/to/docs    # any markdown folder, structure only
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from chunkseam import load_docs, load_evidence
from chunkseam.audit import audit
from chunkseam.report import render_sweep
from chunkseam.sweep import chunk_corpus, sweep

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [("fixed", 1000, 0), ("fixed", 1000, 200), ("recursive", 1000, 0), ("recursive", 1000, 200),
           ("markdown", 1000, 0), ("markdown", 1000, 200), ("recursive", 500, 0), ("markdown", 500, 0)]


def structure_table(docs_dir: str) -> str:
    docs = load_docs(docs_dir)
    n_chars = sum(len(t) for t in docs.values())
    lines = [f"{len(docs)} documents, {n_chars:,} characters", "",
             "| chunker | size/overlap (chars) | code blocks split | tables split | list items split | paragraphs split | sentences split | orphan headings | chunks |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ch, size, ov in CONFIGS:
        r = audit(docs, chunk_corpus(docs, ch, size, ov, "chars"))
        b = r.blocks

        def cell(k: str) -> str:
            x = b[k]
            n = x.total - x.oversize
            return f"{x.split}/{n} ({100 * x.split_rate:.0f}%)" if n else "-"

        lines.append(f"| {ch} | {size}/{ov} | {cell('code')} | {cell('table')} | {cell('list_item')} | {cell('paragraph')} "
                     f"| {cell('sentence')} | {r.orphan_headings}/{r.headings} | {r.n_chunks} |")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) > 1:
        print(structure_table(sys.argv[1]))
        return
    docs = load_docs(ROOT / "examples" / "docs")
    ev = load_evidence(ROOT / "examples" / "evidence.jsonl", docs)
    t = time.perf_counter()
    rows = sweep(docs, ev, ["fixed", "recursive", "markdown"], [256, 512, 1024, 2048], [0, 128])
    print(render_sweep(rows))
    print(f"\n{len(rows)} configurations, {len(docs)} documents, {len(ev)} spans in {time.perf_counter() - t:.2f} s")


if __name__ == "__main__":
    main()
