"""Command line interface: ``chunkseam audit | sweep | chunk``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .align import LoadIssues, load_chunks, load_docs, load_evidence
from .audit import audit
from .chunkers import CHUNKERS, UNITS, make_chunks
from .report import render_audit, render_sweep
from .sweep import sweep


def _ints(s: str) -> list[int]:
    try:
        return [int(x) for x in s.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {s!r}") from None


def _names(s: str) -> list[str]:
    names = [x.strip() for x in s.split(",") if x.strip()]
    bad = [n for n in names if n not in CHUNKERS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown chunker {bad[0]!r}; choose from {', '.join(CHUNKERS)}")
    return names


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chunkseam",
        description="Find where your RAG chunker cuts the evidence your questions need.",
    )
    p.add_argument("--version", action="version", version=f"chunkseam {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="audit chunks you already produced")
    a.add_argument("--docs", required=True, help="directory of .md/.txt files, or JSONL with doc_id and text")
    a.add_argument("--chunks", help="JSONL of chunks (offsets or text; LangChain Document dumps work)")
    a.add_argument("--chunker", choices=CHUNKERS, help="instead of --chunks, chunk with a built-in chunker")
    a.add_argument("--size", type=int, default=1000)
    a.add_argument("--overlap", type=int, default=0)
    a.add_argument("--unit", choices=UNITS, default="chars")
    a.add_argument("--evidence", help="JSONL of gold evidence spans (text or offsets)")
    a.add_argument("--show", type=int, default=10, help="how many split spans to print (default 10)")
    a.add_argument("--json", action="store_true", help="print the full report as JSON")
    a.add_argument("--min-containment", type=float, help="exit 1 if containment is below this (0-1)")
    a.add_argument("--max-structural-split", type=float, help="exit 1 if the structural split rate is above this (0-1)")

    s = sub.add_parser("sweep", help="compare built-in chunker configurations")
    s.add_argument("--docs", required=True)
    s.add_argument("--evidence", required=True)
    s.add_argument("--chunkers", type=_names, default=list(CHUNKERS))
    s.add_argument("--sizes", type=_ints, default=[256, 512, 1024, 2048])
    s.add_argument("--overlaps", type=_ints, default=[0, 128])
    s.add_argument("--unit", choices=UNITS, default="chars")
    s.add_argument("--json", action="store_true")

    c = sub.add_parser("chunk", help="write built-in chunks as JSONL (doc_id, start, end, text)")
    c.add_argument("--docs", required=True)
    c.add_argument("--chunker", choices=CHUNKERS, default="recursive")
    c.add_argument("--size", type=int, default=1000)
    c.add_argument("--overlap", type=int, default=0)
    c.add_argument("--unit", choices=UNITS, default="chars")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"chunkseam: error: {e}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    docs = load_docs(args.docs)
    issues = LoadIssues()

    if args.cmd == "chunk":
        for doc_id, text in docs.items():
            for st, en in make_chunks(text, args.chunker, args.size, args.overlap, args.unit):
                print(json.dumps({"doc_id": doc_id, "start": st, "end": en, "text": text[st:en]}, ensure_ascii=False))
        return 0

    evidence = load_evidence(args.evidence, docs, issues) if args.evidence else []

    if args.cmd == "sweep":
        rows = sweep(docs, evidence, args.chunkers, args.sizes, args.overlaps, args.unit)
        if args.json:
            print(json.dumps([r.to_dict() for r in rows], indent=2))
        else:
            print(render_sweep(rows))
        return 0

    if bool(args.chunks) == bool(args.chunker):
        raise ValueError("give exactly one of --chunks or --chunker")
    if args.chunks:
        chunks = load_chunks(args.chunks, docs, issues)
    else:
        from .sweep import chunk_corpus

        chunks = chunk_corpus(docs, args.chunker, args.size, args.overlap, args.unit)
    if not chunks:
        raise ValueError("no chunks could be placed in the documents")
    report = audit(docs, chunks, evidence, issues)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(render_audit(report, docs, show=args.show))

    failed = []
    if args.min_containment is not None and evidence and report.containment < args.min_containment:
        failed.append(f"containment {report.containment:.3f} < {args.min_containment}")
    if args.max_structural_split is not None and report.structural_split_rate > args.max_structural_split:
        failed.append(f"structural split rate {report.structural_split_rate:.3f} > {args.max_structural_split}")
    for f in failed:
        print(f"chunkseam: FAIL {f}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
