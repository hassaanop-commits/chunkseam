"""Render audit and sweep results as text or markdown."""

from __future__ import annotations

from .audit import Report, show_cut
from .sweep import SweepRow


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def render_audit(report: Report, docs: dict[str, str], *, show: int = 10) -> str:
    r = report
    L = ["# chunkseam audit", ""]
    L.append(f"{r.n_docs} documents, {r.n_chunks} chunks (median {r.chunk_len_median:.0f} chars, max {r.chunk_len_max}), {r.n_evidence} evidence spans")
    L.append("")
    if r.n_evidence:
        L += [
            "## Evidence",
            "",
            "| metric | value |",
            "|---|---|",
            f"| contained in one chunk | **{_pct(r.containment)}** |",
            f"| mean share inside the best single chunk | {_pct(r.mean_best_share)} |",
            f"| mean chunks needed to cover a span | {_num(r.mean_fragments)} |",
            f"| spans with text in no chunk | {_pct(r.uncovered)} |",
            f"| median evidence share of its chunk | {_pct(r.median_dilution)} |",
            "",
        ]
        by_kind = r.containment_by_kind()
        if len(by_kind) > 1:
            L += ["| evidence kind | contained |", "|---|---|"]
            for k, (c, t) in sorted(by_kind.items(), key=lambda kv: kv[1][0] / kv[1][1]):
                L.append(f"| {k} | {c}/{t} ({_pct(c / t)}) |")
            L.append("")
    L += ["## Structure", "", "| block | seen | split | split rate | longer than any chunk |", "|---|---|---|---|---|"]
    for kind, b in r.blocks.items():
        if b.total:
            L.append(f"| {kind} | {b.total} | {b.split} | {_pct(b.split_rate)} | {b.oversize} |")
    L.append("")
    L.append(f"Structural split rate (code, tables, list items, headings, paragraphs): **{_pct(r.structural_split_rate)}**")
    if r.headings:
        L.append(f"Orphaned headings (never in a chunk with their own body): **{r.orphan_headings}** of {r.headings}")
    L.append("")
    L += ["## Index", "", f"- redundancy (chunk chars / distinct chars covered): {r.redundancy:.2f}", f"- document coverage (non-space chars in some chunk): {_pct(r.doc_coverage)}", ""]

    fails = r.failures()
    if fails and show:
        L += [f"## Split evidence ({len(fails)})", "", f"`{'┃'}` marks a chunk boundary inside the span `[...]`.", ""]
        fails = sorted(fails, key=lambda s: s.best_share)
        for s in fails[:show]:
            frag = "gap" if s.fragments is None else f"{s.fragments} chunks"
            L.append(f"- **{s.qid}** `{s.doc_id}` best single chunk {_pct(s.best_share)}, {frag}")
            L.append(f"  > {show_cut(docs[s.doc_id], s)}")
        if len(fails) > show:
            L.append(f"- … {len(fails) - show} more (use --show or --json)")
        L.append("")

    iss = r.issues
    notes = []
    if iss.unlocated_chunks:
        notes.append(f"{len(iss.unlocated_chunks)} chunks could not be found in their document (e.g. {iss.unlocated_chunks[0]})")
    if iss.unlocated_evidence:
        notes.append(f"{len(iss.unlocated_evidence)} evidence spans could not be found (e.g. {iss.unlocated_evidence[0]})")
    if iss.ambiguous_evidence:
        notes.append(f"{len(iss.ambiguous_evidence)} evidence texts occur more than once; the first occurrence was used (e.g. {iss.ambiguous_evidence[0]})")
    if iss.unknown_docs:
        notes.append(f"{len(iss.unknown_docs)} records name a document that is not in --docs (e.g. {iss.unknown_docs[0]})")
    if notes:
        L += ["## Warnings", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(L)


def render_sweep(rows: list[SweepRow]) -> str:
    if not rows:
        return "no configurations to compare"
    unit = rows[0].unit
    L = [
        "# chunkseam sweep",
        "",
        f"size and overlap in {unit}. ★ = best containment for its chunk length (Pareto front).",
        "",
        "| | chunker | size | overlap | contained | chunks/span | structural splits | sentence splits | orphan headings | median chunk (chars) | chunks | redundancy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (x.report.chunk_len_median, -x.report.containment)):
        p = r.report
        L.append(
            f"| {'★' if r.pareto else ''} | {r.chunker} | {r.size} | {r.overlap} | {_pct(p.containment)} | {_num(p.mean_fragments)} "
            f"| {_pct(p.structural_split_rate)} | {_pct(p.blocks['sentence'].split_rate)} | {p.orphan_headings} "
            f"| {p.chunk_len_median:.0f} | {p.n_chunks} | {p.redundancy:.2f} |"
        )
    return "\n".join(L)
