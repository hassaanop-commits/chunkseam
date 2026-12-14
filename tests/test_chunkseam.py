import json
import sys
from pathlib import Path

import pytest

from chunkseam import (
    Chunk,
    Evidence,
    audit,
    find_blocks,
    fixed_chunks,
    load_chunks,
    load_docs,
    load_evidence,
    locate,
    markdown_chunks,
    recursive_chunks,
    show_cut,
)
from chunkseam.cli import main
from chunkseam.structure import sentences

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
from make_corpus import write_corpus  # noqa: E402


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    docs, ev = write_corpus(tmp_path_factory.mktemp("corpus"))
    return str(docs), str(ev)

DOC = """# Title

## Refunds

Refunds are issued within 14 days. The window starts at delivery, not at purchase. Contact support for exceptions.

| Plan | Limit |
|---|---|
| Free | 60 |
| Pro | 600 |

```python
print("hello")
x = 1
```

- first item
- second item
  continues here

## Next

Body of the next section.
"""


def kinds(text):
    return [b.kind for b in find_blocks(text, with_sentences=False)]


def test_blocks_found():
    assert kinds(DOC) == ["heading", "heading", "paragraph", "table", "code", "list_item", "list_item", "heading", "paragraph"]
    code = [b for b in find_blocks(DOC) if b.kind == "code"][0]
    assert DOC[code.start : code.end].startswith("```python") and DOC[code.start : code.end].endswith("```")
    item = [b for b in find_blocks(DOC) if b.kind == "list_item"][1]
    assert DOC[item.start : item.end].endswith("continues here")


def test_heading_inside_code_is_not_a_heading():
    text = "```bash\n# not a heading\necho hi\n```\n"
    assert kinds(text) == ["code"]


def test_sentences_skip_abbreviations_and_decimals():
    t = "Use e.g. the v2 API. The rate is 3.5 per second. Dr. Smith agrees!"
    got = [t[b.start : b.end] for b in sentences(t, 0, len(t))]
    assert got == ["Use e.g. the v2 API.", "The rate is 3.5 per second.", "Dr. Smith agrees!"]


@pytest.mark.parametrize("unit", ["chars", "words"])
@pytest.mark.parametrize("fn", [fixed_chunks, recursive_chunks, markdown_chunks])
def test_chunkers_cover_all_text_and_respect_size(fn, unit):
    size = 120 if unit == "chars" else 20
    spans = fn(DOC, size, 0, unit)
    assert spans and all(0 <= s < e <= len(DOC) for s, e in spans)
    covered = set()
    for s, e in spans:
        covered.update(range(s, e))
    assert all(i in covered for i, ch in enumerate(DOC) if not ch.isspace())
    if unit == "chars":
        assert max(e - s for s, e in spans) <= size


def test_markdown_chunks_never_cross_sections():
    spans = markdown_chunks(DOC, 2000)
    assert [DOC[s:e].splitlines()[0] for s, e in spans] == ["# Title", "## Refunds", "## Next"]


def test_overlap_validation():
    with pytest.raises(ValueError):
        fixed_chunks(DOC, 100, 100)


def test_locate_exact_and_whitespace_insensitive():
    s, e, n = locate(DOC, "Refunds are issued within 14 days.")
    assert DOC[s:e] == "Refunds are issued within 14 days." and n == 1
    hit = locate(DOC, "- second item continues   here")
    assert hit and DOC[hit[0] : hit[1]] == "- second item\n  continues here"
    assert locate(DOC, "not in the document") is None


def _ev(text, qid="q"):
    s, e, _ = locate(DOC, text)
    return Evidence(qid, "d", s, e, text)


def test_audit_counts_contained_and_split_evidence():
    passage = "The window starts at delivery, not at purchase."
    ev = _ev(passage)
    cut = ev.start + 10
    chunks = [Chunk("d", 0, cut), Chunk("d", cut, len(DOC))]
    r = audit({"d": DOC}, chunks, [ev])
    sp = r.spans[0]
    assert not sp.contained and sp.fragments == 2 and sp.cut_at == [cut]
    assert abs(sp.best_share - (len(passage) - 10) / len(passage)) < 1e-9
    assert "┃" in show_cut(DOC, sp)
    assert r.containment == 0.0

    r2 = audit({"d": DOC}, [Chunk("d", 0, len(DOC))], [ev])
    assert r2.containment == 1.0 and r2.spans[0].dilution == pytest.approx(len(passage) / len(DOC))


def test_gap_reported_when_text_is_dropped():
    ev = _ev("Contact support for exceptions.")
    chunks = [Chunk("d", 0, ev.start + 3), Chunk("d", ev.start + 8, len(DOC))]
    sp = audit({"d": DOC}, chunks, [ev]).spans[0]
    assert sp.fragments is None and sp.missing_chars == 4  # "tact" (the space does not count)


def test_whitespace_between_chunks_is_not_a_gap():
    ev = _ev("Contact support for exceptions.")
    mid = ev.start + len("Contact")
    chunks = [Chunk("d", 0, mid), Chunk("d", mid + 1, len(DOC))]  # the space is in neither
    sp = audit({"d": DOC}, chunks, [ev]).spans[0]
    assert sp.fragments == 2 and sp.missing_chars == 0


def test_structure_split_and_orphan_heading():
    table = [b for b in find_blocks(DOC) if b.kind == "table"][0]
    refunds_h = DOC.index("## Refunds")
    body = DOC.index("Refunds are issued")
    cut_in_table = table.start + 15
    chunks = [Chunk("d", 0, body - 2), Chunk("d", body, cut_in_table), Chunk("d", cut_in_table, len(DOC))]
    r = audit({"d": DOC}, chunks)
    assert r.blocks["table"].split == 1
    assert r.orphan_headings >= 1  # "## Refunds" ends up without its body
    assert refunds_h < body

    whole = audit({"d": DOC}, [Chunk("d", 0, len(DOC))])
    assert whole.structural_split_rate == 0 and whole.orphan_headings == 0


def test_oversize_blocks_are_not_blamed():
    text = "A" * 50 + "\n\nshort\n"
    r = audit({"d": text}, [Chunk("d", 0, 25), Chunk("d", 25, 50), Chunk("d", 52, 57)])
    assert r.blocks["paragraph"].oversize == 1 and r.blocks["paragraph"].split == 0


def test_load_langchain_dump_and_evidence(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(DOC, encoding="utf-8")
    docs = load_docs(tmp_path / "docs")
    lc = tmp_path / "chunks.jsonl"
    with open(lc, "w") as f:
        for s, e in recursive_chunks(DOC, 150, 40):
            f.write(json.dumps({"page_content": " ".join(DOC[s:e].split()), "metadata": {"source": "/abs/path/docs/a.md"}}) + "\n")
    chunks = load_chunks(lc, docs)
    assert chunks and all(c.doc_id == "a.md" for c in chunks)
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)  # overlapping chunks resolve in order

    evp = tmp_path / "ev.jsonl"
    evp.write_text(json.dumps({"qid": "q1", "text": "| Pro | 600 |"}) + "\n", encoding="utf-8")
    ev = load_evidence(evp, docs)
    assert ev[0].doc_id == "a.md" and DOC[ev[0].start : ev[0].end] == "| Pro | 600 |"


def test_cli_on_examples(corpus, capsys):
    docs, ev = corpus
    assert main(["audit", "--docs", docs, "--evidence", ev, "--chunker", "markdown", "--size", "512", "--overlap", "128", "--min-containment", "0.99"]) == 0
    assert "contained in one chunk" in capsys.readouterr().out
    assert main(["audit", "--docs", docs, "--evidence", ev, "--chunker", "fixed", "--size", "512", "--min-containment", "0.9"]) == 1
    capsys.readouterr()
    assert main(["sweep", "--docs", docs, "--evidence", ev, "--sizes", "256,512", "--overlaps", "0", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 6 and any(r["pareto"] for r in rows)


def test_cli_chunk_then_audit_roundtrip(corpus, tmp_path, capsys):
    docs = corpus[0]
    assert main(["chunk", "--docs", docs, "--chunker", "recursive", "--size", "400"]) == 0
    out = tmp_path / "c.jsonl"
    out.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["audit", "--docs", docs, "--chunks", str(out), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["n_chunks"] > 0 and rep["doc_coverage"] == 1.0


def test_cli_bad_input_returns_2(tmp_path, capsys):
    assert main(["audit", "--docs", str(tmp_path / "missing"), "--chunker", "fixed"]) == 2
