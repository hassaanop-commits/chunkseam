# chunkseam

**Find where your RAG chunker cuts the evidence your questions need, and which chunk size stops doing it.**

[![CI](https://github.com/hassaanop-commits/chunkseam/actions/workflows/ci.yml/badge.svg)](https://github.com/hassaanop-commits/chunkseam/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

## The problem

A retriever can only return chunks. If the passage that answers a question was split across two chunks, the best retriever in the world hands the model half of it. The other half may rank 40th or not at all. No embedding model or reranker can fix that later, and the usual end-to-end RAG evals do not tell you it happened: they show a wrong answer, not a seam.

Chunk size and overlap are usually picked by habit (`1000/200`), and the choice is then judged through the whole pipeline. Recent benchmarks find that the splitter matters a lot. A [36-strategy study](https://arxiv.org/abs/2603.06976) found paragraph-aware chunking roughly doubled ranking quality over fixed character windows ([summary](https://www.splunk.com/en_us/blog/artificial-intelligence/chunking-techniques.html)), and the best size depends on the kind of question. Yet chunking still [lacks a dedicated evaluation framework](https://arxiv.org/abs/2603.25333) that judges it on its own.

`chunkseam` checks the chunks directly. You give it your documents, your chunks (or a built-in splitter configuration) and, if you have them, the gold evidence spans from your eval set. It reports:

- **Containment.** The share of evidence spans that sit whole inside at least one chunk. This is a hard ceiling on what your retriever can ever return in one piece. It also reports how many chunks a split span needs and how much of it the best single chunk holds.
- **Structural damage.** Code blocks, tables, list items, paragraphs and sentences that are cut by a chunk boundary with no other chunk holding them whole. Blocks longer than your longest chunk are counted apart, since no chunker could keep them.
- **Orphaned headings.** Headings that never share a chunk with their own body, so the section title cannot help retrieval.
- **The seam itself.** Each split span is printed with `┃` where the boundary fell.

No embeddings, no API calls, no dependencies. A 24-configuration sweep over 137k characters takes about half a second.

## Results

### Example knowledge base, with gold evidence

`python benchmarks/make_corpus.py && python benchmarks/run_benchmark.py`. The corpus is seeded and synthetic, written to `examples/` by `benchmarks/make_corpus.py`: 32 operations-guide pages, 137k characters, with headings, prose, tables, fenced Python and numbered runbooks. It has 192 evidence spans of five kinds: single-sentence facts, 2–3 sentence passages, table rows, whole code blocks and whole runbooks. The three chunkers follow common framework behaviour (see [Chunkers](#built-in-chunkers)). An excerpt, sorted by the median chunk length, which is what each retrieved chunk costs you in the prompt:

| | chunker | size/overlap (chars) | contained | chunks per span | structural splits | orphan headings | median chunk |
|---|---|---|---|---|---|---|---|
| ★ | markdown | 512/128 | **100.0%** | 1.00 | 0.0% | 0 | 320 |
|  | markdown | 512/0 | 91.1% | 1.09 | 1.7% | 0 | 321 |
|  | recursive | 512/0 | 87.0% | 1.13 | 2.7% | 137 | 388 |
|  | recursive | 512/128 | 100.0% | 1.00 | 0.0% | 0 | 400 |
|  | fixed | 512/0 | 67.2% | 1.33 | 27.0% | 11 | 512 |
|  | recursive | 1024/0 | 93.2% | 1.07 | 1.5% | 52 | 858 |
|  | fixed | 1024/128 | 83.9% | 1.16 | 6.3% | 0 | 1024 |
|  | fixed | 1024/0 | 79.7% | 1.20 | 13.4% | 2 | 1024 |
|  | fixed | 2048/0 | 90.1% | 1.10 | 6.2% | 1 | 2048 |

★ marks the best containment for its chunk length.

- Fixed 1024-character windows lose about one evidence span in five, even though every span is far shorter than a chunk. Quadrupling to 2048 still loses one in ten. A boundary can land anywhere, so size alone does not fix it.
- A heading-aware splitter at 512/128 contains every span, with chunks a third the size of fixed 1024.
- Containment by kind shows **what** breaks. Under `recursive 1024/0`, facts, passages, table rows and runbooks are all 100% contained but **code blocks are only 59%**. The splitter's first separator is the blank line, and Python code has blank lines after its imports:

```
- 02-dispatch-3 `02-dispatch.md` best single chunk 90.9%, 2 chunks
  > …up in almost every onboarding cohort. [```python import requests┃resp = requests.post( "https://api.exampl … ```] If you are unsure…
```

- `recursive` without overlap orphans up to 137 of 295 headings (the heading is packed onto the end of the previous chunk). The heading-first `markdown` splitter orphans none at 512 and up.

### A real documentation set, structure only

No gold evidence is needed for the structural checks. Below is the FastAPI tutorial (`docs/en/docs/tutorial` at commit `37949d8`): 51 pages, 327k characters. Reproduce with `python benchmarks/run_benchmark.py path/to/fastapi/docs/en/docs/tutorial`.

| chunker | size/overlap (chars) | code blocks split | list items split | paragraphs split | orphan headings | chunks |
|---|---|---|---|---|---|---|
| fixed | 1000/0 | 15/177 (8%) | 26/447 (6%) | 215/2855 (8%) | 28/519 | 351 |
| fixed | 1000/200 | 3/177 (2%) | 0/447 (0%) | 10/2855 (0%) | 0/519 | 419 |
| recursive | 1000/0 | 2/177 (1%) | 0/447 (0%) | 0/2855 (0%) | 53/519 | 378 |
| recursive | 500/0 | 5/175 (3%) | 0/447 (0%) | 0/2855 (0%) | 122/519 | 770 |
| markdown | 1000/0 | 2/177 (1%) | 0/447 (0%) | 0/2855 (0%) | 0/519 | 622 |
| markdown | 500/0 | 4/175 (2%) | 0/447 (0%) | 0/2855 (0%) | 0/519 | 959 |

The recursive splitter keeps prose intact here. But at 500 characters with no overlap, it leaves almost a quarter of the headings (122 of 519) without their section body. That loss is invisible in any chunk-level metric.

## Install

```bash
pip install "git+https://github.com/hassaanop-commits/chunkseam.git"
# or, from a clone
pip install -e ".[dev]"
```

Python 3.10+. No runtime dependencies.

## Usage

### Audit the chunks your pipeline actually produced

Export your chunks as JSONL, one object per line. Name the document (`doc_id`, `source` or `metadata.source`) and give either offsets (`start`/`end`, or LangChain's `start_index`) or the chunk text. Text is placed back on the document by exact match first, then by a whitespace-insensitive match, in order, so overlapping chunks resolve correctly. A LangChain dump works as it is:

```python
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
with open("chunks.jsonl", "w") as f:
    for doc in splitter.split_documents(docs):  # docs loaded with metadata["source"]
        f.write(json.dumps({"page_content": doc.page_content, "metadata": doc.metadata}) + "\n")
```

```bash
chunkseam audit --docs ./kb --chunks chunks.jsonl --evidence evidence.jsonl
```

`--docs` is a folder of `.md`/`.txt`/`.rst` files (the `doc_id` is the relative path) or a JSONL file of `{"doc_id", "text"}`. Absolute `source` paths are matched to documents by suffix.

Evidence is JSONL with the supporting text (or `start`/`end` with a `doc_id`). An optional `kind` adds a per-kind breakdown:

```json
{"qid": "q17", "doc_id": "billing.md", "kind": "table_row", "text": "| Enterprise | 3000 | 250 | eu-west-1 |"}
```

`doc_id` may be left out when the text is unique in the corpus. Most RAG eval sets already contain these spans. They are the "reference context" or "supporting passage" that you would otherwise only use for scoring.

No evidence yet? Leave out `--evidence` and you still get the structural report.

### Sweep built-in splitter settings

```bash
chunkseam sweep --docs ./kb --evidence evidence.jsonl \
    --chunkers fixed,recursive,markdown --sizes 256,512,1024,2048 --overlaps 0,128
chunkseam sweep ... --unit words      # count size in words instead of characters
chunkseam sweep ... --json            # one record per configuration
```

### Try it on the example corpus

```bash
python benchmarks/make_corpus.py
chunkseam audit --docs examples/docs --evidence examples/evidence.jsonl --chunker recursive --size 1024
```

### Use it as a CI gate

```bash
chunkseam audit --docs ./kb --chunks chunks.jsonl --evidence evidence.jsonl \
    --min-containment 0.95 --max-structural-split 0.02
```

The command exits with 1 when a threshold is missed, and with 2 on bad input. `--json` prints the full report, including every span's cut positions.

### Python API

```python
from chunkseam import audit, load_docs, load_evidence, load_chunks

docs = load_docs("kb/")
report = audit(docs, load_chunks("chunks.jsonl", docs), load_evidence("evidence.jsonl", docs))
report.containment, report.structural_split_rate, report.containment_by_kind()
for span in report.failures():
    print(span.qid, span.best_share, span.cut_at)
```

## Metrics

| metric | meaning |
|---|---|
| contained | share of evidence spans that lie entirely inside at least one chunk |
| best single chunk | the largest share of a span that any one chunk holds (mean over spans) |
| chunks per span | fewest chunks whose union covers the span; whitespace a chunker trimmed is not a gap |
| spans with text in no chunk | spans with non-space characters that no chunk contains (the chunker dropped text) |
| median evidence share of its chunk | span length divided by the smallest chunk containing it; low values mean the evidence is diluted in a large chunk |
| structural split rate | code blocks, tables, list items, headings and paragraphs cut by a boundary with no chunk holding them whole, excluding blocks longer than the longest chunk |
| orphaned headings | headings that never share a chunk with the first block of their own body |
| redundancy | total chunk characters / distinct document characters covered (the index-size cost of overlap) |

Block detection covers ATX headings, fenced code (with `#` lines inside code not counted as headings), pipe tables, bullet and numbered list items with continuation lines, paragraphs, and sentences inside multi-sentence paragraphs. Sentence splitting skips common abbreviations (`e.g.`, `Dr.`) and decimals.

## Built-in chunkers

They return offsets, so the audit is exact. They exist so you can compare settings without installing a framework. Their behaviour is close to the common splitters, not identical:

| name | behaviour |
|---|---|
| `fixed` | sliding window of `size` units, step `size - overlap` |
| `recursive` | split on `"\n\n"`, `"\n"`, `". "`, `" "`, then characters; pack pieces up to `size` and carry whole pieces as overlap (the `RecursiveCharacterTextSplitter` approach) |
| `markdown` | split at every heading first, then `recursive` inside each section |

For production decisions, audit your own pipeline's output with `--chunks`. `chunkseam chunk` writes the built-in chunks as JSONL if you want a reference to compare against.

## Limitations

- Containment is a ceiling, not a retrieval score. A contained span can still rank badly, and a large chunk that contains it can bury it (see the dilution metric). Use chunkseam to remove impossible cases before you tune embeddings or rerankers.
- `words` is a whitespace count, not a model tokenizer. English runs at about 1.3 tokens per word.
- Structure detection is for Markdown and plain text. HTML and PDF need converting first, which is what most pipelines do before chunking anyway.
- The example corpus is synthetic and seeded, so it shows mechanisms, not production rates. The FastAPI table is real but structure-only.

## License

MIT
