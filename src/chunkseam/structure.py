"""Find the structural blocks of a markdown or plain-text document.

A block is a unit a reader would not want cut in half: a fenced code block,
a table, a list item, a heading, a paragraph, or a sentence inside a
paragraph. Offsets are character offsets into the original text, end
exclusive, with trailing whitespace trimmed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KINDS = ("code", "table", "list_item", "heading", "paragraph", "sentence")

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_LIST = re.compile(r"^(\s*)([-*+]|\d{1,3}[.)])\s+\S")
_TABLE = re.compile(r"^\s{0,3}\|")

# Sentence end: . ! ? (optionally followed by quotes/brackets), then whitespace,
# then something that can start a sentence.
_SENT_END = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(\[*_`])")
_ABBREV = {
    "e.g", "i.e", "etc", "vs", "dr", "mr", "mrs", "ms", "prof", "inc", "ltd",
    "no", "fig", "approx", "dept", "st", "jr", "sr", "u.s", "cf", "al",
}


@dataclass(frozen=True)
class Block:
    kind: str
    start: int
    end: int

    def __len__(self) -> int:
        return self.end - self.start


def _lines(text: str):
    pos = 0
    for line in text.splitlines(keepends=True):
        yield pos, line
        pos += len(line)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while end > start and text[end - 1].isspace():
        end -= 1
    while start < end and text[start].isspace():
        start += 1
    return start, end


def sentences(text: str, start: int, end: int) -> list[Block]:
    """Split text[start:end] into sentence blocks."""
    out: list[Block] = []
    s = start
    seg = text[start:end]
    for m in _SENT_END.finditer(seg):
        dot = start + m.start()
        # word before the period, e.g. "e.g" in "e.g. this"
        k = dot
        while k > s and not text[k - 1].isspace():
            k -= 1
        word = text[k:dot].lower().strip("(\"'")
        if word in _ABBREV or (len(word) == 1 and word.isalpha()):
            continue
        if text[dot] == "." and dot + 1 < end and text[dot - 1 : dot].isdigit() and text[dot + 1].isdigit():
            continue
        e = start + m.end()
        a, b = _trim(text, s, e)
        if b > a:
            out.append(Block("sentence", a, b))
        s = e
    a, b = _trim(text, s, end)
    if b > a:
        out.append(Block("sentence", a, b))
    return out


def find_blocks(text: str, *, with_sentences: bool = True) -> list[Block]:
    """Return the structural blocks of ``text`` in document order."""
    lines = list(_lines(text))
    blocks: list[Block] = []
    i, n = 0, len(lines)

    def add(kind: str, a: int, b: int) -> None:
        a, b = _trim(text, a, b)
        if b > a:
            blocks.append(Block(kind, a, b))

    while i < n:
        pos, line = lines[i]
        if not line.strip():
            i += 1
            continue

        m = _FENCE.match(line)
        if m:
            marker = m.group(1)[0] * 3
            j = i + 1
            while j < n and not lines[j][1].lstrip().startswith(marker):
                j += 1
            j = min(j, n - 1)
            add("code", pos, lines[j][0] + len(lines[j][1]))
            i = j + 1
            continue

        if _HEADING.match(line):
            add("heading", pos, pos + len(line))
            i += 1
            continue

        if _TABLE.match(line):
            j = i
            while j + 1 < n and _TABLE.match(lines[j + 1][1]):
                j += 1
            kind = "table" if j > i else "paragraph"
            add(kind, pos, lines[j][0] + len(lines[j][1]))
            i = j + 1
            continue

        lm = _LIST.match(line)
        if lm:
            # An item runs until a blank line or the start of another block
            # (markdown allows "lazy" continuation lines without indentation).
            j = i
            while j + 1 < n:
                nxt = lines[j + 1][1]
                if not nxt.strip() or _LIST.match(nxt) or _FENCE.match(nxt) or _HEADING.match(nxt) or _TABLE.match(nxt):
                    break
                j += 1
            add("list_item", pos, lines[j][0] + len(lines[j][1]))
            i = j + 1
            continue

        j = i
        while j + 1 < n:
            nxt = lines[j + 1][1]
            if not nxt.strip() or _FENCE.match(nxt) or _HEADING.match(nxt) or _LIST.match(nxt) or _TABLE.match(nxt):
                break
            j += 1
        a, b = _trim(text, pos, lines[j][0] + len(lines[j][1]))
        if b > a:
            blocks.append(Block("paragraph", a, b))
            if with_sentences:
                sents = sentences(text, a, b)
                if len(sents) > 1:
                    blocks.extend(sents)
        i = j + 1

    blocks.sort(key=lambda b: (b.start, -b.end))
    return blocks


def heading_sections(text: str) -> list[tuple[int, int]]:
    """Split ``text`` into sections that each start at a heading line."""
    starts = [0]
    in_fence = None
    for pos, line in _lines(text):
        m = _FENCE.match(line)
        if m:
            mark = m.group(1)[0]
            in_fence = None if in_fence == mark else (in_fence or mark)
            continue
        if in_fence is None and _HEADING.match(line) and pos > 0:
            starts.append(pos)
    bounds = starts + [len(text)]
    return [(bounds[k], bounds[k + 1]) for k in range(len(starts)) if bounds[k + 1] > bounds[k]]
