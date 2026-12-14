"""Reference chunkers that return character offsets instead of strings.

They are here so that ``chunkseam sweep`` can compare configurations
without any framework installed. They follow the behaviour of the common
framework splitters closely enough to show the same trade-offs:

* ``fixed``     - a sliding window of ``size`` units with ``overlap`` units.
* ``recursive`` - split on paragraph, line, sentence, then word boundaries
                  and pack the pieces up to ``size`` (the LangChain
                  ``RecursiveCharacterTextSplitter`` approach).
* ``markdown``  - split at headings first, then ``recursive`` inside each
                  section, so a chunk never spans two sections.

Sizes are counted in ``unit``: ``"chars"`` or ``"words"`` (whitespace
separated tokens, a rough stand-in for model tokens at about 1.3 tokens
per English word).
"""

from __future__ import annotations

import bisect
import re
from typing import Callable

from .structure import heading_sections

Span = tuple[int, int]
UNITS = ("chars", "words")
CHUNKERS = ("fixed", "recursive", "markdown")
DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")
_WORD = re.compile(r"\S+")


class Measure:
    """Counts units in text[start:end] in O(log n)."""

    def __init__(self, text: str, unit: str = "chars") -> None:
        if unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
        self.unit = unit
        self.text = text
        if unit == "words":
            ms = list(_WORD.finditer(text))
            self.word_starts = [m.start() for m in ms]
            self.word_ends = [m.end() for m in ms]

    def __call__(self, start: int, end: int) -> int:
        if self.unit == "chars":
            return end - start
        lo = bisect.bisect_left(self.word_starts, start)
        hi = bisect.bisect_left(self.word_starts, end)
        return max(0, hi - lo)


def _trim(text: str, s: int, e: int) -> Span:
    while e > s and text[e - 1].isspace():
        e -= 1
    while s < e and text[s].isspace():
        s += 1
    return s, e


def fixed_chunks(text: str, size: int, overlap: int = 0, unit: str = "chars") -> list[Span]:
    _check(size, overlap)
    step = size - overlap
    out: list[Span] = []
    if unit == "chars":
        for s in range(0, max(len(text), 1), step):
            a, b = _trim(text, s, min(s + size, len(text)))
            if b > a:
                out.append((a, b))
            if s + size >= len(text):
                break
        return out
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    for i in range(0, max(len(words), 1), step):
        part = words[i : i + size]
        if part:
            out.append((part[0][0], part[-1][1]))
        if i + size >= len(words):
            break
    return out


def _split_pieces(text: str, s: int, e: int, size: int, seps: tuple[str, ...], measure: Callable[[int, int], int]) -> list[Span]:
    """Split [s, e) into pieces no longer than ``size`` units where possible."""
    if measure(s, e) <= size:
        return [(s, e)]
    for k, sep in enumerate(seps):
        if sep == "":
            # last resort: hard cut by characters
            out, a = [], s
            while a < e:
                b = a + 1
                # grow b while it fits; binary search for speed
                lo, hi = a + 1, e
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if measure(a, mid) <= size:
                        b, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                out.append((a, b))
                a = b
            return out
        idx = text.find(sep, s, e)
        if idx == -1:
            continue
        pieces: list[Span] = []
        a = s
        while idx != -1:
            pieces.append((a, idx + len(sep)))  # keep the separator with the piece
            a = idx + len(sep)
            idx = text.find(sep, a, e)
        if a < e:
            pieces.append((a, e))
        out: list[Span] = []
        for ps, pe in pieces:
            if measure(ps, pe) > size:
                out.extend(_split_pieces(text, ps, pe, size, seps[k + 1 :], measure))
            else:
                out.append((ps, pe))
        return out
    return [(s, e)]


def _merge(text: str, pieces: list[Span], size: int, overlap: int, measure: Callable[[int, int], int]) -> list[Span]:
    out: list[Span] = []
    window: list[Span] = []

    def total(w: list[Span]) -> int:
        return measure(w[0][0], w[-1][1]) if w else 0

    for p in pieces:
        if window and measure(window[0][0], p[1]) > size:
            a, b = _trim(text, window[0][0], window[-1][1])
            if b > a:
                out.append((a, b))
            # keep a tail of whole pieces as overlap
            while window and (total(window) > overlap or (window and measure(window[0][0], p[1]) > size)):
                window.pop(0)
        window.append(p)
    if window:
        a, b = _trim(text, window[0][0], window[-1][1])
        if b > a and (not out or (a, b) != out[-1]):
            out.append((a, b))
    return out


def recursive_chunks(
    text: str,
    size: int,
    overlap: int = 0,
    unit: str = "chars",
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    _start: int = 0,
    _end: int | None = None,
    _measure: Measure | None = None,
) -> list[Span]:
    _check(size, overlap)
    end = len(text) if _end is None else _end
    measure = _measure or Measure(text, unit)
    pieces = _split_pieces(text, _start, end, size, tuple(separators), measure)
    return _merge(text, pieces, size, overlap, measure)


def markdown_chunks(text: str, size: int, overlap: int = 0, unit: str = "chars") -> list[Span]:
    _check(size, overlap)
    measure = Measure(text, unit)
    out: list[Span] = []
    for s, e in heading_sections(text):
        out.extend(recursive_chunks(text, size, overlap, unit, _start=s, _end=e, _measure=measure))
    return out


def make_chunks(text: str, chunker: str, size: int, overlap: int = 0, unit: str = "chars") -> list[Span]:
    if chunker == "fixed":
        return fixed_chunks(text, size, overlap, unit)
    if chunker == "recursive":
        return recursive_chunks(text, size, overlap, unit)
    if chunker == "markdown":
        return markdown_chunks(text, size, overlap, unit)
    raise ValueError(f"chunker must be one of {CHUNKERS}, got {chunker!r}")


def _check(size: int, overlap: int) -> None:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
