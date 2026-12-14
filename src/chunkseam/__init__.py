"""chunkseam: find where your RAG chunker cuts the evidence your questions need."""

__version__ = "0.1.0"

from .align import Chunk, Evidence, load_chunks, load_docs, load_evidence, locate
from .audit import Report, SpanResult, audit, show_cut
from .chunkers import fixed_chunks, make_chunks, markdown_chunks, recursive_chunks
from .structure import Block, find_blocks
from .sweep import sweep

__all__ = [
    "Block", "Chunk", "Evidence", "Report", "SpanResult",
    "audit", "find_blocks", "fixed_chunks", "load_chunks", "load_docs", "load_evidence",
    "locate", "make_chunks", "markdown_chunks", "recursive_chunks", "show_cut", "sweep",
]
