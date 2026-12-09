"""Structure-aware Markdown/PDF chunker for RAG pipelines."""

from __future__ import annotations

from .chunker import chunk_markdown, chunk_pdf
from .markdown import Section, parse_markdown
from .models import Chunk, ChunkingOptions
from .tokenizer import TokenCounter, create_counter

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "ChunkingOptions",
    "Section",
    "TokenCounter",
    "__version__",
    "chunk_markdown",
    "chunk_pdf",
    "create_counter",
    "parse_markdown",
]
