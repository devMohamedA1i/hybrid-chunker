"""Data models for chunks and chunking options."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Chunk",
    "ChunkingOptions",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_OVERLAP_TOKENS",
]

DEFAULT_MAX_TOKENS = 512
DEFAULT_OVERLAP_TOKENS = 64


@dataclass(frozen=True, slots=True)
class Chunk:
    """A single chunk with structural metadata."""

    text: str
    heading_path: tuple[str, ...]
    heading_level: int
    token_count: int
    overlap_prev: int
    overlap_next: int
    char_span: tuple[int, int]
    section_index: int
    source_path: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "heading_path": list(self.heading_path),
            "heading_level": self.heading_level,
            "token_count": self.token_count,
            "overlap_prev": self.overlap_prev,
            "overlap_next": self.overlap_next,
            "char_span": list(self.char_span),
            "section_index": self.section_index,
            "source_path": self.source_path,
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class ChunkingOptions:
    max_tokens: int = DEFAULT_MAX_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS
    tokenizer: str = "tiktoken"  # "tiktoken" or "heuristic"
    include_heading_path: bool = True
    min_chunk_tokens: int = 32
    preserve_code_fences: bool = True
    preserve_tables: bool = True

    def __post_init__(self) -> None:
        if self.max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        if self.overlap_tokens < 0:
            raise ValueError("overlap_tokens must be >= 0")
        if self.overlap_tokens >= self.max_tokens // 2:
            raise ValueError("overlap_tokens must be < max_tokens / 2")
        if self.min_chunk_tokens < 8:
            raise ValueError("min_chunk_tokens must be >= 8")
        if self.tokenizer not in ("tiktoken", "heuristic"):
            raise ValueError(f"unknown tokenizer: {self.tokenizer}")
