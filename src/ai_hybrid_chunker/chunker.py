"""Core chunking logic: tokenize sections and create overlapping windows."""

from __future__ import annotations

from .markdown import Section
from .models import Chunk, ChunkingOptions
from .tokenizer import TokenCounter, create_counter

__all__ = ["chunk_sections", "chunk_markdown", "chunk_pdf"]


def _window_text(
    text: str,
    counter: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
    min_chunk_tokens: int,
) -> list[tuple[str, int, int]]:
    """Split text into overlapping token windows.

    Returns (substring, token_count, overlap_with_next).
    """
    tokens = counter.encode(text)
    if len(tokens) <= max_tokens:
        return [(text, len(tokens), 0)]

    windows: list[tuple[str, int, int]] = []
    step = max_tokens - overlap_tokens
    start = 0

    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        window_tokens = tokens[start:end]
        window_text = counter.decode(window_tokens)
        token_count = len(window_tokens)
        overlap_next = 0
        if end < len(tokens):
            overlap_next = overlap_tokens
        windows.append((window_text, token_count, overlap_next))
        if end == len(tokens):
            break
        start += step

    # Filter too-small trailing chunks
    filtered = [w for w in windows if w[1] >= min_chunk_tokens or w is windows[-1]]
    return filtered


def chunk_sections(
    sections: list[Section],
    options: ChunkingOptions,
    source_path: str = "",
) -> list[Chunk]:
    """Convert parsed sections into token-bounded chunks with overlap."""
    counter = create_counter(options.tokenizer)
    chunks: list[Chunk] = []

    for section_index, section in enumerate(sections):
        # Tokenize the section content
        windows = _window_text(
            section.content,
            counter,
            options.max_tokens,
            options.overlap_tokens,
            options.min_chunk_tokens,
        )

        heading_path = section.heading_path if options.include_heading_path else ()
        base_char = section.char_start

        for i, (win_text, win_tokens, overlap_next) in enumerate(windows):
            overlap_prev = options.overlap_tokens if i > 0 else 0
            # Compute char span within original document
            # Approximate: find the window text in the section content
            rel_start = section.content.find(win_text[:50])
            if rel_start < 0:
                rel_start = 0
            char_start = base_char + rel_start
            char_end = char_start + len(win_text)

            chunk = Chunk(
                text=win_text,
                heading_path=heading_path,
                heading_level=section.level,
                token_count=win_tokens,
                overlap_prev=overlap_prev,
                overlap_next=overlap_next,
                char_span=(char_start, char_end),
                section_index=section_index,
                source_path=source_path,
                metadata={
                    "section_title": section.title,
                    "section_level": section.level,
                },
            )
            chunks.append(chunk)

    return chunks


def chunk_markdown(text: str, options: ChunkingOptions) -> list[Chunk]:
    """Parse markdown and chunk it according to options."""
    from .markdown import parse_markdown

    sections = parse_markdown(text)
    return chunk_sections(sections, options, source_path="")


def chunk_pdf(path: str, options: ChunkingOptions) -> list[Chunk]:
    """Parse PDF and chunk it according to options."""
    from .pdf import parse_pdf

    sections = parse_pdf(path, options)
    return chunk_sections(sections, options, source_path=path)
