"""PDF parsing into text sections using pypdf."""

from __future__ import annotations

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional
    PdfReader = None  # type: ignore[assignment,misc]

from .markdown import Section
from .models import ChunkingOptions

__all__ = ["parse_pdf", "pdf_to_markdown"]


def pdf_to_markdown(path: str) -> str:
    """Extract text from PDF and return a rough markdown representation."""
    if PdfReader is None:
        raise RuntimeError("pypdf not installed; install with 'pip install pypdf'")
    reader = PdfReader(path)
    parts: list[str] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            parts.append(f"## Page {i + 1}\n\n{text.strip()}")
    return "\n\n".join(parts)


def parse_pdf(path: str, options: ChunkingOptions | None = None) -> list[Section]:
    """Parse PDF into sections by treating each page as a section."""
    if PdfReader is None:
        raise RuntimeError("pypdf not installed; install with 'pip install pypdf'")
    markdown = pdf_to_markdown(path)
    # Reuse markdown parser for structure within pages
    from .markdown import parse_markdown

    return parse_markdown(markdown)
