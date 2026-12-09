"""Markdown parsing into a heading tree and structural sections."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "BlockType",
    "Section",
    "parse_markdown",
]


class BlockType(Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    CODE_FENCE = "code_fence"
    TABLE = "table"
    LIST = "list"
    BLOCKQUOTE = "blockquote"
    HR = "hr"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Section:
    """A logical section defined by a heading and its content until the next same/higher heading."""

    level: int
    title: str
    heading_path: tuple[str, ...]
    content: str
    char_start: int
    char_end: int
    blocks: tuple[tuple[BlockType, str, int, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "title": self.title,
            "heading_path": list(self.heading_path),
            "content": self.content,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "blocks": [
                {"type": bt.value, "text": text, "start": start, "end": end}
                for bt, text, start, end in self.blocks
            ],
        }


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})\s*(\w*)\s*$")
_TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")


def _classify_block(text: str) -> BlockType:
    stripped = text.lstrip()
    if _HEADING_RE.match(stripped):
        return BlockType.HEADING
    if _FENCE_RE.match(stripped):
        return BlockType.CODE_FENCE
    if _TABLE_RE.match(stripped):
        return BlockType.TABLE
    if stripped.startswith("> "):
        return BlockType.BLOCKQUOTE
    if stripped.startswith(("- ", "* ", "+ ")) or re.match(r"^\d+\.\s", stripped):
        return BlockType.LIST
    if re.match(r"^[-*_]{3,}\s*$", stripped):
        return BlockType.HR
    if stripped:
        return BlockType.PARAGRAPH
    return BlockType.OTHER


def _split_blocks(text: str) -> list[tuple[BlockType, str, int, int]]:
    """Split markdown into blocks with type and character spans."""
    blocks: list[tuple[BlockType, str, int, int]] = []
    lines = text.splitlines(keepends=True)
    pos = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        start = pos

        # Code fence block
        if _FENCE_RE.match(line.lstrip()):
            fence_char = line.lstrip()[0]
            fence_len = len(line.lstrip().split()[0])
            content = [line]
            pos += len(line)
            i += 1
            while i < n:
                next_line = lines[i]
                content.append(next_line)
                pos += len(next_line)
                i += 1
                if next_line.lstrip().startswith(fence_char * fence_len):
                    break
            block_text = "".join(content)
            blocks.append((BlockType.CODE_FENCE, block_text, start, pos))
            continue

        # Table block (consecutive table rows)
        if _TABLE_RE.match(line):
            content = [line]
            pos += len(line)
            i += 1
            while i < n and (_TABLE_RE.match(lines[i]) or lines[i].strip() == ""):
                content.append(lines[i])
                pos += len(lines[i])
                i += 1
            block_text = "".join(content)
            blocks.append((BlockType.TABLE, block_text, start, pos))
            continue

        # Regular block (paragraph, heading, list, etc.)
        content = [line]
        pos += len(line)
        i += 1
        while i < n and lines[i].strip() != "":
            # Don't merge into headings or fences
            if _HEADING_RE.match(lines[i].lstrip()) or _FENCE_RE.match(lines[i].lstrip()):
                break
            content.append(lines[i])
            pos += len(lines[i])
            i += 1
        # Include trailing blank line
        if i < n and lines[i].strip() == "":
            content.append(lines[i])
            pos += len(lines[i])
            i += 1
        block_text = "".join(content)
        if block_text.strip():
            bt = _classify_block(block_text)
            blocks.append((bt, block_text, start, pos))

    return blocks


def _build_heading_path(blocks: list[tuple[BlockType, str, int, int]]) -> list[Section]:
    """Build sections from heading blocks."""
    sections: list[Section] = []
    heading_stack: list[tuple[int, str]] = []  # (level, title)
    current_content: list[str] = []
    current_blocks: list[tuple[BlockType, str, int, int]] = []
    section_start = 0
    section_idx = 0

    for bt, text, start, end in blocks:
        if bt == BlockType.HEADING:
            # Finalize previous section
            if current_content or current_blocks:
                content = "".join(current_content)
                heading_path = tuple(title for _, title in heading_stack)
                sections.append(
                    Section(
                        level=heading_stack[-1][0] if heading_stack else 0,
                        title=heading_stack[-1][1] if heading_stack else "",
                        heading_path=heading_path,
                        content=content,
                        char_start=section_start,
                        char_end=start,
                        blocks=tuple(current_blocks),
                    )
                )
                section_idx += 1

            # Start new section
            match = _HEADING_RE.match(text.lstrip())
            level = len(match.group(1))
            title = match.group(2).strip()
            # Pop headings of same or higher level
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_content = [text]
            current_blocks = [(bt, text, start, end)]
            section_start = start
        else:
            current_content.append(text)
            current_blocks.append((bt, text, start, end))

    # Final section
    if current_content or current_blocks:
        content = "".join(current_content)
        heading_path = tuple(title for _, title in heading_stack)
        sections.append(
            Section(
                level=heading_stack[-1][0] if heading_stack else 0,
                title=heading_stack[-1][1] if heading_stack else "",
                heading_path=heading_path,
                content=content,
                char_start=section_start,
                char_end=current_blocks[-1][3] if current_blocks else section_start,
                blocks=tuple(current_blocks),
            )
        )

    return sections


def parse_markdown(text: str) -> list[Section]:
    """Parse markdown text into structural sections with heading hierarchy."""
    if not text:
        return []
    blocks = _split_blocks(text)
    return _build_heading_path(blocks)
