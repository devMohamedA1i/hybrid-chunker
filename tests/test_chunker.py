import json
from pathlib import Path

import pytest

from ai_hybrid_chunker import (
    ChunkingOptions,
    chunk_markdown,
    chunk_pdf,
    parse_markdown,
)
from ai_hybrid_chunker.tokenizer import HeuristicCounter, create_counter


class TestTokenizers:
    def test_heuristic_counter_basic(self) -> None:
        counter = HeuristicCounter()
        assert counter.count("hello world") == 2
        assert counter.count("") == 0
        assert counter.count("hello, world!") == 4  # hello , world !

    def test_heuristic_encode_decode(self) -> None:
        counter = HeuristicCounter()
        tokens = counter.encode("hello world")
        assert isinstance(tokens, list)
        assert len(tokens) == 2

    def test_create_counter_heuristic(self) -> None:
        counter = create_counter("heuristic")
        assert isinstance(counter, HeuristicCounter)

    def test_create_counter_tiktoken_fallback(self) -> None:
        # When tiktoken not available, should fall back to heuristic
        counter = create_counter("tiktoken")
        assert counter is not None


class TestMarkdownParsing:
    def test_parse_empty(self) -> None:
        sections = parse_markdown("")
        assert sections == []

    def test_parse_simple_heading(self) -> None:
        md = "# Title\n\nContent here."
        sections = parse_markdown(md)
        assert len(sections) == 1
        assert sections[0].level == 1
        assert sections[0].title == "Title"
        assert sections[0].heading_path == ("Title",)
        assert "Content here." in sections[0].content

    def test_parse_nested_headings(self) -> None:
        md = "# H1\n\n## H2\n\n### H3\n\nText."
        sections = parse_markdown(md)
        assert len(sections) == 3
        assert sections[0].heading_path == ("H1",)
        assert sections[1].heading_path == ("H1", "H2")
        assert sections[2].heading_path == ("H1", "H2", "H3")

    def test_parse_sibling_headings(self) -> None:
        md = "# A\n\nContent A.\n\n# B\n\nContent B."
        sections = parse_markdown(md)
        assert len(sections) == 2
        assert sections[0].heading_path == ("A",)
        assert sections[1].heading_path == ("B",)

    def test_parse_code_fence_preserved(self) -> None:
        md = "# Title\n\n```python\nprint('hello')\n```\n\nAfter."
        sections = parse_markdown(md)
        assert len(sections) == 1
        assert "```python" in sections[0].content
        assert "print('hello')" in sections[0].content

    def test_parse_table_preserved(self) -> None:
        md = "# Title\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\nAfter."
        sections = parse_markdown(md)
        assert len(sections) == 1
        assert "| A | B |" in sections[0].content
        assert "| 1 | 2 |" in sections[0].content

    def test_parse_character_spans(self) -> None:
        md = "# Title\n\nContent."
        sections = parse_markdown(md)
        assert sections[0].char_start >= 0
        assert sections[0].char_end > sections[0].char_start
        # The content should be findable in the original
        assert md[sections[0].char_start : sections[0].char_end] in sections[0].content


class TestChunking:
    def test_chunk_simple(self) -> None:
        md = "# Title\n\nThis is a test paragraph with some content."
        options = ChunkingOptions(max_tokens=20, overlap_tokens=4, tokenizer="heuristic")
        chunks = chunk_markdown(md, options)
        assert len(chunks) >= 1
        assert all(c.token_count <= options.max_tokens for c in chunks)

    def test_chunk_overlap(self) -> None:
        md = "# Title\n\n" + "word " * 100
        options = ChunkingOptions(max_tokens=50, overlap_tokens=10, tokenizer="heuristic")
        chunks = chunk_markdown(md, options)
        assert len(chunks) >= 2
        # First chunk has no prev overlap, second has prev overlap
        assert chunks[0].overlap_prev == 0
        assert chunks[1].overlap_prev == options.overlap_tokens

    def test_chunk_heading_path(self) -> None:
        md = "# H1\n\n## H2\n\nContent here.\n\n### H3\n\nMore content."
        options = ChunkingOptions(max_tokens=64, overlap_tokens=10, tokenizer="heuristic")
        chunks = chunk_markdown(md, options)
        assert len(chunks) >= 1
        # At least one chunk should have the full heading path
        paths = [c.heading_path for c in chunks]
        assert ("H1", "H2", "H3") in paths or ("H1", "H2") in paths

    def test_chunk_without_heading_path(self) -> None:
        md = "# H1\n\nContent."
        options = ChunkingOptions(
            max_tokens=20,
            overlap_tokens=4,
            tokenizer="heuristic",
            include_heading_path=False,
        )
        chunks = chunk_markdown(md, options)
        assert chunks[0].heading_path == ()

    def test_chunk_respects_min_size(self) -> None:
        md = "# Title\n\nShort."
        options = ChunkingOptions(
            max_tokens=100,
            overlap_tokens=10,
            min_chunk_tokens=50,
            tokenizer="heuristic",
        )
        chunks = chunk_markdown(md, options)
        # Should not create a chunk smaller than min_chunk_tokens unless it's the last one
        if len(chunks) > 1:
            assert all(c.token_count >= options.min_chunk_tokens for c in chunks[:-1])

    def test_chunk_metadata(self) -> None:
        md = "# Title\n\nContent."
        options = ChunkingOptions(max_tokens=20, overlap_tokens=4, tokenizer="heuristic")
        chunks = chunk_markdown(md, options)
        assert chunks[0].metadata.get("section_title") == "Title"
        assert chunks[0].metadata.get("section_level") == 1

    def test_chunk_source_path(self) -> None:
        md = "# Title\n\nContent."
        options = ChunkingOptions(max_tokens=20, overlap_tokens=4, tokenizer="heuristic")
        chunks = chunk_markdown(md, options)
        assert chunks[0].source_path == ""

    def test_chunk_pdf_creates_sections(self, tmp_path: Path) -> None:
        # Create a simple PDF with pypdf
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        pdf_path = tmp_path / "test.pdf"
        with open(pdf_path, "wb") as f:
            writer.write(f)

        options = ChunkingOptions(max_tokens=50, overlap_tokens=10, tokenizer="heuristic")
        chunks = chunk_pdf(str(pdf_path), options)
        # Blank page may produce no chunks, that's fine
        assert isinstance(chunks, list)


class TestChunkingOptionsValidation:
    def test_valid_options(self) -> None:
        opts = ChunkingOptions(max_tokens=512, overlap_tokens=64)
        assert opts.max_tokens == 512

    def test_invalid_max_tokens(self) -> None:
        with pytest.raises(ValueError):
            ChunkingOptions(max_tokens=32)

    def test_invalid_overlap(self) -> None:
        with pytest.raises(ValueError):
            ChunkingOptions(max_tokens=100, overlap_tokens=60)

    def test_invalid_min_chunk(self) -> None:
        with pytest.raises(ValueError):
            ChunkingOptions(min_chunk_tokens=4)

    def test_invalid_tokenizer(self) -> None:
        with pytest.raises(ValueError):
            ChunkingOptions(tokenizer="invalid")


class TestCLI:
    def test_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        from ai_hybrid_chunker.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0

    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        from ai_hybrid_chunker.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0

    def test_stdin_markdown(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import sys
        from io import StringIO

        from ai_hybrid_chunker.cli import main

        input_md = "# Title\n\nContent here."
        monkeypatch.setattr(sys, "stdin", StringIO(input_md))
        args = ["-", "--max-tokens", "64", "--overlap", "10", "--tokenizer", "heuristic"]
        exit_code = main(args)
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "Chunks:" in out

    def test_json_output(
        self,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import sys
        from io import StringIO

        from ai_hybrid_chunker.cli import main

        input_md = "# Title\n\nContent here."
        monkeypatch.setattr(sys, "stdin", StringIO(input_md))
        args = ["-", "--json", "--max-tokens", "64", "--overlap", "10", "--tokenizer", "heuristic"]
        exit_code = main(args)
        assert exit_code == 0
        out = capsys.readouterr().out
        data = json.loads(out)
        assert "chunks" in data
        assert "stats" in data
        assert data["stats"]["total_chunks"] >= 1

    def test_file_input(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from ai_hybrid_chunker.cli import main

        md_file = tmp_path / "test.md"
        md_file.write_text("# Hello\n\nWorld content.", encoding="utf-8")
        args = [str(md_file), "--max-tokens", "64", "--overlap", "10", "--tokenizer", "heuristic"]
        exit_code = main(args)
        assert exit_code == 0
        out = capsys.readouterr().out
        assert "Chunks:" in out

    def test_output_file(self, tmp_path: Path) -> None:
        from ai_hybrid_chunker.cli import main

        md_file = tmp_path / "test.md"
        md_file.write_text("# Hello\n\nWorld content.", encoding="utf-8")
        out_file = tmp_path / "out.json"
        args = [str(md_file), "--json", "--output", str(out_file), "--tokenizer", "heuristic"]
        exit_code = main(args)
        assert exit_code == 0
        assert out_file.exists()
        data = json.loads(out_file.read_text())
        assert "chunks" in data


class TestSectionModel:
    def test_section_to_dict(self) -> None:
        from ai_hybrid_chunker.markdown import BlockType, Section

        section = Section(
            level=1,
            title="Test",
            heading_path=("Root", "Test"),
            content="Content",
            char_start=0,
            char_end=10,
            blocks=((BlockType.PARAGRAPH, "Content", 0, 10),),
        )
        d = section.to_dict()
        assert d["level"] == 1
        assert d["title"] == "Test"
        assert d["heading_path"] == ["Root", "Test"]

    def test_chunk_to_dict(self) -> None:
        from ai_hybrid_chunker import Chunk

        chunk = Chunk(
            text="text",
            heading_path=("A",),
            heading_level=1,
            token_count=10,
            overlap_prev=0,
            overlap_next=5,
            char_span=(0, 4),
            section_index=0,
            source_path="test.md",
            metadata={"k": "v"},
        )
        d = chunk.to_dict()
        assert d["text"] == "text"
        assert d["heading_path"] == ["A"]
        assert d["metadata"]["k"] == "v"
