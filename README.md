# ai-hybrid-chunker

Structure-aware document chunker for Markdown and PDF that preserves heading hierarchies and overlap metadata for retrieval-augmented generation pipelines.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## The problem

Naive chunking breaks semantic structure: fixed-size windows cut mid-sentence, discard section titles, and lose the parent-child relationship between headings. Downstream retrieval then returns orphaned fragments without context, hurting both recall and answer quality.

This library splits documents at structural boundaries (headings, tables, code fences) while keeping track of the heading path (e.g., "Introduction > Background > Motivation") and configurable token overlap between adjacent chunks so retrievers see enough context.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Chunk a Markdown file
ai-hybrid-chunker doc.md --max-tokens 512 --overlap 64

# Chunk a PDF (requires poppler-utils)
ai-hybrid-chunker paper.pdf --max-tokens 512 --overlap 64 --pdf

# JSON output for pipeline integration
ai-hybrid-chunker doc.md --json > chunks.json
```

## Architecture

```
Document
   │
   ├── parse_markdown() / parse_pdf()
   │       │
   │       ▼
   │   Heading tree (level, title, byte span)
   │       │
   ├── split_by_structure()
   │       │
   │       ▼
   ├── Sections with heading_path: ["H1", "H2", "H3"]
   │       │
   ├── tokenize_and_window()
   │       │
   │       ▼
   └── Chunk { text, heading_path, token_count, overlap_prev, overlap_next, metadata }
```

### Key properties

| Property | Description |
| --- | --- |
| **Heading path** | Array of ancestor heading titles from root to the chunk's deepest heading |
| **Overlap** | Configurable token overlap between consecutive chunks within the same section |
| **Structure awareness** | Never splits inside code fences, tables, or math blocks; prefers heading boundaries |
| **Token-accurate** | Uses tiktoken `cl100k_base` with heuristic fallback; exact token counts reported |
| **Metadata** | Each chunk carries `source_path`, `section_index`, `heading_level`, `char_span` |

## Usage

### Python API

```python
from ai_hybrid_chunker import ChunkingOptions, chunk_markdown, chunk_pdf

options = ChunkingOptions(
    max_tokens=512,
    overlap_tokens=64,
    tokenizer="tiktoken",
    include_heading_path=True,
)

# Markdown
chunks = chunk_markdown("# Title\n\n## Section\n\nContent...", options)
for chunk in chunks:
    print(chunk.heading_path, chunk.token_count, chunk.text[:80])

# PDF (requires poppler-utils / pdftotext)
chunks = chunk_pdf("paper.pdf", options)
```

### CLI

```bash
ai-hybrid-chunker [OPTIONS] FILE
```

| Option | Description |
| --- | --- |
| `--max-tokens N` | Target tokens per chunk (default: 512) |
| `--overlap N` | Token overlap between chunks (default: 64) |
| `--tokenizer tiktoken|heuristic` | Token counting backend (default: tiktoken) |
| `--min-chunk-tokens N` | Minimum tokens for a chunk (default: 32) |
| `--pdf` | Treat input as PDF instead of Markdown |
| `--json` | Emit JSON array of chunks |
| `--pretty` | Pretty-print JSON |
| `--output FILE` | Write to file instead of stdout |

### Output schema (JSON)

```json
{
  "chunks": [
    {
      "text": "## Section\n\nContent...",
      "heading_path": ["Title", "Section"],
      "heading_level": 2,
      "token_count": 47,
      "overlap_prev": 0,
      "overlap_next": 12,
      "char_span": [0, 204],
      "section_index": 1,
      "source_path": "doc.md",
      "metadata": {}
    }
  ],
  "stats": {
    "total_chunks": 12,
    "total_tokens": 5834,
    "avg_tokens": 486,
    "max_tokens": 512
  }
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).