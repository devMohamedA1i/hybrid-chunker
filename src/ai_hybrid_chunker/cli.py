"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .chunker import chunk_markdown, chunk_pdf
from .models import ChunkingOptions

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-hybrid-chunker",
        description=(
            "Structure-aware Markdown/PDF chunker preserving heading "
            "hierarchies and overlap metadata."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  ai-hybrid-chunker doc.md --max-tokens 512 --overlap 64\n"
            "  ai-hybrid-chunker paper.pdf --pdf --json > chunks.json\n"
            "  cat doc.md | ai-hybrid-chunker --pretty\n"
        ),
    )
    parser.add_argument(
        "file",
        nargs="?",
        default="-",
        help="input file (Markdown or PDF), or '-' for stdin",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="treat input as PDF (default: auto-detect by extension)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="target tokens per chunk (default: 512)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=64,
        help="token overlap between adjacent chunks (default: 64)",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["tiktoken", "heuristic"],
        default="tiktoken",
        help="token counting backend (default: tiktoken)",
    )
    parser.add_argument(
        "--min-chunk-tokens",
        type=int,
        default=32,
        help="minimum tokens for a chunk (default: 32)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="output JSON array of chunks",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="pretty-print JSON output",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write output to file instead of stdout",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.file == "-":
            content = sys.stdin.read()
            is_pdf = False
        else:
            path = Path(args.file)
            if not path.exists():
                print(f"error: file not found: {path}", file=sys.stderr)
                return 1
            is_pdf = args.pdf or path.suffix.lower() == ".pdf"
            content = "" if is_pdf else path.read_text(encoding="utf-8")

        options = ChunkingOptions(
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap,
            tokenizer=args.tokenizer,
            min_chunk_tokens=args.min_chunk_tokens,
        )

        if is_pdf:
            if args.file == "-":
                print("error: PDF input requires a file path", file=sys.stderr)
                return 1
            chunks = chunk_pdf(args.file, options)
        else:
            chunks = chunk_markdown(content, options)

        if args.json:
            output = {
                "chunks": [c.to_dict() for c in chunks],
                "stats": {
                    "total_chunks": len(chunks),
                    "total_tokens": sum(c.token_count for c in chunks),
                    "avg_tokens": sum(c.token_count for c in chunks) / len(chunks) if chunks else 0,
                    "max_tokens": max((c.token_count for c in chunks), default=0),
                },
            }
            json_str = json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None)
        else:
            # Human-readable summary
            lines = [
                f"Chunks: {len(chunks)}",
                f"Total tokens: {sum(c.token_count for c in chunks)}",
                "",
            ]
            for i, chunk in enumerate(chunks):
                path_str = " > ".join(chunk.heading_path) if chunk.heading_path else "(root)"
                snippet = chunk.text[:80].replace("\n", " ")
                lines.append(f"[{i}] {chunk.token_count} tokens | {path_str} | {snippet}...")
            json_str = "\n".join(lines)

        if args.output:
            args.output.write_text(json_str, encoding="utf-8")
        else:
            sys.stdout.write(json_str)
            if not json_str.endswith("\n"):
                sys.stdout.write("\n")
        return 0

    except Exception as error:  # pragma: no cover - CLI error handling
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
