"""Token counting with tiktoken and heuristic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

__all__ = ["TokenCounter", "HeuristicCounter", "TiktokenCounter", "create_counter"]


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


@dataclass(frozen=True, slots=True)
class HeuristicCounter:
    """Offline token estimator splitting on word/punctuation boundaries."""

    def count(self, text: str) -> int:
        if not text:
            return 0
        # Approximate GPT-4 tokenization: words + punctuation as separate tokens
        import re

        return len(re.findall(r"\w+|[^\w\s]", text))

    def encode(self, text: str) -> list[int]:
        # Not reversible; returns token IDs as hashes for slicing
        import re

        words = re.findall(r"\w+|[^\w\s]", text)
        return [hash(w) & 0xFFFFFFFF for w in words]

    def decode(self, tokens: list[int]) -> str:
        # Lossy: just join with spaces
        return " ".join(str(t) for t in tokens)


try:
    import tiktoken

    class TiktokenCounter:
        def __init__(self, encoding_name: str = "cl100k_base") -> None:
            self._enc = tiktoken.get_encoding(encoding_name)

        def count(self, text: str) -> int:
            return len(self._enc.encode(text))

        def encode(self, text: str) -> list[int]:
            return self._enc.encode(text)

        def decode(self, tokens: list[int]) -> str:
            return self._enc.decode(tokens)

except ImportError:  # pragma: no cover - optional dependency
    TiktokenCounter = None  # type: ignore[assignment,misc]


def create_counter(name: str = "tiktoken") -> TokenCounter:
    if name == "heuristic":
        return HeuristicCounter()
    if name == "tiktoken":
        if TiktokenCounter is None:
            return HeuristicCounter()
        return TiktokenCounter()
    raise ValueError(f"unknown tokenizer: {name!r}")
