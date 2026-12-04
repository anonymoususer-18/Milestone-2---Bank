"""Token-based chunking with overlap that respects line/paragraph boundaries and keeps page numbers.

Algorithm
---------
1. Split every page into units (lines / bullet items); each unit remembers its page.
2. Units longer than chunk_size are split into token windows.
3. Greedily pack units into a chunk until the next unit would exceed chunk_size tokens.
4. Start the next chunk with the trailing units of the previous chunk whose tokens fit in `overlap`
   (overlap keeps a sentence that straddles a boundary retrievable from both chunks).
Chunks may cross page boundaries; we record page_start and page_end for the citation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from .extract import Page


@lru_cache(maxsize=4)
def encoder(name: str = "o200k_base"):
    return tiktoken.get_encoding(name)


def count_tokens(text: str, encoding: str = "o200k_base") -> int:
    return len(encoder(encoding).encode(text or ""))


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int
    token_count: int

    @property
    def pages_label(self) -> str:
        return str(self.page_start) if self.page_start == self.page_end else f"{self.page_start}-{self.page_end}"


@dataclass
class _Unit:
    text: str
    page: int
    tokens: int


def _units(pages: list[Page], chunk_size: int, enc) -> list[_Unit]:
    units: list[_Unit] = []
    for page in pages:
        for line in page.text.split("\n"):
            line = line.strip()
            if not line:
                continue
            toks = enc.encode(line)
            if len(toks) <= chunk_size:
                units.append(_Unit(line, page.number, len(toks)))
            else:  # very long line: hard split into windows
                for i in range(0, len(toks), chunk_size):
                    piece = enc.decode(toks[i:i + chunk_size])
                    units.append(_Unit(piece, page.number, len(toks[i:i + chunk_size])))
    return units


def chunk_pages(pages: list[Page], chunk_size: int = 600, overlap: int = 80,
                encoding: str = "o200k_base") -> list[Chunk]:
    if chunk_size < 50:
        raise ValueError("chunk_size must be >= 50 tokens")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    enc = encoder(encoding)
    units = _units(pages, chunk_size, enc)
    chunks: list[Chunk] = []
    current: list[_Unit] = []

    def emit():
        text = "\n".join(u.text for u in current)
        chunks.append(Chunk(len(chunks), text, current[0].page, current[-1].page, len(enc.encode(text))))

    for unit in units:
        size = sum(u.tokens for u in current) + len(current)  # + newlines
        if current and size + unit.tokens > chunk_size:
            emit()
            # carry over trailing units within the overlap budget
            carry, budget = [], overlap
            for u in reversed(current):
                if u.tokens + 1 > budget:
                    break
                carry.insert(0, u)
                budget -= u.tokens + 1
            current = carry
        current.append(unit)
    if current:  # after the loop `current` always holds at least one unit not yet emitted
        emit()
    return chunks
