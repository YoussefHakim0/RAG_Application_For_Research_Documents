"""Split pages into passages of whole sentences.

A chunk never crosses a page boundary, so its page number is always exact.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from .loaders import Page

# Split after . ! ? when the next word looks like a sentence start, but not after
# common abbreviations ("et al. (2020)", "e.g. BM25", "Fig. 3").
_SENTENCE_END = re.compile(
    r"(?<!\bal\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bFig\.)(?<!\bSec\.)(?<!\bEq\.)(?<!\bvs\.)"
    r"(?<=[.!?])\s+(?=[A-Z0-9(\[“\"•])"
)


@dataclass(frozen=True)
class Chunk:
    page: int
    text: str


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_END.split(" ".join(text.split())) if s]


def _fit(sentence: str, max_tokens: int, count: Callable[[str], int]) -> list[str]:
    """Break one oversized "sentence" (a table, a reference list) into pieces that fit."""
    if count(sentence) <= max_tokens:
        return [sentence]
    words = sentence.split(" ")
    if len(words) == 1:
        middle = len(sentence) // 2
        parts = [sentence[:middle], sentence[middle:]]
    else:
        middle = len(words) // 2
        parts = [" ".join(words[:middle]), " ".join(words[middle:])]
    return [piece for part in parts for piece in _fit(part, max_tokens, count)]


def chunk_pages(
    pages: list[Page],
    count_tokens: Callable[[str], int],
    max_tokens: int = 200,
    overlap_tokens: int = 40,
) -> list[Chunk]:
    """Pack sentences into chunks of up to `max_tokens`, repeating a little between them.

    A page's leftover sentences join its previous chunk when they are shorter than the
    overlap. On their own they would be fragments such as a footnote or a page number.
    """
    chunks: list[Chunk] = []
    for page in pages:
        pieces = [
            (piece, count_tokens(piece))
            for sentence in split_sentences(page.text)
            for piece in _fit(sentence, max_tokens, count_tokens)
        ]
        current: list[tuple[str, int]] = []
        repeated = 0  # how many pieces at the start of `current` are overlap
        first_on_page = len(chunks)
        for piece in pieces:
            if current and sum(n for _, n in current) + piece[1] > max_tokens:
                chunks.append(Chunk(page.number, " ".join(t for t, _ in current)))
                # Repeat the last sentences, as long as they fit in the overlap budget.
                overlap: list[tuple[str, int]] = []
                for previous in reversed(current):
                    used = sum(n for _, n in overlap) + previous[1]
                    if used > overlap_tokens or used + piece[1] > max_tokens:
                        break
                    overlap.insert(0, previous)
                current = overlap
                repeated = len(overlap)
            current.append(piece)
        new = current[repeated:]
        if len(chunks) > first_on_page and sum(n for _, n in new) <= overlap_tokens:
            tail = " ".join(t for t, _ in new)
            chunks[-1] = Chunk(page.number, f"{chunks[-1].text} {tail}")
        elif current:
            chunks.append(Chunk(page.number, " ".join(t for t, _ in current)))
    return chunks
