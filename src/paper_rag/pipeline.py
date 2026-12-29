"""Ingestion and retrieval: the part of RAG that runs without an LLM."""

import hashlib
from pathlib import Path
from typing import Literal

from .chunking import chunk_pages
from .embeddings import Embedder
from .loaders import load
from .store import Passage, Store

Mode = Literal["vector", "bm25", "hybrid"]
MODES: tuple[Mode, ...] = ("vector", "bm25", "hybrid")

RRF_K = 60  # The constant from the original reciprocal rank fusion paper; not tuned here.
CANDIDATES = 50

# Raise this when loading, chunking or embedding changes, so files are indexed again.
INDEX_VERSION = b"1"


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge rankings by position, so their score scales never need to be compared."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


class Pipeline:
    def __init__(self, store: Store, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def ingest(
        self, path: Path, collection: str, title: str | None = None, name: str | None = None
    ) -> int:
        """Index one file. Returns the number of chunks added, or 0 if it is unchanged."""
        name = name or path.name
        title = title or Path(name).stem.replace("_", " ")
        digest = hashlib.sha256(
            b"\0".join([INDEX_VERSION, title.encode(), path.read_bytes()])
        ).hexdigest()
        if self.store.has(collection, name, digest):
            return 0
        pages = load(path)
        chunks = chunk_pages(pages, self.embedder.count_tokens)
        # A passage often says "our model" and never names it. Embedding the title with
        # the text ties the passage to its document.
        vectors = self.embedder.embed([f"{title}\n{chunk.text}" for chunk in chunks])
        self.store.add(collection, name, title, digest, pages[-1].number, chunks, vectors)
        return len(chunks)

    def search(
        self, query: str, collection: str, top_k: int = 10, mode: Mode = "hybrid"
    ) -> list[Passage]:
        rankings = []
        if mode in ("vector", "hybrid"):
            vector = self.embedder.embed([query])[0]
            rankings.append(self.store.search_vector(collection, vector, CANDIDATES))
        if mode in ("bm25", "hybrid"):
            rankings.append(self.store.search_text(collection, query, CANDIDATES))
        return self.store.passages(reciprocal_rank_fusion(rankings)[:top_k])
