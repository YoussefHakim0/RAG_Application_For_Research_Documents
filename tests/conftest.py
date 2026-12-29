import hashlib

import numpy as np
import pytest

from paper_rag.pipeline import Pipeline
from paper_rag.store import Store


class FakeEmbedder:
    """Bag-of-words vectors, so tests need no model download."""

    def embed(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, hashlib.md5(word.strip(".,?").encode()).digest()[0]] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def count_tokens(self, text):
        return len(text.split())


@pytest.fixture
def pipeline(tmp_path):
    return Pipeline(Store(tmp_path / "index.db"), FakeEmbedder())


@pytest.fixture
def cv(tmp_path):
    path = tmp_path / "cv.md"
    path.write_text("Sam built a search engine in Python. Sam speaks Arabic and English.")
    return path
