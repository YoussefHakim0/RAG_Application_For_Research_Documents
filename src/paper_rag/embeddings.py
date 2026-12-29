"""Local sentence embeddings: all-MiniLM-L6-v2 on ONNX Runtime, CPU only."""

import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Protocol

import httpx2
import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation

MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised float32 row per text."""

    def count_tokens(self, text: str) -> int: ...


def _download_model(target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "model.tar.gz"
        digest = hashlib.sha256()
        with (
            httpx2.stream("GET", MODEL_URL, timeout=60, follow_redirects=True) as response,
            archive.open("wb") as out,
        ):
            response.raise_for_status()
            for block in response.iter_bytes():
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Embedding model checksum mismatch; refusing to use the download.")
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        shutil.move(Path(tmp) / "onnx", target)


class MiniLMEmbedder:
    def __init__(self, model_dir: Path):
        path = model_dir / "all-MiniLM-L6-v2"
        if not path.exists():
            _download_model(path)
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json")).compile()
        self._session = ort.InferenceSession(
            str(path / "model.onnx"), providers=["CPUExecutionProvider"]
        )

    def count_tokens(self, text: str) -> int:
        encoding = self._tokenizer.encode(
            text, add_special_tokens=False, padding=None, truncation=None
        )
        return len(encoding.ids)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        # Batch texts of similar length together, so short ones carry less padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            rows = order[start : start + batch_size]
            encoded = self._tokenizer.encode_batch(
                [texts[i] for i in rows],
                padding=Padding(),
                truncation=Truncation(max_length=MAX_TOKENS),
            )
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = self._session.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            weights = mask[:, :, None]
            pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            vectors[rows] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return vectors
