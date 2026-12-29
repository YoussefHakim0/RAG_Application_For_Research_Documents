"""One SQLite file holds the text, the BM25 index (FTS5) and the vectors.

Vector search is an exact scan in numpy. That needs no server and stays fast for
tens of thousands of chunks; beyond that, replace this class with pgvector or similar.
"""

import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    collection TEXT NOT NULL,
    name TEXT NOT NULL,
    title TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    pages INTEGER NOT NULL,
    UNIQUE (collection, name)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, text, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS revision (n INTEGER NOT NULL);
INSERT INTO revision SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM revision);
"""

# Without these, a natural-language question matches almost every chunk.
_STOPWORDS = frozenset(
    "a an and are as at be by can did do does for from had has have how i in is it its of on or "
    "that the their them there these they this to was were what when where which who why will "
    "with you your".split()
)


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    document: str
    title: str
    page: int
    text: str


@dataclass(frozen=True)
class Document:
    name: str
    title: str
    pages: int
    chunks: int


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.Lock()
        self._vectors: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection per call, so web server threads never share one."""
        db = sqlite3.connect(self._path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def has(self, collection: str, name: str, sha256: str) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT 1 FROM documents WHERE collection = ? AND name = ? AND sha256 = ?",
                (collection, name, sha256),
            ).fetchone()
        return row is not None

    def add(
        self,
        collection: str,
        name: str,
        title: str,
        sha256: str,
        pages: int,
        chunks: list[Chunk],
        vectors: np.ndarray,
    ) -> None:
        """Insert a document, replacing an earlier version with the same name."""
        with self._connect() as db:
            self._delete(db, collection, name)
            document_id = db.execute(
                "INSERT INTO documents (collection, name, title, sha256, pages)"
                " VALUES (?, ?, ?, ?, ?)",
                (collection, name, title, sha256, pages),
            ).lastrowid
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk_id = db.execute(
                    "INSERT INTO chunks (document_id, page, text, vector) VALUES (?, ?, ?, ?)",
                    (document_id, chunk.page, chunk.text, vector.astype("<f4").tobytes()),
                ).lastrowid
                db.execute(
                    "INSERT INTO chunks_fts (rowid, title, text) VALUES (?, ?, ?)",
                    (chunk_id, title, chunk.text),
                )
            db.execute("UPDATE revision SET n = n + 1")

    def delete(self, collection: str, name: str) -> bool:
        with self._connect() as db:
            deleted = self._delete(db, collection, name)
            db.execute("UPDATE revision SET n = n + 1")
        return deleted

    @staticmethod
    def _delete(db: sqlite3.Connection, collection: str, name: str) -> bool:
        db.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT c.id FROM chunks c"
            " JOIN documents d ON d.id = c.document_id WHERE d.collection = ? AND d.name = ?)",
            (collection, name),
        )
        cursor = db.execute(
            "DELETE FROM documents WHERE collection = ? AND name = ?", (collection, name)
        )
        return cursor.rowcount > 0

    def documents(self, collection: str) -> list[Document]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT d.name, d.title, d.pages, COUNT(c.id) FROM documents d"
                " LEFT JOIN chunks c ON c.document_id = d.id"
                " WHERE d.collection = ? GROUP BY d.id ORDER BY d.title",
                (collection,),
            ).fetchall()
        return [Document(*row) for row in rows]

    def search_vector(self, collection: str, query: np.ndarray, limit: int) -> list[int]:
        ids, matrix = self._matrix(collection)
        if not len(ids):
            return []
        scores = matrix @ query
        return [int(ids[i]) for i in np.argsort(-scores, kind="stable")[:limit]]

    def search_text(self, collection: str, query: str, limit: int) -> list[int]:
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOPWORDS]
        if not words:
            return []
        # Quoting every word keeps user input from being read as FTS5 syntax.
        match = " OR ".join(f'"{word}"' for word in words)
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid"
                " JOIN documents d ON d.id = c.document_id"
                " WHERE chunks_fts MATCH ? AND d.collection = ?"
                " ORDER BY bm25(chunks_fts), c.id LIMIT ?",
                (match, collection, limit),
            ).fetchall()
        return [row[0] for row in rows]

    def passages(self, chunk_ids: list[int]) -> list[Passage]:
        """Load chunks in the order given."""
        marks = ",".join("?" * len(chunk_ids))
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.id, d.name, d.title, c.page, c.text FROM chunks c"
                f" JOIN documents d ON d.id = c.document_id WHERE c.id IN ({marks})",
                chunk_ids,
            ).fetchall()
        by_id = {row[0]: Passage(*row) for row in rows}
        return [by_id[i] for i in chunk_ids if i in by_id]

    def _matrix(self, collection: str) -> tuple[np.ndarray, np.ndarray]:
        """All vectors of a collection, cached in memory until the index changes."""
        with self._lock, self._connect() as db:
            revision = db.execute("SELECT n FROM revision").fetchone()[0]
            cached = self._vectors.get(collection)
            if cached is None or cached[0] != revision:
                rows = db.execute(
                    "SELECT c.id, c.vector FROM chunks c JOIN documents d ON d.id = c.document_id"
                    " WHERE d.collection = ? ORDER BY c.id",
                    (collection,),
                ).fetchall()
                ids = np.array([row[0] for row in rows], dtype=np.int64)
                matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype="<f4")
                cached = (revision, ids, matrix.reshape(len(rows), -1) if rows else matrix)
                self._vectors[collection] = cached
        return cached[1], cached[2]
