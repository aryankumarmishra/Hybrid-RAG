import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from .config import Settings
from .models import Vector


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    name: str
    digest: str
    revision: str
    created_at: str
    size_bytes: int
    chunk_count: int
    chunk_words: int
    chunk_overlap: int


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    document_id: str
    name: str
    revision: str
    ordinal: int
    text: str
    page: int | None
    section: str | None

    @property
    def retrieval_text(self) -> str:
        return " ".join(filter(None, (Path(self.name).stem.replace("-", " "), self.section, self.text)))


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS documents(
                id TEXT PRIMARY KEY, name TEXT NOT NULL, digest TEXT UNIQUE NOT NULL,
                revision TEXT NOT NULL, created_at TEXT NOT NULL, size_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL, chunk_words INTEGER NOT NULL, chunk_overlap INTEGER NOT NULL,
                source BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks(
                id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                name TEXT NOT NULL, revision TEXT NOT NULL, ordinal INTEGER NOT NULL, text TEXT NOT NULL,
                page INTEGER, section TEXT
            );
            CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id, ordinal);
            CREATE TABLE IF NOT EXISTS embeddings(key TEXT PRIMARY KEY, vector BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS retirements(revision TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)

    def bind_index(self, fingerprint: str) -> None:
        row = self.db.execute("SELECT value FROM metadata WHERE key='index'").fetchone()
        if row and row[0] != fingerprint:
            raise RuntimeError("Index configuration changed. Use a new data directory or rebuild the corpus.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('index', ?)", (fingerprint,))

    def documents(self) -> list[Document]:
        return [
            Document(**dict(row))
            for row in self.db.execute(
                "SELECT id,name,digest,revision,created_at,size_bytes,chunk_count,chunk_words,chunk_overlap "
                "FROM documents ORDER BY name, id"
            )
        ]

    def chunks(self) -> dict[str, Chunk]:
        return {
            row["id"]: Chunk(**dict(row))
            for row in self.db.execute("SELECT * FROM chunks ORDER BY name, ordinal, document_id")
        }

    def source(self, document_id: str) -> bytes | None:
        row = self.db.execute("SELECT source FROM documents WHERE id=?", (document_id,)).fetchone()
        return row[0] if row else None

    def stage(self, revisions: list[str]) -> None:
        # Staged revisions are safe to purge until canonical metadata activates them.
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO retirements VALUES (?)", [(r,) for r in revisions])

    def save(self, entries: list[tuple[Document, bytes, list[Chunk]]]) -> None:
        with self.db:
            for doc, source, chunks in entries:
                row = self.db.execute("SELECT revision FROM documents WHERE id=?", (doc.id,)).fetchone()
                if row and row[0] != doc.revision:
                    self.db.execute("INSERT OR IGNORE INTO retirements VALUES (?)", (row[0],))
                self.db.execute("DELETE FROM documents WHERE id=?", (doc.id,))
                self.db.execute(
                    "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        doc.id,
                        doc.name,
                        doc.digest,
                        doc.revision,
                        doc.created_at,
                        doc.size_bytes,
                        doc.chunk_count,
                        doc.chunk_words,
                        doc.chunk_overlap,
                        source,
                    ),
                )
                self.db.executemany(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                    [
                        (c.id, c.document_id, c.name, c.revision, c.ordinal, c.text, c.page, c.section)
                        for c in chunks
                    ],
                )
                self.db.execute("DELETE FROM retirements WHERE revision=?", (doc.revision,))

    def delete(self, document: Document) -> None:
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO retirements VALUES (?)", (document.revision,))
            self.db.execute("DELETE FROM documents WHERE id=?", (document.id,))

    def retired(self) -> list[str]:
        return [row[0] for row in self.db.execute("SELECT revision FROM retirements")]

    def cleanup(self, revisions: list[str]) -> None:
        with self.db:
            self.db.executemany("DELETE FROM retirements WHERE revision=?", [(r,) for r in revisions])

    def cached(self, key: str) -> Vector | None:
        row = self.db.execute("SELECT vector FROM embeddings WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32) if row else None

    def cache(self, entries: dict[str, Vector], limit: int) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO embeddings VALUES (?,?)",
                [(key, value.tobytes()) for key, value in entries.items()],
            )
            self.db.execute(
                "DELETE FROM embeddings WHERE rowid IN ("
                "SELECT rowid FROM embeddings ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                (limit,),
            )


class VectorStore:
    def __init__(self, settings: Settings):
        self.name = settings.collection
        if settings.qdrant_url:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key.get_secret_value() or None,
                timeout=min(12, max(1, int(settings.timeout))),
                check_compatibility=False,
            )
        else:
            self.client = QdrantClient(
                path=str(settings.data_dir / "qdrant"), force_disable_check_same_thread=True
            )

    def ready(self) -> bool:
        return self.client.collection_exists(self.name)

    def ensure(self, dimension: int) -> None:
        if not self.ready():
            self.client.create_collection(
                self.name, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE)
            )

    @staticmethod
    def revisions_filter(revisions: list[str]) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="revision", match=models.MatchAny(any=revisions))]
        )

    def upsert(self, chunks: list[Chunk], vectors: list[Vector]) -> None:
        if chunks:
            self.ensure(len(vectors[0]))
        for start in range(0, len(chunks), 128):
            self.client.upsert(
                self.name,
                wait=True,
                points=[
                    models.PointStruct(id=c.id, vector=v.tolist(), payload={"revision": c.revision})
                    for c, v in zip(chunks[start : start + 128], vectors[start : start + 128], strict=True)
                ],
            )

    def delete(self, revisions: list[str]) -> None:
        if revisions and self.ready():
            self.client.delete(
                self.name, models.FilterSelector(filter=self.revisions_filter(revisions)), wait=True
            )

    def search(self, vector: Vector, limit: int, revisions: list[str]) -> list[tuple[str, float]]:
        if not revisions:
            return []
        result = self.client.query_points(
            self.name,
            query=vector.tolist(),
            limit=limit,
            with_payload=False,
            query_filter=self.revisions_filter(revisions),
        )
        return [(str(p.id), p.score) for p in result.points]
