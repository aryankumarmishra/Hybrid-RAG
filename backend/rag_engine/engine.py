import hashlib
from dataclasses import asdict
from threading import RLock
from time import perf_counter
from typing import Literal
from uuid import uuid4

import structlog

from .config import Settings
from .ingest import InvalidDocument, chunk, parse
from .models import Models, TransformerModels, Vector
from .retrieval import BM25, reciprocal_rank_fusion
from .storage import Chunk, Document, Store, VectorStore, utc_now

Mode = Literal["bm25", "vector", "hybrid"]
logger = structlog.get_logger()


class MissingDocument(ValueError):
    pass


class Engine:
    def __init__(self, settings: Settings, models: Models | None = None):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.models = models or TransformerModels(settings)
        self.store = Store(settings.data_dir / "metadata.sqlite3")
        self.vectors = VectorStore(settings)
        self.store.bind_index(f"{self.models.fingerprint}|{settings.qdrant_url}|{settings.collection}")
        self.lock = RLock()
        self._refresh()
        self._cleanup()
        if self.chunks and not self.vectors.ready():
            indexed = list(self.chunks.values())
            self.vectors.upsert(indexed, self._embed(indexed))

    def _refresh(self) -> None:
        self.documents = {doc.id: doc for doc in self.store.documents()}
        self.chunks = self.store.chunks()
        self.bm25 = BM25({id_: item.retrieval_text for id_, item in self.chunks.items()})

    def _cleanup(self) -> None:
        for revision in self.store.retired():
            try:
                self.vectors.delete([revision])
                self.store.cleanup([revision])
            except Exception:
                logger.warning("retired_revision_cleanup_deferred")
                break

    def close(self) -> None:
        self.vectors.client.close()
        self.store.db.close()

    def _embed(self, chunks: list[Chunk]) -> list[Vector]:
        keys, found, missing = [], {}, {}
        for item in chunks:
            text = item.retrieval_text
            key = hashlib.sha256(f"{self.models.fingerprint}\n{text}".encode()).hexdigest()
            keys.append(key)
            if key not in found and key not in missing:
                cached = self.store.cached(key)
                if cached is None:
                    missing[key] = text
                else:
                    found[key] = cached
        if missing:
            generated = dict(zip(missing, self.models.encode(list(missing.values())), strict=True))
            self.store.cache(generated, self.settings.max_cache_entries)
            found.update(generated)
        return [found[key] for key in keys]

    def ingest(
        self,
        files: list[tuple[str, bytes]],
        words: int | None = None,
        overlap: int | None = None,
        replacing: str | None = None,
    ) -> list[dict]:
        words = self.settings.chunk_words if words is None else words
        overlap = self.settings.chunk_overlap if overlap is None else overlap
        if not (4 <= words <= 250 and 0 <= overlap < words):
            raise InvalidDocument("Use 4–250 words per chunk and a smaller overlap.")
        with self.lock:
            entries, response = [], []
            documents = {doc.digest: doc for doc in self.documents.values()}
            old_doc = self.documents.get(replacing) if replacing else None
            if replacing and (old_doc is None or len(files) != 1):
                raise MissingDocument("Document could not be found.")
            total = len(self.chunks) - (old_doc.chunk_count if old_doc else 0)
            for name, raw in files:
                if not 0 < len(raw) <= self.settings.max_upload_bytes:
                    raise InvalidDocument("File is empty or exceeds the upload size limit.")
                digest = hashlib.sha256(raw).hexdigest()
                if digest in documents and replacing is None:
                    response.append({**asdict(documents[digest]), "duplicate": True})
                    continue
                pieces = chunk(parse(name, raw, self.settings.max_extracted_chars), words, overlap)
                total += len(pieces)
                if total > self.settings.max_chunks or (
                    len(self.documents) + len(entries) + (0 if old_doc else 1) > self.settings.max_documents
                ):
                    raise InvalidDocument("The collection would exceed its document or chunk limit.")
                document_id = old_doc.id if old_doc else str(uuid4())
                revision = str(uuid4())
                record = Document(
                    document_id,
                    name,
                    digest,
                    revision,
                    old_doc.created_at if old_doc else utc_now(),
                    len(raw),
                    len(pieces),
                    words,
                    overlap,
                )
                chunks = [
                    Chunk(str(uuid4()), document_id, name, revision, i, p.text, p.page, p.section)
                    for i, p in enumerate(pieces, 1)
                ]
                entries.append((record, raw, chunks))
                documents[digest] = record
                response.append({**asdict(record), "duplicate": False})
            if entries:
                blocks = [c for _, _, chunks in entries for c in chunks]
                self.store.stage([record.revision for record, _, _ in entries])
                try:
                    self.vectors.upsert(blocks, self._embed(blocks))
                    self.store.save(entries)
                    self._refresh()
                finally:
                    self._cleanup()
            return response

    def reindex(self, id_: str, words: int | None, overlap: int | None) -> dict:
        with self.lock:
            doc = self.documents.get(id_)
            raw = self.store.source(id_)
            if doc is None or raw is None:
                raise MissingDocument("Document could not be found.")
            size = doc.chunk_words if words is None else words
            stride = doc.chunk_overlap if overlap is None else overlap
            return self.ingest([(doc.name, raw)], size, stride, replacing=id_)[0]

    def delete(self, id_: str) -> None:
        with self.lock:
            doc = self.documents.get(id_)
            if doc is None:
                raise MissingDocument("Document could not be found.")
            self.store.delete(doc)
            self._refresh()
            self._cleanup()

    def seed(self) -> None:
        if not self.documents:
            files = sorted(self.settings.demo_dir.glob("*.md"))
            if files:
                self.ingest([(p.name, p.read_bytes()) for p in files])

    def search(self, query: str, mode: Mode, k: int, rerank: bool = False) -> dict:
        start = perf_counter()
        with self.lock:
            limit = max(k, self.settings.candidates) if mode == "hybrid" or rerank else k
            sparse = self.bm25.search(query, limit) if mode != "vector" else []
            dense = []
            if self.chunks and mode != "bm25":
                vector = self.models.encode([query])[0]
                dense = self.vectors.search(vector, limit, [d.revision for d in self.documents.values()])
            if mode == "hybrid":
                ranking = reciprocal_rank_fusion(
                    (id_ for id_, _ in sparse),
                    (id_ for id_, _ in dense),
                    tie_key=lambda id_: (self.chunks[id_].name, self.chunks[id_].ordinal, id_),
                )
            else:
                ranking = sparse if mode == "bm25" else dense
            ranking = ranking[:limit]
            original = dict(ranking)
            rerank_scores = {}
            if rerank and ranking:
                scores = self.models.rerank(query, [self.chunks[id_].retrieval_text for id_, _ in ranking])
                rerank_scores = dict(zip(original, scores, strict=True))
                ranking = [
                    (id_, score)
                    for id_, score in rerank_scores.items()
                    if score >= self.settings.rerank_min_score
                ]
                ranking.sort(key=lambda hit: -hit[1])
            hits = [
                {
                    **asdict(self.chunks[id_]),
                    "score": score,
                    "retrieval_score": original[id_],
                    "reranker_score": rerank_scores.get(id_),
                }
                for id_, score in ranking[:k]
            ]
        return {
            "query": query,
            "mode": mode,
            "rerank": rerank,
            "top_k": k,
            "hits": hits,
            "latency_ms": (perf_counter() - start) * 1000,
        }
