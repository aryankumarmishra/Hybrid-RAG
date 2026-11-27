"""Exercise the real models, on-disk Qdrant and revision lifecycle."""

from tempfile import TemporaryDirectory
from pathlib import Path

from rag_engine.config import Settings
from rag_engine.engine import Engine


def main() -> None:
    with TemporaryDirectory() as folder:
        engine = Engine(Settings(data_dir=Path(folder)))
        try:
            doc = engine.ingest([("guide.txt", b"Cassette storage uses sealed polypropylene boxes.")])[0]
            assert engine.ingest([("alias.txt", b"Cassette storage uses sealed polypropylene boxes.")])[0][
                "duplicate"
            ]
            for mode, rerank in (("bm25", False), ("vector", False), ("hybrid", False), ("hybrid", True)):
                hits = engine.search("What boxes protect cassette storage?", mode, 2, rerank)["hits"]
                assert hits and hits[0]["document_id"] == doc["id"]
            old = set(engine.chunks)
            engine.reindex(doc["id"], 4, 1)
            assert set(engine.chunks).isdisjoint(old)
            engine.delete(doc["id"])
            assert engine.search("cassette", "hybrid", 2)["hits"] == []
            print("Ingestion, duplicate detection, 4 retrieval paths, reindex and deletion passed.")
        finally:
            engine.close()


if __name__ == "__main__":
    main()
