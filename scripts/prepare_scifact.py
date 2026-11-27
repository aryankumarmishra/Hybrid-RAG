"""Download pinned BEIR SciFact artifacts and prepare a deterministic held-out subset."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

DATASET = "https://huggingface.co/datasets/BeIR/scifact/resolve/b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS = "https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"


def fetch(address: str) -> bytes:
    with urlopen(address, timeout=60) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runtime/scifact"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--queries", type=int, default=60)
    parser.add_argument("--documents", type=int, default=500)
    args = parser.parse_args()

    sources = {
        "corpus": f"{DATASET}/corpus/corpus-00000-of-00001.parquet",
        "queries": f"{DATASET}/queries/queries-00000-of-00001.parquet",
        "qrels": f"{QRELS}/{args.split}.tsv",
    }
    raw = {key: fetch(url) for key, url in sources.items()}
    corpus = {row["_id"]: row for row in pq.read_table(io.BytesIO(raw["corpus"])).to_pylist()}
    queries = {row["_id"]: row["text"] for row in pq.read_table(io.BytesIO(raw["queries"])).to_pylist()}
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw["qrels"].decode()), delimiter="\t"):
        if int(row["score"]) > 0:
            labels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    rng = random.Random(4060)
    selected = sorted(rng.sample(sorted(labels), args.queries))
    positives = {item for query in selected for item in labels[query]}
    if not len(positives) <= args.documents <= len(corpus):
        parser.error("document limit must fit all judged positives and the source corpus")
    negatives = rng.sample(sorted(corpus.keys() - positives), args.documents - len(positives))
    if args.out.exists():
        parser.error("output directory already exists, select a fresh directory")
    passages = args.out / "corpus"
    passages.mkdir(parents=True)
    for docid in sorted(positives | set(negatives)):
        doc = corpus[docid]
        (passages / f"{docid}.md").write_text(f"# {doc['title']}\n\n{doc['text']}\n", encoding="utf-8")
    examples = [{"id": key, "question": queries[key], "relevant": labels[key]} for key in selected]
    (args.out / "questions.json").write_text(json.dumps(examples, indent=2) + "\n")
    provenance = {
        "sources": sources,
        "sha256": {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()},
        "split": args.split,
        "seed": 4060,
        "queries": len(selected),
        "documents": args.documents,
        "known_positive_documents": len(positives),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Prepared {len(selected)} {args.split} queries and {args.documents} documents in {args.out}")


if __name__ == "__main__":
    main()
