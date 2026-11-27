import csv
import hashlib
import json
import os
import platform
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil

from .engine import Engine
from .evaluation import Example, make_sample, mean, retrieval_metrics, token_f1
from .generation import answer
from .storage import Chunk, utc_now

STRATEGIES = [
    ("bm25", "BM25", "bm25", False),
    ("vector", "Vector", "vector", False),
    ("hybrid", "Hybrid", "hybrid", False),
    ("hybrid_rerank", "Hybrid + rerank", "hybrid", True),
]


class MemorySampler:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.done = Event()

    def add(self) -> None:
        self.peak = max(self.peak, self.process.memory_info().rss)

    def _poll(self) -> None:
        while not self.done.wait(0.02):
            self.add()

    def __enter__(self) -> "MemorySampler":
        self.base = self.peak = self.process.memory_info().rss
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.done.set()
        self.thread.join()
        self.add()


def label(hit: dict, unit: str) -> str:
    if unit == "document":
        return Path(hit["name"]).stem
    return f"{hit['name']}#{hit['ordinal']}"


def index_fingerprint(engine: Engine) -> str:
    rows = sorted(
        (doc.name, doc.digest, doc.chunk_words, doc.chunk_overlap) for doc in engine.documents.values()
    )
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def load_examples(path: Path) -> list[Example]:
    examples = [Example(**row) for row in json.loads(path.read_text())]
    if not examples:
        raise ValueError("Provide at least one benchmark question.")
    if len({example.id for example in examples}) != len(examples):
        raise ValueError("Evaluation question IDs must be unique.")
    return examples


def benchmark(
    engine: Engine,
    examples: list[Example],
    top_k: int,
    dataset: str,
    unit: str,
    *,
    run_judge: bool = False,
    run_generation: bool = True,
    optimization: dict | None = None,
) -> dict:
    if not 1 <= top_k <= engine.settings.max_top_k:
        raise ValueError("K exceeds the configured retrieval limit.")
    if run_judge and (not run_generation or engine.settings.judge_provider == "disabled"):
        raise ValueError("A configured Ragas judge and generation are required for judge runs.")
    with engine.lock:
        ids = {label({"name": c.name, "ordinal": c.ordinal}, unit): c.text for c in engine.chunks.values()}
        missing = {
            item for example in examples for item, grade in example.relevant.items() if grade > 0
        } - ids.keys()
        if missing:
            raise ValueError("One or more relevance labels are missing from the active corpus.")
        if unit == "passage":
            examples = [
                replace(
                    e,
                    reference_contexts=e.reference_contexts
                    or [ids[key] for key, grade in e.relevant.items() if grade > 0],
                )
                for e in examples
            ]
        return _benchmark(engine, examples, top_k, dataset, unit, run_judge, run_generation, optimization)


def _benchmark(engine, examples, top_k, dataset, unit, run_judge, run_generation, optimization) -> dict:
    # Warm both models before recording. Rotate first strategy to reduce order bias.
    engine.search("Find a passage about the operating process.", "hybrid", top_k, True)
    rows: dict[str, list[dict]] = {item[0]: [] for item in STRATEGIES}
    generated: dict[str, list[dict]] = {item[0]: [] for item in STRATEGIES}
    with MemorySampler() as memory:
        for i, example in enumerate(examples):
            offset = i % len(STRATEGIES)
            for key, _, mode, rerank in STRATEGIES[offset:] + STRATEGIES[:offset]:
                start = perf_counter()
                search = engine.search(example.question, mode, top_k, rerank)
                response = answer(search, engine.settings) if run_generation else None
                e2e_ms = (perf_counter() - start) * 1000
                ranked = list(dict.fromkeys(label(hit, unit) for hit in search["hits"]))
                row = {
                    "question_id": example.id,
                    **retrieval_metrics(ranked, example.relevant, top_k),
                    "retrieval_ms": search["latency_ms"],
                    "e2e_ms": e2e_ms if response else None,
                    "rss_mib": memory.process.memory_info().rss / 2**20,
                    "returned": len(search["hits"]),
                    "ranking": ranked,
                }
                if response:
                    generated[key].append(response)
                    row.update(
                        {
                            "reference_token_f1": token_f1(
                                "" if response["abstained"] else response["answer"], example.reference
                            )
                            if example.reference
                            else None,
                            "citation_validity": response["audit"]["citation_validity"],
                            "unsupported_claims": response["audit"]["unsupported_claims"],
                            "input_tokens": response["usage"]["input_tokens"],
                            "output_tokens": response["usage"]["output_tokens"],
                            "abstained": response["abstained"],
                            "abstention_correct": response["abstained"] if not example.relevant else None,
                            "fallback": response["fallback"],
                        }
                    )
                rows[key].append(row)
    summaries = []
    averages = [
        "precision",
        "recall",
        "mrr",
        "ndcg",
        "retrieval_ms",
        "e2e_ms",
        "rss_mib",
        "reference_token_f1",
        "citation_validity",
        "unsupported_claims",
        "input_tokens",
        "output_tokens",
        "abstained",
        "abstention_correct",
        "fallback",
    ]
    for key, title, _, _ in STRATEGIES:
        values = rows[key]
        summary = {
            "strategy": key,
            "label": title,
            **{metric: mean(r.get(metric) for r in values) for metric in averages},
        }
        for field in ("retrieval_ms", "e2e_ms"):
            observations = [r[field] for r in values if r[field] is not None]
            for p in (50, 95):
                summary[f"{field}_p{p}"] = float(np.percentile(observations, p)) if observations else None
        summary["stage_rss_max_mib"] = max(row["rss_mib"] for row in values)
        summary["evaluation"] = make_sample(engine.settings, generated[key], examples) if run_judge else None
        summaries.append(summary)
    return {
        "id": uuid4().hex[:12],
        "created_at": utc_now(),
        "dataset": dataset,
        "unit": unit,
        "index_sha256": index_fingerprint(engine),
        "question_sha256": hashlib.sha256(
            json.dumps(
                [(e.id, e.question, e.relevant, e.reference) for e in examples], sort_keys=True
            ).encode()
        ).hexdigest(),
        "queries": len(examples),
        "judged_queries": sum(bool(e.relevant) for e in examples),
        "top_k": top_k,
        "documents": len(engine.documents),
        "chunks": len(engine.chunks),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpu": os.cpu_count(),
            "thread_limit": engine.settings.model_threads,
            "device": getattr(engine.models, "device", "test"),
            "vector_store": "remote" if engine.settings.qdrant_url else "local",
            "embedding_model": engine.settings.embed_model,
            "embedding_revision": engine.settings.embed_revision,
            "reranker": engine.settings.rerank_model,
            "reranker_revision": engine.settings.rerank_revision,
            "candidates": engine.settings.candidates,
            "rerank_min_score": engine.settings.rerank_min_score,
            "batch_size": engine.settings.batch_size,
            "generation": engine.settings.provider if run_generation else "disabled",
            "generation_model": engine.settings.llm_model if run_generation else None,
            "ragas_judge": engine.settings.judge_model if run_judge else None,
        },
        "resources": {"warm_rss_mib": memory.base / 2**20, "peak_rss_mib": memory.peak / 2**20},
        "strategies": summaries,
        "rows": rows,
        "optimization": optimization,
    }


def measure_embeddings(engine: Engine) -> dict:
    items: list[Chunk] = list(engine.chunks.values())[:24]
    texts = [item.retrieval_text for item in items]
    if not texts:
        return {}
    engine.models.encode(["warm up"])
    batch, one_by_one, cache = [], [], []
    for trial in range(3):
        steps = [
            (batch, lambda: engine.models.encode(texts)),
            (one_by_one, lambda: [engine.models.encode([text]) for text in texts]),
            (cache, lambda: engine._embed(items)),
        ]
        for target, operation in steps[trial:] + steps[:trial]:
            start = perf_counter()
            operation()
            target.append((perf_counter() - start) * 1000)
    return {
        "passages": len(items),
        "trials": 3,
        "encode_batch_ms": mean(batch),
        "encode_individual_ms": mean(one_by_one),
        "warm_cache_lookup_ms": mean(cache),
    }


def save_report(report: dict, directory: Path, stem: str | None = None) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = stem or report["id"]
    json_path, csv_path = directory / f"{stem}.json", directory / f"{stem}.csv"
    with csv_path.with_suffix(".csv.tmp").open("w", newline="") as stream:
        rows = [
            {"strategy": strategy, **item} for strategy, entries in report["rows"].items() for item in entries
        ]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "ranking": json.dumps(row["ranking"])})
    csv_path.with_suffix(".csv.tmp").replace(csv_path)
    pending = json_path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(json_path)
    return json_path, csv_path
