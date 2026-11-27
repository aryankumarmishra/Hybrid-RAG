# Benchmarks and evaluation

## Recorded runs

Each retrieval experiment used the same fixed query set, corpus and cutoff for all four strategies. The variants were BM25, dense cosine search, RRF hybrid and hybrid with a cross-encoder. Data, model revisions, query and corpus fingerprints, tail latencies and ranks are stored in the report JSON.

| SciFact strategy | Precision@5 | Recall@5 | MRR@5 | nDCG@5 | Mean retrieval | P50 | P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.193 | 0.853 | 0.792 | 0.801 | 5.9 ms | 5.5 ms | 10.0 ms |
| Vector | 0.183 | 0.833 | 0.793 | 0.798 | 36.2 ms | 29.6 ms | 74.2 ms |
| Hybrid | 0.200 | 0.886 | 0.815 | 0.830 | 37.3 ms | 34.0 ms | 69.7 ms |
| Hybrid + rerank | 0.200 | 0.875 | 0.829 | 0.838 | 1271.0 ms | 1033.4 ms | 1864.2 ms |

On the held-out SciFact subset, **hybrid search reached 88.6% Recall@5** versus 85.3% for BM25 and 83.3% for vector search. Reranking raised nDCG@5 from 0.830 to 0.838, with 87.5% recall and 1864.2 ms P95 latency versus 69.7 ms without reranking. Hybrid without reranking had the highest macro recall. The reranker had the highest nDCG and MRR. Warm process RSS was 756.9 MiB and sampled peak was 919.9 MiB. [SciFact JSON](reports/scifact-test-60.json) · [SciFact CSV](reports/scifact-test-60.csv)

The Ops handbook run recorded 100% Recall@5 and 100% reference token F1 with hybrid reranking across 16 labeled answerable questions. It abstained on both unsupported questions. Mean answer latency was 283.5 ms and P95 was 488.5 ms. Each strategy retrieved the relevant passage in the top position for all 16 answerable questions and logged 100% valid proposed citations. Sampled peak process RSS was 713.0 MiB. [Ops JSON](reports/ops-handbook.json) · [Ops CSV](reports/ops-handbook.csv) · [Offline evaluation JSON](reports/ops-handbook-evaluation.json)

On the same 24 passages across three warmed trials, batch encoding averaged 274.76 ms, individual encoding 374.87 ms and SQLite cache lookup 0.72 ms. The batched path used 26.7% less wall time in this run. The cache measurement uses precomputed vectors.

## Metrics and experimental controls

- **Precision@K** is judged relevant items returned in the first $K$ ranks divided by $K$. Missing entries have zero gain. **Recall@K** divides by all known relevant items for that query.
- **MRR@K** averages the reciprocal rank of the first relevant item within $K$. Queries with no hit contribute zero. **nDCG@K** divides observed discounted gain, $\sum_i (2^{rel_i}-1)/\log_2(i+1)$ for ranks starting at one, by the ideal ranking's discounted gain.
- **Response token F1** uses the intersection of normalized answer and reference token counts. It rewards lexical overlap. Citation validity is the fraction of proposed claims whose quote can be located in the cited passage. Abstentions contribute to abstention rates and reference F1 where a reference exists. They have no proposed citations.
- **Latency** uses a monotonic clock and is measured per query with warmed models. The benchmark rotates the order in which the strategies are run. Retrieval includes query encoding and reranking when enabled. End-to-end includes answer generation and validation and omits network and browser time.
- **Memory** reports process RSS rather than model weights alone. The process is sampled at approximately 20 ms for the full run. Per-strategy maximum RSS in the JSON/CSV refers to snapshots at query completion while both models remain loaded.
- **Token use** comes from the generation provider. The extractive benchmark has no model generation calls. SciFact runs retrieval only. These token fields are null. Judge calls are outside retrieval and generation timing.
- Each SciFact strategy retrieves at most five chunks. Before document-level scoring, repeated source documents are collapsed without backfilling. This includes a possible rank penalty for multiple chunks from one document.
- The reported metrics are macro-averages across queries with relevance labels. The two unanswerable Ops handbook queries are included in abstention testing and latency. They have undefined retrieval accuracy.
- There is no training on either test run. The selected SciFact test set was measured with fixed model revisions and default candidate parameters. Prepare a separate train subset before tuning. The original demo set is intentionally easy. SciFact distractors are sampled uniformly and some may be relevant but unjudged. These scores describe the subsets and should not be read as full BEIR leaderboard scores.
- The experiment ran on Python 3.12 on Linux in a managed x86-64 environment with a two-vCPU quota and two PyTorch threads, local Qdrant and no competing inference service. Shared CPU scheduling can affect the timing. RTX 4060, remote vector store and live provider results require separate measurement.

## Dataset sources and terms

**Ops handbook.** Eight original fictional Markdown guides, 24 indexed sections, 16 reference answers and two intentionally unsupported questions. The files and labels are included under the repository MIT license.

**SciFact.** Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020, via the BEIR packaging from Thakur et al. The script reads the official BeIR Hugging Face corpus and qrels mirrors from pinned revisions. The mirror marks its packaging CC BY-SA 4.0. The original SciFact license states CC BY 4.0 for claim/evidence annotations and ODC-By 1.0 for the abstract data. The repository stores provenance and measured ranks but does not redistribute the abstracts or claim text. [Original dataset license](https://github.com/allenai/scifact/blob/master/LICENSE.md) · [BEIR corpus](https://huggingface.co/datasets/BeIR/scifact) · [BEIR qrels](https://huggingface.co/datasets/BeIR/scifact-qrels) · [Pinned URLs and checksums](data/scifact-provenance.json)

The default preparation samples 60 test queries with seed 4060, keeps all their positive abstracts, then samples random distractors to reach 500 documents. Titles become Markdown headings. Queries retain the original claim text. The relevance unit is the abstract ID. Answer generation is disabled for this task because BEIR qrels identify relevant documents and do not supply answer references.

**Models.** The sentence-transformer `all-MiniLM-L6-v2` and cross-encoder `ms-marco-MiniLM-L6-v2` are Apache-2.0 model releases. Each has roughly 22–23 million parameters. Pinned safe weight files are about 90 MB each. Real process RSS also includes libraries, activations, Qdrant, the Python runtime and loaded dataset or judge dependencies. [Bi-encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Cross-encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

## Reproduce the experiments

From a clean checkout:

```bash
uv sync --locked --extra judge
export PYTHONPATH=backend
export HF_HUB_DISABLE_XET=1
uv run --no-sync python -m rag_engine.cli benchmark --optimization --output runtime/reports
uv run --no-sync python -m rag_engine.cli evaluate --output runtime/reports
uv run --no-sync python scripts/prepare_scifact.py --out runtime/scifact --split test
uv run --no-sync python -m rag_engine.cli benchmark \
  --corpus runtime/scifact/corpus --questions runtime/scifact/questions.json \
  --name scifact-test-60 --unit document --no-generation --output runtime/reports
```

Use `--out runtime/scifact-train --split train` to prepare a development subset. For a complete external reproduction, keep the revisions, selection seed, cutoff, chunking and candidate cap fixed. The full benchmark runner can accept other labeled data with filenames or passage labels matching the format in `data/demo-questions.json`.

## Run a Ragas judge

Ragas uses an independent model and embeddings. The fixture-backed adapter tests exercise metric selection and partial score coverage without generating a measured report. The checked-in evaluation uses offline reference and citation checks.

For Ollama, provision a suitable judge and embeddings ahead of time. A small quantized model can be used for integration checks, while judge quality and schema adherence should be evaluated independently.

```bash
ollama pull qwen2.5:3b
ollama pull all-minilm
export RAG_JUDGE_PROVIDER=ollama
export RAG_JUDGE_URL=http://127.0.0.1:11434
export RAG_JUDGE_MODEL=qwen2.5:3b
export RAG_JUDGE_EMBEDDING_MODEL=all-minilm
PYTHONPATH=backend uv run --no-sync python -m rag_engine.cli evaluate --judge --output runtime/reports
```

For a compatible hosted API, set `RAG_JUDGE_PROVIDER=openai`, a base URL including `/v1`, the chat and embedding model IDs, and the backend `RAG_JUDGE_API_KEY` secret. The judge evaluates faithfulness and answer relevance for answered questions, plus context precision, context recall and correctness when references are available. Missing or invalid judge responses contribute to reduced coverage and leave unmeasured scores null. Manually inspect claims and primary sources before treating any answer as fact.
