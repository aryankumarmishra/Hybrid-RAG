# Hybrid RAG & Evaluation Engine

Hybrid RAG is a document search and question-answering workbench for comparing retrieval strategies and checking the evidence behind an answer. It pairs a FastAPI service with a seven-view React dashboard and includes an independent benchmark runner.

[Open the live read-only demo](https://rag-api-production-b9675c64.up.railway.app)

![Overview showing the document index, measured retrieval comparison and recent runs](docs/overview.png)

## Why this project exists

Keyword search is effective for exact names and identifiers. Embedding search can recover paraphrases that share few keywords. A jointly encoded query and passage can improve ordering but costs more CPU time. This project lets you measure each trade-off on labeled data and trace answers to the passages that support them.

- Index PDF, TXT, Markdown, DOCX and CSV with source metadata, deduplication, overlapping chunks, deletion and reindexing.
- Compare BM25, vector search, RRF hybrid search and hybrid with cross-encoder reranking.
- Open inline citations to read the original indexed passage. Generate with the extractive baseline, Ollama or an OpenAI-compatible endpoint.
- Browse measured JSON and CSV reports and run Ragas with a separately configured judge.
- Run the public demo in read-only mode or unlock a private library with a workspace key.

## Architecture

```mermaid
flowchart LR
    Files["PDF, TXT, Markdown, DOCX, CSV"] --> Index["Parse, chunk and deduplicate"]
    Index --> DB["SQLite metadata and source text"]
    Index --> Embed["PyTorch MiniLM embeddings"]
    Embed --> Qdrant["Qdrant cosine search"]
    DB --> BM25["Sparse BM25 index"]
    UX["React + TypeScript + Tailwind"] <--> API["FastAPI REST + SSE"]
    API --> BM25
    API --> Qdrant
    BM25 --> RRF["Rank fusion"]
    Qdrant --> RRF
    RRF --> CE["Optional MiniLM cross-encoder"]
    CE --> Answer["Grounded generation and citation audit"]
    Answer --> API
    Answer --> Judge["Offline evaluation and optional Ragas"]
    Judge --> Reports["JSON + CSV"]
    Reports --> UX
```

Python 3.12, FastAPI, PyTorch, Sentence Transformers, BM25, Qdrant, SQLite, Ragas, React, TypeScript, Tailwind, Docker, Pytest, Playwright and GitHub Actions. The dual encoder embeds query and passages independently. BM25 computes length-normalized term frequencies weighted by inverse document frequency. Cosine ranks normalized 384-dimensional vectors. Reciprocal Rank Fusion adds $1/(60+\mathrm{rank})$ for each candidate's ranks. The cross-encoder jointly scores shortlisted query–passage pairs. [Architecture and ranking equations](ARCHITECTURE.md)

## Run locally

Use Linux, WSL2 or Docker. The checked-in `uv.lock` installs the CPU build of PyTorch on Linux.

```bash
git clone https://github.com/aryankumarmishra/Hybrid-RAG.git
cd Hybrid-RAG
uv sync --locked --extra judge
npm --prefix frontend ci
npm --prefix frontend run build
cp .env.example .env
PYTHONPATH=backend HF_HUB_DISABLE_XET=1 uv run --no-sync uvicorn rag_engine.main:app \
  --host 127.0.0.1 --port 8080
```

Open [the local dashboard](http://127.0.0.1:8080) and try “How long are daily database snapshots retained?” The first run downloads two pinned MiniLM models. For frontend iteration, start the API locally on port `8000` and run `npm --prefix frontend run dev` in another terminal. The Vite development server proxies API calls.

For private editing, set `RAG_PUBLIC_DEMO=false` and provision a random `RAG_ADMIN_KEY` of at least 20 characters. Set `RAG_SEED_DEMO=false` and use a new `RAG_DATA_DIR` for a separate empty workspace. Reload the server and enter the key in the browser. The client holds the key in memory for the session.

### Docker and RTX 4060 development

```bash
docker compose up --build -d
python scripts/smoke_http.py http://127.0.0.1:8080
```

Compose keeps Qdrant and SQLite on separate named volumes. The public demo runs entirely on CPU. On a WSL2 or Linux host with a compatible NVIDIA driver, first install the locked environment, then replace the CPU wheel with the CUDA 12.6 PyTorch 2.6 build before starting the service:

```bash
uv pip install --reinstall-package torch --index-url https://download.pytorch.org/whl/cu126 'torch==2.6.0'
RAG_DEVICE=auto PYTHONPATH=backend uv run --no-sync uvicorn rag_engine.main:app --port 8080
```

The `--no-sync` flag keeps the selected device build in the active environment. Use the CPU path to reproduce the checked-in runs. On a 16 GB laptop, start with default retrieval limits and a small, quantized 1.5B to 3B Ollama model. Actual GPU and RAM use depends on the model, quantization, prompt length and concurrent requests. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) · [Ollama model library](https://ollama.com/library/qwen2.5)

### Enable Ollama or a hosted API

| Setting | Ollama | OpenAI-compatible |
|---|---|---|
| `RAG_PROVIDER` | `ollama` | `openai` |
| `RAG_LLM_URL` | `http://127.0.0.1:11434` | Provider base URL including `/v1` |
| `RAG_LLM_MODEL` | Example `qwen2.5:1.5b` | A model supporting JSON output |
| `RAG_LLM_API_KEY` | Leave empty for local Ollama | Backend secret |

For Compose, use `docker compose --profile ollama up -d`, pull the selected model with `docker compose exec ollama ollama pull qwen2.5:1.5b`, set `RAG_LLM_URL=http://ollama:11434` and recreate the engine with `docker compose up -d --force-recreate engine`. For a Ragas container, also set `INSTALL_JUDGE=1` at build time. The public demo defaults to extractive generation, so queries require no paid provider.

## API

Swagger UI is at [localhost:8080/docs](http://127.0.0.1:8080/docs) and OpenAPI JSON at `/openapi.json`. Private routes accept `Authorization: Bearer <workspace-key>`.

| Method | Path under `/api/v1` | Purpose |
|---|---|---|
| GET | `/health/live`, `/health/ready` | Liveness and vector readiness |
| GET | `/settings`, `/overview` | Active settings, corpus counts and recent reports |
| GET, POST | `/documents` | List or queue a multipart upload |
| DELETE | `/documents/{id}` | Queue deletion |
| POST | `/documents/{id}/reindex` | Rechunk and replace the document revision |
| GET | `/sources/{chunk_id}` | Read a source passage |
| POST | `/search`, `/compare` | Retrieve or compare four strategy rankings |
| POST | `/answer`, `/answer/stream` | Answer in JSON or as server-sent events |
| POST | `/evaluations`, `/benchmarks` | Queue a private experiment |
| GET | `/jobs/{id}` | Check a background job |
| GET | `/reports`, `/reports/{id}` | List or inspect reports |
| GET | `/reports/{id}/download/{ext}` | Download JSON or an available CSV |

```bash
curl -sS http://127.0.0.1:8080/api/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"How long are daily database snapshots retained?","mode":"hybrid","top_k":5,"rerank":true}'
```

![Search result with a grounded citation and its expanded original passage](docs/search.png)

## Datasets and measured results

The original Ops handbook corpus consists of eight fictional operational guides and 18 labeled questions. Sixteen have answer spans and two test abstention. The held-out BEIR SciFact run samples 60 test queries and 500 abstracts, with all known positives for those queries plus deterministic distractors. Corpus text is fetched separately and excluded from the repository and public demo. The two datasets serve distinct evaluation purposes. [Dataset provenance and methodology](BENCHMARKS.md)

On the held-out SciFact subset, **hybrid search reached 88.6% Recall@5** versus 85.3% for BM25 and 83.3% for vector search. Reranking raised nDCG@5 from 0.830 to 0.838, with 87.5% recall and 1864.2 ms P95 latency versus 69.7 ms without reranking.

The Ops handbook run recorded 100% Recall@5 and 100% reference token F1 with hybrid reranking across 16 labeled answerable questions. It abstained on both unsupported questions. Mean answer latency was 283.5 ms and P95 was 488.5 ms.

See [BENCHMARKS.md](BENCHMARKS.md) for the exact run commands, full metrics, judge setup, model settings and dataset terms. The dashboard loads reports from [reports/](reports/).

## Deployment and engineering limits

The included CPU Docker configuration supports a same-origin public demo or separate Vercel and API deployments. GitHub Actions checks the repository and builds a release image. [Owner deployment commands and provider comparison](DEPLOYMENT.md)

Page citations refer to parser-extracted text. Scanned PDFs require OCR before upload. The extractive baseline depends on question overlap and sometimes abstains on paraphrases. Citation validity verifies quote membership. Ragas estimates quality through a judge model and should be read with score coverage. The benchmark measures a warm single-process workload. A hosted LLM, remote Qdrant or concurrent clients will change both latency and memory.

Future work includes OCR, token-aware chunking, harder negative sampling, labeled entailment checks and per-tenant authentication with an external durable job store.

## Project materials

[Architecture](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md) · [Deployment](DEPLOYMENT.md) · [Interview guide and resume bullets](INTERVIEW_GUIDE.md) · [Contributing](CONTRIBUTING.md) · [Progress](PROGRESS.md) · [License](LICENSE)
