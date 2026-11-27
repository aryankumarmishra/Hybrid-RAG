# Development checklist

- [x] Inspect the environment, design the architecture and initialize Git
- [x] Parse, chunk, cache and index the five supported formats
- [x] Implement BM25, Qdrant retrieval, reciprocal rank fusion and cross-encoder reranking
- [x] Generate cited answers with a grounded fallback and staged SSE
- [x] Build independent evaluation and benchmark runners
- [x] Run the original Ops handbook and held-out SciFact CPU benchmarks
- [x] Integrate the seven dashboard views and verify search, citations and exports in Chromium
- [x] Verify the non-root CPU container and its embedded Qdrant startup
- [x] Prepare GitHub CI, container release and owner deployment instructions
- [x] Complete screenshots, architecture, interview materials and measured resume bullets
- [x] Deploy the read-only Railway service and verify its public URL
- [x] Publish the Git history to a GitHub repository

## Verification

The Python suite passed 23 unit, integration and browser tests. The real MiniLM model smoke test exercised all four retrieval paths, reindexing and deletion. The frontend TypeScript check and production build passed. The CPU container passed the HTTP smoke test for readiness, page serving, all four strategies, streaming, original source text, CSV export and public access restrictions.

The public Railway deployment ran from source commit `050d281` and passed the full HTTP smoke test on 27 November 2026. [Public demo](https://rag-api-production-b9675c64.up.railway.app)

A separate Qdrant 1.14.1 server passed the cited query and restart test against persisted SQLite metadata. Docker Compose configuration validation passed. The managed workspace exhausted disk space during the simultaneous two-container launch.

The repository contains measured reports and a separate offline evaluation. The Ragas wiring and provider request contracts have fixture-backed coverage. The saved evaluation has no live judge result.

## Implementation plan

The versioned FastAPI API wraps a single in-process engine. SQLite stores canonical source and chunk text. Qdrant performs vector search. Document revisions make replacement atomic for readers. The BM25 index is rebuilt from canonical state after a write. Bounded workers, a bounded job queue, rate limits and authenticated mutations protect service resources.

The MiniLM bi-encoder embeds text in batches. A separate cross-encoder optionally reranks the shortlist. An extractive baseline can answer without a remote model. Ollama and OpenAI-compatible adapters request verifiable evidence quotes. The independent evaluator supports reference metrics and optional Ragas.

The seven React views use the same API and saved measured reports. One Docker image serves the public demo on a CPU host and can also use a separately hosted Qdrant instance with persistent metadata. See [DEPLOYMENT.md](DEPLOYMENT.md) for authenticated publication commands.
