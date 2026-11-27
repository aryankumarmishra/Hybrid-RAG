# Architecture

The application runs as one FastAPI process with a React client. SQLite holds canonical documents, original file bytes, normalized passages, embedding cache entries and revision metadata. Qdrant stores normalized vectors and revision identifiers. BM25 keeps a token index and postings in process. The same engine serves the HTTP API and runs isolated CLI experiments.

```mermaid
flowchart LR
    UI["React, TypeScript and Tailwind"] --> API["FastAPI REST and SSE"]
    API --> Gate["Bounded query workers"]
    API --> Job["Authenticated background jobs"]
    Job --> Parse["Parse and chunk"]
    Parse --> Stored["SQLite canonical documents and cache"]
    Parse --> Model["MiniLM bi-encoder"]
    Model --> Vector["Qdrant cosine search"]
    Gate --> Sparse["BM25 postings"]
    Stored --> Sparse
    Gate --> Model
    Vector --> Fusion["Reciprocal Rank Fusion"]
    Sparse --> Fusion
    Fusion --> Rank["Optional MiniLM cross-encoder"]
    Rank --> Gen["Extractive, Ollama or hosted generation"]
    Gen --> Audit["Source quote and claim checks"]
    Audit --> API
    Audit --> Eval["Offline metrics and optional Ragas"]
    Eval --> Reports["JSON and CSV reports"]
    Reports --> API
```

## Ingestion and consistency

1. Validate the path-free filename, allowed extension and request size. Given supported file types, parse TXT and Markdown as UTF-8, preserve PDF page numbers, keep Markdown headings and CSV row labels, and read DOCX paragraphs and tables. Empty and encrypted PDFs fail clearly.
2. Normalize Unicode and whitespace. Split each parser unit into a word window with overlap, without crossing PDF page boundaries. SHA-256 detects duplicate file content. Each chunk carries a document ID, revision, ordinal and optional page or section.
3. Cache the embedding by model revision and retrieval text hash. Generate cache misses in batches. Stage a new document revision in SQLite, write its Qdrant vectors, then commit canonical metadata and swap the in-memory search view while holding the engine lock.
4. Query Qdrant with active revisions only. A failed or interrupted write leaves the old revision active. Staged and retired revisions are removed after writes or on startup. Reindexing keeps the document ID and produces new chunk IDs. Deletion removes the document from the active set before attempting vector cleanup.

Embedded Qdrant uses its own on-disk directory in development. For durable hosting, mount the SQLite directory and keep it paired with its Qdrant collection. Back up both together. If a missing collection can be rebuilt, startup re-embeds or reads cached embeddings from canonical chunks. A partial or manually modified external index should be rebuilt against a fresh namespace.

## Ranking

**BM25** scores term frequency and discounts terms common across the corpus. For term $t$ in document $d$, with frequency $f$, document frequency $df$, corpus size $N$, document length $|d|$ and average length $\overline{|d|}$:

$$\operatorname{IDF}(t)=\ln\left(1+\frac{N-df+0.5}{df+0.5}\right),\quad
\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)\frac{f(k_1+1)}{f+k_1(1-b+b|d|/\overline{|d|})}$$

The engine uses $k_1=1.5$ and $b=0.75$, and considers chunks that share at least one token with the query. Titles and section names contribute to the retrieval representation along with passage text.

**Dense retrieval** encodes the query and the passages independently. The 384-dimensional MiniLM embeddings are normalized to unit length, so cosine similarity $u\cdot v/(\|u\|\|v\|)$ becomes their dot product. Qdrant ranks the closest points by cosine similarity. The data size and Qdrant deployment determine whether a remote collection uses its approximate index.

**Hybrid retrieval** combines positions from both ranked lists using $\mathrm{RRF}(d)=\sum_{r:d\in r}1/(60+\mathrm{rank}_r(d))$, where rank starts at one. RRF uses relative order, so sparse and dense score scales can differ. Filename and chunk ordinal break equal fused scores.

**Cross-encoder** jointly processes the query and each shortlisted passage. Token-level attention can model interactions between the two inputs. Prediction uses a maximum sequence length of 256 tokens. A configurable minimum logit can discard weak matches. Scores are model relevance logits, with no correctness calibration. Run the held-out benchmark before adjusting the candidate budget or threshold.

## Generation and evaluation

The default extractive baseline ranks candidate sentences by coverage of meaningful question terms and retrieval position. It publishes an exact quote and a citation, or abstains. The Ollama and OpenAI-compatible adapters request a structured list of claims and evidence quotes. The system message treats questions and passages as untrusted data. Providers receive no tools. The server checks source indexes, literal quote membership, and lexical, numeric and polarity consistency before returning claims. Retrieval status and accepted claims can stream as SSE events. A provider failure can use the extractive path, with the fallback recorded in the response.

Quote membership validates an evidence pointer. Even a quote can be incomplete, outdated or taken out of context. Lexical checks can miss paraphrases or semantic contradictions. Ragas adds model-based estimates for faithfulness, relevance, context precision and recall, and answer correctness. Report coverage and abstentions alongside each judge result.

## Concurrency and access

A bounded gate limits expensive in-flight requests and caps wait time. Already running synchronous work keeps its slot after a request times out. A separate FIFO queue runs one long job at a time. Process-local job records are kept for recent jobs and reset on restart. Saved reports persist with SQLite when the directory is mounted. The engine lock serializes index access and changes. Use a single process, a single serving replica and a trusted TLS-terminating proxy for this architecture.

The public demo serves an immutable example corpus and historical reports. A private instance requires the workspace key for data reads and mutations. Separate private workspaces use separate processes, metadata volumes, collection names and keys. An individually authenticated, multi-tenant service would require an identity model, per-tenant query filters, shared job and rate stores and a database migration before scaling horizontally.

Readiness verifies the vector collection when documents exist. Logs store request IDs, status and elapsed time. Raw documents, queries, answer bodies and credentials stay out of application logs. Third-party inference providers receive the selected passages when enabled by the operator. Restrict proxy request sizes and timeouts for a deployment that exposes private uploads.

## Source layout

| Area | Location |
|---|---|
| API, settings and job controls | `backend/rag_engine/{api,config,jobs}.py` |
| Parsing, metadata and indexing | `backend/rag_engine/{ingest,storage,engine}.py` |
| PyTorch models, BM25 and RRF | `backend/rag_engine/{models,retrieval}.py` |
| Answers, citation audit and judging | `backend/rag_engine/{generation,evaluation}.py` |
| Experiment runner and independent CLI | `backend/rag_engine/{benchmark,cli}.py` |
| Seven React views and client | `frontend/src/` |
| Unit, integration and end-to-end checks | `tests/` |
