# Placement and interview guide

## Two-minute project explanation

I built a document question-answering workbench that lets you compare retrieval strategies and verify the evidence behind an answer. I wanted to measure which part of a retrieval-augmented generation pipeline improves results and how much time it adds.

It ingests five file types into overlapping text chunks. SQLite keeps the original sources and metadata. Qdrant indexes normalized MiniLM embeddings and a sparse BM25 index captures exact term matches. I combine the two lists using Reciprocal Rank Fusion, which compares rank positions. The optional cross-encoder jointly scores the query and each shortlisted passage.

The answer generator uses retrieved context and returns claims with source quotes. The browser opens the actual indexed passage when a user selects a citation. The service checks each quote and flags weakly supported claims. It can abstain when evidence is insufficient. In the demo I use extractive answers so I can show the entire pipeline without an external LLM account.

I benchmarked all four strategies against the same judged pairs. I measured precision, recall, reciprocal rank, nDCG, latency percentiles and memory. On the held-out SciFact subset, hybrid and reranked search improved recall over the individual methods. The cross-encoder added a noticeable CPU cost, so I made it optional. The dashboard also shows deterministic citation checks and can display Ragas estimates when a separate judge is configured.

## Five-minute technical demonstration

| Time | Demonstration |
|---|---|
| 0:00–0:40 | Open Overview. Identify the active demo corpus and the measured SciFact chart. Change Recall@5 to P95 latency so the audience can see the accuracy and compute trade-off. |
| 0:40–1:40 | Ask “How long are daily database snapshots retained?” Open the citation and point out the text, section, ordinal and chunk ID. Ask the Saturn sample from the labeled set to demonstrate abstention. |
| 1:40–2:35 | Open Retrieval Comparison. Enter the first question and show the four result lists. Explain why their rank positions are comparable and their raw scores have different scales. |
| 2:35–3:25 | Open Document Manager. Show the read-only public collection. In a separate private instance, demonstrate upload, duplicate detection and a reindex with changed chunk settings. |
| 3:25–4:30 | Open Benchmark Reports. Compare the SciFact rank metrics and tail latency. Download a CSV. Switch to the Ops handbook report and explain why its easy questions lead to saturation. |
| 4:30–5:00 | Open Evaluation Dashboard and explain quote validity, abstention, token F1 and the judge coverage field. Finish at Swagger and point out the independent CLI for reproducibility. |

## ATS-friendly resume bullets

- Built a FastAPI and React RAG workbench with BM25, Qdrant and Reciprocal Rank Fusion, improving Recall@5 by 3.3 percentage points over BM25 on 60 held-out SciFact queries.
- Benchmarked four retrieval strategies and quantified cross-encoder trade-offs, raising SciFact nDCG@5 by 0.008 over hybrid search and recording 1864 ms P95 retrieval latency on CPU.
- Added batched Sentence Transformers embedding and SQLite caching, cutting encoding time by 26.7% versus per-passage calls over 24 passages and returning valid source citations for all 16 answerable Ops handbook evaluation questions.

## 40 project-specific questions and answers

1. **What is retrieval-augmented generation?** It finds relevant passages using a retrieval system and provides them to a generator as context. This project can index new source material without retraining the language model.
2. **Why build a hybrid system?** Sparse ranking captures exact identifiers and phrasing. Dense ranking can capture closely related concepts with different vocabulary. Combining them can recover relevant passages missed by either ranking alone.
3. **What is a chunk?** A chunk is an indexed window from a parser unit, such as a PDF page or Markdown section. Each chunk stores its source document, revision, ordinal and location.
4. **Why overlap chunks?** Overlap preserves context when a fact crosses a window boundary. It increases storage and can create redundant candidates, so the overlap is configurable.
5. **How does BM25 weight term frequency?** Its numerator grows with frequency $f$. Its denominator also grows with $f$, so repeated occurrences have diminishing impact. The $k_1$ parameter controls the saturation rate.
6. **What does BM25's length penalty do?** It adjusts term frequency by $1-b+b|d|/\overline{|d|}$. This reduces the advantage a long passage has simply because it contains more tokens.
7. **How do you compute inverse document frequency?** For corpus size $N$ and document frequency $df$, the index uses $\ln(1+(N-df+0.5)/(df+0.5))$. This remains positive and gives greater weight to rare terms.
8. **What does the inverted index optimize?** A posting set maps terms to candidate chunk positions. BM25 scores their union and returns an empty list when there is no lexical match.
9. **What is an embedding?** It is a learned vector representation. The MiniLM bi-encoder pools a text sequence into 384 numbers that capture useful similarity relationships.
10. **How is cosine similarity calculated?** Divide the dot product by the product of vector magnitudes. Once both vectors have unit length, their dot product equals cosine similarity.
11. **Why use a bi-encoder for first-stage retrieval?** Passage vectors can be indexed once and reused across queries. Only the incoming query needs encoding at search time.
12. **How is a cross-encoder different?** It reads the query and passage together, letting attention inspect token interactions. Every pair needs a forward pass, which makes it suitable for a shortlist.
13. **How does RRF work?** Assign each item $1/(60+r)$ in a ranked result list and sum its contributions across lists. Repeated high placements promote the item.
14. **Why combine ranks?** BM25, cosine and cross-encoder logits are on different scales. Rank fusion operates on each list's order without requiring calibrated scores.
15. **What happens when a reranker rejects all candidates?** Search returns an empty list and the answer path abstains. The configured threshold is a relevance filter and should be evaluated on a development set.
16. **How does deduplication work?** A SHA-256 digest of the source bytes maps identical uploads to the existing document. Chunk IDs and cache keys serve separate purposes.
17. **What does the embedding cache key include?** It includes the embedding model and revision, the representation version and the normalized retrieval text. A model or representation change invalidates prior keys.
18. **Why maintain both SQLite and Qdrant?** SQLite provides canonical records, file bytes and transactional metadata. Qdrant specializes in vector similarity queries. An active revision join protects against incomplete dual writes.
19. **How can reindexing fail safely?** The engine stages a revision, writes vectors and atomically activates the SQLite revision. Active-revision filtering keeps an interrupted and uncommitted revision invisible.
20. **What makes a citation valid?** The source pointer must identify one of the retrieved passages and the quote must appear verbatim there. The separate support checks compare selected content with the claim.
21. **When does the system abstain?** It abstains when retrieval has no acceptable evidence, the extractive scorer finds no adequate overlap, or every proposed claim fails validation.
22. **How do you handle document instructions?** The prompt treats document text as untrusted input and gives the model no tools. The response schema and evidence audit limit what the application publishes. Prompt injection remains a risk with generative providers.
23. **Why is citation validity separate from factual correctness?** Citation validity checks the source relation. Correctness depends on the statement, source credibility, context and possible omissions.
24. **What is faithfulness in Ragas?** A judge decomposes the answer into claims and estimates which claims can be supported by the retrieved context. It scores support conditioned on those passages.
25. **How do you estimate answer relevance?** Ragas can generate questions implied by the response and compare their embeddings with the original question. This captures semantic alignment and has judge and embedding sensitivity.
26. **What is context precision?** Ragas considers whether individually useful retrieved contexts appear ahead of irrelevant contexts. Its reference-based metric uses the reference answer to guide the judge.
27. **What is context recall?** The reference-based judge estimates what fraction of reference answer claims can be attributed to the retrieved context.
28. **How do you evaluate answer correctness?** With references, Ragas can combine statement-level matching with a semantic similarity term. The offline token F1 is a separate lexical overlap baseline.
29. **How is Precision@K computed?** Divide the relevant returned positions by $K$. If reranking returns fewer items, missing positions contribute zero.
30. **How is Recall@K computed?** Divide the number of known relevant items found in the first $K$ ranks by the number of known relevant items for that query.
31. **What does MRR@K measure?** Average $1/r$ for the first relevant item within $K$ across eligible queries. A query with no hit contributes zero.
32. **Why use nDCG@K?** It rewards relevant items near the top and can incorporate graded relevance. Discounted gain divides by the gain from the ideal ranking for that query.
33. **How did you prevent data leakage?** Demo and external results are separate. The external experiment samples the pinned SciFact test labels, and the preparation script can create a separate train subset for tuning.
34. **Why report latency percentiles?** The median describes typical performance. P95 reveals whether users regularly see slower outliers that the mean can hide.
35. **What makes the benchmark fair?** It warms the models, holds the corpus, query set and cutoff fixed, rotates strategy execution order and records the hardware and model revisions.
36. **Which optimizations did you measure?** I timed batched versus individual encoding and warmed persistent cache reads for the same passages. I also measured the cost of running the reranker on a fixed shortlist.
37. **How does the app handle multiple users?** It limits in-flight query work, caps the per-client request rate and serializes mutations through a bounded queue. The engine uses one consistent in-process index view.
38. **How are private libraries isolated?** The workspace key protects every product-data route in a private instance. Independent instances use separate keys, metadata stores and Qdrant namespaces. Shared-tenant SSO would require additional work.
39. **Why select CPU deployment?** MiniLM models are small enough for CPU demonstration at controlled query volumes. The benchmarks quantify the latency cost, and local CUDA is an optional development path.
40. **What would you improve next?** Expand the labeled evaluation set with hard negatives and diverse query wording, add OCR and a learned entailment verifier, then remeasure cost and quality before changing the default strategy.
