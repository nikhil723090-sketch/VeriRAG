# VeriRAG architecture

```mermaid
flowchart LR
  U[Frontend] --> API[FastAPI]
  API --> CACHE{Semantic cache}
  CACHE -->|miss| EMB[Sentence Transformer or ONNX]
  EMB --> D[FAISS dense]
  API --> S[BM25 sparse]
  D --> RRF[Reciprocal Rank Fusion]
  S --> RRF
  RRF --> CE[Optional cross-encoder]
  CE --> LLM[Configured OpenAI-compatible LLM]
  LLM --> CLAIMS[Claim extraction]
  CLAIMS --> NLI[NLI verification]
  NLI --> DEC{Supported?}
  DEC -->|yes| ANSWER[Answer plus citations]
  DEC -->|no| RETRY[Bounded retrieval retry or abstain]
  RETRY --> D
  ANSWER --> CACHE
  API --> UP[Optional document upload]
  UP --> ING[Extraction and chunking]
  ING --> BUNDLE[Refresh trusted local bundle]
  BUNDLE --> D
  BUNDLE --> S
```

`VeriRAG.pkl` stores the ordered chunk rows, normalized embeddings and model/corpus metadata. The sidecar SHA-256 is checked before pickle loading. FAISS and BM25 are built from that same ordered corpus. BM25's durable artifacts use JSONL, not pickle. Query and answer APIs preserve `chunk_id` and document provenance. A generated answer is accepted only when citations refer to the retrieved context; the verified pipeline also requires the claim-level support policy.

Redis cache entries include the corpus fingerprint, query embedding, answer, citation IDs and TTL. Semantic matches are bounded by a scan limit; large deployments should use Redis Stack vector search. The in-process cache is the development fallback.

The hosted LLM provider is configured with environment variables and is never called without a key. A 4 GB GPU is not assumed to fit a local generation LLM. The default embedding and reranker are compact; NLI loads only when verification is requested. ONNX is an optional CPU inference backend, not the default.

## Deployment boundaries

The repository has a Dockerfile and Compose service for the API and Redis. The current environment has no Docker executable, and no hosted LLM credential was provided; container deployment and generated-answer quality are therefore untested. The local evaluation JSON does not supply retrieval qrels, so retrieval benchmark metrics remain unavailable.
