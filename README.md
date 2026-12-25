# VeriRAG

VeriRAG is an evidence-grounded retrieval and answer-verification backend. The repository includes the notebook workflow, reusable ML components, a FastAPI service, and a versioned `VeriRAG.pkl` bundle for the frontend-facing runtime.

## Build the local runtime bundle

Use Python 3.12 or newer. On Windows, prepare the project environment and build the data artifacts:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe scripts\build_runtime_bundle.py
```

The builder reads `data/raw/` only. It creates processed JSONL, 500-token chunks with 75-token overlap, normalized embeddings, FAISS and BM25 indexes, `VeriRAG.pkl`, and its SHA-256 sidecar. It uses `sentence-transformers/all-MiniLM-L6-v2` by default and downloads that model if it is not cached. Evaluation input files are not used as corpus documents. The raw data is not modified.

`VeriRAG.pkl` is a pickle and must be treated as trusted local data. `main.py` verifies its checksum before deserializing. Do not load a bundle from an untrusted source.

## Start the API

```powershell
Copy-Item .env.example .env
# Put a provider key in .env only if you want hosted LLM generation.
.venv\Scripts\python.exe -m uvicorn main:app --env-file .env --host 127.0.0.1 --port 8000
```

The service exposes OpenAPI docs at `/docs` and these JSON endpoints:

- `GET /health` — bundle, model, cache and configuration status.
- `POST /retrieve` — dense, BM25 or hybrid retrieval.
- `POST /ask` — grounded generation and optional claim verification. Without an LLM API key, it returns retrieved evidence and an explicit abstention reason.
- `POST /verify` — verify an answer against existing chunk IDs.
- `POST /documents/upload` — optional, disabled by default. Set `VERIRAG_ALLOW_UPLOADS=true`; uploads go to `data/uploads/`, then the bundle and indexes are refreshed.
- `GET /metrics` — request counts, latency summaries and process RSS.

Example retrieval request:

```json
{"query":"How does VeriRAG verify a generated claim?","top_k":5,"mode":"hybrid"}
```

Example answer request:

```json
{"query":"How does VeriRAG verify a generated claim?","top_k":5,"mode":"hybrid","verify":true}
```

For API keys, use environment variables (`OPENAI_API_KEY`, `VERIRAG_LLM_MODEL`, and optionally `VERIRAG_LLM_BASE_URL`). Never put secrets in source files or pickle bundles.

## Cache and ONNX

The API uses a bounded in-process semantic cache unless `REDIS_URL` is configured. Cache entries expire and carry the corpus fingerprint; uploaded documents change that fingerprint and clear the cache. Similarity threshold and TTL are configurable in `.env.example`.

ONNX export and dynamic INT8 quantization are optional. Install `requirements-optimization.txt` and run `notebooks/12_caching_optimization.ipynb` explicitly to export and benchmark. The FP32 and INT8 comparison for this workspace is recorded below. Redis behavior is covered by the cache adapter test, though a live Redis server was not available here.

The current workspace has an exported ONNX FP32 encoder in `data/models/onnx/` and an INT8 encoder in `data/models/onnx-int8/`. On eight local query strings, FP32 matched the Sentence Transformers vectors (mean cosine 1.000 and 100% top-5 overlap) and measured 13.1 ms mean query-encoding latency versus 578.2 ms for Sentence Transformers. INT8 measured 28.2 ms, mean cosine 0.967, and 72.5% top-5 overlap, so it is not the recommended backend. Results are machine-specific; the per-query measurements are in `data/optimization/onnx_benchmark.json`. To enable the FP32 model, set `VERIRAG_EMBEDDING_BACKEND=onnx` and `VERIRAG_ONNX_DIR=data/models/onnx` in `.env`.

The reranker is exercised successfully and enabled in `.env.example`; it may download the cross-encoder model on first use if the local Hugging Face cache is empty. The verifier and retry controller were exercised with the local NLI model and a local test generator: the first unsupported claim was rejected, then an evidence-backed answer was accepted on retry. Smoke outputs are in `data/optimization/reranker_smoke.json` and `data/optimization/nli_self_correction_smoke.json`. The OpenAI-compatible generation adapter was tested with a local stub; real hosted answer generation still needs a provider key.

The Redis cache adapter is implemented and its exact/semantic lookup, version isolation, and clearing behavior are covered with an injected client test. A live Redis server was unavailable in this workspace.

## Frontend

The React client is in `frontend/`. Start the API from the project root, then start the frontend in a second terminal:

```powershell
.venv\Scripts\python.exe -m uvicorn main:app --reload --env-file .env --host 127.0.0.1 --port 8000
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173`. The client includes answer and retrieve-only modes, dense/BM25/hybrid selection, source previews, API and model status, and optional uploads. Set `VITE_VERIRAG_API_URL` in `frontend/.env` to point it at another API address. The frontend bundle can be built with `npm.cmd run build` from `frontend/`.

## Docker

Build `VeriRAG.pkl` before building the image because Docker copies the bundle:

```powershell
docker compose up --build
```

Docker is not installed in the current workspace, so the Docker image and deployment have not been executed here. Set allowed frontend origins in `VERIRAG_CORS_ORIGINS` before deployment. Use a real secret manager for production credentials.

## Evaluation and current dataset limits

Run notebooks `00`–`10` in order, then `12_caching_optimization.ipynb` for roadmap Phase 11, and `11_evaluation.ipynb` last for roadmap Phase 12 reporting. Reports distinguish measured results from unavailable ones. The checked-in BEIR and SciFact JSON files have no corpus or qrels; HotpotQA and TriviaQA have answer references but no retrieval labels; faithfulness verification requires actual verifier outputs and confirmed label semantics.

Run automated tests with:

```powershell
.venv\Scripts\python.exe -m pytest
```

