# VeriRAG notebooks

Run notebooks from the repository root. They locate the project root from the current working directory and use the shared implementation in `src/verirag/`. The roadmap's final sequence is 00–10, then 12 for optional caching/optimization, then 11 for final evaluation and reporting.

## Dependency map

```text
00 audit
  └─ 01 preprocessing
      └─ 02 chunking
          └─ 03 embeddings
              └─ 04 dense index ─┐
          02 chunking ─ 05 BM25 ──┴─ 06 hybrid ─ 07 reranking
                                                   └─ 08 generation
                                                        └─ 09 verification
                                                             └─ 10 self-correction
00–10 artifacts ── 12 caching/optimization ── 11 evaluation/report
```

`02` creates `data/chunks/chunks.jsonl`; `03` writes vectors and the exact row ID mapping; `04` and `05` store matching chunk fingerprints; `06` checks those fingerprints; later stages preserve chunk IDs in prompts and reports. Notebook 12 covers roadmap Phase 11. Notebook 11 covers roadmap Phase 12 evaluation; the FastAPI and Docker files cover the backend/deployment implementation.

## Configuration and execution

- Bulk preprocessing, chunking, embedding downloads, index builds, reranking, NLI, external generation, and full pipeline runs have explicit booleans near the top of their notebook.
- Set the relevant flag to `True` only after checking the preceding artifact. No notebook stores API keys. For generation, use `OPENAI_API_KEY` (or `VERIRAG_LLM_API_KEY`) and optionally `VERIRAG_LLM_BASE_URL` / `VERIRAG_LLM_MODEL`.
- `requirements-notebooks.txt` lists dependencies. To prepare the repository virtual environment, run `.venv\Scripts\python.exe -m pip install -r requirements-notebooks.txt`. `python-docx` and NLTK stemming are optional. The system `python` currently has CPU-only PyTorch; CUDA use depends on installing a compatible PyTorch build and available NVIDIA drivers.
- Evaluation datasets remain separate. The present BEIR and SciFact JSON files do not contain corpora or qrels; answer and faithfulness scores require real VeriRAG outputs paired with the correct references/labels.

Every notebook uses relative paths under `data/` and does not mutate source files in `data/raw/` or benchmark inputs in `data/evaluation/`.
