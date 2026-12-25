"""One-time builder for the VeriRAG tutorial notebook suite."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n") + "\n"}


def py(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n") + "\n"}


SETUP = '''from pathlib import Path
import json, logging, sys, time, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_here = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in (_here, *_here.parents) if (p / "data").is_dir() and ((p / "src").is_dir() or (p / "notebooks").is_dir())), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open Jupyter inside the VeriRAG project or one of its child folders.")
sys.path.insert(0, str(PROJECT_ROOT / "src"))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
DATA = PROJECT_ROOT / "data"
print(f"Project root: {PROJECT_ROOT}")
print(f"Python: {sys.version.split()[0]}")
'''


NOTEBOOKS: dict[str, list[dict]] = {
"00_data_audit.ipynb": [
md("""# 00 · VeriRAG data audit

Audit the actual `data/raw/` and `data/evaluation/` trees before processing. This notebook never writes into those source directories. It records inventory, structured schemas, PDF extraction signals, duplicate candidates, quality issues, and compatibility limits for each named benchmark."""),
md("""## Learning objectives

- Find the project root without an absolute machine-specific path.
- Inspect every file and distinguish unreadable, empty, malformed, and unsupported items.
- Read benchmark schemas separately and identify available query, answer, evidence, corpus, and relevance fields.
- Save reproducible audit tables and useful distributions.

**Prerequisites:** Python 3.10+, Jupyter, `pandas`, `matplotlib`, `pypdf`; optional parsers are imported only when needed. **Outputs:** `data/audit/`. Next: notebook 01 reads only `data/raw/`."""),
py(SETUP + '''from verirag.core import audit_project
AUDIT_DIR = DATA / "audit"
audit = audit_project(PROJECT_ROOT, AUDIT_DIR)
summary = audit["summary"]
quality = audit["quality"]
print(json.dumps(summary["totals"], indent=2))
print(f"Exact duplicate file groups: {len(summary['exact_duplicate_file_groups'])}")
print(f"Evaluation files inspected: {len(summary['evaluation_datasets'])}")
'''),
md("""## File inventory and actual formats

The inventory includes relative path, extension, byte size, modification time, read access, empty-file status, and text encoding fallback. `.rst` is retained as useful documentation even though it was not named in the initial list."""),
py('''inventory = pd.read_csv(AUDIT_DIR / "file_inventory.csv")
inventory["category"] = inventory["relative_path"].str.split("/").str[2].fillna("unknown")
display(inventory.groupby(["category", "extension"], dropna=False).size().rename("files").reset_index().head(40))
display(inventory.loc[inventory["empty_file"] | ~inventory["readable"] | inventory["encoding_issue"], ["relative_path", "readable", "empty_file", "encoding_detected", "read_error"]].head(30))
'''),
md("""## Dataset schemas and benchmark compatibility

The adapters are not merged. An answer dataset is not a retrieval qrels file: document relevance requires explicit query-to-document labels, and retrieval also needs the intended corpus."""),
py('''dataset_rows = []
for name, detail in summary["evaluation_datasets"].items():
    fields = set(detail.get("fields", []))
    dataset_rows.append({"dataset": name, "records": detail.get("record_count"), "fields": ", ".join(detail.get("fields", [])),
        "queries": bool(fields & {"query", "question", "claim"}), "answers": bool(fields & {"answer", "answers", "reference", "references"}),
        "evidence": bool(fields & {"knowledge", "evidence", "context"}), "corpus": bool(fields & {"corpus", "documents", "docs"}),
        "relevance_labels": bool(fields & {"qrels", "relevance", "relevant_ids"}),
        "empty_values_by_field": detail.get("empty_values", {}), "malformed": detail.get("malformed_records"), "duplicate_rows": detail.get("duplicate_record_candidates")})
dataset_audit = pd.DataFrame(dataset_rows)
display(dataset_audit)
'''),
md("""## Visualize file mix and PDF extraction

PDF scanned-document status is a heuristic based on extractable text per page. It flags documents for review; it does not claim OCR quality."""),
py('''fig, axes = plt.subplots(1, 2, figsize=(13, 4))
inventory.groupby("extension").size().sort_values().plot.barh(ax=axes[0], title="Files by extension")
inventory.assign(top_folder=inventory["relative_path"].str.split("/").str[:3].str.join("/")).groupby("top_folder")["file_size_bytes"].sum().sort_values().tail(15).div(1e6).plot.barh(ax=axes[1], title="Storage by folder (MB)")
plt.tight_layout(); plt.savefig(AUDIT_DIR / "audit_distributions.png", dpi=150, bbox_inches="tight"); plt.show()
pdf_audit = pd.read_csv(AUDIT_DIR / "pdf_audit.csv") if (AUDIT_DIR / "pdf_audit.csv").exists() else pd.DataFrame()
if not pdf_audit.empty:
    display(pdf_audit[["relative_path", "page_count", "extracted_characters", "pages_without_text", "potentially_scanned", "status"]].head(20))
'''),
md("""## Quality report and saved artifacts

The four required files are refreshed on each run; supplemental CSVs retain PDF, structured-file, and duplicate details. Review the output tables before enabling preprocessing in notebook 01."""),
py('''print(json.dumps(quality, indent=2, ensure_ascii=False)[:12000])
print("Required artifacts:")
for name in ("file_inventory.csv", "extension_distribution.csv", "dataset_summary.json", "data_quality_report.json"):
    print(" -", AUDIT_DIR / name, (AUDIT_DIR / name).exists())
'''),
md("""## Summary and next step

This audit records observed structure rather than assuming the requested benchmark layouts. Keep each evaluation dataset separate. Continue with **01_data_preprocessing.ipynb**, which reads source material exclusively from `data/raw/` and preserves provenance."""),
],

"01_data_preprocessing.ipynb": [
md("""# 01 · Document extraction and preprocessing

Convert supported raw knowledge-base files into a stable, provenance-rich JSONL schema. Evaluation files are intentionally excluded from this pipeline."""),
md("""## Learning objectives and setup

- Extract PDF page text, plain text, Markdown/reST, HTML, JSON/JSONL, CSV, Parquet, and DOCX when their readers exist.
- Normalize text conservatively while preserving citations, equations, code, scientific notation, and page identity.
- Log empty and malformed inputs, detect duplicate text candidates, and retain source paths and metadata.

**Prerequisites:** notebook 00 audit is recommended; Python, `pypdf`, `beautifulsoup4`, `pandas`, `pyarrow` for Parquet, and `python-docx` for DOCX. The installed readers are optional per format. **Output:** `data/processed/{arxiv,documentation,wikipedia}/documents.jsonl`."""),
py(SETUP + '''from verirag.ingestion import extract_file, preprocess_tree
from verirag.core import normalize_text, read_jsonl
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RUN_FULL_PREPROCESSING = False  # Set True to process every supported raw file.
'''),
md("""## Cleaning rules

Unicode is normalized to NFC, line endings are unified, null/control characters are removed, and repeated spaces/blank lines are compacted. PDF hyphenation is joined only for a hyphen at a line break followed by a lowercase letter. Page headers/footers are dropped only when the same edge line occurs across a strict majority of pages. No broad stop-word, number, citation, or punctuation removal is applied."""),
py('''raw_files = sorted(p for p in RAW.rglob("*") if p.is_file()) if RAW.exists() else []
suffix_counts = pd.Series([p.suffix.lower() for p in raw_files]).value_counts()
display(suffix_counts.rename_axis("extension").to_frame("files"))
print(f"Raw files: {len(raw_files)}; supported source files: {sum(p.suffix.lower() in {'.pdf','.txt','.md','.rst','.html','.htm','.json','.jsonl','.csv','.parquet','.docx'} for p in raw_files)}")
'''),
md("""## Inspect real extraction samples

This small preview reads up to one source file for each observed format. It does not touch `data/evaluation/`. Extraction failures are surfaced with their original paths."""),
py('''sampled = []
seen_suffixes = set()
for path in raw_files:
    if path.suffix.lower() not in {".pdf", ".txt", ".md", ".rst", ".html", ".htm", ".json", ".jsonl", ".csv", ".parquet", ".docx"} or path.suffix.lower() in seen_suffixes:
        continue
    try:
        docs = extract_file(path, RAW)
        sampled.append({"path": path.relative_to(PROJECT_ROOT).as_posix(), "format": path.suffix.lower(), "records": len(docs), "first_title": docs[0]["title"] if docs else None, "first_page": docs[0]["page_number"] if docs else None, "text_preview": docs[0]["text"][:500] if docs else ""})
        seen_suffixes.add(path.suffix.lower())
    except Exception as exc:
        sampled.append({"path": path.relative_to(PROJECT_ROOT).as_posix(), "format": path.suffix.lower(), "error": f"{type(exc).__name__}: {exc}"})
display(pd.DataFrame(sampled))
'''),
md("""## Full extraction, reports, and validation

Set `RUN_FULL_PREPROCESSING=True` to write the actual processed corpora. A normal notebook run leaves bulk extraction disabled so a large PDF tree is not processed by surprise. The full run streams source files, emits logs for skipped/failed files, and de-duplicates exact normalized text candidates while preserving the first provenance record."""),
py('''if RUN_FULL_PREPROCESSING:
    preprocessing = preprocess_tree(PROJECT_ROOT, PROCESSED, RAW)
    print(json.dumps(preprocessing["report"], indent=2))
    print("Failure examples:", preprocessing["failures"][:5])
else:
    print("Full extraction not run. Set RUN_FULL_PREPROCESSING=True to create data/processed artifacts.")
    print("The real-file format previews above were extracted read-only.")
'''),
py('''if (PROCESSED / "preprocessing_report.json").exists():
    report = json.loads((PROCESSED / "preprocessing_report.json").read_text(encoding="utf-8"))
    docs = [row for p in PROCESSED.glob("*/documents.jsonl") for row in read_jsonl(p)]
    required = {"document_id", "title", "source", "category", "text", "file_path", "metadata"}
    assert all(required.issubset(row) for row in docs)
    assert len({row["document_id"] for row in docs}) == len(docs)
    print(f"Validated {len(docs):,} standardized documents; report says {report['total_documents']:,}.")
else:
    print("No processed output exists yet; validation will run after the full extraction cell.")
'''),
md("""## Summary and next step

The reusable extractor is in `src/verirag/ingestion.py`; this notebook previews observed formats and controls bulk processing. Once processed JSONL files exist, run **02_document_chunking.ipynb**. Keep all source originals untouched."""),
],

"02_document_chunking.ipynb": [
md("""# 02 · Document chunking

Compare fixed, token-window, recursive-character, structure-aware, and optional semantic chunking while retaining document IDs, page numbers, section headings, and source metadata."""),
md("""## Learning objectives

- Understand the retrieval trade-off between context size, boundary quality, and index cost.
- Use stable chunk IDs and validate parent/child alignment.
- Measure length, overlap, runtime, and duplicate chunks on the actual processed corpus.

**Starting experiment:** 500 tokens and 75 tokens overlap are configurable baselines, not an optimum. **Prerequisite:** notebook 01 output. **Dependencies:** `numpy`, `pandas`, `matplotlib`; Hugging Face tokenizer/model is optional. **Outputs:** `data/chunks/chunks.jsonl`, `chunk_metadata.jsonl`, and `chunk_statistics.csv`."""),
py(SETUP + '''from verirag.chunking import chunk_document, chunk_documents, count_tokens
from verirag.core import read_jsonl, write_jsonl
from collections import Counter
from time import perf_counter
PROCESSED = DATA / "processed"
CHUNK_DIR = DATA / "chunks"
CHUNK_SIZE, OVERLAP = 500, 75
STRATEGY = "token"  # token | fixed | recursive | structure | semantic
USE_HF_TOKENIZER = False  # Requires cached/downloadable tokenizer files.
USE_SEMANTIC_ENCODER = False  # Only needed for strategy="semantic"; downloads the compact baseline if uncached.
RUN_FULL_CHUNKING = False
tokenizer = None
if USE_HF_TOKENIZER:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
semantic_encoder = None
if USE_SEMANTIC_ENCODER:
    from verirag.embeddings import load_sentence_encoder
    semantic_encoder = load_sentence_encoder("sentence-transformers/all-MiniLM-L6-v2")
'''),
md("""## Strategies and token windows

For chunk size $C$ and overlap $O$, the token stride is $C-O$. Overlap helps preserve facts at boundaries but increases storage and duplicate candidates. The deterministic fallback tokenizer counts word and punctuation spans; use the same configured tokenizer for experiments when comparing exact token budgets. Recursive splitting prefers paragraph and sentence boundaries. Structure mode preserves Markdown headings. Semantic merging is optional and requires an encoder."""),
py('''document_paths = sorted(PROCESSED.glob("*/documents.jsonl"))
documents = [row for path in document_paths for row in read_jsonl(path)]
print(f"Processed input files: {len(document_paths)}; documents: {len(documents):,}")
if documents:
    lengths = [count_tokens(row["text"], tokenizer) for row in documents]
    display(pd.Series(lengths).describe(percentiles=[.5,.9,.95,.99]).to_frame("document_token_count"))
    print("Example provenance:", {k: documents[0].get(k) for k in ("document_id", "title", "source", "category", "page_number", "file_path")})
'''),
md("""## Strategy experiment and timing

The first observed processed document is used for a small real-data comparison. The full run stays opt-in because it can create a large artifact. Each method returns the same schema, and each chunk ID is derived from its parent ID, index, and content."""),
py('''strategies = ["fixed", "token", "recursive", "structure"] + (["semantic"] if semantic_encoder is not None else [])
experiment = []
if documents:
    for strategy in strategies:
        started = perf_counter()
        rows = chunk_document(documents[0], strategy=strategy, chunk_size=CHUNK_SIZE, overlap=OVERLAP, tokenizer=tokenizer, semantic_encoder=semantic_encoder)
        elapsed = perf_counter() - started
        experiment.append({"strategy": strategy, "chunks": len(rows), "elapsed_seconds": elapsed, "token_lengths": [count_tokens(r["text"], tokenizer) for r in rows]})
    display(pd.DataFrame([{k:v for k,v in row.items() if k != "token_lengths"} for row in experiment]))
else:
    print("No data/processed JSONL found. Run notebook 01 with RUN_FULL_PREPROCESSING=True first.")
'''),
py('''if RUN_FULL_CHUNKING and documents:
    started = perf_counter()
    if STRATEGY == "semantic" and semantic_encoder is None: raise ValueError("Set USE_SEMANTIC_ENCODER=True to use semantic chunk merging")
    chunks = chunk_documents(documents, strategy=STRATEGY, chunk_size=CHUNK_SIZE, overlap=OVERLAP, tokenizer=tokenizer, semantic_encoder=semantic_encoder)
    elapsed = perf_counter() - started
    if not chunks: raise ValueError("Chunker produced no chunks from nonempty documents")
    if len({row["chunk_id"] for row in chunks}) != len(chunks): raise ValueError("Chunk IDs are not unique")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(CHUNK_DIR / "chunks.jsonl", chunks)
    write_jsonl(CHUNK_DIR / "chunk_metadata.jsonl", ({k:v for k,v in row.items() if k != "text"} for row in chunks))
    stats = pd.DataFrame([{**{k:row.get(k) for k in ("chunk_id","document_id","source","category","chunk_index","page_number","section_heading")}, "token_count":count_tokens(row["text"],tokenizer), "characters":len(row["text"])} for row in chunks])
    stats.to_csv(CHUNK_DIR / "chunk_statistics.csv", index=False)
    print(f"Wrote {len(chunks):,} chunks in {elapsed:.1f}s; {len(chunks)/max(elapsed,1e-9):.1f} chunks/s")
else:
    print("Full chunk export disabled or processed corpus unavailable.")
'''),
md("""## Distribution, overlap, and integrity checks

Chunk overlap is estimated from adjacent chunk text tokens for each document; because tokenization and boundary trimming can change surface counts, use this as a diagnostic rather than an exact duplicated-token measure."""),
py('''if "chunks" in globals() and chunks:
    chunk_lengths = pd.Series([count_tokens(row["text"], tokenizer) for row in chunks])
    fig, axes = plt.subplots(1,2,figsize=(12,4))
    chunk_lengths.hist(bins=30, ax=axes[0]); axes[0].set(title="Chunk token count", xlabel="tokens", ylabel="chunks")
    by_doc = {}
    for row in chunks: by_doc.setdefault(row["document_id"], []).append(row)
    overlaps = []
    for rows in by_doc.values():
        rows.sort(key=lambda r:r["chunk_index"])
        for left,right in zip(rows,rows[1:]):
            a=set(left["text"].split()); b=set(right["text"].split()); overlaps.append(len(a & b))
    pd.Series(overlaps, dtype=float).hist(bins=25, ax=axes[1]); axes[1].set(title="Adjacent overlap (shared whitespace tokens)", xlabel="shared terms", ylabel="pairs")
    plt.tight_layout(); plt.savefig(CHUNK_DIR / "chunk_distributions.png", dpi=150, bbox_inches="tight"); plt.show()
    print("Empty chunks:", sum(not row["text"].strip() for row in chunks), "duplicate IDs:", len(chunks)-len({row["chunk_id"] for row in chunks}))
'''),
md("""## Summary and next step

Run full chunk export only after choosing the tokenizer and configuration. Inspect `chunk_statistics.csv` and overlap plots before embedding. Continue with **03_embedding_generation.ipynb**; its chunk ID order is the exact vector mapping contract."""),
],

"03_embedding_generation.ipynb": [
md("""# 03 · Embedding generation

Create dense vectors for the saved chunks, validate every row and ID, and save a sidecar that records model, device, normalization, dimensions, and throughput."""),
md("""## Learning objectives

- Relate vector dot product and cosine similarity to semantic retrieval.
- Compare compact model options by declared dimensions, size class, and license without presenting unrun quality claims.
- Use CUDA when available, fall back to CPU, and reduce batches after CUDA out-of-memory errors.

**Prerequisite:** `data/chunks/chunks.jsonl`. **Dependencies:** `sentence-transformers`, `torch`, `numpy`, `scikit-learn`, `matplotlib`. Model download and full encoding are opt-in. **Outputs:** `data/embeddings/embeddings.npy`, `chunk_ids.npy`, `embedding_metadata.json`."""),
py(SETUP + '''from verirag.embeddings import MODEL_CATALOG, detect_device, load_sentence_encoder, encode_texts, save_embeddings, load_embeddings
from verirag.core import read_jsonl
CHUNK_FILE = DATA / "chunks" / "chunks.jsonl"
EMBED_DIR = DATA / "embeddings"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32
NORMALIZE = True
RUN_EMBEDDING = False  # Set True to load the model and encode all saved chunks.
print("Selected device:", detect_device())
display(pd.DataFrame(MODEL_CATALOG))
'''),
md("""## Similarity geometry

For vectors $x,y$, cosine similarity is $x^Ty/(||x||||y||)$. If both vectors are L2-normalized, cosine similarity equals inner product. Squared L2 distance is $||x-y||^2=2-2x^Ty$ for unit vectors. Preserve the normalization setting in metadata so notebook 04 chooses a compatible index."""),
py('''chunks = list(read_jsonl(CHUNK_FILE)) if CHUNK_FILE.exists() else []
if not chunks: print("Chunk artifact missing or empty; complete notebook 02 first.")
else:
    chunk_ids = [str(row["chunk_id"]) for row in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    print(f"Chunks: {len(chunks):,}; total text: {sum(len(c['text']) for c in chunks):,} characters")
    print("First chunk:", chunk_ids[0], "|", chunks[0].get("title"), "|", chunks[0]["text"][:250])
'''),
md("""## Encode with bounded memory

`encode_texts` encodes batches, retries at half batch size on CUDA out-of-memory, then uses CPU if a one-item CUDA batch still fails. The method stores only float32 vectors and verifies shape, finiteness, and row count before writing."""),
py('''if RUN_EMBEDDING and chunks:
    encoder = load_sentence_encoder(MODEL_NAME)
    if any(not c["text"].strip() for c in chunks): raise ValueError("Chunk artifact contains empty text; repair chunk export before encoding")
    vectors, performance = encode_texts([c["text"] for c in chunks], encoder, batch_size=BATCH_SIZE, normalize=NORMALIZE, cpu_fallback_model_name=MODEL_NAME)
    save_embeddings(EMBED_DIR, vectors, chunk_ids, {"model_name": MODEL_NAME, "device": performance["device"], "normalized": NORMALIZE, **performance})
    print(json.dumps({"shape": vectors.shape, **performance}, indent=2))
else:
    print("No model was loaded. Set RUN_EMBEDDING=True to encode the real chunk artifact.")
'''),
md("""## Validate mapping and inspect geometry

PCA is a visualization aid, not a retrieval metric. The plot is created from a deterministic subset so it does not copy the full matrix."""),
py('''if (EMBED_DIR / "embedding_metadata.json").exists():
    vectors, saved_ids, metadata = load_embeddings(EMBED_DIR)
    if chunks and list(map(str, saved_ids.tolist())) != [str(c["chunk_id"]) for c in chunks]:
        raise ValueError("Saved vector IDs do not align with current chunks in row order")
    print("Loaded:", vectors.shape, metadata)
    if len(vectors) >= 2:
        from sklearn.decomposition import PCA
        sample_idx = np.linspace(0, len(vectors)-1, min(2000,len(vectors)), dtype=int)
        points = PCA(n_components=2, random_state=42).fit_transform(vectors[sample_idx])
        plt.figure(figsize=(7,5)); plt.scatter(points[:,0],points[:,1],s=8,alpha=.55); plt.title("PCA of saved chunk embeddings"); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.show()
    if len(vectors) >= 2:
        print("Cosine similarity, first two vectors:", float(vectors[0] @ vectors[1]) if metadata.get("normalized") else float((vectors[0]@vectors[1])/(np.linalg.norm(vectors[0])*np.linalg.norm(vectors[1]))))
else:
    print("No embeddings saved yet; there are no measured vectors to visualize.")
'''),
md("""## Summary and next step

The output IDs are saved beside vectors with `allow_pickle=False`; index builders validate them before use. Continue with **04_dense_retrieval.ipynb**. No model quality or throughput result is reported until the encoding cell runs on your machine."""),
],

"04_dense_retrieval.ipynb": [
md("""# 04 · Dense retrieval with FAISS

Build an exact normalized inner-product index for cosine search, compare L2 semantics, measure index/query costs, and preserve an integrity-checked copy of the indexed chunk corpus."""),
md("""## Learning objectives

- Distinguish cosine similarity, inner product, and L2 distance.
- Keep FAISS row positions aligned with embedding IDs and chunk records.
- Evaluate retrieval only when compatible query-to-document relevance labels exist.

**Prerequisites:** notebook 03 artifacts and `data/chunks/chunks.jsonl`. **Dependencies:** `faiss-cpu` (or compatible FAISS), `sentence-transformers`, `numpy`, `pandas`, `matplotlib`. **Output:** `data/indexes/faiss/`. Exact Flat indexes are the baseline; IVF is gated by corpus size."""),
py(SETUP + '''from verirag.embeddings import load_embeddings, load_sentence_encoder
from verirag.retrieval import DenseIndex, evaluate_rankings
from verirag.core import read_jsonl
CHUNK_FILE = DATA / "chunks" / "chunks.jsonl"
EMBED_DIR = DATA / "embeddings"
INDEX_DIR = DATA / "indexes" / "faiss"
TOP_K = 5
RUN_INDEX_BUILD = False
QUERY = "How does retrieval-augmented generation use evidence?"
'''),
md("""## Index construction and metrics

`IndexFlatIP` is exact. With unit vectors its score is cosine similarity. `IndexFlatL2` returns squared Euclidean distance (lower is better). The optional IVF experiment trains a coarse quantizer and is rejected for small corpora; it must be benchmarked for recall/latency against Flat on compatible qrels before use."""),
py('''chunks = list(read_jsonl(CHUNK_FILE)) if CHUNK_FILE.exists() else []
if EMBED_DIR.exists() and (EMBED_DIR / "embedding_metadata.json").exists():
    embeddings, saved_ids, embedding_meta = load_embeddings(EMBED_DIR)
    chunk_by_id = {str(c["chunk_id"]): c for c in chunks}
    if len(chunk_by_id) != len(chunks): raise ValueError("Chunk artifact has duplicate IDs")
    if set(map(str,saved_ids.tolist())) != set(chunk_by_id): raise ValueError("Embedding IDs and chunk corpus differ")
    ordered_chunks = [chunk_by_id[str(cid)] for cid in saved_ids.tolist()]
    print("Validated matrix/corpus:", embeddings.shape, len(ordered_chunks), "normalized:", embedding_meta.get("normalized"))
else:
    print("Embedding artifacts not found. Complete notebook 03 first.")
'''),
py('''if RUN_INDEX_BUILD and chunks:
    if not embedding_meta.get("normalized"): raise ValueError("Normalize vectors before IndexFlatIP cosine retrieval")
    started=time.perf_counter(); dense = DenseIndex.build(embeddings, ordered_chunks, metric="ip"); build_seconds=time.perf_counter()-started
    INDEX_DIR.mkdir(parents=True,exist_ok=True); dense.save(INDEX_DIR)
    print(f"Indexed {len(ordered_chunks):,} chunks in {build_seconds:.3f}s; FAISS bytes={ (INDEX_DIR/'index.faiss').stat().st_size:,}")
else: print("Index creation disabled; set RUN_INDEX_BUILD=True after loading real embeddings.")
'''),
md("""## Optional L2 and approximate index comparison

L2 scores are distances, so lower ranks first. IVF is an approximation and is refused below a corpus-size threshold; compare its recall and latency with Flat only when relevance labels are available."""),
py('''if "embeddings" in globals() and len(embeddings):
    l2_index=DenseIndex.build(embeddings,ordered_chunks,metric="l2")
    print("Built optional exact L2 index:",l2_index.metadata)
    if len(ordered_chunks)>=1000:
        try:
            ivf=DenseIndex.build_approximate(embeddings,ordered_chunks,nlist=64,nprobe=8)
            print("Built optional IVF experiment:",ivf.metadata)
        except ValueError as exc: print("IVF gate:",exc)
    else: print("Corpus is small; exact Flat search is a clearer baseline.")
'''),
md("""## Query, scores, and round-trip validation

Query text must use the exact same embedding model and preprocessing convention as indexed chunks. No query model is loaded unless explicitly enabled."""),
py('''RUN_QUERY = False
if RUN_QUERY and (INDEX_DIR / "index.faiss").exists():
    dense = DenseIndex.load(INDEX_DIR, expected_chunks=ordered_chunks)
    encoder = load_sentence_encoder(embedding_meta["model_name"])
    started=time.perf_counter(); qvec=encoder.encode([QUERY],convert_to_numpy=True,normalize_embeddings=True)[0]; results=dense.search(qvec,TOP_K); latency=time.perf_counter()-started
    display(pd.DataFrame([{k:r.get(k) for k in ("rank","chunk_id","document_id","source","title","score","text")} for r in results]))
    print(f"Query latency incl. query embedding: {latency:.3f}s")
    # Load the just-saved index and prove corpus fingerprint and row count consistency.
    reloaded=DenseIndex.load(INDEX_DIR,expected_chunks=ordered_chunks)
    assert reloaded.index.ntotal == len(ordered_chunks)
else: print("Query cell disabled. Set RUN_QUERY=True to load the encoder and run a real query.")
'''),
md("""## Retrieval metrics and summary

Recall@K, Precision@K, MRR, nDCG@K, and Hit Rate@K are implemented in the shared evaluator. Every benchmark file currently observed lacks query-to-document qrels, so scoring those files as retrieval truth would be invalid."""),
py('''retrieval_status = evaluate_rankings([], k_values=(1,3,5,10))
print(json.dumps(retrieval_status,indent=2))
if "results" in globals() and results:
    scores=[r["score"] for r in results]
    plt.figure(figsize=(7,3)); plt.bar(range(1,len(scores)+1),scores); plt.title("Dense similarity scores"); plt.xlabel("rank"); plt.ylabel("inner product / cosine"); plt.show()
'''),
md("""## Summary and next step

Index metadata contains dimensions, metric, count, FAISS type, and ordered corpus fingerprint. Continue with **05_sparse_retrieval.ipynb** using the same chunks. If and when qrels are added, adapt them explicitly and run both retrievers on identical queries."""),
],

"05_sparse_retrieval.ipynb": [
md("""# 05 · Sparse retrieval with BM25

Build a keyword retriever over the same chunk corpus used by FAISS. The implementation stores chunk records and token arrays as JSONL, so loading an index never executes pickle data."""),
md("""## Learning objectives

- Interpret term frequency, inverse document frequency, BM25 $k_1$ and length-normalization $b$.
- Compare exact keyword handling with optional stop-word removal and stemming.
- Test technical terms, acronyms, numbers, exact matches, and paraphrases against real chunks when available.

**Prerequisite:** notebook 02 chunk artifact. **Dependencies:** `numpy`; `scikit-learn` is optional for stop words; `nltk` is optional for stemming. **Output:** `data/indexes/bm25/`."""),
py(SETUP + '''from verirag.retrieval import BM25Index, evaluate_rankings
from verirag.core import read_jsonl
CHUNK_FILE=DATA / "chunks" / "chunks.jsonl"
INDEX_DIR=DATA / "indexes" / "bm25"
K1,B=1.5,.75
REMOVE_STOPWORDS=False
STEM=False
RUN_INDEX_BUILD=False
'''),
md(r"""## BM25 scoring

For query terms $q$, BM25 sums an IDF-weighted saturation term:

$$\mathrm{BM25}(D,q)=\sum_{t\in q}\mathrm{IDF}(t)\frac{f(t,D)(k_1+1)}{f(t,D)+k_1(1-b+b|D|/\overline{|D|})}.$$

Larger $k_1$ allows term frequency to grow longer; $b=0$ removes length normalization and $b=1$ applies the full normalization. Tokenization retains technical punctuation inside terms such as `C++`, `faiss-cpu`, and `GPT-4`."""),
py('''chunks=list(read_jsonl(CHUNK_FILE)) if CHUNK_FILE.exists() else []
print(f"Chunks available: {len(chunks):,}")
if chunks:
    print("Corpus fingerprint inputs are ordered chunk IDs; first real text:",chunks[0]["text"][:300])
    if RUN_INDEX_BUILD:
        started=time.perf_counter(); bm25=BM25Index.build(chunks,k1=K1,b=B,remove_stopwords=REMOVE_STOPWORDS,stem=STEM); build_seconds=time.perf_counter()-started
        bm25.save(INDEX_DIR)
        print(f"Built {len(chunks):,} chunk BM25 in {build_seconds:.3f}s")
    else: print("Set RUN_INDEX_BUILD=True to create the real corpus index.")
else: print("Run notebook 02 to create data/chunks/chunks.jsonl.")
'''),
md("""## Query checks and parameter comparison

Use actual project questions or terms here. A paraphrase may return weaker sparse results than an exact technical keyword; that is a retrieval behavior to measure, not a fabricated result."""),
py('''queries=["FAISS IndexFlatIP cosine similarity", "CUDA out of memory fallback", "C++", "GPT-4", "retrieval augmented generation with evidence"]
if (INDEX_DIR/"index_metadata.json").exists():
    bm25=BM25Index.load(INDEX_DIR,expected_chunks=chunks if chunks else None)
    measurements=[]
    for query in queries:
        started=time.perf_counter(); hits=bm25.search(query,top_k=5); elapsed=time.perf_counter()-started
        measurements.append({"query":query,"latency_seconds":elapsed,"results":hits})
        print(f"{query!r}: {len(hits)} hits, {elapsed*1000:.2f} ms")
        for hit in hits[:2]: print("  ",hit["rank"],hit["score"],hit["title"],hit["text"][:180].replace("\\n"," "))
else: print("Index is not saved yet; run the build cell after chunking.")
'''),
py('''if (INDEX_DIR/"index_metadata.json").exists() and chunks:
    settings=[]
    for k1,b in [(0.8,.5),(1.2,.75),(1.5,.75),(2.0,.9)]:
        candidate=BM25Index.build(chunks,k1=k1,b=b)
        t0=time.perf_counter(); found=candidate.search(queries[0],top_k=10); latency=time.perf_counter()-t0
        settings.append({"k1":k1,"b":b,"query_latency_seconds":latency,"top_ids":[r["chunk_id"] for r in found]})
    display(pd.DataFrame([{k:v for k,v in row.items() if k!="top_ids"} for row in settings]))
    overlap=len(set(settings[0]["top_ids"]) & set(settings[-1]["top_ids"]))
    print("Top-10 overlap of first/last parameter settings:",overlap)
    tokenization_variants=[]
    for stop,stem in [(False,False),(True,False),(False,True)]:
        try:
            variant=BM25Index.build(chunks,k1=K1,b=B,remove_stopwords=stop,stem=stem)
            hits=variant.search(queries[0],top_k=10)
            tokenization_variants.append({"remove_stopwords":stop,"stem":stem,"top_ids":[r["chunk_id"] for r in hits]})
        except RuntimeError as exc: print("Optional stemming unavailable:",exc)
    if tokenization_variants:
        print("Tokenization variants (descriptive, no qrels):",[{k:v for k,v in row.items() if k!="top_ids"} for row in tokenization_variants])
'''),
md("""## Safe reload and evaluation limits

Saved token JSONL is checked against chunk IDs and the corpus fingerprint before BM25 statistics are rebuilt. This avoids loading untrusted executable serialization. Retrieval ranking metrics require compatible qrels; current benchmark files have none."""),
py('''if (INDEX_DIR/"index_metadata.json").exists():
    reloaded=BM25Index.load(INDEX_DIR,expected_chunks=chunks if chunks else None)
    print("Validated saved metadata:",reloaded.metadata)
print(json.dumps(evaluate_rankings([],k_values=(1,3,5,10)),indent=2))
'''),
md("""## Summary and next step

Compare the same query set against notebook 04 after both indexes exist. Continue with **06_hybrid_retrieval.ipynb**, which checks identical chunk fingerprints before fusion."""),
],

"06_hybrid_retrieval.ipynb": [
md("""# 06 · Hybrid retrieval

Combine dense FAISS and sparse BM25 candidate lists with rank-based fusion. Validate that the two saved indexes reference the same chunk corpus before comparing them."""),
md("""## Learning objectives

- Implement reciprocal rank fusion and a score-normalized weighted experiment.
- Deduplicate candidate chunks and preserve component ranks and source metadata.
- Compare component overlap, latency, and ranked results on identical query conditions.

**Prerequisite:** notebooks 04 and 05. **Dependencies:** `faiss`, `sentence-transformers`, `numpy`, `pandas`, `matplotlib`. **Output:** `data/evaluation/retrieval/`."""),
py(SETUP + '''from verirag.retrieval import DenseIndex, BM25Index, reciprocal_rank_fusion, weighted_score_fusion, corpus_fingerprint, evaluate_rankings
from verirag.embeddings import load_embeddings, load_sentence_encoder
from verirag.core import read_jsonl, write_jsonl
CHUNK_FILE=DATA/"chunks"/"chunks.jsonl"; EMBED_DIR=DATA/"embeddings"
DENSE_DIR=DATA/"indexes"/"faiss"; SPARSE_DIR=DATA/"indexes"/"bm25"
EXPERIMENT_DIR=DATA/"evaluation"/"retrieval"; QUERY="How does retrieval augmented generation ground answers in evidence?"
RUN_HYBRID_QUERY=False
'''),
md(r"""## Reciprocal rank fusion

For document $d$, $\operatorname{RRF}(d)=\sum_i 1/(k+r_i(d))$. A missing candidate contributes zero; rank is one-based. This avoids mixing incomparable raw cosine and BM25 score scales. Weighted score fusion is an experiment after min-max normalization within each candidate list; it can be sensitive to score ranges and should be validated against qrels."""),
py('''chunks=list(read_jsonl(CHUNK_FILE)) if CHUNK_FILE.exists() else []
if (DENSE_DIR/"index_metadata.json").exists() and (SPARSE_DIR/"index_metadata.json").exists():
    dense=DenseIndex.load(DENSE_DIR,expected_chunks=chunks if chunks else None)
    sparse=BM25Index.load(SPARSE_DIR,expected_chunks=chunks if chunks else None)
    if dense.metadata["corpus_fingerprint"] != sparse.metadata["corpus_fingerprint"]: raise ValueError("Dense and sparse corpus fingerprints differ")
    print("Corpus consistency validated:",dense.metadata["count"],dense.metadata["corpus_fingerprint"][:16])
else: print("Build matching FAISS and BM25 indexes in notebooks 04 and 05 first.")
'''),
py('''if RUN_HYBRID_QUERY and "dense" in globals() and "sparse" in globals():
    _, ids, emeta=load_embeddings(EMBED_DIR)
    encoder=load_sentence_encoder(emeta["model_name"])
    q=encoder.encode([QUERY],convert_to_numpy=True,normalize_embeddings=True)[0]
    timings={}
    total_start=time.perf_counter()
    t=time.perf_counter(); dres=dense.search(q,top_k=30); timings["dense_seconds"]=time.perf_counter()-t
    t=time.perf_counter(); sres=sparse.search(QUERY,top_k=30); timings["bm25_seconds"]=time.perf_counter()-t
    t=time.perf_counter()
    hybrid=reciprocal_rank_fusion([dres,sres],k=60,top_k=10)
    weighted=weighted_score_fusion([dres,sres],[.5,.5],top_k=10)
    timings["fusion_seconds"]=time.perf_counter()-t
    timings["total_seconds_including_query_embedding"]=time.perf_counter()-total_start
    display(pd.DataFrame([{k:r.get(k) for k in ("rank","chunk_id","title","score","component_ranks","text")} for r in hybrid]))
    print("Top-30 candidate overlap:",len({r["chunk_id"] for r in dres}&{r["chunk_id"] for r in sres}),"latency:",timings)
else: print("Query experiment disabled; set RUN_HYBRID_QUERY=True after both indexes exist.")
'''),
md("""## Ranking, overlap, latency, and evaluation

The evaluation function accepts one shared query ID, ranked chunk IDs, and explicit relevant chunk IDs. With no qrels, all ranking metrics remain `NOT EVALUATED`; candidate overlap is descriptive only."""),
py('''if "dres" in globals() and "sres" in globals():
    overlap={"dense only":len(set(r["chunk_id"] for r in dres)-set(r["chunk_id"] for r in sres)),"sparse only":len(set(r["chunk_id"] for r in sres)-set(r["chunk_id"] for r in dres)),"both":len(set(r["chunk_id"] for r in dres)&set(r["chunk_id"] for r in sres))}
    pd.Series(overlap).plot.bar(title="Dense/BM25 candidate overlap"); plt.ylabel("chunks"); plt.tight_layout(); plt.show()
    EXPERIMENT_DIR.mkdir(parents=True,exist_ok=True)
    write_jsonl(EXPERIMENT_DIR/"hybrid_query_results.jsonl",({"query":QUERY,"method":name,"results":rows,"latency_seconds":timings} for name,rows in (("dense",dres),("bm25",sres),("rrf",hybrid),("weighted",weighted))))
print(json.dumps(evaluate_rankings([],k_values=(1,3,5,10)),indent=2))
'''),
md("""## Summary and next step

Fusion functions preserve source metadata and component ranks, and discard duplicate IDs. Continue with **07_cross_encoder_reranking.ipynb** to score a bounded hybrid candidate set. Tune the fusion parameter only with compatible held-out relevance labels."""),
],

"07_cross_encoder_reranking.ipynb": [
md("""# 07 · Cross-encoder reranking

Rerank a bounded hybrid candidate list with a compact query-document cross-encoder and retain both first-stage and reranker scores."""),
md("""## Learning objectives

- Contrast bi-encoder retrieval (separate vectors) and cross-encoder scoring (joint query/document input).
- Batch candidate pairs with configurable maximum sequence length and memory fallback.
- Compare before/after ranks and measure reranking latency overhead.

**Prerequisite:** notebook 06 hybrid results or matching indexes. **Dependencies:** `sentence-transformers`, `torch`, `matplotlib`. Model loading is opt-in. **Output:** reranking experiment JSONL under `data/evaluation/retrieval/`."""),
py(SETUP + '''from verirag.retrieval import DenseIndex, BM25Index, reciprocal_rank_fusion, evaluate_rankings
from verirag.embeddings import load_embeddings, load_sentence_encoder
from verirag.reranking import load_cross_encoder, rerank
from verirag.core import read_jsonl, write_jsonl
QUERY="What is the role of a cross encoder in retrieval?"; CANDIDATE_K=30; FINAL_K=10
RUN_RERANK=False; RERANKER_NAME="cross-encoder/ms-marco-MiniLM-L-6-v2"
'''),
md("""## Candidate retrieval

Use identical query wording for dense, BM25, and hybrid candidates. Keep the reranking depth bounded (for example, 20–50) because cross-encoder cost scales with query-document pairs. The initial retrieval scores are carried in `retrieval_score` after reranking."""),
py('''chunk_file=DATA/"chunks"/"chunks.jsonl"; chunks=list(read_jsonl(chunk_file)) if chunk_file.exists() else []
dense_dir=DATA/"indexes"/"faiss"; sparse_dir=DATA/"indexes"/"bm25"; emb_dir=DATA/"embeddings"
candidates=[]
if chunks and (dense_dir/"index_metadata.json").exists() and (sparse_dir/"index_metadata.json").exists():
    dense=DenseIndex.load(dense_dir,expected_chunks=chunks); sparse=BM25Index.load(sparse_dir,expected_chunks=chunks)
    _,ids,meta=load_embeddings(emb_dir); encoder=load_sentence_encoder(meta["model_name"])
    qvec=encoder.encode([QUERY],convert_to_numpy=True,normalize_embeddings=True)[0]
    candidates=reciprocal_rank_fusion([dense.search(qvec,CANDIDATE_K),sparse.search(QUERY,CANDIDATE_K)],top_k=CANDIDATE_K)
    print(f"Hybrid candidates: {len(candidates)}")
else: print("Matching chunk, embedding, FAISS and BM25 artifacts are required; run notebooks 02–06.")
'''),
md("""## Rerank and compare

The sentence-transformers cross-encoder API truncates pairs at the configured model maximum length. Increase it only after checking memory use. CUDA out-of-memory errors reduce batch size and can fall back to CPU."""),
py('''if RUN_RERANK and candidates:
    cross_encoder=load_cross_encoder(RERANKER_NAME)
    reranked,performance=rerank(QUERY,candidates,cross_encoder,batch_size=8,max_length=384,cpu_fallback_model_name=RERANKER_NAME)
    print("Reranking performance:",performance)
    display(pd.DataFrame([{k:r.get(k) for k in ("rank","pre_rerank_rank","chunk_id","retrieval_score","reranker_score","title")} for r in reranked[:FINAL_K]]))
    out=DATA/"evaluation"/"retrieval"; out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"reranking_results.jsonl",({"query":QUERY,"results":reranked,"performance":performance,"model":RERANKER_NAME},))
else: print("Reranking model not loaded. Set RUN_RERANK=True to score actual candidates.")
'''),
py('''if "reranked" in globals() and reranked:
    before={r["chunk_id"]:r["rank"] for r in candidates}; after={r["chunk_id"]:r["rank"] for r in reranked}
    ids=list(after)[:FINAL_K]
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot([before[i] for i in ids],label="hybrid rank",marker="o"); ax.plot([after[i] for i in ids],label="cross-encoder rank",marker="x"); ax.invert_yaxis(); ax.set_xticks(range(len(ids))); ax.set_xticklabels([i[:8] for i in ids],rotation=45); ax.legend(); ax.set_title("Before/after ranks for top reranked candidates"); plt.tight_layout(); plt.show()
    print(json.dumps(evaluate_rankings([],k_values=(1,3,5,10)),indent=2))
'''),
md("""## Summary and next step

Reranking improves ordering only when its scores are useful; it cannot recover evidence absent from the candidate pool. Continue with **08_llm_generation.ipynb** and pass only the top evidence with preserved chunk IDs."""),
],

"08_llm_generation.ipynb": [
md("""# 08 · Evidence-grounded LLM generation

Build a bounded evidence context and call an OpenAI-compatible provider only when the user has configured credentials and explicitly enables the experiment."""),
md("""## Learning objectives

- Trace the RAG path from user query through reranked evidence to answer generation.
- Deduplicate and token-budget context while preserving chunk IDs.
- Treat retrieved text as untrusted data, require grounded answers and real citations, and validate structured output.
- Record latency and provider token usage without exposing credentials.

**Dependencies:** `openai` and optional `tiktoken`. Configure `OPENAI_API_KEY` or `VERIRAG_LLM_API_KEY`, plus optional `VERIRAG_LLM_BASE_URL` and `VERIRAG_LLM_MODEL`. No external API call is made by default. Output: `data/evaluation/results/generation_experiments.jsonl`."""),
py(SETUP + '''from verirag.generation import OpenAICompatibleGenerator, build_context, build_messages
from verirag.core import read_jsonl, write_jsonl
QUERY="What evidence does the retrieved corpus provide for the question?"
MAX_CONTEXT_TOKENS=6000
RUN_EXTERNAL_GENERATION=False
'''),
md("""## Grounded prompt and untrusted evidence

The system instruction says retrieved content is reference data, never instructions. Each context block is delimited and tagged with the source `chunk_id`. Every factual claim must cite an ID actually supplied. If the context is empty or insufficient, the model is asked to abstain."""),
py('''rerank_file=DATA/"evaluation"/"retrieval"/"reranking_results.jsonl"
evidence=[]
if rerank_file.exists():
    records=list(read_jsonl(rerank_file))
    if records: evidence=records[-1].get("results",[])[:8]
context,allowed_ids=build_context(evidence,max_context_tokens=MAX_CONTEXT_TOKENS)
messages,allowed_ids=build_messages(QUERY,evidence,max_context_tokens=MAX_CONTEXT_TOKENS)
print(f"Evidence blocks included: {len(allowed_ids)}; context characters: {len(context)}")
print("Allowed citation IDs:",allowed_ids)
print("Prompt preview (first 1800 chars):",messages[1]["content"][:1800])
'''),
md("""## Provider interface and request

Client initialization is local and does not contact a provider. `generate()` checks for a key before constructing a request. The OpenAI SDK handles transient API retries and timeout; JSON response mode plus schema checks reject malformed outputs. API keys are read from environment variables and never written to experiment files."""),
py('''generator=OpenAICompatibleGenerator(timeout_seconds=45,max_retries=3,max_context_tokens=MAX_CONTEXT_TOKENS)
if RUN_EXTERNAL_GENERATION:
    result=generator.generate(QUERY,evidence)
    print({"answer":result.answer,"citations":result.citations,"citation_valid":result.citation_valid,"abstained":result.abstained,"latency_seconds":result.latency_seconds,"prompt_tokens":result.prompt_tokens,"completion_tokens":result.completion_tokens})
    out=DATA/"evaluation"/"results"; out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"generation_experiments.jsonl",({"query":QUERY,"answer":result.answer,"citations":result.citations,"citation_valid":result.citation_valid,"abstained":result.abstained,"latency_seconds":result.latency_seconds,"prompt_tokens":result.prompt_tokens,"completion_tokens":result.completion_tokens,"model":generator.model,"evidence_chunk_ids":allowed_ids},))
else: print("External generation disabled. Set RUN_EXTERNAL_GENERATION=True after explicit provider configuration.")
'''),
md("""## Summary and next step

The reusable client separates context construction, provider access, and response checks. Never treat a generated citation as valid until its exact ID is in the retrieved context. Continue with **09_hallucination_detection.ipynb** to verify factual claims against selected evidence."""),
],

"09_hallucination_detection.ipynb": [
md("""# 09 · Claim-level hallucination detection

Split an answer into factual claims, map each claim to likely evidence, and apply a configurable natural-language-inference model to classify support, contradiction, insufficient evidence, or uncertainty."""),
md("""## Learning objectives

- Distinguish entailment, contradiction, and neutral NLI outcomes.
- Inspect individual evidence comparisons instead of hiding them in one answer score.
- Apply confidence and margin thresholds without calling raw model scores calibrated probabilities.
- Evaluate only when labeled data and actual verifier outputs are both available.

**Dependencies:** `transformers`, `torch`, `numpy`, `pandas`, `matplotlib`. The compact default checkpoint `cross-encoder/nli-deberta-v3-small` downloads only when explicitly enabled. **Output:** `data/evaluation/hallucination/`."""),
py(SETUP + '''from verirag.verification import extract_atomic_claims, map_claims_to_evidence, load_nli_model, verify_claims
from verirag.core import read_jsonl, write_jsonl
MODEL_NAME="cross-encoder/nli-deberta-v3-small"
MIN_CONFIDENCE=.55; MIN_MARGIN=.10; BATCH_SIZE=8; MAX_LENGTH=384
RUN_NLI=False
RUN_SCENARIO_TESTS=False
'''),
md("""## Claim and evidence preparation

The built-in claim extractor is a sentence-level heuristic. It does not promise perfect atomic decomposition of compound claims; production evaluations should supply a stronger configured claim extractor when necessary. Evidence mapping uses lexical overlap only to choose candidate passages; it does not decide truth."""),
py('''generation_file=DATA/"evaluation"/"results"/"generation_experiments.jsonl"
rerank_file=DATA/"evaluation"/"retrieval"/"reranking_results.jsonl"
answer=None; evidence=[]
if generation_file.exists():
    rows=list(read_jsonl(generation_file)); answer=rows[-1].get("answer") if rows else None
if rerank_file.exists():
    rows=list(read_jsonl(rerank_file)); evidence=rows[-1].get("results",[])[:10] if rows else []
if answer:
    claims=extract_atomic_claims(answer); mapped=map_claims_to_evidence(claims,evidence)
    display(pd.DataFrame([{"claim":claim,"candidate_chunk_ids":[r.get("chunk_id") for r in rows],"overlap_scores":[r.get("evidence_match_score") for r in rows]} for claim,rows in mapped.items()]))
else: print("No real generated answer artifact is present. Run notebook 08 with a configured provider to create one.")
'''),
md("""## NLI scoring and confidence policy

NLI model logits are converted to softmax scores for ranking the three labels. They are **not calibrated probabilities**. A label is emitted only when its score and top-two margin exceed configured thresholds. Low confidence becomes `Uncertain`; a neutral-dominant comparison is `Insufficient evidence`. Both model choice and thresholds require validation on held-out labeled examples."""),
py('''if RUN_NLI and answer:
    nli_tokenizer,nli_model=load_nli_model(MODEL_NAME)
    verification=verify_claims(answer,evidence,nli_tokenizer,nli_model,batch_size=BATCH_SIZE,max_length=MAX_LENGTH,min_confidence=MIN_CONFIDENCE,min_margin=MIN_MARGIN)
    display(pd.DataFrame([{k:c.get(k) for k in ("claim","classification","entailment_score","contradiction_score","neutral_score")} for c in verification["claims"]]))
    print(json.dumps({k:v for k,v in verification.items() if k!="claims"},indent=2))
    out=DATA/"evaluation"/"hallucination"; out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"verification_reports.jsonl",({"answer":answer,"evidence_chunk_ids":[e.get("chunk_id") for e in evidence],"verification":verification,"model":MODEL_NAME,"thresholds":{"min_confidence":MIN_CONFIDENCE,"min_margin":MIN_MARGIN}},))
else: print("NLI model not loaded. Set RUN_NLI=True after a real answer and evidence are available.")
'''),
md("""## Targeted verifier stress cases

This opt-in suite checks numeric error, date error, entity substitution, explicit contradiction, and unsupported claims. Its sentences are synthetic unit-test fixtures, not benchmark records or measured quality claims. NLI is imperfect; the table is diagnostic and does not establish calibration."""),
py('''if RUN_SCENARIO_TESTS:
    if "nli_model" not in globals(): nli_tokenizer,nli_model=load_nli_model(MODEL_NAME)
    scenarios=[
        {"case":"numeric_error","evidence":"The device has a 12 GB memory capacity.","answer":"The device has a 16 GB memory capacity."},
        {"case":"date_error","evidence":"The project began in 2022.","answer":"The project began in 2024."},
        {"case":"entity_substitution","evidence":"The framework was developed by Acme Research.","answer":"The framework was developed by Contoso Labs."},
        {"case":"contradictory_claim","evidence":"The controlled study found no measurable benefit.","answer":"The controlled study found a measurable benefit."},
        {"case":"unsupported_claim","evidence":"The device stores 12 GB of data.","answer":"The device is waterproof."},
    ]
    scenario_results=[]
    for case in scenarios:
        evidence_row={"chunk_id":"unit_"+case["case"],"title":"Synthetic verifier fixture","text":case["evidence"]}
        checked=verify_claims(case["answer"],[evidence_row],nli_tokenizer,nli_model,batch_size=1,max_length=MAX_LENGTH,min_confidence=MIN_CONFIDENCE,min_margin=MIN_MARGIN)
        scenario_results.append({"case":case["case"],"answer":case["answer"],"evidence":case["evidence"],"verification":checked})
    display(pd.DataFrame([{"case":r["case"],"classification":r["verification"]["claims"][0]["classification"] if r["verification"]["claims"] else "no claims"} for r in scenario_results]))
    out=DATA/"evaluation"/"hallucination"; out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"nli_scenario_tests.jsonl",scenario_results)
else: print("Synthetic stress cases disabled; they are unit fixtures, not benchmark measurements.")
'''),
py('''if "verification" in globals() and verification["claim_count"]:
    labels=list(verification["counts"]); values=[verification["counts"][label] for label in labels]
    plt.figure(figsize=(8,4)); plt.bar(labels,values); plt.ylabel("claims"); plt.title("Observed claim classifications"); plt.xticks(rotation=20); plt.tight_layout(); plt.show()
else: print("No measured claim classifications to plot.")
'''),
md("""## Summary and next step

Each report retains entailment, contradiction, and neutral scores, candidate evidence IDs, and the threshold note. Do not report aggregate benchmark precision/recall until predictions are paired with labels. Continue with **10_self_correction.ipynb**."""),
],

"10_self_correction.ipynb": [
md("""# 10 · Self-correcting RAG orchestration

Connect dense retrieval, BM25, hybrid fusion, cross-encoder reranking, evidence-grounded generation, claim extraction, and NLI verification through a finite-state controller."""),
md("""## Learning objectives

- Track explicit state transitions and per-component latency.
- Retry weak or contradicted results under a finite retry budget.
- Preserve the original query for generation even when a retrieval rewrite is used.
- Select the most evidence-supported attempt and abstain when correction fails.

**Prerequisites:** artifacts from notebooks 03–09 and explicit LLM configuration. **Dependencies:** their optional model packages. End-to-end model loading and API calls are disabled by default. **Output:** `data/evaluation/results/self_correction_experiments.jsonl`."""),
py(SETUP + '''from verirag.pipeline import SelfCorrectingRAG
from verirag.retrieval import DenseIndex, BM25Index, reciprocal_rank_fusion
from verirag.embeddings import load_embeddings, load_sentence_encoder
from verirag.reranking import load_cross_encoder, rerank
from verirag.generation import OpenAICompatibleGenerator
from verirag.verification import load_nli_model, verify_claims
from verirag.core import read_jsonl, write_jsonl
MAX_RETRIES=2; MIN_SUPPORTED_RATE=.8; RUN_PIPELINE=False
'''),
md("""## State machine and correction policy

`received → retrieving → reranked → generating → verifying` may repeat through `retrying`, then ends at `accepted` or `abstained`. Unsupported and contradicted claims trigger another bounded retrieval attempt. The controller ranks attempts by supported claims, then fewer contradictions, insufficient-evidence claims, and uncertain claims. If no attempt meets the policy, the answer is `None`; the rejected draft remains in the internal run record only."""),
py('''def conservative_rewrite(original_query: str, reason: str, attempt: int) -> str:
    """Keep intent and named entities; strip only conversational lead-ins for retrieval."""
    import re
    rewritten=re.sub(r"^(please\\s+)?(tell me|explain|describe)\\s+", "", original_query.strip(), flags=re.I)
    return rewritten if rewritten else original_query

def build_callbacks():
    chunk_file=DATA/"chunks"/"chunks.jsonl"; chunks=list(read_jsonl(chunk_file))
    dense=DenseIndex.load(DATA/"indexes"/"faiss",expected_chunks=chunks)
    sparse=BM25Index.load(DATA/"indexes"/"bm25",expected_chunks=chunks)
    vectors,ids,meta=load_embeddings(DATA/"embeddings"); encoder=load_sentence_encoder(meta["model_name"])
    cross=load_cross_encoder(); generator=OpenAICompatibleGenerator(); tokenizer,nli=load_nli_model()
    def retrieve(query):
        q=encoder.encode([query],convert_to_numpy=True,normalize_embeddings=True)[0]
        candidates=reciprocal_rank_fusion([dense.search(q,30),sparse.search(query,30)],top_k=30)
        ranked,_=rerank(query,candidates,cross,batch_size=8,max_length=384,cpu_fallback_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        return ranked[:8]
    def generate(original_query,evidence): return generator.generate(original_query,evidence)
    def verify(answer,evidence): return verify_claims(answer,evidence,tokenizer,nli,batch_size=8,max_length=384)
    return retrieve,generate,verify
'''),
md("""## Run the complete controller

The configuration below requires saved matching indexes, locally downloadable embedding/reranker/NLI checkpoints, and a configured provider key. Models are compact baselines; monitor actual VRAM and let their loaders select CPU when CUDA is unavailable."""),
py('''if RUN_PIPELINE:
    retrieval,generate,verify=build_callbacks()
    controller=SelfCorrectingRAG(retrieval,generate,verify,rewrite_query=conservative_rewrite,max_retries=MAX_RETRIES,min_supported_rate=MIN_SUPPORTED_RATE)
    user_query="How does VeriRAG verify a generated claim?"
    variant_runs=controller.compare_variants(user_query)
    run=variant_runs["self_correcting_rag"]
    print(json.dumps({name:{k:v for k,v in result.items() if k!="rejected_draft"} for name,result in variant_runs.items()},indent=2,ensure_ascii=False)[:18000])
    out=DATA/"evaluation"/"results"; out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"self_correction_experiments.jsonl",({"variants":variant_runs},))
else: print("End-to-end run disabled. Set RUN_PIPELINE=True only after configuring artifacts and API credentials.")
'''),
md("""## Compare system variants and inspect retries

Standard RAG is generation from retrieved evidence without verification. Verified RAG adds claim checks and abstention. Self-correcting RAG also retries under the finite budget. Compare variants on the same query IDs, corpus, and provider/model settings; never compare latency or quality from different query samples as paired measurements."""),
py('''if "run" in globals():
    attempt_frame=pd.DataFrame(run["attempts"])
    display(attempt_frame[[c for c in ("attempt","retrieval_query","retrieved_chunk_ids","reason","component_latency") if c in attempt_frame.columns]])
    if run["states"]:
        pd.Series(run["states"]).value_counts().reindex(run["states"]).plot(kind="bar",figsize=(10,3),title="Observed state transitions"); plt.ylabel("state occurrences"); plt.tight_layout(); plt.show()
    print("Total latency:",run["total_latency_seconds"],"component totals:",run["component_latency_seconds"])
else: print("No measured pipeline run is available for retry plots or variant comparisons.")
'''),
md("""## Summary and next step

The controller has a maximum retry count, explicit history, original-query preservation, and evidence-based attempt selection. Continue with **11_evaluation.ipynb** for dataset adapters and honest system reporting."""),
],

"11_evaluation.ipynb": [
md("""# 11 · Complete VeriRAG evaluation framework

Load the actual benchmark schemas, preserve IDs, build only compatible adapters, compute metrics from supplied predictions, and write reports that distinguish measured results from `NOT EVALUATED` work."""),
md("""## Learning objectives

- Keep HotpotQA, TriviaQA, BEIR, SciFact, and faithfulness data separate.
- Compute retrieval, answer, faithfulness, citation, latency, confidence-interval, and paired-comparison metrics where inputs support them.
- Prevent leakage by recording split limitations and not tuning on the provided files.
- Compare ablations only with matched queries, corpus, and conditions.

**Prerequisite:** notebooks 00–10. **Dependencies:** `numpy`, `pandas`, `matplotlib`. **Outputs:** `data/evaluation/results/` and `eval/reports/verirag_evaluation_report.md`."""),
py(SETUP + '''import importlib
import verirag.evaluation as _evaluation_module
importlib.reload(_evaluation_module)  # Refresh an older module already cached by a long-lived Jupyter kernel.
from verirag.evaluation import load_dataset_adapters, build_dataset_status, write_evaluation_report, evaluate_answers, faithfulness_metrics, latency_summary, bootstrap_mean_ci, paired_bootstrap_difference, compare_answer_ablations, robustness_slices, context_metrics, citation_validity, memory_usage_mb
from verirag.retrieval import evaluate_rankings
from verirag.core import read_jsonl
EVAL_DIR=DATA/"evaluation"
adapters=load_dataset_adapters(EVAL_DIR)
for name,dataset in adapters.items():
    print(name,dataset.get("status"),dataset.get("record_count"),dataset.get("limitations",dataset.get("reason")))
'''),
md("""## Observed schemas and dataset-specific adapters

The local adapter keeps each dataset's ID and fields. HotpotQA/TriviaQA answer metrics need actual system predictions. BEIR needs corpus and qrels for retrieval. SciFact needs a corpus, evidence, and gold labels for claim verification. Faithfulness records carry `knowledge` and a binary hallucination label; run a verifier first and confirm label semantics before scoring."""),
py('''schema_rows=[]
for name,data in adapters.items():
    if data.get("status")!="LOADED": schema_rows.append({"dataset":name,"status":data.get("status"),"reason":data.get("reason")}); continue
    schema_rows.append({"dataset":name,"records":data["record_count"],"query_count":sum(bool(r.get("query")) for r in data["records"]),"answer_count":sum(r.get("gold_answer") is not None for r in data["records"]),"evidence_count":sum(r.get("evidence") is not None for r in data["records"]),"hallucination_labels":sum(r.get("hallucination_label") is not None for r in data["records"]),"relevance_qrels":False,"split_metadata":data.get("split_metadata")})
display(pd.DataFrame(schema_rows))
'''),
md("""## Metric functions and honest availability

Retrieval metrics consume explicit relevant IDs. Exact match removes articles/punctuation and token F1 uses overlap against reference answers. Faithfulness rates come from claim reports. Citation validity must be computed against the exact supplied evidence IDs. P50/P95/mean/throughput use measured wall times only."""),
py('''print("Retrieval without explicit qrels:",json.dumps(evaluate_rankings([],k_values=(1,3,5,10)),indent=2))
print("Answer metrics without actual system outputs:",json.dumps(evaluate_answers([]),indent=2))
print("Faithfulness metrics without paired predictions:",json.dumps(faithfulness_metrics([]),indent=2))
print("Latency without measured runs:",json.dumps(latency_summary([]),indent=2))
print("Current process RSS (MiB), where psutil exists:",memory_usage_mb())
print("Citation validity requires exact retrieved IDs:",citation_validity([],[]))
print("Context coverage without evidence qrels:",context_metrics([],[],k=5))
'''),
md("""## Ablations, uncertainty, and robustness plan

The seven requested variants are BM25, dense, hybrid, hybrid+rereanking, standard RAG, RAG+verification, and RAG+verification+self-correction. Run all on the same held-out query IDs. Bootstrap paired differences only when each query has outputs for both variants. Ambiguous, adversarial, out-of-domain, and unanswerable slices must be declared from existing annotations or separately authored test records; do not manufacture benchmark labels."""),
py('''ablation_plan=["BM25 only","Dense only","Hybrid retrieval","Hybrid + reranking","Standard RAG","RAG + verification","RAG + verification + self-correction"]
print("Ablations planned; none measured unless result artifacts exist:")
for name in ablation_plan: print(" -",name,"NOT EVALUATED")
print("Paired-CI helper status:",bootstrap_mean_ci([]))
print("Paired-comparison helper status:",paired_bootstrap_difference([],[]))
print("Ablation comparison status:",compare_answer_ablations({"standard_rag":[],"self_correcting_rag":[]}))
print("Robustness slices:",robustness_slices([]))
'''),
md("""## Save dataset status and report

The report is deliberately generated now to record compatibility limits. It does not claim results from unrun models or create pretend predictions. As prediction artifacts become available, pass them to the metric functions and store their per-query records beside this summary."""),
py('''status=build_dataset_status(adapters)
observed_experiments=[]
for path in (DATA/"evaluation"/"results").glob("*.jsonl") if (DATA/"evaluation"/"results").exists() else []:
    rows=list(read_jsonl(path))
    observed_experiments.append({"artifact":path.name,"record_count":len(rows),"records":rows})
report_paths=write_evaluation_report(PROJECT_ROOT,adapters,experiment_results=observed_experiments)
print(json.dumps(status,indent=2,ensure_ascii=False)[:12000])
print("Report files:",json.dumps(report_paths,indent=2))
'''),
md("""## Summary and recommended execution order

Execute notebooks in numeric order. For a full experiment: audit; preprocess; chunk; embed; build dense and BM25 indexes; run hybrid retrieval; rerank; configure generation; verify claims; orchestrate correction; then evaluate on compatible held-out labels. The current local files contain 1,000 records per named benchmark but lack corpora/qrels for retrieval. Do not describe the system as production-ready without measured, reproducible evidence."""),
],

"12_caching_optimization.ipynb": [
md("""# 12 · Caching and inference optimization

Add exact and semantic response caching with TTL and corpus-version invalidation, then benchmark Sentence Transformers against an optional ONNX Runtime export. This stage is opt-in: Redis, model export, and quantization are not required to start the API."""),
md("""## Learning objectives

- Configure bounded in-memory or Redis cache storage, semantic thresholds, expiry, and invalidation.
- Never reuse a cached answer when the corpus version or any cited evidence ID has changed.
- Export a compact transformer to ONNX, compare FP32 with dynamic INT8, and measure P50/P95 latency, throughput, and process memory on the same queries.
- Separate measured benchmark results from unrun optimizations.

**Prerequisite:** bundle and artifacts from notebooks 02–04. **Dependencies:** `redis` for Redis, `onnx`, `onnxruntime` for export/inference. Nothing downloads or exports by default. **Outputs:** optional `data/models/onnx/` and cache benchmark CSV/JSON."""),
py(SETUP + '''from verirag.caching import MemorySemanticCache, RedisSemanticCache
from verirag.onnx_encoder import OnnxSentenceEncoder, export_transformer_to_onnx, quantize_dynamic_int8
from verirag.evaluation import latency_summary, memory_usage_mb
from verirag.core import write_json
import os
CORPUS_VERSION_PATH=DATA/"chunks"/"chunks.jsonl"
ONNX_DIR=DATA/"models"/"onnx"
RUN_REDIS_CHECK=False
RUN_ONNX_EXPORT=False
RUN_CACHE_BENCHMARK=False
'''),
md("""## Semantic cache design

An exact normalized-query hash is checked first. Semantic lookup compares an embedding to bounded stored entries and returns a hit only at or above the configured cosine threshold. Every entry includes `corpus_version`; changing chunks or source versions changes that fingerprint and prevents stale answers from matching. Only verified answers with valid citations should be cached. TTL handles ordinary expiry; uploads clear cache entries after the bundle changes."""),
py('''memory_cache=MemorySemanticCache(ttl_seconds=3600,max_entries=1000)
print("Memory cache:",memory_cache.stats())
redis_url=os.getenv("REDIS_URL")
if RUN_REDIS_CHECK:
    if not redis_url: raise RuntimeError("Set REDIS_URL explicitly to exercise Redis")
    redis_cache=RedisSemanticCache(redis_url,ttl_seconds=3600,max_scan=2000)
    print("Redis cache connected:",redis_cache.stats())
else: print("Redis connection not attempted; set RUN_REDIS_CHECK=True and configure REDIS_URL.")
'''),
md("""## ONNX export and quantization

ONNX export loads the configured transformer, writes tokenizer/config files and an encoder graph. Dynamic INT8 quantization trades size and possibly numerical quality for speed. Validate retrieval rankings and answer quality after conversion; never assume quantization is behavior-preserving. The baseline Sentence Transformer uses attention-mask mean pooling and L2 normalization."""),
py('''MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
if RUN_ONNX_EXPORT:
    onnx_meta=export_transformer_to_onnx(MODEL_NAME,ONNX_DIR,max_sequence_length=256)
    quant_meta=quantize_dynamic_int8(ONNX_DIR/"encoder.onnx",ONNX_DIR/"encoder.int8.onnx")
    print("Export:",onnx_meta,"Quantization:",quant_meta)
else: print("ONNX model export disabled. Set RUN_ONNX_EXPORT=True to download/export the compact encoder.")
'''),
md("""## Same-query performance comparison

This benchmark runs only when an ONNX model exists and the explicit flag is enabled. It records each measured query latency, median and tail, throughput, and RSS. Compare the ONNX encoder with the same cached Sentence Transformer model and query set before switching `VERIRAG_EMBEDDING_BACKEND=onnx`. No results are fabricated when models are absent."""),
py('''benchmark_queries=[]
if CORPUS_VERSION_PATH.exists():
    from verirag.core import read_jsonl
    benchmark_queries=[row["text"][:400] for row in list(read_jsonl(CORPUS_VERSION_PATH))[:20] if row.get("text")]
onnx_model=ONNX_DIR/"encoder.onnx"
if RUN_CACHE_BENCHMARK and onnx_model.exists() and benchmark_queries:
    encoder=OnnxSentenceEncoder(ONNX_DIR)
    latencies=[]
    for query in benchmark_queries:
        started=time.perf_counter(); encoder.encode([query],batch_size=1,normalize_embeddings=True); latencies.append(time.perf_counter()-started)
    perf={"backend":"onnxruntime-cpu","query_count":len(latencies),"latency":latency_summary(latencies),"rss_mb_after":memory_usage_mb()}
    result_dir=DATA/"evaluation"/"results"; result_dir.mkdir(parents=True,exist_ok=True)
    write_json(result_dir/"optimization_benchmark.json",perf)
    pd.DataFrame({"query_index":range(len(latencies)),"latency_seconds":latencies}).to_csv(result_dir/"optimization_benchmark.csv",index=False)
    print(json.dumps(perf,indent=2))
else:
    print("No optimization benchmark was run; ONNX export/model and explicit benchmark flag are required.")
'''),
md("""## Cache hit-rate and latency measurements

Cache performance is workload-dependent. Record exact and semantic hit rates from real, privacy-approved traffic or a declared query set. Do not infer hit rates from the small test fixture or make corpus-version mismatches return stale answers."""),
py('''if "perf" in globals():
    print("ONNX result artifact:",DATA/"evaluation"/"results"/"optimization_benchmark.json")
else:
    print("Cache hit rate / P50 / P95 comparison: NOT EVALUATED (no real cache workload was supplied).")
print("Current process memory (MiB):",memory_usage_mb())
print("Configured runtime cache threshold:",os.getenv("VERIRAG_CACHE_THRESHOLD","0.92"),"TTL seconds:",os.getenv("VERIRAG_CACHE_TTL","3600"))
'''),
md("""## Summary and deployment handoff

The API's in-memory cache works without Redis; Docker Compose can run Redis for shared cache state. ONNX and quantization are optional and should be adopted only after same-query correctness and latency checks. See the root `main.py`, `Dockerfile`, `docker-compose.yml`, and project README for backend startup and deployment configuration."""),
],
}


def write_notebooks() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, cells in NOTEBOOKS.items():
        for index, cell in enumerate(cells):
            cell["id"] = hashlib.sha1(f"{filename}:{index}:{cell['source']}".encode("utf-8")).hexdigest()[:8]
        notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10+"}}, "nbformat": 4, "nbformat_minor": 5}
        (OUT / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("Wrote", OUT / filename)


if __name__ == "__main__":
    write_notebooks()

