"""Build processed documents, chunks, embeddings, indexes, and VeriRAG.pkl.

Run explicitly from any directory with:
    python scripts/build_runtime_bundle.py

This reads only data/raw and writes derived artifacts under data/. Evaluation inputs
are never ingested. Model weights download from Hugging Face when not already cached.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from verirag.bundle import build_bundle, save_bundle
from verirag.chunking import chunk_documents, count_tokens
from verirag.core import read_jsonl, write_json, write_jsonl
from verirag.embeddings import encode_texts, load_sentence_encoder
from verirag.ingestion import preprocess_tree
from verirag.retrieval import BM25Index, DenseIndex

LOG = logging.getLogger("verirag.bundle_builder")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    result.add_argument("--batch-size", type=int, default=32)
    result.add_argument("--chunk-size", type=int, default=500)
    result.add_argument("--overlap", type=int, default=75)
    result.add_argument("--skip-preprocessing", action="store_true", help="Reuse existing data/processed documents")
    result.add_argument("--skip-chunking", action="store_true", help="Reuse existing data/chunks/chunks.jsonl")
    result.add_argument("--stats-only", action="store_true", help="Create chunk_statistics.csv from existing chunks, then exit")
    return result


def write_chunk_statistics(chunks: list[dict], chunk_path: Path, model_name: str) -> Path:
    """Write token and provenance statistics using the configured model tokenizer."""
    from transformers import AutoTokenizer
    import pandas as pd

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    stats = [{
        "chunk_id": row["chunk_id"], "document_id": row["document_id"],
        "source": row["source"], "category": row["category"],
        "chunk_index": row["chunk_index"], "page_number": row.get("page_number"),
        "section_heading": row.get("section_heading"),
        "token_count": count_tokens(row["text"], tokenizer),
        "characters": len(row["text"]),
    } for row in chunks]
    stats_path = chunk_path.with_name("chunk_statistics.csv")
    pd.DataFrame(stats).to_csv(stats_path, index=False)
    return stats_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parser().parse_args()
    if args.batch_size < 1 or args.chunk_size < 1 or not 0 <= args.overlap < args.chunk_size:
        raise SystemExit("batch-size and chunk-size must be positive; overlap must be between zero and chunk-size")
    data = ROOT / "data"
    if not args.skip_preprocessing:
        started = time.perf_counter()
        result = preprocess_tree(ROOT)
        LOG.info("Processed %d documents from %d files in %.1fs; failures=%d skipped=%d", result["report"]["total_documents"], result["report"]["source_files_seen"], time.perf_counter() - started, result["report"]["failed_count"], result["report"]["skipped_count"])
        if result["failures"]: LOG.warning("Extraction failures: %s", result["failures"][:8])
    chunk_path = data / "chunks" / "chunks.jsonl"
    if not args.skip_chunking:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        documents = [row for path in sorted((data / "processed").glob("*/documents.jsonl")) for row in read_jsonl(path)]
        if not documents: raise SystemExit("No processed documents found; run preprocessing or inspect data/raw.")
        started = time.perf_counter()
        chunks = chunk_documents(documents, strategy="token", chunk_size=args.chunk_size, overlap=args.overlap, tokenizer=tokenizer)
        if not chunks: raise SystemExit("Chunking produced no nonempty chunks")
        if len({row["chunk_id"] for row in chunks}) != len(chunks): raise SystemExit("Chunk ID collision or duplicate in chunk output")
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(chunk_path, chunks)
        write_jsonl(chunk_path.with_name("chunk_metadata.jsonl"), ({k: v for k, v in row.items() if k != "text"} for row in chunks))
        write_chunk_statistics(chunks, chunk_path, args.model)
        LOG.info("Chunked %d docs into %d chunks in %.1fs", len(documents), len(chunks), time.perf_counter() - started)
    chunks = list(read_jsonl(chunk_path)) if chunk_path.exists() else []
    if not chunks: raise SystemExit(f"Chunk artifact is missing or empty: {chunk_path}")
    if args.stats_only:
        stats_path = write_chunk_statistics(chunks, chunk_path, args.model)
        LOG.info("Chunk statistics saved: %s (%d chunks)", stats_path, len(chunks))
        return 0
    stats_path = chunk_path.with_name("chunk_statistics.csv")
    if not stats_path.exists():
        write_chunk_statistics(chunks, chunk_path, args.model)
    encoder = load_sentence_encoder(args.model)
    vectors, performance = encode_texts([row["text"] for row in chunks], encoder, batch_size=args.batch_size, normalize=True, cpu_fallback_model_name=args.model)
    version = {}
    for package in ("sentence-transformers", "torch", "transformers"):
        try: version[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: version[package] = None
    metadata = {"model_name": args.model, "model_version": version, "device": performance["device"], "normalized": True, "batch_size": performance["batch_size_used"], "elapsed_seconds": performance["elapsed_seconds"], "throughput_texts_per_second": performance["throughput_texts_per_second"], "chunk_size_tokens": args.chunk_size, "overlap_tokens": args.overlap, "embedding_dimension": int(vectors.shape[1]), "python_version": sys.version.split()[0]}
    from verirag.embeddings import save_embeddings
    save_embeddings(data / "embeddings", vectors, [row["chunk_id"] for row in chunks], metadata)
    bundle = build_bundle(chunks, vectors, args.model, metadata)
    details = save_bundle(ROOT / "VeriRAG.pkl", bundle)
    DenseIndex.build(vectors, chunks, metric="ip").save(data / "indexes" / "faiss")
    BM25Index.build(chunks, **bundle["bm25_config"]).save(data / "indexes" / "bm25")
    LOG.info("Embedding complete: shape=%s device=%s throughput=%.1f chunks/s", vectors.shape, performance["device"], performance["throughput_texts_per_second"])
    LOG.info("Bundle saved: %s", json.dumps(details, indent=2))
    LOG.info("Artifacts ready. Run `python -m uvicorn main:app --host 0.0.0.0 --port 8000` from the project root.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

