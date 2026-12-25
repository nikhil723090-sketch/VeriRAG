"""Memory-aware sentence embedding generation and vector validation."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

LOGGER = logging.getLogger("verirag.embeddings")

MODEL_CATALOG = [
    {"model": "sentence-transformers/all-MiniLM-L6-v2", "dimensions": 384, "size_class": "small", "license": "Apache-2.0", "notes": "Compact English baseline; download and benchmark locally."},
    {"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "size_class": "small", "license": "MIT", "notes": "Compact English retrieval model; query instruction conventions should be checked."},
    {"model": "intfloat/e5-small-v2", "dimensions": 384, "size_class": "small", "license": "MIT", "notes": "Compact English model; use query:/passage: prefixes."},
]


def detect_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_sentence_encoder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers to generate or query dense embeddings") from exc
    return SentenceTransformer(model_name, device=device or detect_device())


def encode_texts(texts: Sequence[str], model: Any, batch_size: int = 32, normalize: bool = True, show_progress: bool = True, cpu_fallback_model_name: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode in batches; on CUDA OOM retry at half batch and then on CPU."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not texts:
        dim = int(model.get_sentence_embedding_dimension())
        return np.empty((0, dim), dtype=np.float32), {"elapsed_seconds": 0.0, "throughput_texts_per_second": 0.0, "batch_size_used": batch_size, "device": str(getattr(model, "device", "unknown"))}
    started = time.perf_counter()
    current_batch = batch_size
    device = str(getattr(model, "device", "unknown"))
    while True:
        try:
            chunks = []
            for start in range(0, len(texts), current_batch):
                batch = list(texts[start:start + current_batch])
                vectors = model.encode(batch, batch_size=current_batch, convert_to_numpy=True, normalize_embeddings=normalize, show_progress_bar=show_progress)
                chunks.append(np.asarray(vectors, dtype=np.float32))
            embeddings = np.concatenate(chunks, axis=0)
            break
        except Exception as exc:
            is_oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            if not is_oom:
                raise
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except ImportError: pass
            if current_batch > 1:
                current_batch = max(1, current_batch // 2)
                LOGGER.warning("CUDA OOM during encode; retrying batch_size=%d", current_batch)
                continue
            if device.startswith("cuda"):
                model_name = cpu_fallback_model_name or getattr(model, "model_name_or_path", None)
                if not model_name:
                    raise RuntimeError("CUDA fallback needs the original model name; pass cpu_fallback_model_name") from exc
                cpu_model = load_sentence_encoder(str(model_name), device="cpu")
                model = cpu_model; device = "cpu"; current_batch = 1
                continue
            raise
    elapsed = time.perf_counter() - started
    validate_embeddings(embeddings, expected_rows=len(texts))
    return embeddings, {"elapsed_seconds": elapsed, "throughput_texts_per_second": len(texts) / elapsed if elapsed else 0.0, "batch_size_used": current_batch, "device": device}


def validate_embeddings(embeddings: np.ndarray, expected_rows: int | None = None, expected_dim: int | None = None) -> None:
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {embeddings.shape}")
    if expected_rows is not None and embeddings.shape[0] != expected_rows:
        raise ValueError(f"Row mismatch: embeddings={embeddings.shape[0]} expected={expected_rows}")
    if expected_dim is not None and embeddings.shape[1] != expected_dim:
        raise ValueError(f"Dimension mismatch: embeddings={embeddings.shape[1]} expected={expected_dim}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values")


def save_embeddings(output_dir: str | Path, embeddings: np.ndarray, chunk_ids: Sequence[str], metadata: dict[str, Any]) -> None:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    validate_embeddings(embeddings, expected_rows=len(chunk_ids))
    if len(set(chunk_ids)) != len(chunk_ids): raise ValueError("chunk_ids must be unique and aligned 1:1 with embedding rows")
    np.save(output / "embeddings.npy", np.asarray(embeddings, dtype=np.float32), allow_pickle=False)
    np.save(output / "chunk_ids.npy", np.asarray(chunk_ids, dtype="U"), allow_pickle=False)
    detail = {**metadata, "count": len(chunk_ids), "dimension": int(embeddings.shape[1]), "dtype": "float32", "normalized": bool(metadata.get("normalized", True))}
    (output / "embedding_metadata.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8")


def load_embeddings(input_dir: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = Path(input_dir)
    vectors = np.load(path / "embeddings.npy", allow_pickle=False)
    ids = np.load(path / "chunk_ids.npy", allow_pickle=False)
    metadata = json.loads((path / "embedding_metadata.json").read_text(encoding="utf-8"))
    validate_embeddings(vectors, expected_rows=len(ids), expected_dim=metadata.get("dimension"))
    if metadata.get("count") != len(ids): raise ValueError("Embedding metadata row count does not match chunk_ids.npy")
    if len(set(map(str, ids.tolist()))) != len(ids): raise ValueError("Duplicate chunk IDs in embedding mapping")
    return vectors.astype(np.float32, copy=False), ids, metadata

