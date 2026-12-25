"""Compact cross-encoder reranking with configurable batching and CPU fallback."""
from __future__ import annotations

import logging
import time
from typing import Any, Sequence

LOGGER = logging.getLogger("verirag.reranking")


def load_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str | None = None) -> Any:
    try:
        from sentence_transformers import CrossEncoder
        import torch
    except ImportError as exc: raise RuntimeError("Install sentence-transformers and torch to rerank") from exc
    selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return CrossEncoder(model_name, device=selected, max_length=512)


def rerank(query: str, candidates: Sequence[dict[str, Any]], model: Any, batch_size: int = 16, max_length: int = 384, cpu_fallback_model_name: str | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not query.strip(): return [], {"elapsed_seconds": 0.0, "candidate_count": 0}
    if batch_size < 1 or max_length < 8: raise ValueError("batch_size must be positive and max_length >= 8")
    if not candidates: return [], {"elapsed_seconds": 0.0, "candidate_count": 0}
    if hasattr(model, "max_length"):
        model.max_length = max_length
    started = time.perf_counter()
    pairs = [(query, str(row.get("text", ""))) for row in candidates]
    batch = batch_size
    while True:
        try:
            scores = model.predict(pairs, batch_size=batch, show_progress_bar=False, convert_to_numpy=True)
            break
        except Exception as exc:
            oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            if not oom: raise
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except ImportError: pass
            if batch > 1:
                batch = max(1, batch // 2); LOGGER.warning("Reranker CUDA OOM; retrying batch_size=%d", batch); continue
            if str(getattr(model, "device", "")).startswith("cuda"):
                model_name = cpu_fallback_model_name or getattr(model, "model_name", None)
                if not model_name: raise RuntimeError("CUDA fallback needs the original cross-encoder model name; pass cpu_fallback_model_name") from exc
                model = load_cross_encoder(str(model_name), device="cpu"); batch = 1; continue
            raise
    elapsed = time.perf_counter() - started
    result = []
    for original, score in zip(candidates, scores):
        row = dict(original); row["retrieval_score"] = original.get("score"); row["reranker_score"] = float(score); result.append(row)
    result.sort(key=lambda row: row["reranker_score"], reverse=True)
    for rank, row in enumerate(result, 1): row["pre_rerank_rank"] = row.get("rank"); row["rank"] = rank; row["method"] = "cross_encoder"
    return result, {"elapsed_seconds": elapsed, "candidate_count": len(candidates), "batch_size_used": batch}

