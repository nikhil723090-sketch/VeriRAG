"""Versioned trusted-local pickle bundle for the frontend API runtime.

Pickle can execute code when loaded. Only load a bundle produced by this project's
trusted builder and verify its adjacent SHA-256 file before deserializing it.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .retrieval import corpus_fingerprint

BUNDLE_FORMAT = "verirag.runtime.v1"


def build_bundle(chunks: Sequence[dict[str, Any]], embeddings: np.ndarray, model_name: str, embedding_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks): raise ValueError("Embedding rows and chunks must align")
    ids = [str(chunk.get("chunk_id", "")) for chunk in chunks]
    if not all(ids) or len(ids) != len(set(ids)): raise ValueError("Chunks must have unique nonempty chunk IDs")
    if not np.isfinite(vectors).all(): raise ValueError("Bundle vectors contain nonfinite values")
    if vectors.shape[0] and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-3): raise ValueError("Bundle vectors must be normalized for cosine retrieval")
    return {"format": BUNDLE_FORMAT, "created_at_utc": datetime.now(timezone.utc).isoformat(), "model_name": model_name, "embedding_metadata": dict(embedding_metadata or {}), "corpus_fingerprint": corpus_fingerprint(chunks), "chunk_ids": ids, "chunks": [dict(chunk) for chunk in chunks], "embeddings": vectors, "bm25_config": {"k1": 1.5, "b": 0.75, "remove_stopwords": False, "stem": False}}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> dict[str, Any]:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if bundle.get("format") != BUNDLE_FORMAT: raise ValueError("Unexpected VeriRAG bundle format")
    handle, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(handle); temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as stream: pickle.dump(bundle, stream, protocol=5)
        digest = _sha256(temporary)
        os.replace(temporary, path)
        sidecar = path.with_suffix(path.suffix + ".sha256")
        sidecar.write_text(digest + "\n", encoding="ascii")
        return {"path": str(path), "sha256": digest, "size_bytes": path.stat().st_size, "chunk_count": len(bundle["chunk_ids"]), "embedding_dimension": int(bundle["embeddings"].shape[1])}
    finally:
        if temporary.exists(): temporary.unlink()


def load_bundle(path: str | Path, verify_checksum: bool = True) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file(): raise FileNotFoundError(f"VeriRAG bundle not found: {path}")
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if verify_checksum:
        if not sidecar.is_file(): raise ValueError(f"Missing checksum sidecar for trusted bundle: {sidecar}")
        expected = sidecar.read_text(encoding="ascii").strip().split()[0]
        actual = _sha256(path)
        if not expected or actual != expected: raise ValueError("VeriRAG pickle checksum mismatch; refusing to deserialize")
    # This format is pickle and must be restricted to a checksum-verified trusted-local artifact.
    with path.open("rb") as stream: bundle = pickle.load(stream)
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT: raise ValueError("Unsupported VeriRAG bundle format")
    chunks, ids = bundle.get("chunks"), bundle.get("chunk_ids")
    vectors = np.asarray(bundle.get("embeddings"), dtype=np.float32)
    if not isinstance(chunks, list) or not isinstance(ids, list) or len(chunks) != len(ids) or vectors.ndim != 2 or len(vectors) != len(ids): raise ValueError("Bundle chunks, IDs, and embedding rows are not aligned")
    if [str(c.get("chunk_id")) for c in chunks] != [str(x) for x in ids]: raise ValueError("Bundle chunk IDs do not match chunk row order")
    if corpus_fingerprint(chunks) != bundle.get("corpus_fingerprint"): raise ValueError("Bundle corpus fingerprint mismatch")
    if not np.isfinite(vectors).all(): raise ValueError("Bundle vectors contain nonfinite values")
    bundle["embeddings"] = vectors
    return bundle

