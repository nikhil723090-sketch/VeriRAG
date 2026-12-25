"""Frontend-ready runtime built from the trusted VeriRAG.pkl bundle."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .bundle import build_bundle, load_bundle, save_bundle
from .caching import MemorySemanticCache, RedisSemanticCache
from .chunking import chunk_documents
from .core import stable_id
from .embeddings import encode_texts, load_sentence_encoder
from .generation import OpenAICompatibleGenerator
from .ingestion import extract_file
from .onnx_encoder import OnnxSentenceEncoder
from .pipeline import SelfCorrectingRAG
from .reranking import load_cross_encoder, rerank
from .retrieval import BM25Index, DenseIndex, reciprocal_rank_fusion
from .verification import load_nli_model, verify_claims

LOGGER = logging.getLogger("verirag.runtime")


class VeriRAGRuntime:
    """Load and serve retrieval, optional generation/verification, caching, and uploads."""
    def __init__(self, bundle_path: str | Path, cache: Any | None = None):
        self.bundle_path = Path(bundle_path)
        self.bundle = load_bundle(self.bundle_path)
        self.chunks: list[dict[str, Any]] = self.bundle["chunks"]
        self.vectors: np.ndarray = self.bundle["embeddings"]
        self.model_name = self.bundle["model_name"]
        self.corpus_version = self.bundle["corpus_fingerprint"]
        self.bm25_config = self.bundle.get("bm25_config", {"k1": 1.5, "b": 0.75})
        self.chunk_by_id = {str(chunk["chunk_id"]): chunk for chunk in self.chunks}
        if len(self.chunk_by_id) != len(self.chunks): raise ValueError("Bundle has duplicate chunk IDs")
        self.dense = DenseIndex.build(self.vectors, self.chunks, metric="ip")
        self.sparse = BM25Index.build(self.chunks, **self.bm25_config)
        self._embedding_encoder: Any | None = None
        self._cross_encoder: Any | None = None
        self._nli: tuple[Any, Any] | None = None
        self._lock = threading.RLock()
        self.generator = OpenAICompatibleGenerator(timeout_seconds=float(os.getenv("VERIRAG_LLM_TIMEOUT", "45")), max_retries=int(os.getenv("VERIRAG_LLM_RETRIES", "3")))
        self.cache = cache or self._make_cache()
        self.cache_threshold = float(os.getenv("VERIRAG_CACHE_THRESHOLD", "0.92"))
        self.rerank_enabled = os.getenv("VERIRAG_RERANK_ENABLED", "false").casefold() in {"1", "true", "yes"}
        self.verify_model_name = os.getenv("VERIRAG_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
        self.verify_enabled = os.getenv("VERIRAG_VERIFY_ENABLED", "true").casefold() in {"1", "true", "yes"}
        self.max_retries = int(os.getenv("VERIRAG_MAX_RETRIES", "1"))

    @staticmethod
    def _make_cache() -> Any:
        redis_url = os.getenv("REDIS_URL")
        if redis_url:
            try: return RedisSemanticCache(redis_url, ttl_seconds=int(os.getenv("VERIRAG_CACHE_TTL", "3600")), max_scan=int(os.getenv("VERIRAG_CACHE_MAX_SCAN", "2000")))
            except Exception as exc: LOGGER.warning("Redis cache unavailable; using bounded in-process cache: %s", exc)
        return MemorySemanticCache(ttl_seconds=int(os.getenv("VERIRAG_CACHE_TTL", "3600")), max_entries=int(os.getenv("VERIRAG_CACHE_MAX_ENTRIES", "1000")))

    def _get_encoder(self) -> Any:
        if self._embedding_encoder is None:
            backend = os.getenv("VERIRAG_EMBEDDING_BACKEND", "sentence-transformers").casefold()
            if backend == "onnx":
                model_dir = Path(os.getenv("VERIRAG_ONNX_DIR", "data/models/onnx"))
                self._embedding_encoder = OnnxSentenceEncoder(model_dir)
            elif backend == "sentence-transformers":
                self._embedding_encoder = load_sentence_encoder(self.model_name)
            else: raise ValueError("VERIRAG_EMBEDDING_BACKEND must be sentence-transformers or onnx")
        return self._embedding_encoder

    def encode_query(self, query: str) -> np.ndarray:
        if not query or not query.strip(): raise ValueError("query must be nonempty")
        vectors = self._get_encoder().encode([query.strip()], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        vector = np.asarray(vectors[0], dtype=np.float32)
        if vector.shape[0] != self.vectors.shape[1] or not np.isfinite(vector).all(): raise ValueError("Query embedding is invalid or has a different dimension")
        return vector

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid", query_vector: np.ndarray | None = None) -> list[dict[str, Any]]:
        if not query or not query.strip(): raise ValueError("query must be nonempty")
        if not 1 <= top_k <= 100: raise ValueError("top_k must be between 1 and 100")
        if mode not in {"dense", "bm25", "hybrid"}: raise ValueError("mode must be dense, bm25, or hybrid")
        candidate_k = min(len(self.chunks), max(top_k * 4, top_k))
        dense_results: list[dict[str, Any]] = []
        sparse_results: list[dict[str, Any]] = []
        if mode in {"dense", "hybrid"}:
            vector = query_vector if query_vector is not None else self.encode_query(query)
            dense_results = self.dense.search(vector, candidate_k)
        if mode in {"bm25", "hybrid"}: sparse_results = self.sparse.search(query, candidate_k)
        if mode == "dense": results = dense_results[:top_k]
        elif mode == "bm25": results = sparse_results[:top_k]
        else: results = reciprocal_rank_fusion([dense_results, sparse_results], k=int(os.getenv("VERIRAG_RRF_K", "60")), top_k=candidate_k)
        if self.rerank_enabled and results:
            if self._cross_encoder is None: self._cross_encoder = load_cross_encoder(os.getenv("VERIRAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
            results, _ = rerank(query, results, self._cross_encoder, batch_size=int(os.getenv("VERIRAG_RERANK_BATCH", "8")), max_length=int(os.getenv("VERIRAG_RERANK_MAX_LENGTH", "384")), cpu_fallback_model_name=os.getenv("VERIRAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
        return results[:top_k]

    def _verify(self, answer: str, evidence: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if self._nli is None: self._nli = load_nli_model(self.verify_model_name)
        tokenizer, model = self._nli
        return verify_claims(answer, evidence, tokenizer, model, batch_size=int(os.getenv("VERIRAG_NLI_BATCH", "4")), max_length=int(os.getenv("VERIRAG_NLI_MAX_LENGTH", "384")), min_confidence=float(os.getenv("VERIRAG_NLI_MIN_CONFIDENCE", "0.55")), min_margin=float(os.getenv("VERIRAG_NLI_MIN_MARGIN", "0.10")))

    @staticmethod
    def _rewrite(original: str, reason: str, attempt: int) -> str:
        import re
        cleaned = re.sub(r"^(?:please\s+)?(?:tell me|explain|describe)\s+", "", original.strip(), flags=re.I)
        return cleaned or original.strip()

    def ask(self, query: str, top_k: int = 5, mode: str = "hybrid", verify: bool = True) -> dict[str, Any]:
        if not query or not query.strip(): raise ValueError("query must be nonempty")
        query = query.strip(); started = time.perf_counter()
        query_vector = self.encode_query(query) if mode in {"dense", "hybrid"} else None
        cached = self.cache.get(query, query_vector, self.corpus_version, self.cache_threshold) if query_vector is not None else None
        if cached:
            result = dict(cached["result"])
            ids = result.get("evidence_chunk_ids", [])
            citation_ids = result.get("citations", [])
            if ids and all(str(cid) in self.chunk_by_id for cid in ids) and set(map(str, citation_ids)).issubset(set(map(str, ids))):
                result["cached"] = True; result["cache_similarity"] = cached["similarity"]; result["latency_seconds"] = time.perf_counter() - started
                return result
        evidence = self.retrieve(query, top_k=top_k, mode=mode, query_vector=query_vector)
        if not evidence:
            return {"query": query, "answer": None, "abstained": True, "reason": "no_evidence_retrieved", "evidence": [], "latency_seconds": time.perf_counter() - started, "cached": False}
        if not self.generator.api_key:
            return {"query": query, "answer": None, "abstained": True, "reason": "llm_provider_not_configured", "evidence": self._public_sources(evidence), "latency_seconds": time.perf_counter() - started, "cached": False}
        if not verify:
            generated = self.generator.generate(query, evidence)
            result = {"query": query, "answer": generated.answer if generated.citation_valid else None, "abstained": not generated.citation_valid, "reason": "unverified_answer" if generated.citation_valid else "invalid_or_missing_citations", "citations": generated.citations, "citation_valid": generated.citation_valid, "verification": None, "evidence": self._public_sources(evidence), "latency_seconds": time.perf_counter() - started, "cached": False, "token_usage": {"prompt_tokens": generated.prompt_tokens, "completion_tokens": generated.completion_tokens}}
            return result
        if verify and not self.verify_enabled:
            return {"query": query, "answer": None, "abstained": True, "reason": "verification_disabled_by_configuration", "evidence": self._public_sources(evidence), "latency_seconds": time.perf_counter() - started, "cached": False}
        generation_results: list[Any] = []
        def retrieve_callback(retrieval_query: str) -> list[dict[str, Any]]:
            return self.retrieve(retrieval_query, top_k=top_k, mode=mode, query_vector=query_vector if retrieval_query == query else None)
        def generate_callback(original_query: str, chunks: Sequence[dict[str, Any]]) -> Any:
            generated = self.generator.generate(original_query, chunks); generation_results.append(generated); return generated
        def verify_callback(answer: str, chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
            return self._verify(answer, chunks)
        controller = SelfCorrectingRAG(retrieve_callback, generate_callback, verify_callback, rewrite_query=self._rewrite, max_retries=self.max_retries, min_supported_rate=float(os.getenv("VERIRAG_MIN_SUPPORTED_RATE", "0.8")))
        run = controller.run(query)
        chosen = next((item for item in reversed(generation_results) if item.answer == run.get("answer")), None) if run.get("answer") else None
        selected_chunks = [self.chunk_by_id[str(cid)] for cid in run.get("evidence_chunk_ids", []) if str(cid) in self.chunk_by_id]
        citations = list(getattr(chosen, "citations", [])) if chosen else []
        citation_valid = bool(getattr(chosen, "citation_valid", False)) if chosen else False
        accepted_answer = run.get("answer") if citation_valid else None
        reason = "verified" if accepted_answer else ("invalid_or_missing_citations" if run.get("answer") else "evidence_insufficient_or_verification_failed")
        result = {"query": query, "answer": accepted_answer, "abstained": accepted_answer is None, "reason": reason, "citations": citations, "citation_valid": citation_valid, "verification": run.get("verification"), "evidence": self._public_sources(selected_chunks), "attempts": run.get("attempts", []), "states": run.get("states", []), "component_latency_seconds": run.get("component_latency_seconds", {}), "latency_seconds": time.perf_counter() - started, "cached": False}
        if query_vector is not None and result["evidence"] and result["answer"] and not result["abstained"] and citation_valid and (not verify or self._all_claims_supported(result["verification"])):
            self.cache.set(query, query_vector, self.corpus_version, result)
        return result

    @staticmethod
    def _all_claims_supported(report: dict[str, Any] | None) -> bool:
        if not report: return False
        counts = report.get("counts", {})
        return int(counts.get("Contradicted", 0)) == 0 and int(counts.get("Insufficient evidence", 0)) == 0 and int(counts.get("Uncertain", 0)) == 0

    @staticmethod
    def _public_sources(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        sources = []
        for item in results:
            text = str(item.get("text", ""))
            sources.append({"chunk_id": item.get("chunk_id"), "document_id": item.get("document_id"), "title": item.get("title"), "source": item.get("source"), "page_number": item.get("page_number"), "section_heading": item.get("section_heading"), "url": item.get("url"), "score": item.get("score"), "retrieval_score": item.get("retrieval_score"), "reranker_score": item.get("reranker_score"), "text": text[:1800], "metadata": item.get("metadata", {})})
        return sources

    def verify_answer(self, answer: str, chunk_ids: Sequence[str]) -> dict[str, Any]:
        evidence = [self.chunk_by_id[str(cid)] for cid in chunk_ids if str(cid) in self.chunk_by_id]
        if not evidence: raise ValueError("No valid evidence chunk IDs were supplied")
        return self._verify(answer, evidence)

    def add_file(self, path: str | Path) -> dict[str, Any]:
        path = Path(path)
        docs = extract_file(path, path.parent)
        for doc in docs:
            doc["source"] = "uploads"
            doc["category"] = path.suffix.lower().lstrip(".")
            doc["document_id"] = stable_id(doc["file_path"], doc["text"], prefix="doc_")
        new_chunks = chunk_documents(docs, strategy="token", chunk_size=int(os.getenv("VERIRAG_CHUNK_SIZE", "500")), overlap=int(os.getenv("VERIRAG_CHUNK_OVERLAP", "75")))
        if not new_chunks: raise ValueError("Uploaded file produced no extractable text")
        with self._lock:
            existing = set(self.chunk_by_id)
            new_chunks = [c for c in new_chunks if c["chunk_id"] not in existing]
            if not new_chunks: return {"documents": len(docs), "new_chunks": 0, "corpus_fingerprint": self.corpus_version}
            vectors, _ = encode_texts([c["text"] for c in new_chunks], self._get_encoder(), batch_size=16, normalize=True, show_progress=False, cpu_fallback_model_name=self.model_name)
            combined_chunks = self.chunks + new_chunks
            combined_vectors = np.concatenate([self.vectors, vectors], axis=0)
            new_bundle = build_bundle(combined_chunks, combined_vectors, self.model_name, self.bundle.get("embedding_metadata", {}))
            save_bundle(self.bundle_path, new_bundle)
            self.bundle = new_bundle; self.chunks = new_bundle["chunks"]; self.vectors = new_bundle["embeddings"]
            self.corpus_version = new_bundle["corpus_fingerprint"]; self.chunk_by_id = {str(c["chunk_id"]): c for c in self.chunks}
            self.dense = DenseIndex.build(self.vectors, self.chunks, metric="ip")
            self.sparse = BM25Index.build(self.chunks, **self.bm25_config)
            self.cache.clear()
        return {"documents": len(docs), "new_chunks": len(new_chunks), "corpus_fingerprint": self.corpus_version}

    def health(self) -> dict[str, Any]:
        return {"bundle_loaded": True, "bundle_format": self.bundle.get("format"), "corpus_fingerprint": self.corpus_version, "chunk_count": len(self.chunks), "embedding_dimension": int(self.vectors.shape[1]), "embedding_model": self.model_name, "llm_configured": bool(self.generator.api_key), "verification_enabled": self.verify_enabled, "reranking_enabled": self.rerank_enabled, "cache": self.cache.stats() if hasattr(self.cache, "stats") else {"backend": type(self.cache).__name__}}

