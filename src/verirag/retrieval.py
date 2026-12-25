"""Dense, BM25, hybrid retrieval and ranking metrics with artifact validation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .core import read_jsonl, write_json, write_jsonl


def corpus_fingerprint(chunks: Sequence[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode()); digest.update(b"\0")
    return digest.hexdigest()


def _result(chunk: dict[str, Any], score: float, rank: int, method: str) -> dict[str, Any]:
    return {"chunk_id": chunk["chunk_id"], "document_id": chunk.get("document_id"), "source": chunk.get("source"), "title": chunk.get("title"), "page_number": chunk.get("page_number"), "section_heading": chunk.get("section_heading"), "url": chunk.get("url"), "text": chunk.get("text", ""), "metadata": chunk.get("metadata", {}), "score": float(score), "rank": rank, "method": method}


class DenseIndex:
    """FAISS exact inner-product/L2 index whose row IDs map to chunk order."""
    def __init__(self, index: Any, chunks: Sequence[dict[str, Any]], metric: str, metadata: dict[str, Any]):
        self.index, self.chunks, self.metric, self.metadata = index, list(chunks), metric, dict(metadata)
        self.id_to_row = {str(chunk["chunk_id"]): i for i, chunk in enumerate(chunks)}

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: Sequence[dict[str, Any]], metric: str = "ip") -> "DenseIndex":
        try:
            import faiss
        except ImportError as exc: raise RuntimeError("Install faiss-cpu (or a compatible FAISS build) for dense retrieval") from exc
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(chunks): raise ValueError("Embedding rows must match chunk count")
        if not np.isfinite(vectors).all(): raise ValueError("Nonfinite embeddings are not indexable")
        ids = [str(c.get("chunk_id", "")) for c in chunks]
        if not all(ids) or len(ids) != len(set(ids)): raise ValueError("Every chunk must have a unique nonempty chunk_id")
        if metric == "ip":
            norms = np.linalg.norm(vectors, axis=1)
            if len(norms) and not np.allclose(norms, 1.0, atol=2e-3): raise ValueError("IndexFlatIP is configured for cosine similarity; pass L2-normalized embeddings")
            index = faiss.IndexFlatIP(vectors.shape[1])
        elif metric == "l2": index = faiss.IndexFlatL2(vectors.shape[1])
        else: raise ValueError("metric must be 'ip' or 'l2'")
        index.add(vectors)
        meta = {"metric": metric, "dimension": int(vectors.shape[1]), "count": len(chunks), "corpus_fingerprint": corpus_fingerprint(chunks), "faiss_type": type(index).__name__}
        return cls(index, chunks, metric, meta)

    @classmethod
    def build_approximate(cls, embeddings: np.ndarray, chunks: Sequence[dict[str, Any]], nlist: int = 64, nprobe: int = 8) -> "DenseIndex":
        """Build IVF only on sufficiently large corpora; small-corpus exact search is preferable."""
        try: import faiss
        except ImportError as exc: raise RuntimeError("FAISS is required") from exc
        vectors = np.asarray(embeddings, dtype=np.float32)
        if len(chunks) < max(1000, nlist * 39): raise ValueError("Corpus too small for a meaningful IVF experiment; use IndexFlatIP")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=2e-3): raise ValueError("Normalize vectors before IVF inner-product search")
        quantizer = faiss.IndexFlatIP(vectors.shape[1])
        index = faiss.IndexIVFFlat(quantizer, vectors.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors); index.add(vectors); index.nprobe = nprobe
        return cls(index, chunks, "ip", {"metric": "ip", "dimension": vectors.shape[1], "count": len(chunks), "nlist": nlist, "nprobe": nprobe, "corpus_fingerprint": corpus_fingerprint(chunks), "faiss_type": type(index).__name__})

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k < 1: raise ValueError("top_k must be positive")
        if not self.chunks: return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.metadata["dimension"] or not np.isfinite(query).all(): raise ValueError("Invalid query embedding dimension or values")
        if self.metric == "ip":
            norm = float(np.linalg.norm(query))
            if not math.isclose(norm, 1.0, abs_tol=2e-3): query /= max(norm, 1e-12)
        scores, rows = self.index.search(query, min(top_k, len(self.chunks)))
        output = []
        for rank, (score, row) in enumerate(zip(scores[0], rows[0]), 1):
            if row < 0: continue
            output.append(_result(self.chunks[int(row)], float(score), rank, f"dense_{self.metric}"))
        return output

    def save(self, directory: str | Path) -> None:
        import faiss
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        write_jsonl(path / "chunks.jsonl", self.chunks)
        write_json(path / "index_metadata.json", self.metadata)

    @classmethod
    def load(cls, directory: str | Path, expected_chunks: Sequence[dict[str, Any]] | None = None) -> "DenseIndex":
        import faiss
        path = Path(directory); metadata = json.loads((path / "index_metadata.json").read_text(encoding="utf-8"))
        chunks = list(read_jsonl(path / "chunks.jsonl"))
        if len(chunks) != metadata.get("count") or corpus_fingerprint(chunks) != metadata.get("corpus_fingerprint"): raise ValueError("Dense index corpus metadata is corrupt or incomplete")
        if expected_chunks is not None and corpus_fingerprint(expected_chunks) != metadata.get("corpus_fingerprint"): raise ValueError("Dense index corpus differs from expected chunks")
        index = faiss.read_index(str(path / "index.faiss"))
        if index.ntotal != len(chunks) or index.d != metadata.get("dimension"): raise ValueError("FAISS index dimensions/count do not match metadata")
        return cls(index, chunks, metadata["metric"], metadata)


def tokenize(text: str, remove_stopwords: bool = False, stem: bool = False) -> list[str]:
    tokens = re.findall(r"[\w]+(?:[.+#/-][\w]+)*", str(text).casefold(), flags=re.UNICODE)
    if remove_stopwords:
        try:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
        except ImportError: pass
    if stem:
        try:
            from nltk.stem.snowball import SnowballStemmer
        except ImportError as exc: raise RuntimeError("Install nltk to enable optional stemming") from exc
        stemmer = SnowballStemmer("english")
        tokens = [stemmer.stem(token) for token in tokens]
    return tokens


class BM25Index:
    """BM25Okapi-style index with JSON token storage (never unpickles artifacts)."""
    def __init__(self, chunks: Sequence[dict[str, Any]], tokenized: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75, remove_stopwords: bool = False, stem: bool = False):
        if k1 <= 0 or not 0 <= b <= 1: raise ValueError("BM25 requires k1 > 0 and b in [0, 1]")
        if len(chunks) != len(tokenized): raise ValueError("Token rows must align with chunks")
        self.chunks, self.tokenized = list(chunks), [list(x) for x in tokenized]
        self.k1, self.b, self.remove_stopwords, self.stem = float(k1), float(b), remove_stopwords, stem
        self.lengths = np.asarray([len(tokens) for tokens in self.tokenized], dtype=np.float64)
        self.avgdl = float(self.lengths.mean()) if len(self.lengths) else 0.0
        self.term_freqs = [Counter(tokens) for tokens in self.tokenized]
        document_frequency: Counter[str] = Counter()
        for tf in self.term_freqs: document_frequency.update(tf.keys())
        self.idf = {term: math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}
        self.metadata = {"k1": self.k1, "b": self.b, "remove_stopwords": remove_stopwords, "stem": stem, "count": len(chunks), "avg_document_length": self.avgdl, "corpus_fingerprint": corpus_fingerprint(chunks), "tokenizer": "unicode-word-with-technical-punctuation-v1"}

    @classmethod
    def build(cls, chunks: Sequence[dict[str, Any]], **kwargs: Any) -> "BM25Index":
        tokenized = [tokenize(c.get("text", ""), kwargs.get("remove_stopwords", False), kwargs.get("stem", False)) for c in chunks]
        return cls(chunks, tokenized, **kwargs)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if top_k < 1: raise ValueError("top_k must be positive")
        terms = tokenize(query, self.remove_stopwords, self.stem)
        if not terms or not self.chunks: return []
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for term in terms:
            idf = self.idf.get(term)
            if idf is None: continue
            for i, tf_map in enumerate(self.term_freqs):
                tf = tf_map.get(term, 0)
                if not tf: continue
                denominator = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / max(self.avgdl, 1e-12))
                scores[i] += idf * tf * (self.k1 + 1) / denominator
        order = np.argsort(-scores, kind="stable")
        return [_result(self.chunks[int(i)], float(scores[i]), rank, "bm25") for rank, i in enumerate(order[:min(top_k, len(order))], 1) if scores[i] > 0]

    def save(self, directory: str | Path) -> None:
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        write_jsonl(path / "chunks.jsonl", self.chunks)
        write_jsonl(path / "tokens.jsonl", ({"chunk_id": c["chunk_id"], "tokens": tokens} for c, tokens in zip(self.chunks, self.tokenized)))
        write_json(path / "index_metadata.json", self.metadata)

    @classmethod
    def load(cls, directory: str | Path, expected_chunks: Sequence[dict[str, Any]] | None = None) -> "BM25Index":
        path = Path(directory); meta = json.loads((path / "index_metadata.json").read_text(encoding="utf-8"))
        chunks, token_rows = list(read_jsonl(path / "chunks.jsonl")), list(read_jsonl(path / "tokens.jsonl"))
        if len(chunks) != meta.get("count") or corpus_fingerprint(chunks) != meta.get("corpus_fingerprint"): raise ValueError("BM25 corpus metadata mismatch")
        if expected_chunks is not None and corpus_fingerprint(expected_chunks) != meta.get("corpus_fingerprint"): raise ValueError("BM25 index corpus differs from expected chunks")
        if [r.get("chunk_id") for r in token_rows] != [c.get("chunk_id") for c in chunks]: raise ValueError("BM25 token rows are not aligned to chunk IDs")
        obj = cls(chunks, [r["tokens"] for r in token_rows], k1=meta["k1"], b=meta["b"], remove_stopwords=meta["remove_stopwords"], stem=meta["stem"])
        return obj


def reciprocal_rank_fusion(result_lists: Sequence[Sequence[dict[str, Any]]], k: int = 60, top_k: int = 10) -> list[dict[str, Any]]:
    if k < 1 or top_k < 1: raise ValueError("k and top_k must be positive")
    fused: dict[str, dict[str, Any]] = {}
    for results in result_lists:
        seen: set[str] = set()
        for rank, result in enumerate(results, 1):
            chunk_id = str(result["chunk_id"])
            if chunk_id in seen: continue
            seen.add(chunk_id)
            if chunk_id not in fused: fused[chunk_id] = {**result, "score": 0.0, "component_ranks": []}
            fused[chunk_id]["score"] += 1.0 / (k + rank)
            fused[chunk_id]["component_ranks"].append(rank)
    ranked = sorted(fused.values(), key=lambda row: (-row["score"], row["chunk_id"]))[:top_k]
    for rank, row in enumerate(ranked, 1): row["rank"], row["method"] = rank, "rrf"
    return ranked


def weighted_score_fusion(result_lists: Sequence[Sequence[dict[str, Any]]], weights: Sequence[float], top_k: int = 10) -> list[dict[str, Any]]:
    if len(result_lists) != len(weights) or not result_lists: raise ValueError("Provide one weight for every nonempty result list")
    if any(w < 0 for w in weights) or sum(weights) <= 0: raise ValueError("weights must be nonnegative with positive sum")
    total_weight = sum(weights); fused: dict[str, dict[str, Any]] = {}
    for results, weight in zip(result_lists, weights):
        if not results: continue
        scores = [float(r["score"]) for r in results]; low, high = min(scores), max(scores)
        for row in results:
            normalized = (float(row["score"]) - low) / (high - low) if high > low else 1.0
            target = fused.setdefault(str(row["chunk_id"]), {**row, "score": 0.0, "component_ranks": []})
            target["score"] += weight / total_weight * normalized
            target["component_ranks"].append(row["rank"])
    ranked = sorted(fused.values(), key=lambda row: (-row["score"], row["chunk_id"]))[:top_k]
    for rank, row in enumerate(ranked, 1): row["rank"], row["method"] = rank, "weighted"
    return ranked


def retrieval_metrics(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10, relevance_grades: dict[str, float] | None = None) -> dict[str, float | None]:
    relevant = set(map(str, relevant_ids)); ranked = list(map(str, ranked_ids[:k]))
    if not relevant: return {"recall": None, "precision": None, "mrr": None, "ndcg": None, "hit_rate": None}
    hits = [1 if item in relevant else 0 for item in ranked]
    recall = sum(hits) / len(relevant); precision = sum(hits) / k
    reciprocal = next((1 / i for i, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum((2 ** float((relevance_grades or {}).get(item, 1.0 if item in relevant else 0.0)) - 1) / math.log2(i + 1) for i, item in enumerate(ranked, 1))
    ideal_rels = sorted([float((relevance_grades or {}).get(item, 1.0)) for item in relevant], reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
    return {"recall": recall, "precision": precision, "mrr": reciprocal, "ndcg": dcg / idcg if idcg else 0.0, "hit_rate": float(bool(sum(hits)))}


def evaluate_rankings(rows: Sequence[dict[str, Any]], k_values: Sequence[int] = (1, 3, 5, 10)) -> dict[str, Any]:
    """Rows contain query_id, ranked_ids, relevant_ids; omit queries without qrels."""
    valid = [r for r in rows if r.get("relevant_ids")]
    if not valid: return {"status": "NOT EVALUATED", "reason": "No compatible query-to-document relevance labels were provided", "query_count": 0, "metrics": {}}
    metrics: dict[str, Any] = {}
    for k in k_values:
        by_name = [retrieval_metrics(r["ranked_ids"], r["relevant_ids"], k=k) for r in valid]
        metrics[str(k)] = {name: float(np.mean([m[name] for m in by_name if m[name] is not None])) for name in ("recall", "precision", "mrr", "ndcg", "hit_rate")}
    return {"status": "EVALUATED", "query_count": len(valid), "metrics": metrics}

