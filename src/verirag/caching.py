"""Bounded exact/semantic answer caches with TTL and corpus-version invalidation."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from typing import Any, Protocol

import numpy as np


def _normalized_key(query: str) -> str:
    return " ".join(query.casefold().split())


def _entry_key(query: str, corpus_version: str) -> str:
    return hashlib.sha256((corpus_version + "\x00" + _normalized_key(query)).encode("utf-8")).hexdigest()


def _cosine(left: list[float], right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32); b = np.asarray(right, dtype=np.float32)
    if a.shape != b.shape or not a.size: return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else -1.0


class CacheBackend(Protocol):
    def get(self, query: str, query_vector: np.ndarray, corpus_version: str, threshold: float) -> dict[str, Any] | None: ...
    def set(self, query: str, query_vector: np.ndarray, corpus_version: str, result: dict[str, Any]) -> None: ...
    def clear(self) -> None: ...


class MemorySemanticCache:
    """LRU semantic cache for development and single-process API deployments."""
    def __init__(self, ttl_seconds: int = 3600, max_entries: int = 1000):
        if ttl_seconds < 1 or max_entries < 1: raise ValueError("TTL and max_entries must be positive")
        self.ttl_seconds, self.max_entries = ttl_seconds, max_entries
        self.entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.hits = 0; self.misses = 0

    def get(self, query: str, query_vector: np.ndarray, corpus_version: str, threshold: float = 0.92) -> dict[str, Any] | None:
        now = time.time(); exact_key = _entry_key(query, corpus_version)
        exact = self.entries.get(exact_key)
        if exact:
            if exact["expires_at"] > now:
                self.entries.move_to_end(exact_key); self.hits += 1
                return {"result": exact["result"], "similarity": 1.0, "exact": True}
            self.entries.pop(exact_key, None)
        best_key, best_score, best = None, -1.0, None
        for key, row in list(self.entries.items()):
            if row["expires_at"] <= now:
                self.entries.pop(key, None); continue
            if row["corpus_version"] != corpus_version: continue
            score = _cosine(row["query_vector"], query_vector)
            if score > best_score: best_key, best_score, best = key, score, row
        if best is not None and best_score >= threshold:
            self.entries.move_to_end(best_key); self.hits += 1
            return {"result": best["result"], "similarity": best_score, "exact": False}
        self.misses += 1
        return None

    def set(self, query: str, query_vector: np.ndarray, corpus_version: str, result: dict[str, Any]) -> None:
        key = _entry_key(query, corpus_version)
        self.entries[key] = {"query": query, "query_vector": np.asarray(query_vector, dtype=np.float32).tolist(), "corpus_version": corpus_version, "result": result, "expires_at": time.time() + self.ttl_seconds}
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries: self.entries.popitem(last=False)

    def clear(self) -> None:
        self.entries.clear()

    def stats(self) -> dict[str, Any]: return {"backend": "memory", "entries": len(self.entries), "hits": self.hits, "misses": self.misses, "ttl_seconds": self.ttl_seconds}


class RedisSemanticCache:
    """Redis-backed bounded semantic cache using a Redis key scan (no RediSearch required).

    The scan has a hard cap and is suitable for small caches. Larger deployments should
    replace the lookup with Redis Stack vector search while retaining corpus_version filtering.
    """
    def __init__(self, url: str, ttl_seconds: int = 3600, max_scan: int = 2000, prefix: str = "verirag:cache", client: Any | None = None):
        try: import redis
        except ImportError as exc: raise RuntimeError("Install redis to enable the Redis cache backend") from exc
        self.client = client if client is not None else redis.Redis.from_url(url, decode_responses=True)
        self.client.ping()
        self.ttl_seconds, self.max_scan, self.prefix = ttl_seconds, max_scan, prefix
        self.hits = 0; self.misses = 0

    def get(self, query: str, query_vector: np.ndarray, corpus_version: str, threshold: float = 0.92) -> dict[str, Any] | None:
        exact_key = f"{self.prefix}:entry:{_entry_key(query, corpus_version)}"
        raw = self.client.get(exact_key)
        if raw:
            self.hits += 1; return {"result": json.loads(raw)["result"], "similarity": 1.0, "exact": True}
        best, best_score = None, -1.0
        scanned = 0
        for key in self.client.scan_iter(match=f"{self.prefix}:entry:*", count=100):
            raw = self.client.get(key)
            if not raw: continue
            row = json.loads(raw)
            if row.get("corpus_version") != corpus_version: continue
            score = _cosine(row.get("query_vector", []), query_vector)
            if score > best_score: best, best_score = row, score
            scanned += 1
            if scanned >= self.max_scan: break
        if best and best_score >= threshold:
            self.hits += 1; return {"result": best["result"], "similarity": best_score, "exact": False}
        self.misses += 1; return None

    def set(self, query: str, query_vector: np.ndarray, corpus_version: str, result: dict[str, Any]) -> None:
        key = f"{self.prefix}:entry:{_entry_key(query, corpus_version)}"
        row = {"query": query, "query_vector": np.asarray(query_vector, dtype=np.float32).tolist(), "corpus_version": corpus_version, "result": result}
        self.client.set(key, json.dumps(row, ensure_ascii=False, separators=(",", ":")), ex=self.ttl_seconds)

    def clear(self) -> None:
        keys = list(self.client.scan_iter(match=f"{self.prefix}:entry:*", count=100))
        if keys: self.client.delete(*keys)

    def stats(self) -> dict[str, Any]: return {"backend": "redis", "hits": self.hits, "misses": self.misses, "ttl_seconds": self.ttl_seconds, "max_scan": self.max_scan}

