from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verirag.bundle import build_bundle, load_bundle, save_bundle
from verirag.caching import MemorySemanticCache, RedisSemanticCache
from verirag.generation import OpenAICompatibleGenerator
from verirag.pipeline import SelfCorrectingRAG
from verirag.retrieval import BM25Index, DenseIndex, reciprocal_rank_fusion
import verirag.runtime as runtime_module
from verirag.runtime import VeriRAGRuntime


def tiny_chunks():
    return [
        {"chunk_id": "c1", "document_id": "d1", "title": "FAISS", "source": "test", "text": "FAISS uses vector similarity and inner products."},
        {"chunk_id": "c2", "document_id": "d2", "title": "Python", "source": "test", "text": "Python has a standard library and useful documentation."},
    ]


def test_bundle_checksum_and_alignment(tmp_path: Path):
    chunks = tiny_chunks()
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    payload = build_bundle(chunks, vectors, "fixture-model")
    path = tmp_path / "VeriRAG.pkl"
    save_bundle(path, payload)
    loaded = load_bundle(path)
    assert loaded["chunk_ids"] == ["c1", "c2"]
    assert loaded["embeddings"].shape == (2, 2)
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(path)


def test_dense_and_sparse_index_round_trip(tmp_path: Path):
    chunks = tiny_chunks()
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    dense = DenseIndex.build(vectors, chunks)
    dense.save(tmp_path / "faiss")
    loaded_dense = DenseIndex.load(tmp_path / "faiss", expected_chunks=chunks)
    assert loaded_dense.search(vectors[0], 1)[0]["chunk_id"] == "c1"
    sparse = BM25Index.build(chunks)
    sparse.save(tmp_path / "bm25")
    loaded_sparse = BM25Index.load(tmp_path / "bm25", expected_chunks=chunks)
    assert loaded_sparse.search("FAISS inner products", 1)[0]["chunk_id"] == "c1"
    assert not list((tmp_path / "bm25").glob("*.pkl"))
    fused = reciprocal_rank_fusion([dense.search(vectors[0], 2), loaded_sparse.search("FAISS", 2)])
    assert fused[0]["chunk_id"] == "c1"


def test_semantic_cache_corpus_version_and_similarity():
    cache = MemorySemanticCache(ttl_seconds=60, max_entries=2)
    query_vec = np.asarray([1.0, 0.0], dtype=np.float32)
    cache.set("What is FAISS?", query_vec, "v1", {"answer": "FAISS evidence"})
    assert cache.get("What is FAISS?", query_vec, "v1", 0.9)["exact"] is True
    assert cache.get("What is FAISS search?", query_vec, "v1", 0.9)["result"]["answer"] == "FAISS evidence"
    assert cache.get("What is FAISS?", query_vec, "v2", 0.9) is None


def test_redis_cache_adapter_semantics_with_injected_client():
    class FakeRedisClient:
        def __init__(self): self.values = {}
        def ping(self): return True
        def get(self, key): return self.values.get(key)
        def set(self, key, value, ex=None): self.values[key] = value; return True
        def scan_iter(self, match, count=100): return iter(key for key in list(self.values) if key.startswith(match.removesuffix("*")))
        def delete(self, *keys):
            for key in keys: self.values.pop(key, None)
        def __bool__(self): return True

    client = FakeRedisClient()
    cache = RedisSemanticCache("redis://injected-client", ttl_seconds=60, client=client)
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    cache.set("What is FAISS?", vector, "v1", {"answer": "Vector search"})
    exact = cache.get("What is FAISS?", vector, "v1", 0.9)
    semantic = cache.get("Explain FAISS", vector, "v1", 0.9)
    stale = cache.get("What is FAISS?", vector, "v2", 0.9)
    assert exact and exact["exact"] is True
    assert semantic and semantic["result"]["answer"] == "Vector search"
    assert stale is None
    cache.clear()
    assert client.values == {}


def test_pipeline_abstains_when_claims_are_unsupported():
    evidence = [{"chunk_id": "c1", "text": "The report contains no evidence for the requested claim."}]
    controller = SelfCorrectingRAG(
        retrieve=lambda _: evidence,
        generate=lambda _q, _e: "Unsupported result.",
        verify=lambda _a, _e: {"supported_claim_rate": 0.0, "counts": {"Supported": 0, "Contradicted": 0, "Insufficient evidence": 1, "Uncertain": 0}},
        max_retries=1,
    )
    run = controller.run("Is this fact true?")
    assert run["answer"] is None
    assert run["abstained"] is True
    assert len(run["attempts"]) == 2


def test_openai_compatible_generator_validates_citations_without_network(monkeypatch):
    import openai
    responses = iter([
        '{"answer":"FAISS performs vector similarity [[c1]].","citations":["c1"],"abstained":false}',
        '{"answer":"Unsupported citation [[outside]].","citations":["outside"],"abstained":false}',
    ])

    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["response_format"] == {"type": "json_object"}
            assert '<evidence chunk_id="c1">' in kwargs["messages"][1]["content"]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))], usage=None)

    class FakeOpenAI:
        def __init__(self, **kwargs): self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    generator = OpenAICompatibleGenerator(api_key="local-test-only")
    evidence = [{"chunk_id": "c1", "text": "FAISS performs vector similarity."}]
    valid = generator.generate("What does FAISS do?", evidence)
    invalid = generator.generate("What does FAISS do?", evidence)
    assert valid.citation_valid is True and valid.citations == ["c1"]
    assert invalid.citation_valid is False and invalid.citations == []


def test_runtime_sparse_retrieval_uses_bundle(tmp_path: Path):
    chunks = tiny_chunks()
    bundle = build_bundle(chunks, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), "fixture-model")
    path = tmp_path / "VeriRAG.pkl"
    save_bundle(path, bundle)
    runtime = VeriRAGRuntime(path, cache=MemorySemanticCache())
    results = runtime.retrieve("FAISS vector inner products", top_k=2, mode="bm25")
    assert results and results[0]["chunk_id"] == "c1"
    assert runtime.health()["chunk_count"] == 2


def test_runtime_dense_and_hybrid_load_query_encoder_lazily(tmp_path: Path, monkeypatch):
    chunks = tiny_chunks()
    bundle = build_bundle(chunks, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), "fixture-model")
    path = tmp_path / "VeriRAG.pkl"
    save_bundle(path, bundle)

    class FakeEncoder:
        def encode(self, texts, **kwargs):
            assert texts == ["FAISS vector similarity"]
            assert kwargs["normalize_embeddings"] is True
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(runtime_module, "load_sentence_encoder", lambda _name: FakeEncoder())
    runtime = VeriRAGRuntime(path, cache=MemorySemanticCache())
    dense = runtime.retrieve("FAISS vector similarity", top_k=1, mode="dense")
    hybrid = runtime.retrieve("FAISS vector similarity", top_k=1, mode="hybrid")
    assert dense[0]["chunk_id"] == "c1"
    assert hybrid[0]["chunk_id"] == "c1"

