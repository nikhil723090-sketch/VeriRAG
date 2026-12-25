from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import main


class FakeRuntime:
    def __init__(self):
        self.cache = type("Cache", (), {"stats": lambda self: {"backend": "test"}})()

    def health(self): return {"bundle_loaded": True, "chunk_count": 1}
    def retrieve(self, query, top_k, mode): return [{"chunk_id": "c1", "document_id": "d1", "title": "Test", "source": "unit", "text": "Test evidence", "score": 0.8}]
    def _public_sources(self, rows): return rows
    def ask(self, query, top_k, mode, verify): return {"query": query, "answer": None, "abstained": True, "reason": "llm_provider_not_configured", "evidence": self.retrieve(query, top_k, mode)}
    def verify_answer(self, answer, chunk_ids): return {"claim_count": 1, "counts": {"Supported": 1}}
    def add_file(self, path): return {"documents": 1, "new_chunks": 1, "corpus_fingerprint": "new"}


def test_health_and_retrieval_endpoint():
    with TestClient(main.create_app(FakeRuntime())) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["chunk_count"] == 1
        response = client.post("/retrieve", json={"query": "test", "top_k": 2, "mode": "hybrid"})
        assert response.status_code == 200
        assert response.json()["results"][0]["chunk_id"] == "c1"
        assert response.headers.get("x-request-id")


def test_request_validation_and_ask_abstention():
    with TestClient(main.create_app(FakeRuntime())) as client:
        invalid = client.post("/retrieve", json={"query": "", "top_k": 0})
        assert invalid.status_code == 422
        answer = client.post("/ask", json={"query": "test"})
        assert answer.status_code == 200
        assert answer.json()["abstained"] is True


def test_upload_is_configurable_and_stores_outside_raw(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("VERIRAG_ALLOW_UPLOADS", "true")
    with TestClient(main.create_app(FakeRuntime())) as client:
        response = client.post("/documents/upload", files={"file": ("guide.txt", b"Actual upload content.", "text/plain")})
        assert response.status_code == 200
        assert response.json()["status"] == "indexed"
        assert list((tmp_path / "data" / "uploads").rglob("guide.txt"))
        assert not (tmp_path / "data" / "raw").exists()

