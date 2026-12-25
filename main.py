"""VeriRAG FastAPI backend for a frontend client.

Run from the project root with ``uvicorn main:app --host 0.0.0.0 --port 8000``.
The server will start in degraded mode if VeriRAG.pkl is not present; health reports
that state, while retrieval/answer endpoints return HTTP 503 until a bundle is built.
"""
from __future__ import annotations

import logging
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal



from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from verirag.evaluation import memory_usage_mb  # noqa: E402
from verirag.runtime import VeriRAGRuntime  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
LOGGER = logging.getLogger("verirag.api")


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"


class AskRequest(QueryRequest):
    verify: bool = True


class VerifyRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=30000)
    chunk_ids: list[str] = Field(min_length=1, max_length=50)


def create_app(runtime: VeriRAGRuntime | None = None) -> FastAPI:
    """Create an injectable FastAPI app; runtime injection supports isolated API tests."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime
        app.state.request_count = 0
        app.state.error_count = 0
        app.state.latencies = []
        if app.state.runtime is None:
            bundle_path = Path(os.getenv("VERIRAG_BUNDLE_PATH", str(PROJECT_ROOT / "VeriRAG.pkl")))
            try:
                app.state.runtime = VeriRAGRuntime(bundle_path)
                LOGGER.info("Loaded trusted bundle %s", bundle_path)
            except FileNotFoundError:
                LOGGER.warning("Bundle is missing at %s; API starts degraded", bundle_path)
            except Exception:
                app.state.error_count += 1
                LOGGER.exception("Could not load VeriRAG bundle")
        yield

    app = FastAPI(title="VeriRAG API", version="0.1.0", description="Evidence-grounded retrieval, answer generation, and verification.", lifespan=lifespan)
    origins = [item.strip() for item in os.getenv("VERIRAG_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173").split(",") if item.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            request.app.state.error_count += 1
            LOGGER.exception("request failed id=%s path=%s", request_id, request.url.path)
            raise
        latency = time.perf_counter() - started
        request.app.state.request_count += 1
        request.app.state.latencies.append(latency)
        if len(request.app.state.latencies) > 2000: request.app.state.latencies = request.app.state.latencies[-1000:]
        response.headers["x-request-id"] = request_id
        LOGGER.info("request id=%s method=%s path=%s status=%s latency_ms=%.2f", request_id, request.method, request.url.path, response.status_code, latency * 1000)
        return response

    def get_runtime() -> VeriRAGRuntime:
        active = getattr(app.state, "runtime", None)
        if active is None: raise HTTPException(status_code=503, detail="VeriRAG runtime bundle is unavailable; build VeriRAG.pkl and restart the API")
        return active

    @app.get("/health")
    def health() -> dict[str, Any]:
        active = getattr(app.state, "runtime", None)
        if active is None: return {"status": "degraded", "bundle_loaded": False, "request_count": getattr(app.state, "request_count", 0)}
        return {"status": "ok", **active.health(), "request_count": app.state.request_count}

    @app.post("/retrieve")
    def retrieve(payload: QueryRequest) -> dict[str, Any]:
        active = get_runtime()
        try:
            started = time.perf_counter()
            results = active.retrieve(payload.query, payload.top_k, payload.mode)
            return {"query": payload.query, "mode": payload.mode, "results": active._public_sources(results), "latency_seconds": time.perf_counter() - started}
        except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc: raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/ask")
    def ask(payload: AskRequest) -> dict[str, Any]:
        active = get_runtime()
        try: return active.ask(payload.query, payload.top_k, payload.mode, payload.verify)
        except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc: raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("generation request failed")
            raise HTTPException(status_code=502, detail=f"Generation or verification failed: {type(exc).__name__}") from exc

    @app.post("/verify")
    def verify(payload: VerifyRequest) -> dict[str, Any]:
        active = get_runtime()
        try: return active.verify_answer(payload.answer, payload.chunk_ids)
        except ValueError as exc: raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc: raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/documents/upload")
    def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        active = get_runtime()
        if os.getenv("VERIRAG_ALLOW_UPLOADS", "false").casefold() not in {"1", "true", "yes"}:
            raise HTTPException(status_code=403, detail="Document uploads are disabled by configuration")
        safe_name = Path(file.filename or "upload").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in {".pdf", ".txt", ".md", ".rst", ".html", ".htm"}:
            raise HTTPException(status_code=415, detail=f"Unsupported upload extension: {suffix or '[none]'}")
        max_bytes = int(os.getenv("VERIRAG_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
        content = file.file.read(max_bytes + 1)
        if len(content) > max_bytes: raise HTTPException(status_code=413, detail="Upload exceeds configured size limit")
        upload_dir = PROJECT_ROOT / "data" / "uploads" / str(uuid.uuid4())
        upload_dir.mkdir(parents=True, exist_ok=False)
        destination = upload_dir / re.sub(r"[^A-Za-z0-9._ -]", "_", safe_name)
        destination.write_bytes(content)
        try:
            result = active.add_file(destination)
            return {"filename": destination.name, "status": "indexed", **result}
        except ValueError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("upload ingestion failed")
            raise HTTPException(status_code=503, detail=f"Upload ingestion failed: {type(exc).__name__}") from exc

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        active = getattr(app.state, "runtime", None)
        latencies = getattr(app.state, "latencies", [])
        return {"request_count": getattr(app.state, "request_count", 0), "error_count": getattr(app.state, "error_count", 0), "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None, "p50_latency_seconds": sorted(latencies)[int((len(latencies) - 1) * 0.50)] if latencies else None, "p95_latency_seconds": sorted(latencies)[int((len(latencies) - 1) * 0.95)] if latencies else None, "process_rss_mb": memory_usage_mb(), "cache": active.cache.stats() if active and hasattr(active.cache, "stats") else None}

    return app


app = create_app()

