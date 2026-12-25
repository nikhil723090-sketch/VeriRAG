"""Finite-state self-correcting RAG orchestration with evidence-based selection."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence


class PipelineState(str, Enum):
    RECEIVED = "received"
    RETRIEVING = "retrieving"
    RERANKED = "reranked"
    GENERATING = "generating"
    VERIFYING = "verifying"
    RETRYING = "retrying"
    ACCEPTED = "accepted"
    ABSTAINED = "abstained"
    FAILED = "failed"


@dataclass
class Attempt:
    attempt: int
    retrieval_query: str
    retrieved_chunk_ids: list[str]
    answer: str | None
    verification: dict[str, Any] | None
    reason: str
    component_latency: dict[str, float] = field(default_factory=dict)


class SelfCorrectingRAG:
    """Coordinate retrieval/generation/verification callbacks without model coupling.

    Callbacks are ``retrieve(query)->list[chunks]``, ``generate(original_query, evidence)->dict|string``,
    and ``verify(answer, evidence)->report``. A rewrite callback only changes retrieval wording; the
    original user intent is always sent to generation.
    """
    def __init__(self, retrieve: Callable[[str], list[dict[str, Any]]], generate: Callable[[str, Sequence[dict[str, Any]]], Any], verify: Callable[[str, Sequence[dict[str, Any]]], dict[str, Any]], rewrite_query: Callable[[str, str, int], str] | None = None, max_retries: int = 2, min_supported_rate: float = 0.8, max_weak_retrieval_retries: int = 1):
        if max_retries < 0 or max_weak_retrieval_retries < 0: raise ValueError("retry limits cannot be negative")
        if not 0 <= min_supported_rate <= 1: raise ValueError("min_supported_rate must be in [0, 1]")
        self.retrieve, self.generate, self.verify, self.rewrite_query = retrieve, generate, verify, rewrite_query
        self.max_retries, self.min_supported_rate, self.max_weak_retrieval_retries = max_retries, min_supported_rate, max_weak_retrieval_retries

    @staticmethod
    def _answer_text(generated: Any) -> str:
        if isinstance(generated, str): return generated
        if hasattr(generated, "answer"): return str(generated.answer)
        if isinstance(generated, dict): return str(generated.get("answer", ""))
        raise TypeError("generate callback must return a string, dict, or GenerationResult")

    @staticmethod
    def _quality(report: dict[str, Any]) -> tuple[float, float, float, float]:
        rate = report.get("supported_claim_rate")
        rate = float(rate) if rate is not None else 0.0
        counts = report.get("counts", {})
        contradiction = int(counts.get("Contradicted", 0))
        unsupported = int(counts.get("Insufficient evidence", 0))
        uncertain = int(counts.get("Uncertain", 0))
        return rate, -contradiction, -unsupported, -uncertain

    def run(self, user_query: str) -> dict[str, Any]:
        if not user_query or not user_query.strip(): raise ValueError("user_query must be nonempty")
        total_start = time.perf_counter(); states = [PipelineState.RECEIVED.value]; history: list[Attempt] = []
        retrieval_query = user_query.strip(); best: tuple[tuple[float, float, float, float], str, dict[str, Any], list[dict[str, Any]], int] | None = None
        weak_retries = 0
        for attempt_no in range(self.max_retries + 1):
            timings: dict[str, float] = {}
            states.append(PipelineState.RETRIEVING.value); t = time.perf_counter()
            evidence = self.retrieve(retrieval_query) or []
            timings["retrieval"] = time.perf_counter() - t
            ids = [str(item.get("chunk_id", "")) for item in evidence if item.get("chunk_id")]
            if not evidence:
                reason = "no_evidence_retrieved"
                history.append(Attempt(attempt_no, retrieval_query, ids, None, None, reason, timings))
                if attempt_no < self.max_retries and weak_retries < self.max_weak_retrieval_retries and self.rewrite_query:
                    weak_retries += 1; states.append(PipelineState.RETRYING.value)
                    retrieval_query = self.rewrite_query(user_query, reason, attempt_no + 1) or user_query
                    continue
                break
            states.append(PipelineState.RERANKED.value)
            states.append(PipelineState.GENERATING.value); t = time.perf_counter()
            generated = self.generate(user_query, evidence)
            answer = self._answer_text(generated)
            timings["generation"] = time.perf_counter() - t
            states.append(PipelineState.VERIFYING.value); t = time.perf_counter()
            report = self.verify(answer, evidence)
            timings["verification"] = time.perf_counter() - t
            quality = self._quality(report)
            reason = "verified"
            if quality[1] < 0: reason = "contradicted_claims"
            elif quality[2] < 0: reason = "unsupported_claims"
            elif quality[3] < 0: reason = "uncertain_claims"
            history.append(Attempt(attempt_no, retrieval_query, ids, answer, report, reason, timings))
            if best is None or quality > best[0]: best = (quality, answer, report, evidence, attempt_no)
            if quality[0] >= self.min_supported_rate and quality[1] == 0 and quality[2] == 0 and quality[3] == 0:
                states.append(PipelineState.ACCEPTED.value)
                return self._result(user_query, answer, report, evidence, history, states, total_start, attempt_no, False)
            if attempt_no >= self.max_retries: break
            states.append(PipelineState.RETRYING.value)
            if self.rewrite_query:
                retrieval_query = self.rewrite_query(user_query, reason, attempt_no + 1) or user_query
            else:
                # Safe default query expansion retains original wording and adds a retrieval hint only.
                retrieval_query = user_query.strip()
        if best is None:
            states.append(PipelineState.ABSTAINED.value)
            return self._result(user_query, None, None, [], history, states, total_start, None, True)
        quality, answer, report, evidence, chosen_attempt = best
        fully_supported = quality[0] >= self.min_supported_rate and quality[1] == 0 and quality[2] == 0 and quality[3] == 0
        if fully_supported:
            states.append(PipelineState.ACCEPTED.value)
            return self._result(user_query, answer, report, evidence, history, states, total_start, chosen_attempt, False)
        states.append(PipelineState.ABSTAINED.value)
        # Keep the rejected draft in attempt history for debugging, but do not present it as an answer.
        return self._result(user_query, None, report, evidence, history, states, total_start, chosen_attempt, True, rejected_draft=answer)

    def run_standard(self, user_query: str) -> dict[str, Any]:
        """One-pass RAG baseline with no verification or retry."""
        if not user_query or not user_query.strip(): raise ValueError("user_query must be nonempty")
        started = time.perf_counter(); timings = {}
        t = time.perf_counter(); evidence = self.retrieve(user_query.strip()) or []; timings["retrieval"] = time.perf_counter() - t
        t = time.perf_counter(); generated = self.generate(user_query.strip(), evidence); timings["generation"] = time.perf_counter() - t
        answer = self._answer_text(generated)
        return {"variant": "standard_rag", "query": user_query, "answer": answer, "abstained": False, "verification": None, "evidence_chunk_ids": [x.get("chunk_id") for x in evidence], "attempts": 1, "component_latency_seconds": timings, "total_latency_seconds": time.perf_counter() - started}

    def run_verified(self, user_query: str) -> dict[str, Any]:
        """One-pass RAG plus verification and conservative answer rejection, without retries."""
        if not user_query or not user_query.strip(): raise ValueError("user_query must be nonempty")
        started = time.perf_counter(); timings = {}
        t = time.perf_counter(); evidence = self.retrieve(user_query.strip()) or []; timings["retrieval"] = time.perf_counter() - t
        answer = None; report = None
        if evidence:
            t = time.perf_counter(); generated = self.generate(user_query.strip(), evidence); candidate = self._answer_text(generated); timings["generation"] = time.perf_counter() - t
            t = time.perf_counter(); report = self.verify(candidate, evidence); timings["verification"] = time.perf_counter() - t
            quality = self._quality(report)
            if quality[0] >= self.min_supported_rate and quality[1] == 0 and quality[2] == 0 and quality[3] == 0: answer = candidate
        return {"variant": "verified_rag", "query": user_query, "answer": answer, "abstained": answer is None, "verification": report, "evidence_chunk_ids": [x.get("chunk_id") for x in evidence], "attempts": 1, "component_latency_seconds": timings, "total_latency_seconds": time.perf_counter() - started}

    def compare_variants(self, user_query: str) -> dict[str, dict[str, Any]]:
        """Run standard, one-pass verified, and finite-retry self-correcting variants."""
        return {"standard_rag": self.run_standard(user_query), "verified_rag": self.run_verified(user_query), "self_correcting_rag": {"variant": "self_correcting_rag", **self.run(user_query)}}

    @staticmethod
    def _result(query: str, answer: str | None, report: dict[str, Any] | None, evidence: Sequence[dict[str, Any]], history: Sequence[Attempt], states: Sequence[str], started: float, chosen_attempt: int | None, abstained: bool, rejected_draft: str | None = None) -> dict[str, Any]:
        component: dict[str, float] = {}
        for item in history:
            for name, value in item.component_latency.items(): component[name] = component.get(name, 0.0) + value
        return {"query": query, "answer": answer, "abstained": abstained, "verification": report, "evidence_chunk_ids": [e.get("chunk_id") for e in evidence], "chosen_attempt": chosen_attempt, "attempts": [item.__dict__ for item in history], "states": list(states), "total_latency_seconds": time.perf_counter() - started, "component_latency_seconds": component, "rejected_draft": rejected_draft}

