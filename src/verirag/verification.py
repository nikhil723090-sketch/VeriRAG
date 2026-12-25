"""Claim segmentation, evidence mapping, and configurable NLI verification."""
from __future__ import annotations

import re
import time
from typing import Any, Sequence

import numpy as np

from .retrieval import tokenize


def extract_atomic_claims(answer: str) -> list[str]:
    """Heuristic sentence-level claim extraction; complex sentences may need an LLM adapter."""
    text = re.sub(r"\[\[[^\]]+\]\]", "", answer or "")
    pieces = re.split(r"(?<=[.!?])\s+|\n+|;\s+(?=[A-Z0-9])", text)
    claims = []
    for piece in pieces:
        claim = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", piece).strip()
        if not claim or len(tokenize(claim)) < 3: continue
        if claim.lower() in {"i don't know", "i cannot determine that from the available evidence"}: continue
        claims.append(claim)
    return claims


def map_claims_to_evidence(claims: Sequence[str], evidence: Sequence[dict[str, Any]], top_n: int = 3) -> dict[str, list[dict[str, Any]]]:
    """Rank evidence by query-term overlap (candidate mapping only, not entailment)."""
    if top_n < 1: raise ValueError("top_n must be positive")
    mapped: dict[str, list[dict[str, Any]]] = {}
    for claim in claims:
        terms = set(tokenize(claim))
        scored = []
        for item in evidence:
            body_terms = set(tokenize(str(item.get("text", ""))))
            score = len(terms & body_terms) / max(1, len(terms))
            scored.append((score, item))
        selected = [dict(item, evidence_match_score=float(score)) for score, item in sorted(scored, key=lambda row: row[0], reverse=True)[:top_n] if score > 0]
        mapped[claim] = selected
    return mapped


def classify_nli_scores(entailment: float, contradiction: float, neutral: float, min_confidence: float = 0.55, min_margin: float = 0.10) -> tuple[str, float, float]:
    """Threshold on model score and top-two margin; outputs are not calibrated probabilities."""
    vals = {"Supported": float(entailment), "Contradicted": float(contradiction), "Insufficient evidence": float(neutral)}
    label, score = max(vals.items(), key=lambda pair: pair[1])
    other = max(value for key, value in vals.items() if key != label)
    if score < min_confidence or score - other < min_margin: return "Uncertain", score, score - other
    if label == "Insufficient evidence" and score < min_confidence + 0.1: return "Uncertain", score, score - other
    return label, score, score - other


def load_nli_model(model_name: str = "cross-encoder/nli-deberta-v3-small", device: str | None = None) -> tuple[Any, Any]:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc: raise RuntimeError("Install transformers and torch to load an NLI verifier") from exc
    selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(selected)
    model.eval()
    return tokenizer, model


def _label_indices(model: Any) -> dict[str, int]:
    raw = getattr(getattr(model, "config", None), "id2label", {}) or {}
    mapping: dict[str, int] = {}
    for index, label in raw.items():
        key = str(label).casefold()
        if "entail" in key: mapping["entailment"] = int(index)
        elif "contrad" in key: mapping["contradiction"] = int(index)
        elif "neutral" in key: mapping["neutral"] = int(index)
    if len(mapping) < 3 and model.config.num_labels == 3:
        # Common MNLI checkpoint convention: contradiction, neutral, entailment.
        mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}
    if len(mapping) != 3: raise ValueError(f"Cannot map NLI labels from model config: {raw}")
    return mapping


def verify_claims(answer: str, evidence: Sequence[dict[str, Any]], tokenizer: Any, model: Any, batch_size: int = 8, max_length: int = 384, min_confidence: float = 0.55, min_margin: float = 0.10, evidence_top_n: int = 3, claim_extractor: Any | None = None) -> dict[str, Any]:
    import torch
    if batch_size < 1: raise ValueError("batch_size must be positive")
    claims = list(claim_extractor(answer)) if claim_extractor is not None else extract_atomic_claims(answer)
    mapped = map_claims_to_evidence(claims, evidence, evidence_top_n)
    pairs, refs = [], []
    for claim in claims:
        for item in mapped[claim]:
            pairs.append((str(item.get("text", "")), claim)); refs.append((claim, item))
    started = time.perf_counter()
    predictions: list[list[float]] = []
    offset, current_batch = 0, batch_size
    while offset < len(pairs):
        try:
            device = next(model.parameters()).device
            premise, hypothesis = zip(*pairs[offset:offset + current_batch])
            encoded = tokenizer(list(premise), list(hypothesis), truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
            with torch.inference_mode():
                logits = model(**encoded).logits
                batch_scores = torch.softmax(logits, dim=-1).detach().cpu().tolist()
            predictions.extend(batch_scores)
            offset += len(premise)
        except Exception as exc:
            oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            if not oom: raise
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            if current_batch > 1:
                current_batch = max(1, current_batch // 2)
                continue
            if str(next(model.parameters()).device).startswith("cuda"):
                model.to("cpu")
                continue
            raise
    label_idx = _label_indices(model)
    by_claim: dict[str, list[dict[str, Any]]] = {claim: [] for claim in claims}
    for (claim, item), scores in zip(refs, predictions):
        e, c, n = scores[label_idx["entailment"]], scores[label_idx["contradiction"]], scores[label_idx["neutral"]]
        classification, confidence, margin = classify_nli_scores(e, c, n, min_confidence, min_margin)
        by_claim[claim].append({"chunk_id": item.get("chunk_id"), "entailment_score": e, "contradiction_score": c, "neutral_score": n, "classification": classification, "top_score": confidence, "margin": margin, "score_semantics": "softmax model scores; not calibrated probabilities"})
    claim_results = []
    for claim in claims:
        checks = by_claim[claim]
        if not checks:
            classification = "Insufficient evidence"
            aggregate = {"entailment_score": 0.0, "contradiction_score": 0.0, "neutral_score": 1.0}
        else:
            # Best supporting evidence wins; otherwise retain the strongest contradiction/neutral result.
            priority = {"Supported": 3, "Contradicted": 2, "Uncertain": 1, "Insufficient evidence": 0}
            best = max(checks, key=lambda item: (priority[item["classification"]], item["top_score"]))
            classification = best["classification"]
            aggregate = {name: max(item[name] for item in checks) for name in ("entailment_score", "contradiction_score", "neutral_score")}
        claim_results.append({"claim": claim, **aggregate, "classification": classification, "evidence_checks": checks})
    counts = {label: sum(row["classification"] == label for row in claim_results) for label in ("Supported", "Contradicted", "Insufficient evidence", "Uncertain")}
    total = len(claim_results)
    report = {"claims": claim_results, "claim_count": total, "counts": counts, "supported_claim_rate": counts["Supported"] / total if total else None, "contradiction_rate": counts["Contradicted"] / total if total else None, "unsupported_claim_rate": (counts["Contradicted"] + counts["Insufficient evidence"]) / total if total else None, "evidence_coverage": sum(bool(row["evidence_checks"]) for row in claim_results) / total if total else None, "elapsed_seconds": time.perf_counter() - started, "confidence_note": "Thresholds apply to model softmax scores and margins. No probability calibration is claimed."}
    return report

