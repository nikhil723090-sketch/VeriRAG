"""Stable, metadata-preserving text chunking strategies."""
from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from .core import stable_id


def _token_spans(text: str, tokenizer: Any | None) -> list[tuple[int, int]]:
    if tokenizer is not None:
        try:
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            spans = encoded.get("offset_mapping")
            if spans:
                return [(int(a), int(b)) for a, b in spans]
        except (TypeError, NotImplementedError, ValueError):
            pass
    # Word and punctuation tokens give a deterministic dependency-free fallback.
    return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text, flags=re.UNICODE)]


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    return len(_token_spans(text, tokenizer))


def _windows(text: str, spans: list[tuple[int, int]], chunk_size: int, overlap: int) -> list[str]:
    if not spans:
        return []
    stride = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(spans), stride):
        end = min(len(spans), start + chunk_size)
        piece = text[spans[start][0]:spans[end - 1][1]].strip()
        if piece:
            chunks.append(piece)
        if end == len(spans):
            break
    return chunks


def recursive_character_chunks(text: str, max_chars: int = 2400, overlap_chars: int = 300) -> list[str]:
    """Split on paragraph, sentence, whitespace, then hard character boundaries."""
    if max_chars < 1 or not 0 <= overlap_chars < max_chars:
        raise ValueError("Require max_chars >= 1 and 0 <= overlap_chars < max_chars")
    text = text.strip()
    if not text:
        return []
    separators = ["\n\n", "\n", ". ", " "]
    pieces = [text]
    for separator in separators:
        next_pieces: list[str] = []
        for piece in pieces:
            if len(piece) <= max_chars:
                next_pieces.append(piece)
            else:
                split = piece.split(separator)
                next_pieces.extend([part + (separator if i < len(split) - 1 else "") for i, part in enumerate(split) if part])
        pieces = next_pieces
    # Greedily pack pieces; only hard-split a single oversized segment.
    atomic: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            atomic.append(piece)
        else:
            atomic.extend(piece[i:i + max_chars] for i in range(0, len(piece), max_chars))
    packed: list[str] = []
    current = ""
    for piece in atomic:
        candidate = (current + piece).strip() if not current else current + piece
        if current and len(candidate) > max_chars:
            packed.append(current.strip())
            tail = current[-overlap_chars:] if overlap_chars else ""
            current = tail + piece
        else:
            current = candidate
    if current.strip():
        packed.append(current.strip())
    return packed


def structure_aware_segments(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Split Markdown/reST/plain text into heading-aware sections and paragraphs."""
    lines = str(document.get("text", "")).splitlines()
    heading = document.get("title") or ""
    segments: list[dict[str, Any]] = []
    current: list[str] = []
    heading_pattern = re.compile(r"^\s{0,3}(?:#{1,6}\s+|(?:={3,}|-{3,})\s*$|[A-Z][A-Za-z0-9 ,:()/_-]{2,100}$)")
    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            segments.append({"text": body, "section_heading": heading or None})
    for line in lines:
        match = heading_pattern.match(line)
        is_md = line.lstrip().startswith("#")
        if match and (is_md or line.strip().endswith(("===", "---"))):
            flush(); current = []
            heading = re.sub(r"^\s{0,3}#{1,6}\s+", "", line).strip(" =-#")
        elif not line.strip():
            if current and current[-1] != "":
                current.append("")
        else:
            current.append(line)
    flush()
    return segments or ([{"text": str(document.get("text", "")).strip(), "section_heading": heading or None}] if str(document.get("text", "")).strip() else [])


def chunk_document(document: dict[str, Any], strategy: str = "token", chunk_size: int = 500, overlap: int = 75, tokenizer: Any | None = None, semantic_encoder: Any | None = None, semantic_threshold: float = 0.72) -> list[dict[str, Any]]:
    """Chunk one standardized document with stable IDs and inherited provenance."""
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size >= 1 and 0 <= overlap < chunk_size")
    text = str(document.get("text", "")).strip()
    if not text:
        return []
    parts: list[tuple[str, str | None]] = []
    if strategy in {"token", "fixed"}:
        unit = chunk_size if strategy == "token" else max(1, chunk_size * 5)
        spans = _token_spans(text, tokenizer if strategy == "token" else None)
        parts = [(piece, document.get("section_heading")) for piece in _windows(text, spans, unit, min(overlap if strategy == "token" else overlap * 5, unit - 1))]
    elif strategy == "recursive":
        parts = [(p, document.get("section_heading")) for p in recursive_character_chunks(text, max_chars=chunk_size * 5, overlap_chars=min(overlap * 5, chunk_size * 5 - 1))]
    elif strategy in {"structure", "semantic"}:
        segments = structure_aware_segments(document)
        for segment in segments:
            segment_text = segment["text"]
            spans = _token_spans(segment_text, tokenizer)
            for piece in _windows(segment_text, spans, chunk_size, overlap):
                parts.append((piece, segment.get("section_heading")))
        if strategy == "semantic" and semantic_encoder is not None and len(parts) > 1:
            # Optional, conservative merging of adjacent segments with high cosine similarity.
            import numpy as np
            vectors = np.asarray(semantic_encoder.encode([p[0] for p in parts], normalize_embeddings=True), dtype=np.float32)
            merged: list[tuple[str, str | None]] = []
            i = 0
            while i < len(parts):
                body, heading = parts[i]
                if i + 1 < len(parts) and float(vectors[i] @ vectors[i + 1]) >= semantic_threshold and count_tokens(body + " " + parts[i + 1][0], tokenizer) <= chunk_size:
                    body = body + "\n\n" + parts[i + 1][0]
                    i += 1
                merged.append((body, heading)); i += 1
            parts = merged
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    output: list[dict[str, Any]] = []
    document_id = str(document.get("document_id") or stable_id(document.get("file_path", ""), document.get("title", ""), prefix="doc_"))
    for index, (body, heading) in enumerate(parts):
        body = body.strip()
        if not body:
            continue
        record = {key: document.get(key) for key in ("document_id", "title", "source", "category", "page_number", "url", "authors", "publication_date", "file_path", "language", "metadata")}
        record.update({"text": body, "chunk_index": index, "section_heading": heading})
        record["document_id"] = document_id
        record["chunk_id"] = stable_id(document_id, index, body, prefix="chunk_")
        record["token_count"] = count_tokens(body, tokenizer)
        output.append(record)
    return output


def chunk_documents(documents: Iterable[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        chunks.extend(chunk_document(document, **kwargs))
    return chunks

