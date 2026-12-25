"""Read-only source extraction and cleaning into the VeriRAG document schema."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .core import SUPPORTED_DOCUMENT_SUFFIXES, infer_category, normalize_text, stable_id, write_json, write_jsonl

LOGGER = logging.getLogger("verirag.ingestion")


def _repair_pdf_hyphenation(text: str) -> str:
    # Join only a line-end hyphen followed by a lowercase letter, preserving compounds and line structure otherwise.
    return re.sub(r"(?<=[A-Za-z])[-\u2010]\n(?=[a-z])", "", text)


def _decode_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeError(f"Could not decode {path}")


def _html_to_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError("HTML extraction requires beautifulsoup4") from exc
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select("script, style, noscript, svg, nav, footer, header, aside, form, [aria-hidden='true']"):
        node.decompose()
    # Keep heading hierarchy and readable block boundaries; suppress common boilerplate by tag only.
    for node in soup.select("h1, h2, h3, h4, h5, h6, p, li, pre, blockquote, dt, dd, tr"):
        node.insert_before("\n")
        node.insert_after("\n")
    return normalize_text(soup.get_text(" ", strip=True))


def _record_to_text(record: Any) -> tuple[str, str, dict[str, Any]]:
    if isinstance(record, dict):
        priority = ("text", "content", "body", "markdown", "description", "abstract", "page_content")
        text_value = next((record.get(key) for key in priority if isinstance(record.get(key), str) and record.get(key).strip()), None)
        if text_value is None:
            text_value = "\n".join(f"{key}: {value}" for key, value in record.items() if isinstance(value, (str, int, float)) and str(value).strip())
        title = str(record.get("title") or record.get("name") or record.get("id") or "")
        return normalize_text(text_value), title, record
    if isinstance(record, str):
        return normalize_text(record), "", {}
    return normalize_text(json.dumps(record, ensure_ascii=False, default=str)), "", {"raw_type": type(record).__name__}


def _load_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".rst"}:
        return [{"text": _decode_text(path)}]
    if suffix in {".html", ".htm"}:
        return [{"text": _html_to_text(_decode_text(path))}]
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF extraction requires pypdf") from exc
        reader = PdfReader(str(path), strict=False)
        pages = []
        for page_number, page in enumerate(reader.pages, 1):
            pages.append({"text": _repair_pdf_hyphenation(page.extract_text(extraction_mode="layout") or page.extract_text() or ""), "page_number": page_number})
        # Remove a repeated edge line only if it appears on a strict majority of pages.
        nonempty = [page for page in pages if page["text"].strip()]
        first_counts = Counter(next((line.strip() for line in page["text"].splitlines() if line.strip()), "") for page in nonempty)
        last_counts = Counter(next((line.strip() for line in reversed(page["text"].splitlines()) if line.strip()), "") for page in nonempty)
        threshold = max(3, int(len(nonempty) * 0.6))
        repeated = {line for line, count in (*first_counts.items(), *last_counts.items()) if line and count >= threshold}
        for page in pages:
            if repeated:
                lines = page["text"].splitlines()
                if lines and lines[0].strip() in repeated: lines = lines[1:]
                if lines and lines[-1].strip() in repeated: lines = lines[:-1]
                page["text"] = "\n".join(lines)
        return pages
    if suffix == ".json":
        value = json.loads(_decode_text(path))
        records = value if isinstance(value, list) else [value]
        return [{"text": _record_to_text(item)[0], "record": item} for item in records]
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip(): continue
                try: value = json.loads(line)
                except json.JSONDecodeError as exc: raise ValueError(f"Malformed JSONL line {line_number}: {exc}") from exc
                rows.append({"text": _record_to_text(value)[0], "record": value})
        return rows
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return [{"text": _record_to_text(row)[0], "record": row} for row in csv.DictReader(stream)]
    if suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc: raise RuntimeError("Parquet extraction requires pandas and pyarrow or fastparquet") from exc
        return [{"text": _record_to_text(row)[0], "record": row} for row in pd.read_parquet(path).to_dict(orient="records")]
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc: raise RuntimeError("DOCX extraction requires python-docx") from exc
        doc = Document(path)
        blocks = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                style = paragraph.style.name if paragraph.style else ""
                blocks.append((f"## {paragraph.text}" if style.lower().startswith("heading") else paragraph.text))
        return [{"text": "\n\n".join(blocks)}]
    raise ValueError(f"Unsupported source format: {suffix}")


def extract_file(path: str | Path, raw_root: str | Path) -> list[dict[str, Any]]:
    """Extract one file into one or more standard document records."""
    path, raw_root = Path(path).resolve(), Path(raw_root).resolve()
    category = infer_category(path, raw_root)
    source = path.relative_to(raw_root).parts[0] if path.is_relative_to(raw_root) and len(path.relative_to(raw_root).parts) > 1 else category
    subcategory = path.relative_to(raw_root).parts[1] if path.is_relative_to(raw_root) and len(path.relative_to(raw_root).parts) > 2 else category
    extracted = _load_file(path)
    documents: list[dict[str, Any]] = []
    for index, item in enumerate(extracted):
        raw_record = item.get("record", {})
        text = normalize_text(item.get("text", ""))
        if path.suffix.lower() == ".pdf": text = normalize_text(_repair_pdf_hyphenation(text))
        if not text: continue
        if isinstance(raw_record, dict):
            extracted_title = raw_record.get("title") or raw_record.get("name")
            if not extracted_title and isinstance(raw_record.get("metadata"), dict): extracted_title = raw_record["metadata"].get("title")
            metadata = raw_record.get("metadata") if isinstance(raw_record.get("metadata"), dict) else {}
            if raw_record:
                metadata = {**metadata, "source_record": raw_record}
            authors = raw_record.get("authors") or metadata.get("authors")
            date = raw_record.get("publication_date") or raw_record.get("published") or metadata.get("publication_date")
            url = raw_record.get("url") or raw_record.get("source_url")
            language = raw_record.get("language") or raw_record.get("lang")
            original_id = raw_record.get("id")
        else:
            extracted_title = authors = date = url = language = original_id = None
            metadata = {}
        title = str(extracted_title or path.stem)
        file_rel = path.relative_to(raw_root.parent.parent).as_posix() if path.is_relative_to(raw_root.parent.parent) else str(path)
        doc_id = stable_id(file_rel, original_id or "", item.get("page_number", ""), index, prefix="doc_")
        documents.append({"document_id": doc_id, "title": title, "source": source, "category": subcategory, "text": text, "page_number": item.get("page_number"), "url": url, "authors": authors, "publication_date": date, "file_path": file_rel, "language": language, "metadata": {**metadata, **({"source_record_id": str(original_id)} if original_id is not None else {})}})
    return documents


def preprocess_tree(project_root: str | Path, output_root: str | Path | None = None, raw_root: str | Path | None = None) -> dict[str, Any]:
    """Process only data/raw into category JSONL files; never reads evaluation as corpus."""
    from time import perf_counter
    root = Path(project_root).resolve()
    raw = Path(raw_root) if raw_root else root / "data" / "raw"
    out = Path(output_root) if output_root else root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    seen_hashes: set[str] = set()
    counts: Counter[str] = Counter()
    skipped: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = {}
    files = sorted(p for p in raw.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_DOCUMENT_SUFFIXES)
    for path in files:
        try:
            docs = extract_file(path, raw)
            if not docs:
                skipped.append({"file_path": str(path), "reason": "empty_after_extraction"})
            for doc in docs:
                fingerprint = hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()
                if fingerprint in seen_hashes:
                    skipped.append({"file_path": doc["file_path"], "document_id": doc["document_id"], "reason": "duplicate_text_candidate"})
                    continue
                seen_hashes.add(fingerprint)
                by_category.setdefault(doc["source"], []).append(doc)
                counts[doc["source"]] += 1
        except Exception as exc:
            failures.append({"file_path": str(path), "reason": f"{type(exc).__name__}: {exc}"})
    output_files: dict[str, str] = {}
    for category, docs in by_category.items():
        destination = out / category / "documents.jsonl"
        write_jsonl(destination, docs)
        output_files[category] = destination.relative_to(root).as_posix()
    report = {"documents_by_source": dict(counts), "total_documents": sum(counts.values()), "source_files_seen": len(files), "skipped_count": len(skipped), "failed_count": len(failures), "output_files": output_files, "elapsed_seconds": perf_counter() - started}
    write_json(out / "preprocessing_report.json", report)
    write_jsonl(out / "skipped_documents.jsonl", skipped)
    write_jsonl(out / "extraction_failures.jsonl", failures)
    return {"report": report, "skipped": skipped, "failures": failures}

