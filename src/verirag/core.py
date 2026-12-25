"""Shared paths, stable identifiers, JSONL helpers, and data audit utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

LOGGER = logging.getLogger("verirag")
SUPPORTED_DOCUMENT_SUFFIXES = {".pdf", ".txt", ".md", ".rst", ".html", ".htm", ".json", ".jsonl", ".csv", ".parquet", ".docx"}


def find_project_root(start: str | Path | None = None) -> Path:
    """Find a directory with both data/ and the VeriRAG source/notebook layout."""
    here = Path(start or Path.cwd()).resolve()
    candidates = [here, *here.parents]
    for candidate in candidates:
        if (candidate / "data").is_dir() and ((candidate / "src").exists() or (candidate / "notebooks").exists() or (candidate / "notebook").exists()):
            return candidate
    raise FileNotFoundError(f"Could not find VeriRAG project root above {here}; expected data/ and a notebook or src directory")


def stable_id(*parts: Any, prefix: str = "") -> str:
    """Return a deterministic content-derived ID; no process-randomized hash()."""
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8", errors="replace")
    digest = hashlib.sha256(payload).hexdigest()[:24]
    return f"{prefix}{digest}"


def normalize_text(value: Any) -> str:
    """Normalize Unicode and whitespace without altering technical punctuation."""
    text = unicodedata.normalize("NFC", str(value or "")).replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc")
    lines = [re.sub(r"[\t \u00a0]+", " ", line).strip() for line in text.split("\n")]
    compact: list[str] = []
    for line in lines:
        if line or (compact and compact[-1]):
            compact.append(line)
    return "\n".join(compact).strip()


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read JSONL with line-numbered errors; blank lines are ignored."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                yield row
            except Exception as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}: {exc}") from exc


def write_jsonl(path: str | Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Atomically write JSONL records and return their count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(dict(record), ensure_ascii=False, default=str) + "\n")
            count += 1
    os.replace(temporary, path)
    return count


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def infer_category(path: Path, raw_root: Path) -> str:
    """Map data/raw/<category>/... to the standardized top-level category."""
    try:
        relative = path.resolve().relative_to(raw_root.resolve())
        return relative.parts[0] if relative.parts else "unknown"
    except (ValueError, OSError):
        return "unknown"


def inspect_structured_file(path: Path, max_rows: int = 100_000) -> dict[str, Any]:
    """Inspect JSON/JSONL/CSV/Parquet shape and common quality signals."""
    suffix = path.suffix.lower()
    result: dict[str, Any] = {"path": str(path), "format": suffix, "status": "inspected", "record_count": 0, "fields": [], "malformed_records": 0, "duplicate_record_candidates": 0, "empty_values": {}, "error": None}
    try:
        if suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
            rows = obj if isinstance(obj, list) else [obj]
            result["top_level_type"] = type(obj).__name__
            result["root_keys"] = sorted(obj) if isinstance(obj, dict) else []
        elif suffix == ".jsonl":
            rows = []
            with path.open("r", encoding="utf-8-sig") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        result["malformed_records"] += 1
                        continue
                    if len(rows) >= max_rows:
                        break
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))[:max_rows]
        elif suffix == ".parquet":
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("Parquet inspection requires pandas and pyarrow or fastparquet") from exc
            frame = pd.read_parquet(path)
            result["record_count"] = int(len(frame))
            result["fields"] = [str(c) for c in frame.columns]
            result["empty_values"] = {str(c): int(frame[c].isna().sum()) for c in frame.columns}
            result["sample"] = frame.head(3).astype(object).where(frame.head(3).notna(), None).to_dict(orient="records")
            return result
        else:
            result["status"] = "unsupported"
            return result
        result["record_count"] = len(rows)
        dict_rows = [row for row in rows if isinstance(row, dict)]
        if len(dict_rows) != len(rows):
            result["malformed_records"] += len(rows) - len(dict_rows)
        fields = sorted({str(key) for row in dict_rows for key in row})
        result["fields"] = fields
        result["empty_values"] = {field: sum(field not in row or row[field] is None or row[field] == "" or row[field] == [] for row in dict_rows) for field in fields}
        seen: set[str] = set()
        duplicates = 0
        for row in dict_rows:
            signature = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
            if signature in seen:
                duplicates += 1
            seen.add(signature)
        result["duplicate_record_candidates"] = duplicates
        result["sample"] = dict_rows[:3]
    except Exception as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def audit_project(project_root: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    """Inventory raw/evaluation files and save the four requested audit artifacts."""
    from time import perf_counter
    root = Path(project_root).resolve()
    out = Path(output_dir) if output_dir else root / "data" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    inventory: list[dict[str, Any]] = []
    structured: list[dict[str, Any]] = []
    pdf_details: list[dict[str, Any]] = []
    pdf_samples: list[dict[str, Any]] = []
    file_hashes: dict[str, list[str]] = defaultdict(list)
    extension_bytes: Counter[str] = Counter()
    extension_count: Counter[str] = Counter()
    evaluation_summaries: dict[str, Any] = {}
    for base_name in ("raw", "evaluation"):
        base = root / "data" / base_name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            stat = path.stat()
            suffix = path.suffix.lower() or "[no extension]"
            try:
                with path.open("rb") as stream:
                    stream.read(1)
                readable, error = True, None
            except OSError as exc:
                readable, error = False, str(exc)
            relative = path.relative_to(root).as_posix()
            encoding = None
            if suffix in {".txt", ".md", ".rst", ".html", ".htm", ".json", ".jsonl", ".csv"} and readable:
                try:
                    data = path.read_bytes()
                    for candidate_encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                        try:
                            data.decode(candidate_encoding)
                            encoding = candidate_encoding
                            break
                        except UnicodeDecodeError:
                            continue
                except OSError as exc:
                    readable, error = False, str(exc)
            row = {"filename": path.name, "extension": suffix, "relative_path": relative, "file_size_bytes": stat.st_size, "modified_time_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(), "readable": readable, "empty_file": stat.st_size == 0, "encoding_detected": encoding, "encoding_issue": suffix in {".txt", ".md", ".rst", ".html", ".htm", ".json", ".jsonl", ".csv"} and readable and encoding not in {"utf-8", "utf-8-sig"}, "read_error": error}
            inventory.append(row)
            extension_count[suffix] += 1
            extension_bytes[suffix] += stat.st_size
            if suffix in {".json", ".jsonl", ".csv", ".parquet"}:
                detail = inspect_structured_file(path)
                detail["relative_path"] = relative
                structured.append(detail)
                if base_name == "evaluation" and "results" not in path.relative_to(base).parts[:-1]:
                    evaluation_summaries[path.stem] = detail
            if suffix == ".pdf" and readable:
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(str(path), strict=False)
                    text_lengths = []
                    for page_number, page in enumerate(reader.pages, 1):
                        sample = (page.extract_text() or "").strip()
                        text_lengths.append(len(sample))
                        if page_number <= 2:
                            pdf_samples.append({"relative_path": relative, "page_number": page_number, "extracted_characters": len(sample), "sample_text": sample[:1000]})
                    pdf_details.append({"relative_path": relative, "page_count": len(reader.pages), "extracted_characters": sum(text_lengths), "pages_without_text": sum(length < 20 for length in text_lengths), "potentially_scanned": bool(text_lengths) and sum(text_lengths) / len(text_lengths) < 30, "status": "inspected", "error": None})
                except Exception as exc:
                    pdf_details.append({"relative_path": relative, "page_count": None, "extracted_characters": None, "pages_without_text": None, "potentially_scanned": None, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            if readable:
                try:
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""): digest.update(block)
                    file_hashes[digest.hexdigest()].append(relative)
                except OSError:
                    pass
    try:
        import pandas as pd
        pd.DataFrame(inventory).to_csv(out / "file_inventory.csv", index=False)
        pd.DataFrame([{"extension": ext, "file_count": extension_count[ext], "total_bytes": extension_bytes[ext], "total_mb": round(extension_bytes[ext] / 1_048_576, 3)} for ext in sorted(extension_count)]).to_csv(out / "extension_distribution.csv", index=False)
    except ImportError:
        for name, rows in (("file_inventory.csv", inventory), ("extension_distribution.csv", [{"extension": ext, "file_count": extension_count[ext], "total_bytes": extension_bytes[ext]} for ext in sorted(extension_count)])):
            with (out / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["extension"])
                writer.writeheader(); writer.writerows(rows)
    elapsed = perf_counter() - started
    duplicates = [paths for paths in file_hashes.values() if len(paths) > 1]
    with (out / "duplicate_file_candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sha256", "paths"]); writer.writeheader()
        for digest, paths in file_hashes.items():
            if len(paths) > 1: writer.writerow({"sha256": digest, "paths": json.dumps(paths, ensure_ascii=False)})
    try:
        import pandas as pd
        pd.DataFrame(pdf_details).to_csv(out / "pdf_audit.csv", index=False)
        pd.DataFrame(pdf_samples).to_csv(out / "pdf_page_samples.csv", index=False)
        pd.DataFrame(structured).to_csv(out / "structured_dataset_audit.csv", index=False)
    except ImportError:
        pass
    role_map = {}
    for name, detail in evaluation_summaries.items():
        fields = set(detail.get("fields", []))
        role_map[name] = {"queries": sorted(fields & {"query", "question", "claim"}), "answers": sorted(fields & {"answer", "answers", "reference", "references"}), "evidence": sorted(fields & {"context", "knowledge", "evidence"}), "relevance_labels": sorted(fields & {"qrels", "relevance", "relevant_ids", "label"}), "corpus": sorted(fields & {"corpus", "documents", "docs"}), "record_count": detail.get("record_count")}
    evaluation_rows = []
    for name, detail in evaluation_summaries.items():
        roles = role_map[name]
        evaluation_rows.append({"dataset_name": name, "relative_path": detail.get("relative_path"), "record_count": detail.get("record_count"), "schema_fields": json.dumps(detail.get("fields", [])), "corpus_or_documents": bool(roles["corpus"]), "queries_or_questions": bool(roles["queries"]), "ground_truth_answers": bool(roles["answers"]), "evidence_or_context": bool(roles["evidence"]), "relevance_labels": bool(roles["relevance_labels"]), "matched_roles": json.dumps(roles, ensure_ascii=False), "malformed_records": detail.get("malformed_records", 0), "duplicate_record_candidates": detail.get("duplicate_record_candidates", 0), "status": detail.get("status"), "error": detail.get("error")})
    try:
        import pandas as pd
        pd.DataFrame(evaluation_rows).to_csv(out / "evaluation_dataset_audit.csv", index=False)
        pdf_by_path = {row["relative_path"]: row for row in pdf_details}
        structured_by_path = {row.get("relative_path"): row for row in structured}
        format_rows = []
        for row in inventory:
            relative, suffix = row["relative_path"], row["extension"]
            detail = structured_by_path.get(relative) or pdf_by_path.get(relative) or {}
            format_rows.append({"relative_path": relative, "format": suffix, "category": relative.split("/")[1] if "/" in relative else "", "status": detail.get("status", "readable" if row["readable"] else "unreadable"), "record_count": detail.get("record_count"), "page_count": detail.get("page_count"), "schema_fields": json.dumps(detail.get("fields", []), ensure_ascii=False), "malformed_records": detail.get("malformed_records", 0), "empty_file": row["empty_file"], "encoding_detected": row.get("encoding_detected"), "error": detail.get("error") or row.get("read_error")})
        pd.DataFrame(format_rows).to_csv(out / "format_inspection.csv", index=False)
    except ImportError:
        pass
    named_datasets = {"beir", "hotpotqa", "triviaqa", "scifact", "rag_faithfulness"}
    missing_named = sorted(named_datasets - set(evaluation_summaries))
    def is_generated_evaluation_result(path: str) -> bool:
        parts = Path(path).parts
        return len(parts) >= 4 and parts[:3] == ("data", "evaluation", "results")
    structured_issues = [{"path": x["path"], "status": x["status"], "malformed_records": x["malformed_records"], "duplicate_record_candidates": x["duplicate_record_candidates"], "empty_values_by_field": x["empty_values"], "error": x["error"]} for x in structured if not is_generated_evaluation_result(x.get("relative_path", x["path"])) and (x["status"] != "inspected" or x["malformed_records"] or x["duplicate_record_candidates"] or any(x["empty_values"].values()))]
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "project_root": str(root), "totals": {"files": len(inventory), "storage_bytes": sum(row["file_size_bytes"] for row in inventory), "empty_files": sum(row["empty_file"] for row in inventory), "unreadable_files": sum(not row["readable"] for row in inventory)}, "files_by_tree": {tree: {"file_count": sum(row["relative_path"].startswith(f"data/{tree}/") for row in inventory), "storage_bytes": sum(row["file_size_bytes"] for row in inventory if row["relative_path"].startswith(f"data/{tree}/"))} for tree in ("raw", "evaluation")}, "extensions": dict(extension_count), "evaluation_datasets": evaluation_summaries, "evaluation_field_roles": role_map, "missing_named_evaluation_datasets": missing_named, "pdf_audit": {"files": len(pdf_details), "page_count_total": sum(item["page_count"] or 0 for item in pdf_details), "potentially_scanned": sum(bool(item["potentially_scanned"]) for item in pdf_details), "errors": sum(item["status"] != "inspected" for item in pdf_details)}, "exact_duplicate_file_groups": duplicates, "audit_seconds": elapsed}
    quality = {"generated_at_utc": summary["generated_at_utc"], "total_files": len(inventory), "empty_files": summary["totals"]["empty_files"], "unreadable_files": summary["totals"]["unreadable_files"], "encoding_fallback_files": [row["relative_path"] for row in inventory if row["encoding_issue"]], "missing_named_evaluation_datasets": missing_named, "structured_dataset_issues": structured_issues, "pdf_parse_issues": [x for x in pdf_details if x["status"] != "inspected"], "potentially_scanned_pdf_paths": [x["relative_path"] for x in pdf_details if x["potentially_scanned"]], "exact_duplicate_file_groups": duplicates, "unsupported_extensions": sorted({row["extension"] for row in inventory if row["extension"] not in SUPPORTED_DOCUMENT_SUFFIXES | {".jsonl", ".csv", ".parquet"}})}
    write_json(out / "dataset_summary.json", summary)
    write_json(out / "data_quality_report.json", quality)
    return {"inventory": inventory, "summary": summary, "quality": quality, "structured": structured}

