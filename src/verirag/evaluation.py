"""Dataset adapters and metric/report helpers that distinguish measured from unavailable."""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .core import write_json
from .retrieval import evaluate_rankings


KNOWN_DATASETS = {"hotpotqa": "hotpotqa.json", "triviaqa": "triviaqa.json", "beir": "beir.json", "scifact": "scifact.json", "rag_faithfulness": "rag_faithfulness.json"}


def load_dataset_adapters(evaluation_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Adapt observed fields only; preserve source IDs and never infer missing qrels."""
    directory = Path(evaluation_dir); result = {}
    for name, filename in KNOWN_DATASETS.items():
        path = directory / filename
        if not path.exists():
            result[name] = {"status": "NOT EVALUATED", "reason": f"Missing {filename}", "records": []}; continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(rows, list): raise ValueError("Expected top-level JSON list")
            adapted = []
            for row in rows:
                if not isinstance(row, dict): continue
                query = row.get("query") or row.get("question") or row.get("claim")
                adapted.append({"id": str(row.get("id", "")), "query": query, "gold_answer": row.get("answer"), "aliases": row.get("aliases", []), "evidence": row.get("knowledge"), "hallucination_label": row.get("hallucination"), "raw": row})
            result[name] = {"status": "LOADED", "path": str(path), "record_count": len(adapted), "records": adapted, "has_queries": any(r["query"] for r in adapted), "has_gold_answers": any(r["gold_answer"] for r in adapted), "has_evidence": any(r["evidence"] for r in adapted), "has_relevance_labels": False, "split_metadata": None, "limitations": ["No train/test split metadata found in source file.", "No query-to-document qrels found in source file."]}
        except Exception as exc:
            result[name] = {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}", "records": []}
    return result


def normalize_answer(text: str) -> str:
    text = str(text or "").casefold()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(ref) for ref in references if ref is not None))


def token_f1(prediction: str, references: Sequence[str]) -> float:
    pred = normalize_answer(prediction).split()
    best = 0.0
    for reference in references:
        gold = normalize_answer(str(reference)).split()
        if not pred and not gold: return 1.0
        if not pred or not gold: continue
        common = sum((__import__("collections").Counter(pred) & __import__("collections").Counter(gold)).values())
        if common:
            precision, recall = common / len(pred), common / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def answer_relevance(query: str, answer: str) -> float:
    """Lexical query-answer overlap proxy; this is not semantic or human-judged relevance."""
    from .retrieval import tokenize
    q, a = set(tokenize(query)), set(tokenize(answer))
    if not q or not a: return 0.0
    overlap = len(q & a)
    precision, recall = overlap / len(a), overlap / len(q)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def citation_validity(cited_ids: Iterable[str], evidence_ids: Iterable[str]) -> dict[str, Any]:
    cited, evidence = list(map(str, cited_ids)), set(map(str, evidence_ids))
    valid = sum(cid in evidence for cid in cited)
    return {"citation_count": len(cited), "valid_citation_count": valid, "citation_validity": valid / len(cited) if cited else None, "all_citations_valid": valid == len(cited)}


def memory_usage_mb() -> float | None:
    """Return current process RSS in MiB where psutil is available."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return None


def context_metrics(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10) -> dict[str, Any]:
    """Context coverage proxy; only meaningful when explicit evidence relevance labels exist."""
    return evaluate_rankings([{"query_id": "context", "ranked_ids": list(ranked_ids), "relevant_ids": list(relevant_ids)}], k_values=(k,))


def evaluate_answers(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """predictions use query_id, answer, references; actual generated answers only."""
    valid = [r for r in predictions if r.get("references") is not None and r.get("answer") is not None]
    if not valid: return {"status": "NOT EVALUATED", "reason": "No model/system predictions with reference answers supplied", "count": 0}
    per_row = []
    for row in valid:
        refs = row["references"] if isinstance(row["references"], list) else [row["references"]]
        per_row.append({"query_id": row.get("query_id"), "exact_match": exact_match(row["answer"], refs), "token_f1": token_f1(row["answer"], refs), "answer_relevance_lexical_proxy": answer_relevance(str(row.get("query", "")), str(row["answer"]))})
    return {"status": "EVALUATED", "count": len(per_row), "exact_match": float(np.mean([r["exact_match"] for r in per_row])), "token_f1": float(np.mean([r["token_f1"] for r in per_row])), "answer_relevance_lexical_proxy": float(np.mean([r["answer_relevance_lexical_proxy"] for r in per_row])), "per_query": per_row}


def faithfulness_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Score only reports with labels; preserve unknown labels and claim coverage."""
    valid = [r for r in rows if r.get("label") in {"yes", "no", "true", "false", 1, 0} and r.get("verification")]
    if not valid: return {"status": "NOT EVALUATED", "reason": "No generated verification reports paired with usable faithfulness labels", "count": 0}
    gold_positive = [str(r["label"]).casefold() in {"yes", "true", "1"} for r in valid]
    predicted_positive = [float(r["verification"].get("unsupported_claim_rate") or 0) > 0 for r in valid]
    tp = sum(p and g for p, g in zip(predicted_positive, gold_positive)); fp = sum(p and not g for p, g in zip(predicted_positive, gold_positive)); fn = sum(not p and g for p, g in zip(predicted_positive, gold_positive)); tn = sum(not p and not g for p, g in zip(predicted_positive, gold_positive))
    reports = [r["verification"] for r in valid]
    def mean_available(name: str) -> float | None:
        values = [float(report[name]) for report in reports if report.get(name) is not None]
        return float(np.mean(values)) if values else None
    return {"status": "EVALUATED", "count": len(valid), "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None, "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None, "accuracy": (tp + tn) / len(valid), "mean_supported_claim_rate": mean_available("supported_claim_rate"), "mean_contradiction_rate": mean_available("contradiction_rate"), "mean_unsupported_claim_rate": mean_available("unsupported_claim_rate"), "mean_evidence_coverage": mean_available("evidence_coverage"), "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "label_mapping": "hallucination yes/true/1 -> unsupported; no/false/0 -> supported; confirm semantics for the source benchmark"}


def latency_summary(seconds: Sequence[float]) -> dict[str, float | int | None]:
    values = np.asarray([float(x) for x in seconds if math.isfinite(float(x))], dtype=np.float64)
    if not len(values): return {"count": 0, "mean_seconds": None, "p50_seconds": None, "p95_seconds": None, "throughput_per_second": None}
    mean = float(values.mean())
    return {"count": len(values), "mean_seconds": mean, "p50_seconds": float(np.percentile(values, 50)), "p95_seconds": float(np.percentile(values, 95)), "throughput_per_second": float(len(values) / values.sum()) if values.sum() else None}


def bootstrap_mean_ci(values: Sequence[float], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    if not len(x): return {"status": "NOT EVALUATED", "reason": "No paired observations"}
    if len(x) < 2: return {"status": "NOT EVALUATED", "reason": "At least two observations are required for a bootstrap interval", "mean": float(x.mean())}
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return {"status": "EVALUATED", "confidence": confidence, "mean": float(x.mean()), "lower": float(np.quantile(samples, alpha)), "upper": float(np.quantile(samples, 1 - alpha)), "n": len(x), "seed": seed}


def paired_bootstrap_difference(baseline: Sequence[float], candidate: Sequence[float], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    if len(baseline) != len(candidate): return {"status": "NOT EVALUATED", "reason": "Paired arrays have different lengths"}
    return bootstrap_mean_ci(np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float), confidence, n_resamples, seed)


def compare_answer_ablations(variants: dict[str, Sequence[dict[str, Any]]], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Compare answer variants on paired query IDs; input rows need answer and references."""
    if len(variants) < 2: return {"status": "NOT EVALUATED", "reason": "At least two answer variants are required"}
    per_variant: dict[str, dict[str, Any]] = {}
    id_to_em: dict[str, dict[str, float]] = {}
    for name, rows in variants.items():
        metrics = evaluate_answers(rows)
        per_variant[name] = {k: v for k, v in metrics.items() if k != "per_query"}
        if metrics.get("status") == "EVALUATED":
            id_to_em[name] = {str(row["query_id"]): float(row["exact_match"]) for row in metrics["per_query"] if row.get("query_id") is not None}
    comparisons = {}
    names = list(variants)
    for baseline_name, candidate_name in zip(names, names[1:]):
        common = sorted(set(id_to_em.get(baseline_name, {})) & set(id_to_em.get(candidate_name, {})))
        if not common:
            comparisons[f"{baseline_name}__vs__{candidate_name}"] = {"status": "NOT EVALUATED", "reason": "No paired query IDs have reference answers"}
            continue
        baseline = [id_to_em[baseline_name][qid] for qid in common]
        candidate = [id_to_em[candidate_name][qid] for qid in common]
        comparisons[f"{baseline_name}__vs__{candidate_name}"] = {"status": "EVALUATED", "paired_query_count": len(common), "exact_match_difference_ci": paired_bootstrap_difference(baseline, candidate, confidence, n_resamples, seed)}
    return {"status": "EVALUATED" if any(item.get("status") == "EVALUATED" for item in comparisons.values()) else "NOT EVALUATED", "variants": per_variant, "paired_comparisons": comparisons, "comparison_metric": "exact match; bootstrap paired by query ID"}


def robustness_slices(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Report annotated ambiguous/adversarial/OOD/unanswerable slices only when supplied."""
    allowed = {"ambiguous", "adversarial", "out_of_domain", "unanswerable"}
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in allowed}
    for row in predictions:
        label = str(row.get("robustness_slice", "")).casefold()
        if label in grouped: grouped[label].append(row)
    result = {}
    for label, rows in grouped.items():
        result[label] = evaluate_answers(rows) if rows else {"status": "NOT EVALUATED", "reason": "No annotated examples and actual predictions supplied", "count": 0}
    return result


def build_dataset_status(adapters: dict[str, dict[str, Any]]) -> dict[str, Any]:
    status = {}
    for name, data in adapters.items():
        if data.get("status") != "LOADED": status[name] = {"status": "NOT EVALUATED", "reason": data.get("reason", "Dataset unavailable")}; continue
        status[name] = {"records": data["record_count"], "retrieval": {"status": "NOT EVALUATED", "reason": "No corpus and no query-to-document relevance labels are present in this file"}, "generation": {"status": "NOT EVALUATED", "reason": "No VeriRAG predictions were supplied; source references are available only where listed"}, "faithfulness": {"status": "NOT EVALUATED", "reason": "Requires generated predictions paired with claim-level verifier output"}}
        if name == "rag_faithfulness": status[name]["faithfulness"]["source_labels_available"] = True
        if name == "scifact": status[name]["retrieval"]["additional_reason"] = "The file contains claims only; it has no corpus, evidence documents, or labels"
    return status


def write_evaluation_report(project_root: str | Path, adapters: dict[str, dict[str, Any]], experiment_results: Sequence[dict[str, Any]] = ()) -> dict[str, str]:
    root = Path(project_root); out = root / "data" / "evaluation" / "results"; reports = root / "eval" / "reports"
    out.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    dataset_status = build_dataset_status(adapters)
    ablation_names = ["BM25 only", "Dense retrieval only", "Hybrid retrieval", "Hybrid retrieval + reranking", "Standard RAG", "RAG + hallucination verification", "RAG + verification + self-correction"]
    ablations = {name: {"status": "NOT EVALUATED", "reason": "No compatible, matched-query result set was supplied for this variant"} for name in ablation_names}
    robustness = {name: {"status": "NOT EVALUATED", "reason": "No annotated examples and actual system predictions were supplied"} for name in ("ambiguous", "adversarial", "out_of_domain", "unanswerable")}
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dataset_status": dataset_status, "ablation_status": ablations, "robustness_status": robustness, "experiment_results": list(experiment_results), "measurement_policy": "Only supplied and executed system predictions count as measured; absent predictions and incompatible labels remain NOT EVALUATED."}
    json_path = out / "verirag_evaluation.json"; csv_path = out / "verirag_evaluation.csv"; md_path = reports / "verirag_evaluation_report.md"
    write_json(json_path, report)
    import csv
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "records", "retrieval_status", "generation_status", "faithfulness_status", "notes"]); writer.writeheader()
        for name, item in dataset_status.items():
            writer.writerow({"dataset": name, "records": item.get("records", 0), "retrieval_status": item.get("retrieval", {}).get("status", item.get("status", "NOT EVALUATED")), "generation_status": item.get("generation", {}).get("status", "NOT EVALUATED"), "faithfulness_status": item.get("faithfulness", {}).get("status", "NOT EVALUATED"), "notes": item.get("retrieval", {}).get("reason", item.get("reason", ""))})
    lines = ["# VeriRAG evaluation report", "", f"Generated at {report['generated_at']}.", "", "## Dataset compatibility", "", "No retrieval or generation scores are claimed until actual VeriRAG predictions and compatible labels are supplied. The observed files do not include document corpora or query-to-document relevance judgments.", "", "| Dataset | Records | Retrieval | Generation | Faithfulness |", "|---|---:|---|---|---|"]
    for name, item in dataset_status.items():
        lines.append(f"| {name} | {item.get('records', 0)} | {item.get('retrieval', {}).get('status', item.get('status', 'NOT EVALUATED'))} | {item.get('generation', {}).get('status', 'NOT EVALUATED')} | {item.get('faithfulness', {}).get('status', 'NOT EVALUATED')} |")
    lines.extend(["", "## Ablations", "", "| Variant | Status |", "|---|---|"])
    for name, item in ablations.items(): lines.append(f"| {name} | {item['status']} |")
    lines.extend(["", "## Robustness slices", "", "| Slice | Status |", "|---|---|"])
    for name, item in robustness.items(): lines.append(f"| {name.replace('_', ' ')} | {item['status']} |")
    lines.extend(["", "## Limitations", "", "- BEIR contains query IDs and query text only; no BEIR corpus or qrels are present.", "- SciFact contains claim IDs and claim text only; no corpus, evidence, or labels are present.", "- HotpotQA and TriviaQA contain questions and reference answers but no corpus or retrieval labels; answer metrics need actual system outputs.", "- RAG faithfulness contains evidence, answers, and a binary hallucination field. It can support a faithfulness experiment only after verifier outputs are produced and label semantics are confirmed.", "- No train/test split metadata was found. The adapters do not fit models or tune thresholds on these records.", "", "## Experiment results", "", "No experiments were run while producing this report. Run the evaluation notebook after the retrieval, generation, and verifier artifacts are available.", ""])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}

