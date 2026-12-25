# VeriRAG evaluation report

Generated at 2026-12-25T20:35:42Z.

## Dataset compatibility

No retrieval or generation scores are claimed until actual VeriRAG predictions and compatible labels are supplied. The observed files do not include document corpora or query-to-document relevance judgments.

| Dataset | Records | Retrieval | Generation | Faithfulness |
|---|---:|---|---|---|
| hotpotqa | 1000 | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| triviaqa | 1000 | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| beir | 1000 | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| scifact | 1000 | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| rag_faithfulness | 1000 | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |

## Ablations

| Variant | Status |
|---|---|
| BM25 only | NOT EVALUATED |
| Dense retrieval only | NOT EVALUATED |
| Hybrid retrieval | NOT EVALUATED |
| Hybrid retrieval + reranking | NOT EVALUATED |
| Standard RAG | NOT EVALUATED |
| RAG + hallucination verification | NOT EVALUATED |
| RAG + verification + self-correction | NOT EVALUATED |

## Robustness slices

| Slice | Status |
|---|---|
| ambiguous | NOT EVALUATED |
| adversarial | NOT EVALUATED |
| out of domain | NOT EVALUATED |
| unanswerable | NOT EVALUATED |

## Limitations

- BEIR contains query IDs and query text only; no BEIR corpus or qrels are present.
- SciFact contains claim IDs and claim text only; no corpus, evidence, or labels are present.
- HotpotQA and TriviaQA contain questions and reference answers but no corpus or retrieval labels; answer metrics need actual system outputs.
- RAG faithfulness contains evidence, answers, and a binary hallucination field. It can support a faithfulness experiment only after verifier outputs are produced and label semantics are confirmed.
- No train/test split metadata was found. The adapters do not fit models or tune thresholds on these records.

## Experiment results

No experiments were run while producing this report. Run the evaluation notebook after the retrieval, generation, and verifier artifacts are available.
