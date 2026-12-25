import os
import json
from datasets import load_dataset

# Agar direct VeriRAG/evaluation mein save karna ho toh "/data" hata dein
base_dir = "C:/Users/NIKHIL/OneDrive - Indian Institute of Technology Patna/Desktop/VeriRAG/data/evaluation"
os.makedirs(base_dir, exist_ok=True)

LIMIT = 1000

def save_json(filename, data):
    path = os.path.join(base_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(data)} samples -> {filename}")

# 1. HotpotQA (Multi-hop reasoning)
print("\n[1/5] Downloading HotpotQA...")
ds_hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
hotpot_data = []
for row in ds_hotpot.take(LIMIT):
    hotpot_data.append({
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
    })
save_json("hotpotqa.json", hotpot_data)

# 2. TriviaQA (Factoid QA)
print("\n[2/5] Downloading TriviaQA...")
ds_trivia = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
trivia_data = []
for row in ds_trivia.take(LIMIT):
    trivia_data.append({
        "id": row["question_id"],
        "question": row["question"],
        "answer": row["answer"]["value"],
        "aliases": row["answer"]["aliases"],
    })
save_json("triviaqa.json", trivia_data)

# 3. BEIR (Retrieval benchmark - Natural Questions subset)
print("\n[3/5] Downloading BEIR...")
ds_beir = load_dataset("BeIR/nq", "queries", split="queries", streaming=True)
beir_data = []
for row in ds_beir.take(LIMIT):
    beir_data.append({
        "id": row["_id"],
        "query": row["text"],
    })
save_json("beir.json", beir_data)

# 4. SciFact (Scientific claim verification)
print("\n[4/5] Downloading SciFact...")
ds_scifact = load_dataset("BeIR/scifact", "queries", split="queries", streaming=True)
scifact_data = []
for row in ds_scifact.take(LIMIT):
    scifact_data.append({
        "id": row["_id"],
        "claim": row["text"],
    })
save_json("scifact.json", scifact_data)

# 5. RAG Faithfulness Benchmark (HaluEval QA - Hallucination detection)
print("\n[5/5] Downloading RAG Faithfulness Benchmark (HaluEval)...")
ds_faith = load_dataset("pminervini/HaluEval", "qa_samples", split="data", streaming=True)
faith_data = []
for i, row in enumerate(ds_faith.take(LIMIT)):
    faith_data.append({
        "id": f"faith_{i}",
        "knowledge": row["knowledge"],
        "question": row["question"],
        "answer": row["answer"],
        "hallucination": row["hallucination"],
    })
save_json("rag_faithfulness.json", faith_data)

print(f"\nAll 5 benchmark files ready in: {base_dir}")