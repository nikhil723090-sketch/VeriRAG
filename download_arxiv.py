import os
import time
import urllib.request
import arxiv

# Agar VeriRAG folder ke bahar direct Desktop par save karna hai, toh "/VeriRAG" hata dein
base_dir = "C:/Users/NIKHIL/OneDrive - Indian Institute of Technology Patna/Desktop/VeriRAG/data/raw/arxiv"

categories = {
    "rag": ('"Retrieval Augmented Generation" OR "Retrieval-Augmented Generation"', 40),
    "transformers": ('"Transformer" AND ("attention" OR "LLM" OR "language model")', 30),
    "hallucination": ('"hallucination" AND ("LLM" OR "large language model")', 30),
}

client = arxiv.Client()
downloaded_ids = set()
total_downloaded = 0

for folder_name, (query, limit) in categories.items():
    save_dir = os.path.join(base_dir, folder_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n--- Downloading {limit} papers for: {folder_name.upper()} ---")

    search = arxiv.Search(
        query=query,
        max_results=limit + 15,
        sort_by=arxiv.SortCriterion.Relevance
    )

    count = 0
    for paper in client.results(search):
        if count >= limit:
            break

        paper_id = paper.get_short_id()
        if paper_id in downloaded_ids:
            continue

        filepath = os.path.join(save_dir, f"{paper_id}.pdf")
        if not os.path.exists(filepath):
            try:
                urllib.request.urlretrieve(paper.pdf_url, filepath)
                time.sleep(1)
            except Exception as e:
                print(f"Skipped {paper_id} (Error: {e})")
                continue

        downloaded_ids.add(paper_id)
        count += 1
        total_downloaded += 1
        print(f"[{folder_name} {count}/{limit}] {paper.title}")

print(f"\nDone! Total {total_downloaded} papers saved in {base_dir}")