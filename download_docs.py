import os
import json
import urllib.request
import urllib.parse

base_dir = "C:/Users/NIKHIL/OneDrive - Indian Institute of Technology Patna/Desktop/VeriRAG/data/raw/documentation"

# Har framework se 100 pages = Total 400 pages
sources = {
    "python": {
        "repo": "python/cpython",
        "branch": "main",
        "prefix": "Doc/",
        "exts": (".rst", ".md"),
        "limit": 100,
    },
    "fastapi": {
        "repo": "fastapi/fastapi",
        "branch": "master",
        "prefix": "docs/en/docs/",
        "exts": (".md",),
        "limit": 100,
    },
    "pytorch": {
        "repo": "pytorch/pytorch",
        "branch": "main",
        "prefix": "docs/source/",
        "exts": (".rst", ".md"),
        "limit": 100,
    },
    "huggingface": {
        "repo": "huggingface/transformers",
        "branch": "main",
        "prefix": "docs/source/en/",
        "exts": (".md",),
        "limit": 100,
    },
}

headers = {"User-Agent": "VeriRAG-Docs-Downloader"}
total_downloaded = 0

for name, cfg in sources.items():
    save_dir = os.path.join(base_dir, name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n--- Fetching file list for: {name.upper()} ---")

    tree_url = f"https://api.github.com/repos/{cfg['repo']}/git/trees/{cfg['branch']}?recursive=1"
    req = urllib.request.Request(tree_url, headers=headers)

    with urllib.request.urlopen(req) as resp:
        tree_data = json.loads(resp.read().decode("utf-8"))

    doc_files = [
        item["path"]
        for item in tree_data.get("tree", [])
        if item["type"] == "blob"
        and item["path"].startswith(cfg["prefix"])
        and item["path"].endswith(cfg["exts"])
    ][: cfg["limit"]]

    count = 0
    for file_path in doc_files:
        safe_name = file_path[len(cfg["prefix"]):].replace("/", "_")
        local_path = os.path.join(save_dir, safe_name)

        if not os.path.exists(local_path):
            raw_url = f"https://raw.githubusercontent.com/{cfg['repo']}/{cfg['branch']}/{urllib.parse.quote(file_path)}"
            try:
                urllib.request.urlretrieve(raw_url, local_path)
            except Exception as e:
                print(f"Skipped {file_path} (Error: {e})")
                continue

        count += 1
        total_downloaded += 1
        if count % 20 == 0 or count == len(doc_files):
            print(f"[{name}] {count}/{len(doc_files)} downloaded")

print(f"\nDone! Total {total_downloaded} documentation pages saved in {base_dir}")