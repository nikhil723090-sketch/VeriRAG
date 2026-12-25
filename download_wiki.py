import os
import re
import json
import time
import urllib.request
import urllib.parse

base_dir = "C:/Users/NIKHIL/OneDrive - Indian Institute of Technology Patna/Desktop/VeriRAG/data/raw/wikipedia"

# Total 500 articles: 200 AI + 150 Science + 150 General Knowledge
categories = {
    "artificial_intelligence": ("artificial intelligence machine learning deep learning LLM", 200),
    "science": ("physics chemistry biology astronomy quantum mechanics", 150),
    "general_knowledge": ("world history geography economics philosophy", 150),
}

API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "VeriRAG-Wiki-Downloader/1.0 (student-project)"}

def fetch_json(params):
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def safe_filename(title):
    return re.sub(r'[\\/*?:"<>|]', "_", title).strip()[:100]

downloaded_ids = set()
total_downloaded = 0

for folder_name, (query, limit) in categories.items():
    save_dir = os.path.join(base_dir, folder_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n--- Downloading {limit} articles for: {folder_name.upper()} ---")

    count = 0
    offset = 0

    while count < limit:
        search_data = fetch_json({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 0,
            "srlimit": 50,
            "sroffset": offset,
            "format": "json",
        })

        results = search_data.get("query", {}).get("search", [])
        if not results:
            break

        for item in results:
            if count >= limit:
                break

            page_id = item["pageid"]
            title = item["title"]

            if page_id in downloaded_ids:
                continue

            filepath = os.path.join(save_dir, f"{safe_filename(title)}.txt")
            if not os.path.exists(filepath):
                try:
                    page_data = fetch_json({
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": 1,
                        "pageids": page_id,
                        "format": "json",
                    })
                    extract = page_data["query"]["pages"][str(page_id)].get("extract", "")
                    if len(extract.strip()) < 200:  # Bahut chhote/stub pages skip karein
                        continue

                    with open(filepath, "w", encoding="utf-8") as f:
                        f.write(f"{title}\n\n{extract}")
                    time.sleep(0.2)
                except Exception as e:
                    print(f"Skipped {title} (Error: {e})")
                    continue

            downloaded_ids.add(page_id)
            count += 1
            total_downloaded += 1
            if count % 25 == 0 or count == limit:
                print(f"[{folder_name}] {count}/{limit} downloaded")

        offset += 50

print(f"\nDone! Total {total_downloaded} Wikipedia articles saved in {base_dir}")