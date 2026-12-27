import json, random
from itertools import islice
from datasets import load_dataset

SOURCES = [
    ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", 800),
    ("fineweb_web", "HuggingFaceFW/fineweb", "sample-10BT", "text", 800),
    ("open_hermes", "teknium/OpenHermes-2.5", None, None, 800),  # custom field extract
    ("dolly", "databricks/databricks-dolly-15k", None, "context", 800),
]

def clean_chunk(text, min_words=40, max_words=220):
    words = text.strip().split()
    if len(words) < min_words:
        return None
    return " ".join(words[:max_words])

rows = []
for tag, name, config, col, limit in SOURCES:
    ds = load_dataset(name, config, split="train", streaming=True)
    kept = 0
    for ex in islice(ds, limit * 5):  # oversample slightly for filtering
        if tag == "open_hermes":
            convs = ex.get("conversations", [])
            raw = " ".join(c.get("value", "") for c in convs[:2])
        else:
            raw = ex.get(col, "")
        chunk = clean_chunk(raw)
        if not chunk:
            continue
        rows.append({"doc_id": f"{tag}_{kept}", "source": tag, "text": chunk})
        kept += 1
        if kept >= limit:
            break

random.seed(42)
random.shuffle(rows)
with open("corpus_sample.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"Wrote {len(rows)} chunks across {len(SOURCES)} sources.")