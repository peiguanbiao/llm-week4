import json
from pathlib import Path

from rag_qa import retrieve

BASE = Path(__file__).parent
DEV_SET = BASE / "eval" / "dev_set.json"
TOP_K = 3

items = json.loads(DEV_SET.read_text(encoding="utf-8"))
answerable = [item for item in items if item["category"] == "answerable"]

hits = 0
print(f"retrieval hit@{TOP_K} on {len(answerable)} answerable dev questions")
for item in answerable:
    rows = retrieve(item["question"], TOP_K)
    got_ids = [row["id"] for row in rows]
    hit = bool(set(item["evidence_chunks"]) & set(got_ids))
    hits += int(hit)
    print(f"{'HIT ' if hit else 'MISS'} {item['id']} gold={item['evidence_chunks']} got={got_ids}")

print(f"\nretrieval hit@{TOP_K}: {hits}/{len(answerable)} = {hits / len(answerable):.1%}")
