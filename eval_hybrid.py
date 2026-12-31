import json
from pathlib import Path

from hybrid_search import retrieve_hybrid

BASE = Path(__file__).parent
DEV_SET = BASE / "eval" / "dev_set.json"

items = json.loads(DEV_SET.read_text(encoding="utf-8"))
answerable = [item for item in items if item["category"] == "answerable"]

hits = 0
print(f"hybrid retrieval hit@3 on {len(answerable)} answerable dev questions")
for item in answerable:
    rows = retrieve_hybrid(item["question"], top_k=3)
    got_ids = [row["id"] for row in rows]
    hit = bool(set(item["evidence_chunks"]) & set(got_ids))
    hits += int(hit)
    details = [
        f"{row['id']}(v={row['vector_rank']},k={row['keyword_rank']})"
        for row in rows
    ]
    print(
        f"{'HIT ' if hit else 'MISS'} {item['id']} "
        f"gold={item['evidence_chunks']} got={details}"
    )

print(f"\nhybrid hit@3: {hits}/{len(answerable)} = {hits / len(answerable):.1%}")
