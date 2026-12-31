import json
from pathlib import Path

from hybrid_search import retrieve_hybrid
from parent_child_search import retrieve_parent_child
from rag_qa import retrieve as retrieve_vector

BASE = Path(__file__).parent
TEST_SET = BASE / "eval" / "test_set_50.json"
OUT_PATH = BASE / "eval" / "results" / "test50_retrieval.json"

items = [x for x in json.loads(TEST_SET.read_text(encoding="utf-8")) if x["category"] == "answerable"]

methods = {
    "vector_top3": lambda q: retrieve_vector(q, top_k=3),
    "hybrid_parent_rrf": lambda q: retrieve_hybrid(q, top_k=3),
    "parent_child_three_rrf": lambda q: retrieve_parent_child(q, top_k=3),
}
all_results = {}
for method_name, fn in methods.items():
    hits = 0
    rows = []
    for item in items:
        top = fn(item["question"])
        ids = [row["id"] for row in top]
        hit = bool(set(ids) & set(item["evidence_chunks"]))
        hits += int(hit)
        rows.append({"id": item["id"], "hit": hit, "gold": item["evidence_chunks"], "got": ids})
    print(f"{method_name}: hit@3 {hits}/{len(items)} = {hits / len(items):.1%}")
    misses = [r for r in rows if not r["hit"]]
    print("  misses:", ", ".join(r["id"] for r in misses) or "none")
    all_results[method_name] = {"hit@3": hits, "total": len(items), "rows": rows}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved:", OUT_PATH)
