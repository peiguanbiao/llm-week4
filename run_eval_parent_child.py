import json
import sys
from datetime import datetime
from pathlib import Path

from rag_qa_parent_child import answer_parent_child

BASE = Path(__file__).parent
DEV_SET = BASE / "eval" / "dev_set.json"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "parent_child_dev"
OUT = BASE / "eval" / "results" / f"{LABEL}.json"

items = json.loads(DEV_SET.read_text(encoding="utf-8"))
results = []

for item in items:
    print("=" * 70)
    print(item["id"], item["category"], item["question"], flush=True)
    try:
        result = answer_parent_child(item["question"], verbose=False)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "answer": result["answer"],
            "retrieved_ids": [hit["id"] for hit in result["hits"]],
            "vector_rank": [hit["vector_rank"] for hit in result["hits"]],
            "keyword_rank": [hit["keyword_rank"] for hit in result["hits"]],
            "child_rank": [hit["child_rank"] for hit in result["hits"]],
            "best_child_ids": [hit["best_child_id"] for hit in result["hits"]],
            "rrf_scores": [round(hit["rrf_score"], 6) for hit in result["hits"]],
            "usage": result["usage"],
            "error": None,
        })
        print(result["answer"])
    except Exception as exc:
        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "answer": None,
            "error": repr(exc),
        })
        print("ERROR:", repr(exc))

OUT.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "label": LABEL,
    "retrieval": "three-way RRF: parent-vector top20 + parent-BM25 top20 + child-record BM25 (best per parent)",
    "results": results,
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nsaved:", OUT)
