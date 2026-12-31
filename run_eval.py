import json
import sys
from datetime import datetime
from pathlib import Path

from rag_qa import answer_question

BASE = Path(__file__).parent
DEV_SET = BASE / "eval" / "dev_set.json"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
OUT = BASE / "eval" / "results" / f"{LABEL}.json"

items = json.loads(DEV_SET.read_text(encoding="utf-8"))
results = []

for item in items:
    print("=" * 70)
    print(item["id"], item["category"], item["question"], flush=True)
    try:
        result = answer_question(item["question"], verbose=False)
        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "answer": result["answer"],
            "retrieved_ids": [hit["id"] for hit in result["hits"]],
            "retrieved_scores": [round(hit["score"], 4) for hit in result["hits"]],
            "usage": result["usage"],
            "error": None,
        })
        print(result["answer"])
    except Exception as exc:  # keep going and record failures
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
    "top_k": 3,
    "results": results,
}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nsaved:", OUT)
