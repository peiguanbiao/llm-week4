import json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).parent
CHUNKS_PATH = Path(r"D:\life\code\llm-week3\data\chunks.json")
OUT_PATH = BASE / "data" / "children.json"

chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
records = {}
parent_chunk_ids = defaultdict(list)

for chunk in chunks:
    source = None
    record_position = 0

    # build_chunks.py stored chunk text as source headings + one line per record.
    for line in chunk["text"].split("\n"):
        if line.startswith("【来源：") and line.endswith("】"):
            source = line[len("【来源："):-1]
            continue

        record_id = chunk["record_ids"][record_position]
        record_position += 1
        if source is None:
            raise ValueError(f"{chunk['id']} {record_id}: missing source heading")

        if record_id in records:
            old = records[record_id]
            if old["text"] != line:
                raise ValueError(f"same record id has different text: {record_id}")
            if old["source"] != source:
                raise ValueError(f"same record id has different source: {record_id}")
        else:
            records[record_id] = {"text": line, "source": source}

        if chunk["id"] not in parent_chunk_ids[record_id]:
            parent_chunk_ids[record_id].append(chunk["id"])

    if record_position != len(chunk["record_ids"]):
        raise ValueError(
            f"{chunk['id']}: recovered {record_position} records, "
            f"expected {len(chunk['record_ids'])}"
        )

children = [
    {
        "id": record_id,
        "text": record["text"],
        "source": record["source"],
        "parent_chunk_ids": parent_chunk_ids[record_id],
    }
    for record_id, record in sorted(records.items())
]

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(children, ensure_ascii=False, indent=2), encoding="utf-8")

print("unique child records:", len(children))
print("records with one parent:", sum(len(c["parent_chunk_ids"]) == 1 for c in children))
print("records with multiple parents (overlap):", sum(len(c["parent_chunk_ids"]) > 1 for c in children))
print("empty source:", sum(not c["source"] for c in children))
print("saved:", OUT_PATH)
