import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
CHUNKS_PATH = Path(r"D:\life\code\llm-week3\data\chunks.json")
DEV_PATH = BASE / "eval" / "dev_set.json"
OUT_PATH = BASE / "eval" / "test_answerable_candidates.json"

chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))
dev_gold = {cid for item in dev for cid in item.get("evidence_chunks", [])}
dev_questions = {item["question"] for item in dev}

pool = [c for c in chunks if c["id"] not in dev_gold]
rng = random.Random(20261231)
rng.shuffle(pool)
selected = pool[:45]

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    timeout=90.0,
    max_retries=2,
)

SYSTEM = """你是测评题库编辑。根据给定的原文片段，写一条中文事实问答题。
硬性要求：
1. 问题必须能仅凭给定文本直接、唯一地作答，不要依赖外部常识或原文没有的数据。
2. 问题自然简洁，明确指出对象、字段或限定词；不要出现“根据资料”“该片段”等说法。
3. reference_answer 用一到两句中文，必须能由原文直接支持。
4. evidence_quote 必须逐字摘自给定文本，是连续子串，尽量不超过 80 字，且能支撑答案。
5. topic 用不超过 12 字概括。
只返回一个 JSON 对象，不要 Markdown，不要额外说明：
{"question":"...", "reference_answer":"...", "evidence_quote":"...", "topic":"..."}"""

items = []
for index, chunk in enumerate(selected, start=1):
    user = f"原文片段（chunk_id={chunk['id']}）：\n{chunk['text']}"
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "deepseek-flash"),
        temperature=0,
        max_tokens=500,
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    raw = (response.choices[0].message.content or "").strip()
    try:
        data = json.loads(raw)
    except Exception as exc:
        print(index, chunk["id"], "invalid JSON:", repr(exc))
        continue

    quote = str(data.get("evidence_quote", "")).strip()
    question = str(data.get("question", "")).strip()
    reference = str(data.get("reference_answer", "")).strip()
    valid = bool(question and reference and len(quote) >= 8 and quote in chunk["text"])
    if not valid:
        print(index, chunk["id"], "REJECT: quote_not_in_chunk or empty field")
        continue
    if question in dev_questions:
        print(index, chunk["id"], "REJECT: duplicate dev question")
        continue

    items.append({
        "id": f"A{len(items) + 1:03d}",
        "category": "answerable",
        "question": question,
        "reference_answer": reference,
        "evidence_quote": quote,
        "evidence_chunks": [chunk["id"]],
        "topic": str(data.get("topic", "")).strip(),
    })
    print(index, chunk["id"], "OK", question)

OUT_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
print("valid candidates:", len(items), "saved:", OUT_PATH)
