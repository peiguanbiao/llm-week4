import json
from pathlib import Path

BASE = Path(__file__).parent
CANDIDATES_PATH = BASE / "eval" / "test_answerable_candidates.json"
OUT_PATH = BASE / "eval" / "test_set_50.json"
CHUNKS_PATH = Path(r"D:\life\code\llm-week3\data\chunks.json")

candidates = json.loads(CANDIDATES_PATH.read_text(encoding="utf-8"))
# Ambiguous: they only say "代码X" without naming a code table.
DROP_IDS = {"A011", "A014", "A033", "A043"}

answerable = [item for item in candidates if item["id"] not in DROP_IDS]

unanswerable = [
    {
        "question": "预算管理一体化系统上线前需要完成几次压力测试？",
        "reason": "全文没有“压力测试”相关内容。",
        "checked_terms": ["压力测试"],
    },
    {
        "question": "预算管理一体化系统正式运行支持的最大并发用户数是多少？",
        "reason": "全文没有“最大并发用户”的数值要求。",
        "checked_terms": ["最大并发用户"],
    },
    {
        "question": "预算管理一体化系统每年必须开展几次应急演练？",
        "reason": "全文没有“应急演练”相关内容。",
        "checked_terms": ["应急演练"],
    },
    {
        "question": "预算单位公务卡单笔消费限额是多少元？",
        "reason": "全文没有“公务卡单笔消费限额”，只有公务卡字段定义。",
        "checked_terms": ["公务卡单笔消费限额"],
    },
    {
        "question": "预算管理一体化系统于哪一年首次上线？",
        "reason": "全文没有“首次上线”的年份。",
        "checked_terms": ["首次上线"],
    },
    {
        "question": "省级财政部门应当在多少个工作日内批复用款计划？",
        "reason": "全文没有“多少个工作日内”的办理时限。",
        "checked_terms": ["多少个工作日内"],
    },
    {
        "question": "一体化系统的数据备份至少需要保留多少年？",
        "reason": "全文没有数据备份保留年限。",
        "checked_terms": ["备份至少", "保留多少年"],
    },
    {
        "question": "预算管理一体化系统项目验收需要提交几份验收报告？",
        "reason": "全文没有“验收报告”的要求。",
        "checked_terms": ["验收报告"],
    },
    {
        "question": "预算管理一体化系统必须使用哪个品牌的国产数据库？",
        "reason": "全文只有“国产化”要求，没有具体数据库品牌；“品牌”一次只是资产字段。",
        "checked_terms": ["国产数据库品牌", "达梦", "人大金仓"],
    },
    {
        "question": "预算管理一体化系统的系统管理员应当多长时间修改一次密码？",
        "reason": "全文没有管理员密码修改周期；“密码”只出现在安全标准文件名里。",
        "checked_terms": ["多长时间修改一次密码", "修改一次密码"],
    },
]

all_items = []
for index, item in enumerate(answerable, start=1):
    all_items.append({
        "id": f"T{index:03d}",
        "category": "answerable",
        "question": item["question"],
        "reference_answer": item["reference_answer"],
        "evidence_quote": item["evidence_quote"],
        "evidence_chunks": item["evidence_chunks"],
        "topic": item.get("topic", ""),
    })

for offset, item in enumerate(unanswerable, start=len(answerable) + 1):
    all_items.append({
        "id": f"T{offset:03d}",
        "category": "unanswerable",
        "question": item["question"],
        "reference_answer": "根据现有资料无法确定答案。",
        "reason": item["reason"],
        "checked_terms": item["checked_terms"],
    })

# Mechanical checks.
assert len(all_items) == 50, len(all_items)
assert sum(item["category"] == "answerable" for item in all_items) == 40
assert sum(item["category"] == "unanswerable" for item in all_items) == 10
assert len({item["question"] for item in all_items}) == 50

chunk_rows = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
chunks = {c["id"]: c["text"] for c in chunk_rows}
for item in all_items:
    if item["category"] == "answerable":
        assert item["evidence_quote"] in chunks[item["evidence_chunks"][0]], item["id"]
        # A record can belong to two overlapping parent chunks. Any parent
        # containing the exact evidence quote is a valid hit.
        item["evidence_chunks"] = [
            c["id"] for c in chunk_rows if item["evidence_quote"] in c["text"]
        ]

for item in all_items:
    if item["category"] == "unanswerable":
        for term in item["checked_terms"]:
            assert not any(term in text for text in chunks.values()), (item["id"], term)

OUT_PATH.write_text(json.dumps(all_items, ensure_ascii=False, indent=2), encoding="utf-8")
print("total:", len(all_items))
print("answerable:", sum(item["category"] == "answerable" for item in all_items))
print("unanswerable:", sum(item["category"] == "unanswerable" for item in all_items))
print("dropped ambiguous candidates:", sorted(DROP_IDS))
print("saved:", OUT_PATH)
