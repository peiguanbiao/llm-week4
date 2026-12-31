import os
import sys
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

print("正在导入依赖 ...", flush=True)

import numpy as np
from dotenv import load_dotenv
from fastembed import TextEmbedding
from openai import OpenAI
from psycopg import connect

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
)
CACHE_DIR = os.environ.get("FASTEMBED_CACHE_DIR", r"D:\life\models\fastembed_cache")
EMBED_MODEL = "jinaai/jina-embeddings-v2-base-zh"
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
TOP_K = 3

SYSTEM_PROMPT = """你是财政制度知识库问答助手。请严格依据用户提供的【资料】回答问题。

规则：
1. 只能使用【资料】中明确写出的信息，不要补充资料外的知识。
2. 如果资料足以回答，请用中文简洁回答，并在相应句子后用 [1]、[2] 等标注来源编号。
3. 引用编号必须对应资料编号，不要编造编号、来源、定义或数字。
4. 如果资料没有明确答案，或资料只是相似但不同的概念，请明确回答“根据现有资料无法确定答案”，并简单说明资料中缺什么。不要把相似概念当成答案。
5. 回答问题前先核对问题中的专有名词和限定词。不得把名称相近的概念当作同一个概念。如果资料没有出现问题中的名称，或没有明确说明两个名称等价，必须说明“资料未出现该名称/无法确认二者关系”，并列出资料中实际出现的相近名称及其定义。
"""


def vector_literal(vector) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vector) + "]"


print("正在加载 Jina 嵌入模型（约需几秒钟）...", flush=True)
embedding_model = TextEmbedding(model_name=EMBED_MODEL, cache_dir=CACHE_DIR)


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    query_vector = np.array(
        next(iter(embedding_model.embed([question]))), dtype=np.float32
    )
    q = vector_literal(query_vector)

    with connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, token_count, sources, text,
                       1 - (embedding <=> %s::vector) AS score
                FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (q, q, top_k),
            )
            rows = cur.fetchall()

    return [
        {
            "id": chunk_id,
            "token_count": token_count,
            "sources": sources,
            "text": text,
            "score": float(score),
        }
        for chunk_id, token_count, sources, text, score in rows
    ]


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        source_text = "；".join(hit["sources"])
        blocks.append(
            f"【资料{number}】\n"
            f"来源：{source_text}\n"
            f"chunk_id：{hit['id']}\n"
            f"内容：\n{hit['text']}"
        )

    user_prompt = "\n\n".join(blocks) + f"\n\n问题：{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def generate(question: str, hits: list[dict]):
    client = OpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=LLM_BASE_URL,
        timeout=90.0,
        max_retries=2,
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        max_tokens=800,
        messages=build_messages(question, hits),
        extra_body={"thinking": {"type": "disabled"}},
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        raise RuntimeError("模型返回了空回答")
    return answer, response.usage


def answer_question(question: str, top_k: int = TOP_K, verbose: bool = True) -> dict:
    hits = retrieve(question, top_k)
    answer, usage = generate(question, hits)

    if verbose:
        print("\n==== 检索 top-k ====")
        for number, hit in enumerate(hits, start=1):
            print(f"\n[{number}] {hit['id']} | score={hit['score']:.4f} | tokens={hit['token_count']}")
            for source in hit["sources"]:
                print(f"    来源：{source}")
            print("    片段开头：", hit["text"][:180].replace("\n", " "))

        print("\n==== 回答 ====")
        print(answer)
        print("\n==== 引用对应 ====")
        for number, hit in enumerate(hits, start=1):
            print(f"[{number}] {hit['id']} | {'；'.join(hit['sources'])}")
        print("\n==== token 用量 ====")
        print(
            f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
            f"total={usage.total_tokens}"
        )

    return {
        "question": question,
        "answer": answer,
        "hits": hits,
        "usage": {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or "数据库表要素是什么？"
    answer_question(question)
