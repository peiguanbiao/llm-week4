import sys

from hybrid_search import retrieve_hybrid
from rag_qa import generate


def answer_hybrid(question: str, top_k: int = 3, verbose: bool = True) -> dict:
    hits = retrieve_hybrid(question, top_k=top_k)
    answer, usage = generate(question, hits)

    if verbose:
        print("\n==== 混合检索 top-k ====")
        for number, hit in enumerate(hits, start=1):
            print(
                f"\n[{number}] {hit['id']} | rrf={hit['rrf_score']:.6f}"
                f" | vector_rank={hit['vector_rank']} | keyword_rank={hit['keyword_rank']}"
            )
            for source in hit["sources"]:
                print("    来源：", source)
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
    answer_hybrid(question)
