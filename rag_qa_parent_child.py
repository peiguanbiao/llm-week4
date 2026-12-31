import sys

from parent_child_search import retrieve_parent_child
from rag_qa import generate


def answer_parent_child(question: str, top_k: int = 3, verbose: bool = True) -> dict:
    hits = retrieve_parent_child(question, top_k=top_k)
    answer, usage = generate(question, hits)

    if verbose:
        print("\n==== 三路 RRF top-k ====")
        for number, hit in enumerate(hits, start=1):
            print(
                f"\n[{number}] {hit['id']} | rrf={hit['rrf_score']:.6f}"
                f" | vector_rank={hit['vector_rank']} | keyword_rank={hit['keyword_rank']}"
                f" | child_rank={hit['child_rank']}"
            )
            print("    最佳子记录：", (hit["best_child_text"] or "")[:180])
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
    answer_parent_child(question)
