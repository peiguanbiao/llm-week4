import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from fastembed.rerank.cross_encoder import TextCrossEncoder

from hybrid_search import bm25_index, chunks_by_id
from rag_qa import retrieve as retrieve_vector

CACHE_DIR = os.environ.get("FASTEMBED_CACHE_DIR", r"D:\life\models\fastembed_cache")
RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"

print("正在加载 BGE reranker 模型 ...", flush=True)
reranker = TextCrossEncoder(
    model_name=RERANK_MODEL,
    cache_dir=CACHE_DIR,
)


def retrieve_reranked(
    question: str,
    top_k: int = 3,
    vector_candidates: int = 20,
    keyword_candidates: int = 20,
    batch_size: int = 8,
) -> list[dict]:
    """Get a wide candidate set from vector+BM25, then re-score each with a cross-encoder.

    Reranker input is (question, candidate_chunk_text), and its output is one
    relevance score per candidate. It sees every candidate together with the
    question, unlike the bi-encoder embedding model.
    """
    vector_hits = retrieve_vector(question, top_k=vector_candidates)
    bm25_hits = bm25_index.search(question, top_k=keyword_candidates)

    vector_rank = {hit["id"]: rank for rank, hit in enumerate(vector_hits, 1)}
    keyword_rank = {hit["id"]: rank for rank, hit in enumerate(bm25_hits, 1)}
    candidate_ids = list(dict.fromkeys(
        [hit["id"] for hit in vector_hits] + [hit["id"] for hit in bm25_hits]
    ))

    documents = [chunks_by_id[chunk_id]["text"] for chunk_id in candidate_ids]
    scores = list(reranker.rerank(question, documents, batch_size=batch_size))
    order = sorted(range(len(candidate_ids)), key=lambda i: float(scores[i]), reverse=True)

    results = []
    for rank, position in enumerate(order[:top_k], start=1):
        chunk_id = candidate_ids[position]
        hit = dict(chunks_by_id[chunk_id])
        hit.update({
            "rank": rank,
            "rerank_score": float(scores[position]),
            "vector_rank": vector_rank.get(chunk_id),
            "keyword_rank": keyword_rank.get(chunk_id),
        })
        results.append(hit)
    return results


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]).strip() or "数据库表要素是什么？"
    print("问题：", question)
    for hit in retrieve_reranked(question, top_k=3):
        print(
            f"\n[{hit['rank']}] {hit['id']} | rerank_score={hit['rerank_score']:.4f}"
            f" | vector_rank={hit['vector_rank']} | keyword_rank={hit['keyword_rank']}"
        )
        for source in hit["sources"]:
            print("    来源：", source)
        print("    片段开头：", hit["text"][:180].replace("\n", " "))
