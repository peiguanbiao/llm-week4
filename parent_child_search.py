import json
from collections import defaultdict
from pathlib import Path

from hybrid_search import BM25Index, bm25_index, chunks_by_id
from rag_qa import retrieve as retrieve_vector

BASE = Path(__file__).parent
CHILDREN_PATH = BASE / "data" / "children.json"

children = json.loads(CHILDREN_PATH.read_text(encoding="utf-8"))
children_by_id = {child["id"]: child for child in children}
child_bm25 = BM25Index([child["text"] for child in children])
child_bm25.id_by_position = [child["id"] for child in children]


def retrieve_parent_child(
    question: str,
    top_k: int = 3,
    vector_candidates: int = 20,
    keyword_candidates: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """Three-way RRF: parent-vector, parent-BM25, child-record BM25.

    The child-record BM25 scores every recovered record. For each parent
    chunk, only its best-ranked child is used for RRF (the first child seen
    in the sorted child ranking). The model still receives the parent text.
    """
    vector_hits = retrieve_vector(question, top_k=vector_candidates)
    keyword_hits = bm25_index.search(question, top_k=keyword_candidates)

    vector_rank = {hit["id"]: rank for rank, hit in enumerate(vector_hits, 1)}
    keyword_rank = {hit["id"]: rank for rank, hit in enumerate(keyword_hits, 1)}

    child_hits = child_bm25.search(question, top_k=len(children))
    child_rank = {}
    best_child_id = {}
    for rank, child_hit in enumerate(child_hits, 1):
        child = children_by_id[child_hit["id"]]
        for parent_id in child["parent_chunk_ids"]:
            if parent_id not in child_rank:
                child_rank[parent_id] = rank
                best_child_id[parent_id] = child["id"]

    candidate_ids = set(vector_rank) | set(keyword_rank) | set(child_rank)
    fused = defaultdict(float)
    for chunk_id in candidate_ids:
        if chunk_id in vector_rank:
            fused[chunk_id] += 1.0 / (rrf_k + vector_rank[chunk_id])
        if chunk_id in keyword_rank:
            fused[chunk_id] += 1.0 / (rrf_k + keyword_rank[chunk_id])
        if chunk_id in child_rank:
            fused[chunk_id] += 1.0 / (rrf_k + child_rank[chunk_id])

    ranked_ids = sorted(candidate_ids, key=lambda cid: fused[cid], reverse=True)[:top_k]
    results = []
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        hit = dict(chunks_by_id[chunk_id])
        child_id = best_child_id.get(chunk_id)
        hit.update({
            "rank": rank,
            "rrf_score": fused[chunk_id],
            "vector_rank": vector_rank.get(chunk_id),
            "keyword_rank": keyword_rank.get(chunk_id),
            "child_rank": child_rank.get(chunk_id),
            "best_child_id": child_id,
            "best_child_text": children_by_id[child_id]["text"] if child_id else None,
        })
        results.append(hit)
    return results


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]).strip() or "数据库表要素是什么？"
    print("问题：", question)
    for hit in retrieve_parent_child(question, top_k=3):
        print(
            f"\n[{hit['rank']}] {hit['id']} | rrf={hit['rrf_score']:.6f}"
            f" | vector_rank={hit['vector_rank']} | keyword_rank={hit['keyword_rank']}"
            f" | child_rank={hit['child_rank']} | best_child={hit['best_child_id']}"
        )
        print("    最佳子记录：", (hit["best_child_text"] or "")[:180])
        for source in hit["sources"]:
            print("    来源：", source)
