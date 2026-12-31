import math
import re
from collections import Counter, defaultdict

from psycopg import connect
from rag_qa import DATABASE_URL, retrieve as retrieve_vector


def tokenize(text: str) -> list[str]:
    """English/number terms as-is; Chinese text becomes character bigrams.

    No extra segmentation package is required. Example:
    "国库集中支付" -> ["国库", "库集", "集中", "中支", "支付"]
    "VD11003 支付方式" -> ["vd11003", "支付", "付方", "方式"]
    """
    tokens = []
    pieces = re.findall(
        r"[a-z0-9]+(?:[._-][a-z0-9]+)*%?|[\u4e00-\u9fff]+",
        text.lower(),
    )
    for piece in pieces:
        if re.fullmatch(r"[\u4e00-\u9fff]+", piece):
            if len(piece) == 1:
                tokens.append(piece)
            else:
                tokens.extend(piece[i:i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens


class BM25Index:
    """Small in-memory BM25 index using the standard smoothed IDF formula."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(text) for text in texts]
        self.doc_freq = Counter(
            token for tokens in self.doc_tokens for token in set(tokens)
        )
        self.doc_count = len(self.doc_tokens)
        self.avg_len = sum(map(len, self.doc_tokens)) / self.doc_count

    def scores(self, query: str) -> list[float]:
        query_terms = set(tokenize(query))
        result = []
        for tokens in self.doc_tokens:
            term_freq = Counter(tokens)
            score = 0.0
            for term in query_terms:
                tf = term_freq.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freq[term]
                idf = math.log(
                    (self.doc_count - df + 0.5) / (df + 0.5) + 1.0
                )
                length_norm = 1 - self.b + self.b * len(tokens) / self.avg_len
                score += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
            result.append(score)
        return result

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        scores = self.scores(query)
        order = sorted(
            range(self.doc_count), key=lambda index: scores[index], reverse=True
        )[:top_k]
        return [
            {"id": self.id_by_position[index], "bm25_score": scores[index]}
            for index in order
        ]


def load_all_chunks() -> list[dict]:
    with connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, token_count, sources, text FROM chunks ORDER BY id"
            )
            rows = cur.fetchall()
    return [
        {
            "id": chunk_id,
            "token_count": token_count,
            "sources": sources,
            "text": text,
        }
        for chunk_id, token_count, sources, text in rows
    ]


# Load the 364 chunks once and build the keyword index alongside the vector DB.
_all_chunks = load_all_chunks()
_by_id = {chunk["id"]: chunk for chunk in _all_chunks}
_bm25 = BM25Index([chunk["text"] for chunk in _all_chunks])
_bm25.id_by_position = [chunk["id"] for chunk in _all_chunks]

# Public aliases for the rerank stage.
all_chunks = _all_chunks
chunks_by_id = _by_id
bm25_index = _bm25


def retrieve_hybrid(
    question: str,
    top_k: int = 3,
    vector_candidates: int = 20,
    keyword_candidates: int = 20,
    rrf_k: int = 60,
) -> list[dict]:
    """Combine vector and BM25 rankings using Reciprocal Rank Fusion (RRF).

    RRF score = 1/(rrf_k + vector_rank) + 1/(rrf_k + keyword_rank).
    A chunk missing from one branch contributes 0 from that branch.
    """
    vector_hits = retrieve_vector(question, top_k=vector_candidates)
    bm25_hits = _bm25.search(question, top_k=keyword_candidates)

    vector_rank = {hit["id"]: rank for rank, hit in enumerate(vector_hits, 1)}
    keyword_rank = {hit["id"]: rank for rank, hit in enumerate(bm25_hits, 1)}

    fused = defaultdict(float)
    for chunk_id in set(vector_rank) | set(keyword_rank):
        if chunk_id in vector_rank:
            fused[chunk_id] += 1.0 / (rrf_k + vector_rank[chunk_id])
        if chunk_id in keyword_rank:
            fused[chunk_id] += 1.0 / (rrf_k + keyword_rank[chunk_id])

    ranked_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:top_k]
    results = []
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        hit = dict(_by_id[chunk_id])
        hit.update({
            "rank": rank,
            "rrf_score": fused[chunk_id],
            "vector_rank": vector_rank.get(chunk_id),
            "keyword_rank": keyword_rank.get(chunk_id),
            "score": fused[chunk_id],
        })
        results.append(hit)
    return results


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]).strip() or "数据库表要素是什么？"
    print("问题：", question)
    for hit in retrieve_hybrid(question, top_k=3):
        print(
            f"\n[{hit['rank']}] {hit['id']} | rrf={hit['rrf_score']:.6f} "
            f"| vector_rank={hit['vector_rank']} | keyword_rank={hit['keyword_rank']}"
        )
        for source in hit["sources"]:
            print("    来源：", source)
        print("    片段开头：", hit["text"][:180].replace("\n", " "))
