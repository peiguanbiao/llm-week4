# Rerank（cross-encoder）评测记录

模型：`BAAI/bge-reranker-v2-m3-int8`，FastEmbed `TextCrossEncoder`
候选：向量 top20 ∪ BM25 top20（按 chunk id 去重），再对每个候选与问题成对打分，取 top3
代码：`rerank_search.py`、`eval_rerank.py`
原始输出：`eval/results/rerank_retrieval_console.txt`

## 指标

| 检索方式 | hit@3 | 正确答案排第1（11题中） |
|---|---:|---:|
| 纯向量 | 8/11 | 约 6/11 |
| 向量+BM25 RRF | 10/11 | 6/11 |
| 上述候选 + BGE rerank | 10/11 | 10/11 |

Rerank 把多个原本不是第 1 的正确答案提到了第 1：
- D03、D04：`chunk-0255` 从融合第2/3 提到第1
- D05：`chunk-0290` 从融合第3 提到第1
- D09：`chunk-0347` 从融合第2 提到第1

D02 的第1是 chunk-0001；D01、D07、D08、D10、D11 的第1也都正确。

但仍漏 **D06**：`chunk-0333` 没有进入 rerank 的 top15（candidate 中有它，但 reranker 给的分低）。所以 hit@3 没变 10/11，只是排序质量明显提高。

## 耗时问题

`eval_rerank.py` 在 CPU 上跑了 **1289 秒（约21分29秒）** 才跑完 11 题，其中包含加载模型和每次最多约30-35个长候选的成对打分。CPU 推理很慢，不能直接用于交互式检索；下一步如果保留 reranker，需要缩小候选池、控制最大长度、或改用量化/更小模型/远程 GPU。当前先把它当作探索性结果，不视作可直接上线方案。
