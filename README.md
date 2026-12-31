# llm-week4 — RAG 问答与评测

第 4 周学习项目：在 Week 3 的 364 个 chunk / pgvector 索引上，做端到端 RAG 问答；逐步比较向量检索、BM25、RRF、rerank、parent-child，并建立评测集。

**当前推荐入口：`rag_qa_parent_child.py`**（子记录检索 + 三路 RRF + DeepSeek 生成）。

## 前置条件

- Docker Desktop 运行中，容器 `pgvector-week3` 是 Up 状态（端口 5432）
- PostgreSQL 的 `chunks` 表里有 Week 3 导入的 364 个 chunk 及 768 维 embedding
- Python 3.14，以下依赖装在 `D:\life\code\llm-week4\.venv`
- `.env` 中设置 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`；`.env` 不提交 Git
- 模型缓存默认在 `D:\life\models\fastembed_cache`，可用 `FASTEMBED_CACHE_DIR` 覆盖
- 默认数据库连接 `postgresql://postgres:postgres@127.0.0.1:5432/postgres`，可用 `DATABASE_URL` 覆盖（本地学习用密码，不能用于公网）

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若 pgvector 容器停了：

```powershell
docker start pgvector-week3
docker ps
```

## 当前推荐流程

```text
用户问题
  ├─ 父块向量检索 top20
  ├─ 父块 BM25（字符二元组）top20
  └─ 5766 条子记录的 BM25 → 取每个父块排名最高的子记录
                    ↓
       三路 RRF（k=60）→ top3 个父块
                    ↓
      系统提示词 + 问题 + 父块文本/来源
                    ↓
       DeepSeek → 回答 + [1][2][3] 引用
```

运行：

```powershell
.\.venv\Scripts\python.exe rag_qa_parent_child.py "数据库表要素是什么？"
```

窗口会打印：

- 三路检索后的 top-3 父块、RRF 分数、vector_rank / keyword_rank / child_rank
- 每个父块最相关的子记录
- DeepSeek 回答
- 引用编号 [n] 对应的 chunk_id 和来源
- token 用量

## 一周的迭代与结果

所有实验都只在同一个 15 题 dev set（11 可回答 + 3 无依据 + 1 边界）上做比较，最后在新建 50 题冻结测试集上验收。

| 版本 | 检索 | dev hit@3 | dev 内容正确 | dev 引用正确 |
|---|---|---:|---:|---:|
| baseline_v0 | Jina 纯向量 top3 | 8/11 | 8/11 | 7/11 |
| prompt_rule5 | 纯向量，提示词加“专有名词核对” | 8/11 | 8/11 | 7/11 |
| hybrid_rule5 | 父块向量 + 父块 BM25，RRF | 10/11 | 10/11 | 10/11 |
| rerank | 候选 + BGE cross-encoder | 10/11（top1 10/11） | 未做端到端 | — |
| parent_child | 三路 RRF（加子记录 BM25） | **11/11** | **11/11** | **11/11** |

Rerank 用 `BAAI/bge-reranker-v2-m3-int8`，把 top1 的正确率从 6/11 提到 10/11，但 hit@3 没有增加，且 11 题跑了 1289 秒，因此没有接入默认流程。

### 50 道冻结测试集

40 道可回答 + 10 道无依据；不是原来的 15 道。来源：从未作为 dev gold 的父块中随机抽 45 个，让 DeepSeek 起草题目并机械校验 `evidence_quote` 在原文真实存在；剔掉 4 条未说明是哪张代码表的歧义题，保留 40；另加 10 条无依据题。

| 检索方式 | hit@3 | 正确证据排第 1 |
|---|---:|---:|
| 纯向量 | 19/40 = 47.5% | 12/40 |
| 父块向量 + 父块 BM25 | 32/40 = 80.0% | 24/40 |
| parent-child 三路 RRF | **33/40 = 82.5%** | 28/40 |

端到端（人工对照 reference_answer）：

- 可回答题内容正确：33/40 = 82.5%
- 可回答题错误拒答：7/40 = 17.5%（都是检索未命中 gold 的题）
- 33 道答对题的引用编号均对应含 evidence_quote 的父块
- 无依据题正确拒答：10/10 = 100%
- 50 题 token 合计：97,722

**重要：15 题 dev 的 11/11 是开发集成绩，不是泛化成绩。50 题测试集只有 33/40。以后不要再用这 50 题调参。** 50 题偏向细颗粒的代码值、字段英文短名、要素编号查询，与 dev 的分布也不同。

## 主要文件

| 文件 | 作用 |
|---|---|
| `rag_qa.py` | 纯向量基线 + 提示词 + DeepSeek（SYSTEM_PROMPT 已加规则5） |
| `hybrid_search.py` | 中文 bigram 分词、BM25、RRF；父块混合检索 |
| `rag_qa_hybrid.py` | 父块向量+BM25 RRF 的完整问答 |
| `rerank_search.py` | BGE cross-encoder 重排实验，默认不启用 |
| `build_children.py` | 从 Week3 chunks.json 恢复 5766 条子记录，生成 `data/children.json` |
| `parent_child_search.py` | 父块向量 + 父块 BM25 + 子记录 BM25 的三路 RRF |
| `rag_qa_parent_child.py` | **当前推荐入口**：三路检索 + 生成 |
| `eval_retrieval.py` / `eval_hybrid.py` / `eval_rerank.py` / `eval_parent_child.py` | 不同检索方式的 hit@3 |
| `run_eval*.py` | 在 dev 集上跑完整回答并保存结果 |
| `make_test_candidates.py` / `make_test_set.py` | 生成并校验 50 题测试集（含无依据题） |
| `eval_test50_retrieval.py` | 冻结测试集上的三种检索指标 |
| `run_test50_answer.py` | 冻结测试集上的完整问答 |
| `eval/dev_set.json` | 15 题开发集（有类标、参考要点、证据 chunk） |
| `eval/test_set_50.json` | 冻结 50 题测试集（有原始证据 quote，证据父块含重叠闭包） |
| `eval/test50_review.md` | 周末验收结果与 7 道错题 |
| `eval/` 下各 `*_review.md` | 每一步的对照和失败分析 |

`data/children.json` 已提交（约 1.7MB）。它通过 `chunks.json` 的 `text + record_ids` 无损重建，没有重新解析 DOCX；693 条记录因 Week3 overlap 属于两个父块。运行 `build_children.py` 需要本地 Week 3 的 `chunks.json` 在脚本顶部默认路径。

## 关键设计解释

### 提示词规则与引用

- 回答的 `[1][2][3]` 是本次 top-3 的顺序编号，不是数据库 ID。
- `chunk_id` 来自数据库，例如 `chunk-0255`。
- 系统提示词第 5 条是在试跑中新增的：回答前核对问题中的专有名词；不得把名称相近的概念当作同一个；资料没有出现该名称时明确说明，并列出资料实际出现的相近名称。
- 这条规则修好了“预算单位零余额账户 = 单位零余额账户”的无依据等价，但没有提高 dev 的总分，反而暴露 D03 引用波动。**提示词不能补回没有被召回的答案。**

### BM25 与 RRF

- BM25 是关键词检索打分：词频、逆文档频率、长度归一化。因安装 jieba 镜像超时，采用不依赖分词的**中文字符二元组**（如“国库集中支付”→“国库/库集/集中/中支/支付”）。
- RRF 只看排名：`Σ 1/(60+rank)`，不依赖不同检索的原始分数标度。
- 父块向量 top20、父块 BM25 top20、子记录 BM25 的每父块最佳名次，三路排名都进 RRF。

### parent-child（子块召回、父块返回）

- **父块**：Week3 的 566～800 token chunk，发给 DeepSeek。
- **子块**：Week3 的一个 paragraph 或一条表格行记录。用小而聚焦的子块做检索，再把命中的父块整段发给模型，保留上下文和来源。
- 为什么加子块：D06 的父块 0333 混有“可靠性/性能/可扩展/可维护”四个章节，答案“系统可用性指标≥99.6%”只是其中一句；父块太长，向量/BM25/rerank 的信号都被稀释。子记录 BM25 把该句子排第1，成功把父块带回 top3。
- 它仍不是万能：50 题测试上只比父块混合多 1 题。

### rerank

- `BAAI/bge-reranker-v2-m3-int8` 是 cross-encoder，把 `(问题, 候选片段)` 成对输入输出的相关性分数（不是余弦、不是概率）。
- 它让正确片段多在 top-1，但 hit@3 不升反（仍是 10/11），CPU 成本过高，所以只保留作实验。
- `BAAI/bge-reranker-v2-m3-int8` 对应 HF `onnx-community/bge-reranker-v2-m3-ONNX` 的 int8 版本，原始模型是 `BAAI/bge-reranker-v2-m3`。

### 评测

- `hit@3`：正确证据块在 top-3 中。
- “内容正确”和“引用正确”是人工对照 dev reference_answer/原文判定，不是自动 LLM 评分。
- test set 生成有 LLM 辅助，可能带偏向；evidence_quote 逐条做了原文子串校验。
- 重叠父块处理：同一 evidence_quote 出现在多个父块时，这些父块都算正确来源（40 题中有 16 题不唯一）。
- `temperature=0` 不能保证随机输出逐字一致；引用编号也由生成模型自己写，错误和不稳定都可能发生。

## 限制

- 只有一篇公开财政部技术标准，领域和题量有限。
- 50 题测试集偏“字段/代码查表”题；不代表所有财政制度问答。
- 7/40 测试题没有召回：T004、T011、T023、T025、T028、T032、T038。
- 没有自动评测器，也没有人工双人标注；准确率为单人对照。
- SQL 检索为全量扫描，没有 ANN 索引调优。
- 没有做 query rewrite、模型多样本重试、引用自动验证或生产级鉴权限流。

## 下一步

Week 5：用 Java（Spring Boot 3 + Spring AI 或 LangChain4j）重做微服务，接 OpenAI 兼容接口，做 `/api/qa`、`/api/ingest`、SSE、鉴权、限流、调用日志和 token 统计。在此之前不要继续使用 50 题测试集调参；若要优化召回，先新建独立验证集。
