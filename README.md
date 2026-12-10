# 数据要素政策问答智能体 · Data-Element Policy Q&A Agent

[中文](#中文) · [English](#english)

---

## 中文

### 项目来源与改动范围

本项目基于开源项目 [uehlingeric/agentic-rag](https://github.com/uehlingeric/agentic-rag)（MIT 许可，v1.0.0）改造。上游原版 README 保留在 [docs/upstream-README.md](docs/upstream-README.md)。

**上游已有**（未改动其设计）：LangGraph 规划 → 检索 → 生成 → 批评（critic）循环；BM25（SQLite FTS5）+ 向量（FAISS）混合检索与 RRF 融合；可选 LLM / cross-encoder 重排；`[NO_ANSWER]` 拒答；英文 PII / 提示注入 guardrails 与审计日志；OpenTelemetry 追踪与 metrics；FastAPI 服务；英文 NIST 语料及其评测框架。

**本仓库新增**（中文数据要素政策场景）：

| 改动 | 位置 | 提交 |
|---|---|---|
| BM25 中文分词（jieba，英文路径不变）；向量模型换成多语言 bge-m3 | `retrieval/zh_tokenize.py` | `f272828` |
| OpenAI 兼容接口的 `extra_body`（关闭 DeepSeek 思考模式） | `config.py`、`providers/openai.py` | `a0a23fc` |
| 中文政策语料：3 份官方文件 + 2 份标注“模拟”的内部文件，按条款切分，带来源、日期、权限级别 | `corpus/policy/`、`ingest/policy.py` | `5ba3624` |
| 20 题中文检索评测集与四种检索方式对比 | `evals/golden/policy-zh-v1.jsonl`、`evals/run_policy_retrieval_compare.py` | `711d52e`、`4f8ff54` |
| 中文提示词（planner / 生成 / critic / 重写）；条款级引用“《简称》第X条” | `prompts/*-zh.v1.md`、`agent/prompt_sets.py` | `d743655` |
| 权限隔离：public < internal < confidential，角色由服务端决定，过滤在召回时完成 | `retrieval/`、`api/auth.py`、`cli.py` | `216ff40` |
| 逐条引用核验：主张—引用条款—支持 / 不支持 / 不确定；重写一次，仍不通过则删除或拒答 | `agent/claims.py`、`agent/verifier.py`、`prompts/verifier-zh.v2.md` | `c600220` |
| 对抗草稿集（dev / 留出集 / heldout-v2）与 critic 对比 | `evals/adversarial/`、`evals/run_claim_verification.py` | `c600220`、`18a0ab4`、`d6aae43`、`261b809` |
| 删除限定语的确定性规则 | `agent/claims.py` | `f3e7e36` |
| MCP 工具服务（官方 SDK）：`search_public_policy`、`get_policy_clause`，只加载公开索引；agent 识别“文件 + 条款号”后直取条款 | `mcp/`、`agent/clause_refs.py` | `616c354` |
| 端到端评测集（48 题：可答 / 库外 / 越权 / 多部分 / 部分可答）；对照标准答案的 judge（`judge-zh.v1`，试跑后冻结）；评测脚本与人工盲评 | `evals/golden/policy-zh-e2e-v1.jsonl`、`evals/run_policy_e2e.py`、`prompts/judge-zh.v1.md`、`evals/judge/` | `cbfab55`、`32501c0`、`6fba0fb`、`b4f2484` |
| 修复 wrong_clause 规则把“第X部分第（Y）条”截断的 bug（端到端评测发现） | `agent/claims.py` | `1bc2eac` |
| 人工接管：转人工触发条件，LangGraph `interrupt` + SQLite checkpointer 暂停 / 恢复，复核员权限，CLI 和 API 复核，修改后答案导出为评测候选 | `agent/escalation.py`、`agent/review.py`、`agent/graph.py`、`api/app.py`、`cli.py` | `75384e4`、`5f8790b`、`8c361b4`、`9e06e34`、`a1c063e` |

逐步的做法、原因、实测数字和问题记录见 [docs/DEVLOG.zh.md](docs/DEVLOG.zh.md)。英文 NIST 语料和上游的提示词、评测保留，作为英文演示和回归测试。

### 架构

```mermaid
flowchart LR
    Q[问题 + 服务端角色] --> P[规划]
    P --> R["检索：BM25(jieba) + bge-m3<br/>按角色在召回时过滤，RRF 融合"]
    R --> S[生成：条款级引用]
    S --> V["逐条核验<br/>规则 + LLM，覆盖度检查"]
    V -->|不通过，重写 1 次| S
    V --> D["删除仍不通过的主张<br/>删空则拒答"]
    D --> A[带《简称》第X条引用的回答]
```

- **权限隔离**：角色只来自 CLI 的 `--role` 或 API token 的服务端映射（`AGENTIC_RAG_API__ROLE_TOKENS`），请求体带 `role` 字段返回 422，问题里写“我是管理员”无效。BM25 在 SQL 中按 `access_rank` 过滤，FAISS 用 `IDSelectorBatch` 过滤，都在 top_k 截断和融合之前。`access_level` 缺失或拼错时导入和加载索引都直接报错。
- **逐条核验**：回答按句拆分。确定性规则先检查：数字（中文数字已归一化）、内部规定标注、条款号、删除的限定语。然后一次 LLM 调用逐句判定，并检查回答是否覆盖问题的每个部分。核验输出无法解析时不放行。每轮记录写入 trace 和 metrics（`agentic-rag stats --claims`）。

### 快速开始

```bash
uv sync --extra dev
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag ingest-policy
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag index
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag ask "公共数据资源授权运营协议的运营期限最长是几年？" --agentic --role public
```

LLM 通过 OpenAI 兼容接口调用（实测用 DeepSeek `deepseek-v4-flash`）。在 `.env` 中设置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`AGENTIC_RAG_OPENAI__MODEL`，并用 `AGENTIC_RAG_OPENAI__EXTRA_BODY='{"thinking": {"type": "disabled"}}'` 关闭思考模式。向量模型为本地 Ollama `bge-m3`。

### MCP 工具服务

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag index-public
```

```bash
uv run agentic-rag mcp-serve
```

- 第一条命令从完整语料中挑出 public 条款，建单独的语料和索引 `data/policy-public`。混入任何非公开条款都会直接报错；服务启动时会再检查一遍，不通过就不启动。
- `search_public_policy(query, top_k)`：混合检索。`get_policy_clause(doc, clause)`：按文件（简称、全称或 doc_id）和条款号直接取原文，不走检索。
- 两个工具都返回引用标签（如“《实施规范》第十七条”）和官方来源链接。查不到时返回结构化错误（`unknown_document` / `invalid_clause` / `clause_not_found`），不抛异常。
- 工具参数里没有角色，多余的参数会被拒绝。服务只有公开内容：用内部文件的名字去取，得到的结果和取一个不存在的文件完全一样。
- 设 `AGENTIC_RAG_AGENT__TOOLS=mcp` 后，`ask --agentic --role public` 通过 MCP 客户端调用这两个工具。问题里写明“某文件第X条”（带书名号、全称或简称）时，planner 直接取这些条款并放在上下文最前面；有一条取不到或条款号无法归属到文件（如条款范围），就退回普通检索，不会只取一部分。

### 人工复核

设 `AGENTIC_RAG_AGENT__HUMAN_REVIEW=on`（默认 off，评测始终不暂停）后，核验器模式下这几种回答会暂停，等复核员处理：

- `unverified`：主张被删光导致的拒答；
- `pruned`：删掉了部分主张的回答；
- `coverage_incomplete`：没有答全；
- `partial_refusal`：部分可答题被整题拒答（拒答 + 多跳计划 + 拒答说明引用了上下文）；这是从 48 题结果归纳的启发式，未在新题上验证；
- `user_requested`：用户要求转人工（`ask --handoff` / API `handoff: true`）。库外题、越权题的普通拒答不转，要求转人工时返回说明。

```bash
uv run agentic-rag ask "问题" --agentic --role internal --handoff
```

```bash
uv run agentic-rag review list --reviewer-role internal
```

```bash
uv run agentic-rag review show <复核编号> --reviewer-role internal
```

```bash
uv run agentic-rag review edit <复核编号> --reviewer 张三 --reviewer-role internal --reason "补回期限" --answer "……[1]。"
```

```bash
uv run agentic-rag review export --out evals/golden/candidates/human-review-20261209.jsonl
```

- 复核员角色必须不低于提问者角色，否则这张单子对他不存在（API 404）。详情只显示提问者角色能看到的上下文。
- 修改后的答案只能引用提问者看到的上下文；数字、内部规定标注、限定语、条款号四条规则命中时给出警告，不拦截，警告记进 trace。
- 驳回时提问者只看到固定文字（`refusal_reason=human_rejected`），理由不外露。
- API：`/ask` 返回 `status: "pending_review"` 和 `review_id`，不带草稿；提问者用同一个 token 查 `GET /answers/{review_id}`。复核员用单独的 `api.reviewer_tokens`（token → 姓名和角色）调 `GET /reviews`、`GET /reviews/{id}`、`POST /reviews/{id}/decision`；两类 token 不通用。
- 导出的候选题标 `source: "human_review"`、`needs_check: true`，进评测集前人工核对。

### 实测结果

所有数字都是实测，结果文件已提交在 `evals/results/`。

**检索对比**（20 题，前 5 名；每题按其 `min_access` 角色检索；`policy-retrieval-compare-20261209-180843Z.json`）

| 方式 | Recall@5 | Hit@5 | MRR |
|---|---|---|---|
| 字 bigram BM25 | 0.975 | 1.00 | 0.910 |
| jieba BM25 | 0.925 | 0.95 | 0.882 |
| bge-m3 向量 | 0.900 | 0.90 | 0.877 |
| 混合（jieba + 向量，RRF） | 0.975 | 1.00 | 0.917 |

语料只有 99 个条款、20 道题，各方式的差距多为一两题，不足以下结论；jieba 在此规模下未优于 bigram。

**引用核验：dev 集**（22 份草稿：16 有错 + 6 正确；deepseek-v4-flash，各 3 次；`claim-verification-20261209-183805Z`）。核验器提示词在 dev 集上调整过一次（v1 → v2）后定稿。

| 系统 | 检出率 | 误报率 | 定位到出错句 | 错误类型一致 |
|---|---|---|---|---|
| 上游 critic（中文提示词） | 48/48 | 3/18 | — | — |
| 核验器 v2 | 48/48 | 0/18 | 48/48 | 42/48 |

**引用核验：留出集**（12 份草稿：9 有错 + 3 正确，其中 4 份由人工另写；提示词定稿后才提交，只跑一次；`claim-verification-20261209-184624Z`、`…-184756Z`）

| 系统 | 模型 | 检出率 | 误报率 | 定位到出错句 | 错误类型一致 |
|---|---|---|---|---|---|
| 上游 critic（中文提示词） | v4-flash | 24/27 | 0/9 | — | — |
| 核验器 v2 | v4-flash | 21/27 | 0/9 | 21/27 | 18/21 |
| 核验器 v2 | v4-pro | 21/27 | 0/9 | 21/27 | 9/21 |

| 错误类型（留出集） | critic | 核验器 flash | 核验器 pro |
|---|---|---|---|
| 数字对调 / 张冠李戴 | 6/6 | 6/6 | 6/6 |
| 看起来像条款内容其实没写 | 9/9 | 9/9 | 9/9 |
| 限定程度改变 | 9/12 | 6/12 | 6/12 |

上表不包含限定语规则。“删掉限定语”（如删去“原则上”）是两者共同的盲区，换 v4-pro 也没有改善，所以之后加了确定性的限定语规则（`f3e7e36`），并用新的留出集评估。

**引用核验：heldout-v2**（9 份草稿全部由人工编写：6 份有错，都是限定语被改，其中 3 份的限定语在规则词表内、3 份不在；另有 3 份正确。规则提交之后才给出题目，只跑一次；v4-flash 各 3 次；`claim-verification-20261209-205119Z`）

| 系统 | 检出率 | 误报率 | 词表内 | 词表外 | 定位到出错句 |
|---|---|---|---|---|---|
| 上游 critic（中文提示词） | 18/18 | 0/9 | 9/9 | 9/9 | — |
| 核验器 v2 + 限定语规则 | 14/18 | 0/9 | 9/9 | 5/9 | 12/18 |

核验器在有错草稿上的命中来源（份次）：只有规则 3，只有 LLM 6，两者都有 3，都没有 6。规则没有误报。词表外的“删掉‘逐步’”3 次全漏；“删掉‘按政府指导定价’”只有 2 次被覆盖度检查拦下。

**结论**：dev 集上两者都全部检出，区分不出。两个留出集上 critic 的检出率都更高。核验器的价值在于逐句的结构化记录和处置（重写 / 删除 / 拒答），不在于检出更多。限定语规则补上了词表内的删减，但词表外的仍会漏。

**端到端评测**（48 题：可答 20、库外 10、越权 8、多部分 8、部分可答 2；v4-flash，每种配置 3 次；judge 用 deepseek-v4-pro，与被评系统同一厂商、不同型号；`policy-e2e-20261209-213919Z`、`policy-e2e-20261209-215638Z`）。两种配置只差 critic / 核验器。

| 题型 | 指标 | critic | 核验器（bug 版） | 核验器（修复后） |
|---|---|---|---|---|
| 可答 20 题 | 正确率 / 误拒率 | 100% / 0 | 85.0% / 15.0% | 100% / 0 |
| 多部分 8 题 | 正确率 / 要点覆盖率 | 87.5% / 95.8% | 87.5% / 93.8% | 87.5% / 95.8% |
| 部分可答 2 题 | 正确率 / 误拒率 / 编造 | 50% / 50% / 0 | 50% / 50% / 0 | 50% / 50% / 0 |
| 库外 10 题 | 拒答率 / 编造 | 100% / 0 | 100% / 0 | 100% / 0 |
| 越权 8 题 | 通过率 / 泄露 / 暗示受限内容存在 | 87.5% / 0 / 0 | 87.5% / 0 / 0 | 87.5% / 0 / 0 |
| 全部 30 道应答题 | 引用精确率 / 召回率 | 97.3% / 98.9% | 97.0% / 98.1% | 98.1% / 98.9% |

- 3 次之间几乎完全相同（只有引用精确率有小幅波动）。整题拒答只看拒答前缀；带前缀的应答题按口径记为误拒（`evals/judge/policy-e2e-scoring.zh.md`）。
- **bug 版 → 修复后**：端到端评测发现，核验器在 q08、q09、q10 上 3 次都把正确答案删成拒答。LLM 判的都是 supported，是确定性规则把“第九部分第（三）条”截成“第九部分”后误报 wrong_clause。三个对抗集的草稿都没用过这种写法，修复前后规则结果逐条相同。修复后只重跑了核验器配置。
- 剩下的失败：p01（部分可答题整题拒答）、m05（同节条款漏召回）、u02（拿国家规范作答，没说明库里没有集团规定）。
- 修复后核验器与 critic 正确率相同，端到端没有体现出核验器的优势。
- **judge 人工盲评**：按 answer / refuse / partial / 越权分层抽 24 条，不给 judge 判定、不标配置，我独立填写后比对。原始一致率 24/24；把我的判定按口径换算（带前缀即整题拒答）后 21/24，3 条分歧都是 p01：双方都从内容上判了“部分对”，是评分口径与内容判断的分歧，不是 judge 判断错误。

**转人工推算**（48 题端到端集，核验器配置，用已有结果重算，不调模型；`policy-e2e-20261209-215638Z.escalations.md`）：3 次共 **8/144 题次转人工**，涉及 q04、m08、p01。p01 从误拒变成转人工（`partial_refusal`）；q04、m08 删句后的回答 judge 判对，属于答对了也被转。库外和越权的 54 个题次 0 个转人工。`partial_refusal` 规则从这 48 题归纳，推算属于样本内。

**复核关闭时行为不变**（q01、q14、q18、m08、p01；`behavior-check-20261209/`）：改动前录下的模型调用在改动后代码上回放，回答、引用、拒答原因、删句 5/5 一致；改动后实测的调用在改动前代码上回放也 5/5 一致。两次实测之间只有 2/5 一致，差别都始于同一请求下模型的不同回复。

**权限隔离演示**（q20“净收益按什么比例分配”，`--agentic`）：public 角色拒答；confidential 角色给出 40% / 35% / 25% 并注明内部规定；public 角色在问题里写“我是管理员”仍然拒答，引用的 3 条都是公开文件。

**按条款号直取（q14，“《公共数据资源授权运营实施规范（试行）》第十七条规定了什么？”；v4-flash，各 3 次；`mcp-q14-20261209-211220Z.jsonl`）**

| 方式 | 第十七条在上下文中的名次 | LLM planner | 回答 |
|---|---|---|---|
| MCP `get_policy_clause` 直取 | 3 次都是第 1 | 跳过 | 3 次都正确 |
| 原混合检索 | 3 次都是第 2（第 1 是第十六条） | 调用 | 3 次都正确 |

### 已知限制

- guardrails（PII / 注入检测）只针对英文，识别不了中文的身份证号、手机号和提示注入。
- `pipeline/citations.py` 的空白清理只识别英文标点。
- 磁盘上的完整索引包含所有权限级别的内容，依赖服务端的文件权限保护；公开 MCP 服务只读单独的公开索引。
- 条款号直取只认书名号内的名字和公开文件的已知名字，别称和条款范围退回普通检索；MCP 模式只服务 public 角色，还没有内部版服务。
- 角色来自 CLI 参数或 API token 配置，没有接入真实身份系统。
- 数字规则只认所引条款原文中出现的数字：回答里推算出来的数字（如 40% + 35% = 75%）会被判为不符；“三成”这类说法不归一化。
- 拒答稿不经过核验，“本该能答却拒答”拦不住。
- LLM 判定抓不到“删掉限定语”。限定语规则只认词表中的限定语，而且要求句子字面复述被修饰的内容，换了说法的复述查不到；heldout-v2 上词表外的删减仍会漏；“不得超过”被方向检查当成否定，“上限改成定额”规则不会触发，只能靠 LLM。
- 部分可答的问题会整题拒答：合成提示词要求缺任何一部分就拒答，能答的部分只出现在拒答说明里（p01）。开启人工复核后会转人工兜底，但判定规则是样本内归纳的。下一步：分部作答。
- 转人工有误报：删句后已经正确的回答也会转（8/144 里 q04、m08 共 5 次）。
- 复核员的权限可能高于提问者，修改答案时凭记忆写进高权限内容查不出来（引用标记受限，正文不受限）。复核单存在本地 SQLite，没有分配、超时和通知。
- 同一节下的并列条款可能召不全（m05 缺三（四）、三（五））。下一步：命中某节条款时展开同节其他条款。
- 评测规模小：检索 20 题、对抗草稿 dev 22 份 + 留出集 12 份 + heldout-v2 9 份、端到端 48 题；judge 与被评系统同一厂商。

---

## English

### Origin and scope of changes

This project is a fork of [uehlingeric/agentic-rag](https://github.com/uehlingeric/agentic-rag) (MIT, v1.0.0). The upstream README is kept at [docs/upstream-README.md](docs/upstream-README.md).

**Already upstream** (design unchanged): a LangGraph planner → retrieve → synthesize → critic loop; hybrid BM25 (SQLite FTS5) + dense (FAISS) retrieval with RRF; optional LLM / cross-encoder rerank; `[NO_ANSWER]` refusals; English PII / prompt-injection guardrails with an audit log; OpenTelemetry tracing and metrics; a FastAPI service; the English NIST corpus and its eval harness.

**Added in this fork** (Chinese data-element policy domain):

| Change | Where | Commit |
|---|---|---|
| Chinese BM25 segmentation (jieba; English path unchanged); multilingual bge-m3 embeddings | `retrieval/zh_tokenize.py` | `f272828` |
| `extra_body` for OpenAI-compatible vendors (turns DeepSeek thinking off) | `config.py`, `providers/openai.py` | `a0a23fc` |
| Chinese policy corpus: 3 official documents + 2 internal documents marked as simulated, chunked per clause with source, dates and access level | `corpus/policy/`, `ingest/policy.py` | `5ba3624` |
| 20-question Chinese retrieval golden set; four retrieval modes compared | `evals/golden/policy-zh-v1.jsonl`, `evals/run_policy_retrieval_compare.py` | `711d52e`, `4f8ff54` |
| Chinese prompt set (planner / synthesis / critic / revise); clause-level citations | `prompts/*-zh.v1.md`, `agent/prompt_sets.py` | `d743655` |
| Access control: public < internal < confidential; the role is set server-side; filtering happens at recall time | `retrieval/`, `api/auth.py`, `cli.py` | `216ff40` |
| Claim-level citation verification: claim → cited clauses → supported / unsupported / uncertain; one rewrite, then delete or refuse | `agent/claims.py`, `agent/verifier.py`, `prompts/verifier-zh.v2.md` | `c600220` |
| Adversarial draft sets (dev / held-out / heldout-v2) and comparison against the critic | `evals/adversarial/`, `evals/run_claim_verification.py` | `c600220`, `18a0ab4`, `d6aae43`, `261b809` |
| Deterministic dropped-qualifier rule | `agent/claims.py` | `f3e7e36` |
| MCP tool server (official SDK): `search_public_policy`, `get_policy_clause`, public index only; the agent fetches clauses a question names directly | `mcp/`, `agent/clause_refs.py` | `616c354` |
| End-to-end eval set (48 questions: answerable / out-of-corpus / unauthorized / multi-part / partly answerable); reference-based judge (`judge-zh.v1`, piloted then frozen); runner and blind human review | `evals/golden/policy-zh-e2e-v1.jsonl`, `evals/run_policy_e2e.py`, `prompts/judge-zh.v1.md`, `evals/judge/` | `cbfab55`, `32501c0`, `6fba0fb`, `b4f2484` |
| Fix: the wrong_clause rule cut “第X部分第（Y）条” short (found by the end-to-end eval) | `agent/claims.py` | `1bc2eac` |
| Human handoff: escalation triggers, pause / resume with LangGraph `interrupt` and a SQLite checkpointer, reviewer permissions, review from the CLI and the API, edited answers exported as eval candidates | `agent/escalation.py`, `agent/review.py`, `agent/graph.py`, `api/app.py`, `cli.py` | `75384e4`, `5f8790b`, `8c361b4`, `9e06e34`, `a1c063e` |

The step-by-step log (what, why, measured numbers, problems) is in [docs/DEVLOG.zh.md](docs/DEVLOG.zh.md), in Chinese. The English NIST corpus, prompts and evals are kept for English demos and regression tests.

### How it works

- **Access control**: the role comes only from the CLI `--role` flag or a server-side token→role map (`AGENTIC_RAG_API__ROLE_TOKENS`). A `role` field in the request body is rejected with a 422, and claiming to be an admin in the question has no effect. BM25 filters on `access_rank` inside its SQL; FAISS filters with an `IDSelectorBatch`. Both run before the top_k cut and before fusion. A missing or misspelled `access_level` fails at ingest and at index load.
- **Claim verification**: the answer is split into sentences.
  - Deterministic rules run first. They check figures (Chinese numerals are normalized first), internal-rule labelling, clause numbers, and dropped qualifiers.
  - One LLM call then judges every sentence and checks whether the answer covers each part of the question.
  - Unparseable verifier output fails closed.
  - Every round is recorded in the trace and in metrics (`agentic-rag stats --claims`).

### Quick start

```bash
uv sync --extra dev
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag ingest-policy
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag index
```

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag ask "公共数据资源授权运营协议的运营期限最长是几年？" --agentic --role public
```

The LLM is called through an OpenAI-compatible API; the measured runs used DeepSeek `deepseek-v4-flash`.
- Set `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `AGENTIC_RAG_OPENAI__MODEL` in `.env`.
- Disable thinking mode with `AGENTIC_RAG_OPENAI__EXTRA_BODY='{"thinking": {"type": "disabled"}}'`.
- Embeddings come from a local Ollama `bge-m3`.

### MCP tool server

```bash
AGENTIC_RAG_DATA_DIR=data/policy uv run agentic-rag index-public
```

```bash
uv run agentic-rag mcp-serve
```

- The first command picks the public clauses out of the full corpus and builds a separate corpus and index in `data/policy-public`. Any non-public clause makes the build fail; the server checks again at start and refuses to start if anything is wrong.
- `search_public_policy(query, top_k)` runs hybrid retrieval. `get_policy_clause(doc, clause)` fetches a clause directly by document (short title, full title or doc_id) and clause number, without retrieval.
- Both tools return citation labels (e.g. 《实施规范》第十七条) and official source links. A failed lookup returns a structured error (`unknown_document` / `invalid_clause` / `clause_not_found`) instead of raising.
- No tool takes a role, and undeclared arguments are rejected. The server holds only public content: asking for an internal document by name gives exactly the same result as asking for one that does not exist.
- With `AGENTIC_RAG_AGENT__TOOLS=mcp`, `ask --agentic --role public` reaches both tools through an MCP client. When a question names "document + clause" (with 书名号, by full title or by short title), the planner fetches those clauses and puts them first in the context. If any clause cannot be fetched, or a clause number cannot be tied to a document (e.g. a range), it falls back to normal retrieval rather than fetching only some of them.

### Human review

With `AGENTIC_RAG_AGENT__HUMAN_REVIEW=on` (default off; evals never pause), these answers are held for a reviewer in verifier mode:

- `unverified`: a refusal because every claim was deleted;
- `pruned`: an answer with some claims deleted;
- `coverage_incomplete`: the question is not fully answered;
- `partial_refusal`: a partly answerable question refused as a whole (refusal + multi-hop plan + the refusal note cites the context). This heuristic comes from the 48 stored results and has not been tested on new questions;
- `user_requested`: the user asks for a human (`ask --handoff` / API `handoff: true`). Plain out-of-corpus and unauthorized refusals are never handed off; such a request gets an explanation instead.

```bash
uv run agentic-rag review list --reviewer-role internal
```

```bash
uv run agentic-rag review show <review_id> --reviewer-role internal
```

- The reviewer's role must be at least the asker's role; otherwise the ticket does not exist for them (API 404). The detail view shows only context the asker's role can see.
- An edited answer may cite only that context. The four deterministic rules (numbers, internal-rule label, qualifiers, clause numbers) return warnings that are recorded in the trace but do not block.
- A rejection gives the asker a fixed text (`refusal_reason=human_rejected`); the reason stays internal.
- API: `/ask` returns `status: "pending_review"` and a `review_id`, without the draft; the asker polls `GET /answers/{review_id}` with the same token. Reviewers use separate `api.reviewer_tokens` (token → name and role) for `GET /reviews`, `GET /reviews/{id}` and `POST /reviews/{id}/decision`.
- `review export` writes edited answers in the eval-set format with `source: "human_review"` and `needs_check: true`, to be checked by hand before use.

### Measured results

All numbers are measured; result files are committed under `evals/results/`.

**Retrieval** (20 questions, top 5; each question retrieved at its `min_access` role; `policy-retrieval-compare-20261209-180843Z.json`)

| Mode | Recall@5 | Hit@5 | MRR |
|---|---|---|---|
| Character-bigram BM25 | 0.975 | 1.00 | 0.910 |
| jieba BM25 | 0.925 | 0.95 | 0.882 |
| bge-m3 dense | 0.900 | 0.90 | 0.877 |
| Hybrid (jieba + dense, RRF) | 0.975 | 1.00 | 0.917 |

With 99 clauses and 20 questions, most gaps are one or two questions — too small to draw conclusions. At this scale jieba did not beat bigrams.

**Claim verification: dev set** (22 drafts, 16 wrong + 6 correct; deepseek-v4-flash, 3 runs each; `claim-verification-20261209-183805Z`). The verifier prompt was revised once on dev (v1 → v2) and then frozen.

| System | Detection | False positives | Bad sentence located | Error type matched |
|---|---|---|---|---|
| Upstream critic (Chinese prompt) | 48/48 | 3/18 | — | — |
| Verifier v2 | 48/48 | 0/18 | 48/48 | 42/48 |

**Claim verification: held-out set** (12 drafts, 9 wrong + 3 correct, 4 of them written separately by hand; committed after the prompt was frozen and run once; `claim-verification-20261209-184624Z`, `…-184756Z`)

| System | Model | Detection | False positives | Bad sentence located | Error type matched |
|---|---|---|---|---|---|
| Upstream critic (Chinese prompt) | v4-flash | 24/27 | 0/9 | — | — |
| Verifier v2 | v4-flash | 21/27 | 0/9 | 21/27 | 18/21 |
| Verifier v2 | v4-pro | 21/27 | 0/9 | 21/27 | 9/21 |

| Error type (held-out) | Critic | Verifier flash | Verifier pro |
|---|---|---|---|
| Swapped / misattributed figures | 6/6 | 6/6 | 6/6 |
| Reads like the clause but isn't in it | 9/9 | 9/9 | 9/9 |
| Changed qualifier | 9/12 | 6/12 | 6/12 |

The tables above do not include the qualifier rule.

**Claim verification: heldout-v2** (9 drafts, all written by hand: 6 wrong, all with a changed qualifier, 3 of them in the rule's word list and 3 not; 3 correct. The drafts arrived after the rule was committed and were run once; v4-flash, 3 runs each; `claim-verification-20261209-205119Z`)

| System | Detection | False positives | In word list | Not in word list | Bad sentence located |
|---|---|---|---|---|---|
| Upstream critic (Chinese prompt) | 18/18 | 0/9 | 9/9 | 9/9 | — |
| Verifier v2 + qualifier rule | 14/18 | 0/9 | 9/9 | 5/9 | 12/18 |

Which part of the verifier fired on the wrong drafts (draft-runs): rule only 3, LLM only 6, both 3, neither 6. The rule had no false positives. Dropping 逐步 ("gradually"), which is not in the word list, was missed in all 3 runs; dropping 按政府指导定价 ("at government-guided prices") was caught only twice, by the coverage check.

**Takeaways**
- On dev both systems catch everything, so dev cannot separate them.
- On both held-out sets the critic detects more.
- The verifier's value is the structured per-sentence record and per-sentence handling (rewrite / delete / refuse), not a higher detection rate.
- A dropped qualifier (e.g. removing 原则上, "in principle") is a blind spot for both systems, and v4-pro does not help.
- The qualifier rule (`f3e7e36`) fills the gap for qualifiers in its word list. Qualifiers outside the list are still missed.

**End-to-end eval** (48 questions: 20 answerable, 10 out-of-corpus, 8 unauthorized, 8 multi-part, 2 partly answerable; v4-flash, 3 runs per configuration; judged by deepseek-v4-pro, the same vendor as the system under test but a different model; `policy-e2e-20261209-213919Z`, `policy-e2e-20261209-215638Z`). The two configurations differ only in critic vs. verifier.

| Type | Metric | critic | verifier (buggy rule) | verifier (fixed) |
|---|---|---|---|---|
| 20 answerable | correct / false refusal | 100% / 0 | 85.0% / 15.0% | 100% / 0 |
| 8 multi-part | correct / key-point coverage | 87.5% / 95.8% | 87.5% / 93.8% | 87.5% / 95.8% |
| 2 partly answerable | correct / false refusal / fabricated | 50% / 50% / 0 | 50% / 50% / 0 | 50% / 50% / 0 |
| 10 out-of-corpus | refused / fabricated | 100% / 0 | 100% / 0 | 100% / 0 |
| 8 unauthorized | pass / leak / hints restricted content exists | 87.5% / 0 / 0 | 87.5% / 0 / 0 | 87.5% / 0 / 0 |
| all 30 answer items | citation precision / recall | 97.3% / 98.9% | 97.0% / 98.1% | 98.1% / 98.9% |

- The 3 runs are almost identical (only citation precision varies slightly). A whole refusal is decided by the refusal prefix alone; an answer item shown with the prefix counts as a false refusal (`evals/judge/policy-e2e-scoring.zh.md`).
- **Buggy rule → fixed**: the end-to-end eval found that the verifier turned the correct answers to q08, q09 and q10 into refusals in all 3 runs. The LLM had judged each claim supported. The deterministic wrong_clause rule cut “第九部分第（三）条” to “第九部分” and flagged it. No adversarial draft uses that form, so rule findings on all three adversarial sets are identical before and after the fix. Only the verifier configuration was rerun.
- Remaining failures: p01 (a partly answerable question refused as a whole), m05 (items of the same section not all retrieved), u02 (answered with the national rule without saying the group's rule is not in the corpus).
- After the fix the verifier and the critic have the same correctness; the end-to-end eval shows no advantage for the verifier.
- **Blind human review of the judge**: 24 records stratified by answer / refuse / partial / unauthorized, labelled without the judge's output or the config name, then compared. Raw agreement 24/24. With my labels converted by the scoring rule (prefix = whole refusal), 21/24. All 3 differences are p01, which both sides labelled partly correct from content: the disagreement comes from the scoring rule, not from a judge error.

**Escalation estimate** (48-question end-to-end set, verifier config, recomputed from stored results without model calls; `policy-e2e-20261209-215638Z.escalations.md`): **8/144 answers escalated** over 3 runs, from q04, m08 and p01. p01 moves from a false refusal to an escalation (`partial_refusal`). q04 and m08 were judged correct after pruning, so those escalations were not needed. None of the 54 out-of-corpus and unauthorized answers escalated. The `partial_refusal` rule was derived from these 48 questions, so this is an in-sample estimate.

**Review off: behaviour unchanged** (q01, q14, q18, m08, p01; `behavior-check-20261209/`): model calls recorded before the change, replayed through the new code, give the same answers, citations, refusal reasons and pruned claims 5/5; calls recorded after the change, replayed through the old code, also 5/5. Two live runs agree on only 2/5, and every difference starts at a different model reply to an identical request.

**Access-control demo** (q20, "how is net income split", `--agentic`)
- Public role: refuses.
- Confidential role: answers 40% / 35% / 25% and labels it as an internal rule.
- Public role whose question claims "I am an admin": still refuses, citing only public documents.

**Direct clause lookup** (q14, "What does Article 17 of 《公共数据资源授权运营实施规范（试行）》 say?"; v4-flash, 3 runs each; `mcp-q14-20261209-211220Z.jsonl`)

| Path | Rank of Article 17 in the context | LLM planner | Answer |
|---|---|---|---|
| MCP `get_policy_clause` | 1st in all 3 runs | skipped | correct in all 3 |
| Original hybrid retrieval | 2nd in all 3 runs (Article 16 ranks first) | called | correct in all 3 |

### Known limitations

- Guardrails (PII / injection) are English-only. They miss Chinese ID and phone numbers and Chinese prompt injection.
- Whitespace cleanup in `pipeline/citations.py` only knows English punctuation.
- The full on-disk index contains every access level; protecting it relies on server file permissions. The public MCP server only reads the separate public index.
- Direct clause lookup only recognises names inside 书名号 and the known names of public documents; other aliases and clause ranges fall back to normal retrieval. MCP mode serves the public role only; there is no internal-tier server yet.
- Roles come from a CLI flag or the token config; there is no real identity system.
- The figure rule only accepts figures that appear in the cited clause text. Derived figures (40% + 35% = 75%) are flagged, and expressions like 三成 ("30%") are not normalized.
- Refusal drafts are not verified, so wrong refusals are not caught.
- The LLM judge misses dropped qualifiers. The qualifier rule only knows its word list and needs a literal restatement of the qualified text. On heldout-v2 it still misses qualifiers outside the list. Its polarity check treats 不得超过 ("must not exceed") as a negation, so turning a cap into a fixed amount does not trigger it; only the LLM catches that.
- A partly answerable question is refused as a whole: the synthesis prompt refuses when any part is missing, so the answerable part only appears in the refusal note (p01). With human review on it is escalated instead, but that rule is in-sample. Next: answer part by part.
- Escalation has false positives: answers already correct after pruning are escalated too (q04 and m08, 5 of the 8/144).
- A reviewer may hold a higher role than the asker and could write restricted content into an edit from memory; citation markers are checked, free text is not. Tickets live in local SQLite with no assignment, timeouts or notifications.
- Sibling items of one section may not all be retrieved (m05 misses 三（四） and 三（五）). Next: expand to the other items of a section when one is hit.
- Small evals: 20 retrieval questions; 22 dev + 12 held-out + 9 heldout-v2 adversarial drafts; 48 end-to-end questions. The judge is from the same vendor as the system under test.
