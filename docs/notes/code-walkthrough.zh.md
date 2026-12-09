# 核心流程代码导读（agentic 管线）

基于上游 v1.0.0。只讲 `AgenticPipeline.ask()` 这条主线，面试最可能被问到的就是这些。

## 一张图

```
question
  │
  ▼
planner ──► retrieve ──► synthesize ──► critic ──┬─ pass / 已达上限 ──► END
 (拆不拆)    (检索+重排)   (写带[n]的答案)  (挑毛病)  │
                               ▲                 └─ revise 且 revision_count < 2
                               └───────────────────────┘
END 之后（图外）：resolve_citations() 把 [n] 映射到片段，删掉越界编号
```

拒答走捷径：synthesize 输出以 `[NO_ANSWER]` 开头 → `draft_refusal=True` → critic 直接 PASS，不检查。

## 文件对照

| 环节 | 文件 / 函数 | 做什么 |
|---|---|---|
| 组图 | `agent/graph.py` `build_graph()` | 4 个节点、3 条固定边、critic 后 1 条条件边 `route_critic` |
| 入口 | `agent/graph.py` `AgenticPipeline.ask()` | 把真实节点函数绑到 LLM / 检索器上，每次调用重新 compile 一次图；跑完把状态转成 `AgentAnswer` |
| 状态 | `agent/state.py` `AgentState` | LangGraph 的 channel 定义，见下节 |
| 规划 | `agent/planner.py` `plan_query()` | 一次 LLM 调用，判断 DIRECT 还是 MULTI_HOP（拆成 2–4 个子查询）。解析失败就退回 DIRECT，`fallback=True` |
| 检索 | `agent/gather.py` `gather()` | 每个子查询依次：混合检索取候选池 → 重排取 top_k；然后跨子查询去重，按“总预算 ÷ 子查询数”分配上下文 token |
| 混合检索 | `retrieval/retriever.py` `retrieve()` | BM25（`bm25.py`）+ 向量（`dense.py`，FAISS 内积）→ `reciprocal_rank_fusion` |
| 拼上下文 | `pipeline/context.py` `build_context()` | 把片段编号成 `<excerpt id="n" source=...>`，超预算截断（第一个片段总会放进去），并中和片段里的标签，防注入 |
| 生成 | `agent/synthesizer.py` `synthesize_draft()` | 首轮用 `agent-synthesis` 提示词；有 critique 时用 `agent-revise`，把上一稿和问题清单一起喂回去 |
| 拒答识别 | `pipeline/base.py` `scrub_sentinel()` | 开头是 `[NO_ANSWER]` 就算拒答；出现在中间的哨兵（“week-5 failure mode”）只删掉，不算拒答 |
| 批评 | `agent/critic.py` `critique_draft()` | LLM 按 4 类问题检查：未引用的主张、引用不支持、不完整、矛盾；输出 JSON |
| 引用校验 | `pipeline/citations.py` `resolve_citations()` | **只做编号检查**：`[n]` 在 1..N 内就有效，越界的删掉。不看内容 |
| 追踪 | `observability/tracing.py` + 每个节点的 `TraceEvent` | 双轨：OpenTelemetry span（发到 Jaeger），以及状态里累积的 `trace` 元组（`--trace` 输出） |

## AgentState：两类 channel

- **累加型**（`Annotated[..., operator.add]`）：`usage`、`critiques`、`trace`。每个节点只返回自己这一步新增的部分，LangGraph 自动相加。**坑**：节点如果把已有的值原样再返回一遍，就会重复累加。
- **覆盖型**（其余全部）：`plan`、`context`、`draft`、`critique`、`revision_count` 等，后写的覆盖先写的。

`critique`（单数，最新一次）给路由用；`critiques`（复数，全部历史）给最终输出用。

## 循环怎么停

- `route_critic`：`critique.verdict == REVISE` 且 `revision_count < max_revisions`（默认 2）才回到 synthesize，否则结束。
- `revision_count` 由 synthesize 节点自己加一（带 critique 进来时 +1），图本身不强制。所以最多 1 次初稿 + 2 次重写。
- 到上限时 critic 仍说 revise → 照样输出，但 `caveat=True`（带警告发出，而不是继续重写）。

## 值得记住的设计取舍（面试素材）

1. **critic 解析失败时“放行”（fail open → PASS）。**理由：坏掉的 critic 不该浪费付费的重写次数，最差也就退化成普通 RAG。代价是批评形同虚设时你不会知道，只能从 `fallback` 字段看出来。
2. **planner 解析失败退回 DIRECT。**同一个思路：智能体部分出错时，退化成普通 RAG，而不是直接报错。
3. **拒答不进 critic。**理由见 ADR-006：拒答对不对由评测里的拒答正确率来衡量，不靠重写。**副作用：错误拒答（本该能答却拒了）在线上不会被拦下。**
4. **引用编号校验放在图外、最后一步做。**所以 critic 看到的是带越界编号的原稿。
5. **每次调用都重新 compile 图**，为了让节点闭包捕获 `mode`。作者认为编译开销相对一次 LLM 调用可以忽略。

## 你的改动插在哪

| 计划步骤 | 位置 | 备注 |
|---|---|---|
| 2 中文检索 | `retrieval/bm25.py` + `retrieval/zh_tokenize.py` | **已完成**（jieba 分词，13 个测试）；向量模型换成 `bge-m3`，在 `config.yaml` 里 |
| 3 权限隔离 | `retriever.py` 的 `retrieve()` 加参数，或按角色选两套索引；`api/app.py` 决定角色 | 角色必须由服务端决定。过滤要在融合**之前**做，不能拿到 top_k 之后再筛 |
| 4 逐条引用核验 | 新增一个节点或扩展 `critic.py` | 现有 critic 已经有 `unsupported_citation` 这类问题，但它是整篇打分、自由文本。你要做的是结构化的“主张—引用—支持/不支持/不确定”记录，可以单独存起来做统计 |
| 5 评测 | `evals/` | 已有 golden set、LLM-as-judge 和校准，照着格式加中文题 |
| 6 MCP | 新模块，包一层 `Retriever` | 工具参数里不能出现“角色” |

## 计划里没写、但必须改的地方

1. **提示词全是 NIST 专用的英文。**`prompts/planner.v1.md`、`agent-synthesis.v2.md`、`critic.v1.md`、`agent-revise.v1.md` 开头都写死了“NIST security and privacy publications”。要新增中文版本（比如 `*.v3.md`），并在配置里指定版本号。
2. **`citations.py` 的清理正则只认英文标点**（`" ([.!?,;:])"`），对“。”“，”无效。影响很小，但中文答案里删掉越界编号后可能留下多余空格。
3. **guardrails 是为英文 NIST 语料调的**（`guardrails/pii.py`、`injection.py`，NER 用的是 `en_core_web_sm`）。中文的身份证号、手机号它识别不了，中文的提示注入也拦不住。演示版可以先在配置里说明这一限制，不必重写。
4. **切块按 tiktoken 计数**（`ingest/chunk.py`）。中文 token 数和字数不是一回事，`target_tokens: 512` 对应的中文篇幅要实测一下。按条款切的话，这个参数影响不大。

## 面试可能问的

- 为什么用 LangGraph，不用一个 while 循环？→ 状态和路由是显式的：每个节点只返回自己的增量，条件边一眼能看出何时重写；trace 也是自然按节点分开的。
- 混合检索为什么用 RRF，不用分数加权？→ BM25 和余弦分数的量纲不同，RRF 只看排名，不需要调权重。
- critic 和 judge 有什么区别？→ critic 在线上帮答案改进，提示词要求给出可执行的修改意见；judge 在离线评测里打分。两者的提示词是分开的（ADR-007），防止“自己给自己打分”。
- 最多重写几次？到上限怎么办？→ 默认 2 次；到上限还不通过就照样输出，但打上 caveat。
- 拒答怎么识别？中途冒出 `[NO_ANSWER]` 怎么处理？→ 见上面“拒答识别”。
