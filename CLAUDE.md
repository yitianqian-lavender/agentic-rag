# 项目说明（给 Claude Code）

## 这是什么
基于开源项目 uehlingeric/agentic-rag（MIT，v1.0.0）改造的**数据要素政策问答智能体**。
目标岗位：国家数据集团「智能体开发工程师」（JD 重点：引用溯源、无答案识别、权限过滤、工具协议/MCP、Trace 与失败归因）。
同时投美国岗位，所以保持中英双语：中文政策语料为主线，上游 NIST 英文语料保留作英文演示和回归测试。

## 已定的决策
- LLM：DeepSeek API（`deepseek-v4-flash`），经 OpenAI 兼容接口；`.env` 里设 `OPENAI_BASE_URL`，并用 `AGENTIC_RAG_OPENAI__EXTRA_BODY='{"thinking": {"type": "disabled"}}'` 关闭思考模式（否则思考吃掉 max_tokens，答案被截断）。
- 向量模型：本地 Ollama `bge-m3`（多语言）。
- 分支：`policy-agent`，从 `v1.0.0` 开出；`origin` 是我的 fork，`upstream` 是原作者仓库。
- 简历写法：“基于开源 Agentic RAG 系统，新增中文政策检索、权限隔离及逐条引用核验，并建立评测集”。必须区分上游已有功能和我做的改动。

## 已完成
1. BM25 中文分词（`retrieval/zh_tokenize.py`，jieba；英文路径不变）+ 13 个测试
2. 核心流程中文导读：`docs/notes/code-walkthrough.zh.md`（先读这个了解架构）
3. `openai.extra_body` 设置 + 3 个测试

## 接下来的顺序
1. 语料：3 份官方文件（“数据二十条”、数据产业指导意见、公共数据授权运营实施规范）+ 2 份明确标注“模拟”的内部文档。按“第X条”切分，保留标题、来源链接、发布日期、条款号、权限级别，输出现有 `chunks.jsonl` 格式。上游 `ingest/` 是为 NIST PDF 写的，不要只替换下载地址。
2. 中文提示词：planner / agent-synthesis / critic / agent-revise 都写死了 NIST 英文，新增中文版本并按语料选择。
3. 权限隔离：角色由服务端决定，不接受问题文本自报；过滤在融合之前做，不能取 top_k 后再筛。加自动测试。
4. 逐条引用核验：“主张—引用条款—支持/不支持/不确定”结构化记录；不支持时最多重写一次，仍不通过则删去该主张或拒答。注意上游 critic 会跳过拒答稿，错误拒答目前拦不住。
5. 评测集约 60 题（可答 / 库外 / 跨文件 / 越权），我人工确认标准答案。只填实测数字。
6. MCP 服务：`search_public_policy`、`get_policy_clause`，工具参数里不能出现角色。
7. 第 1–4 步完成就投递，评测和 MCP 之后补。

## 协作方式
- 用中文跟我说明每一处改动的原因和位置：面试要能讲清楚，我需要真正理解代码。
- 每次改动后跑 `uv run pytest -q`、`uv run ruff check src tests`、`uv run mypy`。
- 不要提交 `.env`，不要把密钥写进任何文件或输出。
- 提交说明和 PR 描述里不加 `Co-Authored-By`、`Claude-Session` 等共同作者 / 署名行（用户级设置 `~/.claude/settings.json` 已关闭 attribution）。
- 每完成一步，在 `docs/DEVLOG.zh.md` 按现有格式追加一节（做了什么、为什么、实测结果、问题与修复、提交号），只写实测数字；“已知限制”有变化时同步更新。
- 已知的上游限制：guardrails（PII / 注入检测）只针对英文；`pipeline/citations.py` 的清理正则只认英文标点。
