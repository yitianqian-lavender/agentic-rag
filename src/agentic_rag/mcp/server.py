"""Public policy MCP server: ``search_public_policy`` and ``get_policy_clause``.

Run with ``agentic-rag mcp-serve`` (stdio). The server's tier is fixed by its
configuration (``mcp.tier``, only "public" exists) and it loads a public-only
data dir (``mcp.data_dir``, built by ``agentic-rag index-public``); start-up
fails closed if that directory holds anything non-public. No tool takes a
role: a caller sees exactly what this server holds. An internal tier would be
a separate server process with its own data dir and tool names.

Also exposes ``policy://documents`` (JSON list of the documents and the names
``get_policy_clause`` accepts), which the agent uses to recognise clause
references in a question.
"""


# No `from __future__ import annotations`: the SDK evaluates the tool
# signatures, and get_policy_clause's description uses a local variable.

import json
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from agentic_rag.mcp.catalog import PolicyCatalog, to_record
from agentic_rag.mcp.public_index import load_public_corpus
from agentic_rag.mcp.schemas import (
    QUERY_MAX_CHARS,
    TOP_K_MAX,
    ClauseResult,
    SearchHit,
    SearchResult,
)
from agentic_rag.pipeline.pipeline import SupportsRetrieve
from agentic_rag.retrieval.base import RetrievalMode

DOCUMENTS_URI = "policy://documents"
SEARCH_TOOL = "search_public_policy"
CLAUSE_TOOL = "get_policy_clause"


class StrictMCPServer(MCPServer):
    """MCPServer whose tools reject arguments they do not declare.

    The SDK's argument model ignores unknown keys, so ``{"role": "admin"}``
    would be accepted silently. Here the input schemas say
    ``additionalProperties: false`` and a call carrying any undeclared
    argument is refused before the tool runs.
    """

    async def list_tools(self) -> list[Any]:
        tools = await super().list_tools()
        for tool in tools:
            tool.input_schema["additionalProperties"] = False
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        tool = self._tool_manager.get_tool(name)
        if tool is not None:
            unknown = sorted(set(arguments) - set(tool.parameters.get("properties", {})))
            if unknown:
                raise ToolError(f"Unknown argument(s) for {name}: {', '.join(unknown)}")
        return await super().call_tool(name, arguments, context)


def build_server(
    rows: list[dict[str, Any]],
    retriever: SupportsRetrieve,
    *,
    tier: str = "public",
) -> StrictMCPServer:
    """Server over already-verified public ``rows`` and a retriever on the same index."""
    if tier != "public":  # pragma: no cover - Literal in settings; defence in depth
        raise ValueError(f"unsupported MCP tier: {tier!r}")
    catalog = PolicyCatalog(rows)
    by_id = {r["chunk_id"]: r for r in rows}
    names = "；".join(
        f"《{d.short_title}》（{d.doc_id}，例：{d.clause_example}）" for d in catalog.documents
    )

    server = StrictMCPServer(
        "agentic-rag-public-policy",
        instructions=(
            "数据要素政策公开文件检索。只包含公开文件；按条款号取原文用 get_policy_clause，"
            "按内容找条款用 search_public_policy。"
        ),
    )

    @server.tool(name=SEARCH_TOOL)
    async def search_public_policy(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=QUERY_MAX_CHARS,
                description="检索问题或关键词（中文或英文）。",
            ),
        ],
        top_k: Annotated[int, Field(ge=1, le=TOP_K_MAX, description="返回条数。")] = 5,
    ) -> SearchResult:
        """在公开政策文件中做混合检索（BM25 + 向量，RRF 融合）。

        返回条款原文、引用标签和来源链接。
        """
        hits = await retriever.retrieve(query, mode=RetrievalMode.HYBRID, top_k=top_k)
        results = [
            SearchHit(
                **to_record(by_id[h.chunk.chunk_id]).model_dump(),
                rank=i + 1,
                score=float(h.score),
            )
            for i, h in enumerate(hits)
            if h.chunk.chunk_id in by_id
        ]
        return SearchResult(query=query, top_k=top_k, results=results)

    @server.tool(name=CLAUSE_TOOL)
    def get_policy_clause(
        doc: Annotated[
            str,
            Field(
                min_length=1,
                max_length=100,
                description=f"文件简称、全称或 doc_id，可带书名号。可查询的文件：{names}。",
            ),
        ],
        clause: Annotated[
            str,
            Field(
                min_length=1,
                max_length=30,
                description="条款号，如“第十七条”“17”“（八）”“二（二）”“第二部分”。",
            ),
        ],
    ) -> ClauseResult:
        """按文件和条款号直接取条款原文（不经过检索）。找不到时返回 found=false 和结构化错误。"""
        return catalog.get(doc, clause)

    @server.resource(DOCUMENTS_URI, name="documents", mime_type="application/json")
    def documents() -> str:
        """公开文件列表及 get_policy_clause 接受的文件名。"""
        return json.dumps([d.model_dump() for d in catalog.documents], ensure_ascii=False, indent=2)

    return server


def server_from_settings() -> StrictMCPServer:
    from agentic_rag.config import get_settings
    from agentic_rag.providers.registry import get_embedding_provider
    from agentic_rag.retrieval.retriever import Retriever

    settings = get_settings()
    data_dir = Path(settings.mcp.data_dir)
    rows = load_public_corpus(data_dir)  # fails closed on any non-public row
    retriever = Retriever.load(
        data_dir / "index",
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    ).for_role("public")
    return build_server(rows, retriever, tier=settings.mcp.tier)


def main() -> None:
    server_from_settings().run("stdio")


if __name__ == "__main__":
    main()
