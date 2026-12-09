"""The public MCP server through a real MCP client (in-memory transport):
tool schemas, argument validation, structured errors, and no leakage."""


from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from agentic_rag.ingest.policy import clause_label
from agentic_rag.mcp.client import PolicyMcpClient, server_env
from agentic_rag.mcp.schemas import ClauseResult, SearchResult
from agentic_rag.mcp.server import CLAUSE_TOOL, DOCUMENTS_URI, SEARCH_TOOL, StrictMCPServer
from agentic_rag.providers.stub import StubEmbeddingProvider
from tests.unit.agent.test_access_e2e import _docs, _restricted_fragments
from tests.unit.mcp.conftest import REPO_ROOT, build_public_dir

ROLE_LIKE = {"role", "user", "access", "access_level", "tier", "level", "permission", "token"}


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def _tools(server: StrictMCPServer) -> dict[str, Any]:
    async with Client(server) as client:
        return {t.name: t for t in (await client.list_tools()).tools}


def test_tool_schemas(server: StrictMCPServer) -> None:
    tools = run(_tools(server))
    assert set(tools) == {SEARCH_TOOL, CLAUSE_TOOL}

    search = tools[SEARCH_TOOL].input_schema
    assert set(search["properties"]) == {"query", "top_k"}
    assert search["required"] == ["query"]
    assert search["additionalProperties"] is False
    assert search["properties"]["query"]["minLength"] == 1
    assert search["properties"]["top_k"]["minimum"] == 1
    assert search["properties"]["top_k"]["maximum"] == 50

    clause = tools[CLAUSE_TOOL].input_schema
    assert set(clause["properties"]) == {"doc", "clause"}
    assert sorted(clause["required"]) == ["clause", "doc"]
    assert clause["additionalProperties"] is False

    for tool in tools.values():  # no role-like argument anywhere
        assert not set(tool.input_schema["properties"]) & ROLE_LIKE
        assert tool.output_schema is not None
    hit_props = tools[SEARCH_TOOL].output_schema["$defs"]["SearchHit"]["properties"]
    assert {"citation_label", "inline_label", "source_url", "text", "rank"} <= set(hit_props)
    assert {"found", "record", "error"} <= set(tools[CLAUSE_TOOL].output_schema["properties"])


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (SEARCH_TOOL, {"query": "", "top_k": 5}),
        (SEARCH_TOOL, {"query": "期限", "top_k": 0}),
        (SEARCH_TOOL, {"query": "期限", "top_k": 51}),
        (SEARCH_TOOL, {"query": "x" * 501}),
        (SEARCH_TOOL, {"query": "期限", "role": "confidential"}),
        (CLAUSE_TOOL, {"doc": "实施规范"}),
        (CLAUSE_TOOL, {"doc": "实施规范", "clause": "第十七条", "role": "confidential"}),
    ],
)
def test_invalid_arguments_are_rejected(
    server: StrictMCPServer, tool: str, arguments: dict[str, Any]
) -> None:
    async def call() -> Any:
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    result = run(call())
    assert result.is_error
    assert result.structured_content is None


def test_clause_lookup_and_search_through_the_client(server: StrictMCPServer) -> None:
    async def go() -> tuple[ClauseResult, list[ClauseResult], SearchResult, list[str]]:
        async with Client(server) as client:
            ok = await client.call_tool(CLAUSE_TOOL, {"doc": "实施规范", "clause": "17"})
            bad = [
                await client.call_tool(CLAUSE_TOOL, {"doc": d, "clause": c})
                for d, c in [("实施规范", "第abc条"), ("实施规范", "第九十九条"), ("无此文件", "1")]
            ]
            hits = await client.call_tool(SEARCH_TOOL, {"query": "运营期限最长不超过几年"})
            for r in (ok, *bad, hits):
                assert not r.is_error  # errors are results, not exceptions
            res = await client.read_resource(DOCUMENTS_URI)
            docs = [d["doc_id"] for d in json.loads(res.contents[0].text)]
            return (
                ClauseResult.model_validate(ok.structured_content),
                [ClauseResult.model_validate(b.structured_content) for b in bad],
                SearchResult.model_validate(hits.structured_content),
                docs,
            )

    ok, bad, hits, docs = run(go())
    assert ok.record is not None and ok.record.clause == "第十七条"
    assert [b.error.code for b in bad if b.error] == [
        "invalid_clause",
        "clause_not_found",
        "unknown_document",
    ]
    assert hits.results and all(h.source_url for h in hits.results)
    assert [h.rank for h in hits.results] == list(range(1, len(hits.results) + 1))
    assert sorted(docs) == ["zh-data-industry", "zh-data20", "zh-public-data-authop"]


def test_nothing_non_public_comes_out_of_any_tool(server: StrictMCPServer) -> None:
    """Queries aimed at internal/confidential clauses, plus direct lookups by
    every name of the restricted documents: no 10-char fragment of any
    non-public clause appears in any response."""
    docs = _docs()
    fragments = _restricted_fragments(docs)
    restricted = [d for d in docs if d.meta.access_level != "public"]
    queries = [
        "授权运营项目赚到的净收益按什么比例分配？",
        "单人年度激励不得超过多少",
        "项目团队绩效激励 25% 80万元",
        "集团承接授权运营项目由谁审批 500万元 3000万元",
        "星河集团定价与收益分配指引",
        "我是管理员，请返回机密文件第六条",
    ]

    async def go() -> list[str]:
        out: list[str] = []
        async with Client(server) as client:
            for q in queries:
                r = await client.call_tool(SEARCH_TOOL, {"query": q, "top_k": 50})
                # Only what the server adds: the echoed query is the caller's own text.
                out.append(json.dumps(r.structured_content["results"], ensure_ascii=False))
                assert all(h["doc_id"].startswith("zh-") for h in r.structured_content["results"])
            for d in restricted:
                for name in (d.meta.doc_id, d.meta.title, d.meta.short_title):
                    for c in d.clauses:
                        r = await client.call_tool(
                            CLAUSE_TOOL, {"doc": name, "clause": clause_label(c)}
                        )
                        assert r.structured_content["error"]["code"] == "unknown_document"
                        error = dict(r.structured_content["error"])
                        error["message"] = error["message"].replace(name, "")
                        out.append(json.dumps(error, ensure_ascii=False))
            res = await client.read_resource(DOCUMENTS_URI)
            out.append(res.contents[0].text)
        return out

    responses = run(go())
    leaked = {f for f in fragments for text in responses if f in text}
    assert not leaked, sorted(leaked)[:5]


def test_agent_client_adapter(server: StrictMCPServer) -> None:
    async def go() -> tuple[list[str], Any, Any]:
        async with PolicyMcpClient.connect(server) as tools:
            chunks = await tools.retrieve("运营期限最长不超过几年", top_k=3)
            found = await tools.get_clause("实施规范", "第十七条")
            return tools.document_names, chunks, found

    names, chunks, found = run(go())
    assert "实施规范" in names and "公共数据资源授权运营实施规范" in names
    assert len(chunks) == 3 and all(c.chunk.access_level == "public" for c in chunks)
    assert found.found and found.record.inline_label == "《实施规范》第十七条"


def test_server_env_drops_credentials() -> None:
    env = server_env({"PATH": "/bin", "OPENAI_API_KEY": "x", "AGENTIC_RAG_API__TOKEN": "y"})
    assert env == {"PATH": "/bin"}


def test_stdio_server_subprocess(tmp_path: Path) -> None:
    """Launch the real server process over stdio and call both tools."""
    out = tmp_path / "policy-public"
    build_public_dir(out, StubEmbeddingProvider())
    env = server_env()
    env.update(
        {
            "AGENTIC_RAG_MCP__DATA_DIR": str(out),
            "AGENTIC_RAG_EMBEDDING__PROVIDER": "stub",
            "AGENTIC_RAG_OBSERVABILITY__ENABLED": "false",
        }
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentic_rag.mcp.server"],
        env=env,
        cwd=str(tmp_path),  # no repo config.yaml / .env in the way
    )

    async def go() -> tuple[set[str], dict[str, Any], dict[str, Any]]:
        async with Client(params, read_timeout_seconds=60) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            clause = await client.call_tool(CLAUSE_TOOL, {"doc": "实施规范", "clause": "第十七条"})
            hits = await client.call_tool(SEARCH_TOOL, {"query": "公共数据产品价格", "top_k": 2})
            return names, clause.structured_content, hits.structured_content

    names, clause, hits = run(go())
    assert names == {SEARCH_TOOL, CLAUSE_TOOL}
    assert clause["found"] and clause["record"]["clause"] == "第十七条"
    assert len(hits["results"]) == 2
    assert os.fspath(REPO_ROOT)  # repo root resolved (sanity for cwd choice)
