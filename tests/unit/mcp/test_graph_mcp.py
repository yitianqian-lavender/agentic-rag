"""The agent graph with the public MCP server: clause references are fetched
with get_policy_clause and pinned first; everything else falls back."""

from __future__ import annotations

import asyncio
from typing import Any

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.config import Settings
from agentic_rag.mcp.client import PolicyMcpClient
from agentic_rag.mcp.server import StrictMCPServer
from agentic_rag.rerank.base import NoopReranker
from tests.unit.agent.test_access_e2e import EchoLLM

Q14 = "《公共数据资源授权运营实施规范（试行）》第十七条规定了什么？"


def ask(server: StrictMCPServer, question: str) -> tuple[Any, EchoLLM, list[dict[str, Any]]]:
    async def go() -> tuple[Any, EchoLLM, list[dict[str, Any]]]:
        llm = EchoLLM()
        async with PolicyMcpClient.connect(server) as tools:
            settings = Settings(agent={"prompt_set": "policy-zh", "tools": "mcp"})
            pipeline = AgenticPipeline(tools, NoopReranker(), llm, settings, tools=tools)
            return await pipeline.ask(question), llm, tools.calls

    return asyncio.run(go())


def _planner(result: Any) -> dict[str, Any]:
    return next(e.payload for e in result.trace if e.node == "planner")


def _context_clauses(result: Any) -> list[str]:
    retrieve = next(e.payload for e in result.trace if e.node == "retrieve")
    return retrieve["context_chunk_ids"]


def _planner_llm_called(llm: EchoLLM) -> bool:
    return any("检索规划器" in m.content[:40] for m in llm.messages)


def test_q14_is_fetched_directly_and_ranked_first(server: StrictMCPServer) -> None:
    result, llm, calls = ask(server, Q14)
    lookup = _planner(result)["clause_lookup"]
    assert lookup["outcome"] == "pinned"
    assert calls[0]["tool"] == "get_policy_clause" and calls[0]["found"]
    assert not _planner_llm_called(llm)
    retrieve = next(e.payload for e in result.trace if e.node == "retrieve")
    assert len(retrieve["pinned_chunk_ids"]) == 1
    assert _context_clauses(result)[0] == retrieve["pinned_chunk_ids"][0]
    assert result.answer.context[0].chunk.clause == "第十七条"


def test_two_clauses_are_both_pinned_in_order(server: StrictMCPServer) -> None:
    result, _, calls = ask(server, "《实施规范》第十七条和第十八条有什么区别？")
    clause_calls = [c for c in calls if c["tool"] == "get_policy_clause"]
    assert [c["arguments"]["clause"] for c in clause_calls] == ["第十七条", "第十八条"]
    chunks = result.answer.context
    assert [c.chunk.clause for c in chunks[:2]] == ["第十七条", "第十八条"]


def test_range_falls_back_to_planner_and_retrieval(server: StrictMCPServer) -> None:
    result, llm, calls = ask(server, "实施规范第十七条至第十九条讲什么？")
    assert _planner(result)["clause_lookup"]["outcome"] == "incomplete_reference"
    assert not [c for c in calls if c["tool"] == "get_policy_clause"]  # nothing fetched
    assert _planner_llm_called(llm)


def test_restricted_title_is_not_found_and_falls_back(server: StrictMCPServer) -> None:
    result, llm, calls = ask(server, "《星河集团定价与收益分配指引（模拟）》第六条是什么？")
    assert _planner(result)["clause_lookup"]["outcome"] == "not_found"
    assert calls[0]["error"] == "unknown_document"
    assert _planner_llm_called(llm)
    assert all(c.chunk.access_level == "public" for c in result.answer.context)


def test_question_without_reference_uses_planner(server: StrictMCPServer) -> None:
    result, llm, calls = ask(server, "数据二十条一共有几条？")
    assert "clause_lookup" not in _planner(result)
    assert _planner_llm_called(llm)
    assert {c["tool"] for c in calls} == {"search_public_policy"}


def test_clauses_from_two_documents_are_both_pinned(server: StrictMCPServer) -> None:
    result, _, calls = ask(server, "《数据二十条》第（四）条和《实施规范》第二十一条有什么关系？")
    clause_calls = [c["arguments"] for c in calls if c["tool"] == "get_policy_clause"]
    assert clause_calls == [
        {"doc": "数据二十条", "clause": "第（四）条"},
        {"doc": "实施规范", "clause": "第二十一条"},
    ]
    first_two = [(c.chunk.doc_id, c.chunk.clause) for c in result.answer.context[:2]]
    assert first_two == [("zh-data20", "（四）"), ("zh-public-data-authop", "第二十一条")]
