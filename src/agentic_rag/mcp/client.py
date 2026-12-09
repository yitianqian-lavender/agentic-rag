"""Agent-side client of the public policy MCP server.

``PolicyMcpClient`` speaks MCP (stdio subprocess in production, in-memory in
tests) and adapts the two tools to what the agent needs:

- ``retrieve`` implements the pipeline's ``SupportsRetrieve`` protocol over
  ``search_public_policy``, so ``gather`` is unchanged;
- ``get_clause`` wraps ``get_policy_clause``;
- ``document_names`` (from the ``policy://documents`` resource) lets the
  planner recognise clause references in a question.

The client never sends a role: the server it is connected to decides what
exists. It is only used for the public role (see ``cli.ask``).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from mcp import Client, StdioServerParameters

from agentic_rag.mcp.schemas import TOP_K_MAX, ClauseRecord, ClauseResult, SearchResult
from agentic_rag.mcp.server import CLAUSE_TOOL, DOCUMENTS_URI, SEARCH_TOOL
from agentic_rag.retrieval.base import ChunkRecord, RetrievalMode, ScoredChunk

_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


class McpToolError(RuntimeError):
    """The server reported a tool error (bad arguments, server failure)."""


def server_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the server subprocess, without credentials.

    The server only embeds queries (Ollama) and reads its data dir; it needs
    no LLM or API keys, so none are passed down.
    """
    env = dict(os.environ if environ is None else environ)
    return {k: v for k, v in env.items() if not any(m in k.upper() for m in _SECRET_MARKERS)}


def stdio_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "agentic_rag.mcp.server"],
        env=server_env(),
        cwd=os.getcwd(),
    )


def record_to_chunk(record: ClauseRecord) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=record.chunk_id,
        doc_id=record.doc_id,
        section_id=record.clause,
        section_ids=[record.clause],
        section_path=record.clause,
        heading=f"{record.short_title} {record.clause}",
        page_start=0,
        page_end=0,
        token_count=0,
        text=record.text,
        title=record.title,
        short_title=record.short_title,
        clause=record.clause,
        access_level="public",  # the public server holds nothing else
    )


class PolicyMcpClient:
    def __init__(self, client: Client, document_names: list[str]) -> None:
        self._client = client
        self.document_names = document_names
        self.calls: list[dict[str, Any]] = []  # tool-call log, for traces and tests

    @classmethod
    @asynccontextmanager
    async def connect(cls, server: Any = None) -> AsyncIterator[PolicyMcpClient]:
        """Connect to ``server`` (an MCPServer in-process, or stdio params;
        default: launch ``python -m agentic_rag.mcp.server``)."""
        async with Client(server if server is not None else stdio_params()) as client:
            resource = await client.read_resource(DOCUMENTS_URI)
            docs = json.loads(resource.contents[0].text)  # type: ignore[union-attr]
            names = [alias for d in docs for alias in d["aliases"]]
            yield cls(client, names)

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._client.call_tool(name, arguments)
        if result.is_error or result.structured_content is None:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            raise McpToolError(f"{name} failed: {text}")
        return result.structured_content

    async def get_clause(self, doc: str, clause: str) -> ClauseResult:
        data = await self._call(CLAUSE_TOOL, {"doc": doc, "clause": clause})
        result = ClauseResult.model_validate(data)
        self.calls.append(
            {
                "tool": CLAUSE_TOOL,
                "arguments": {"doc": doc, "clause": clause},
                "found": result.found,
                "error": result.error.code if result.error else None,
            }
        )
        return result

    async def retrieve(
        self, query: str, *, mode: RetrievalMode = RetrievalMode.HYBRID, top_k: int = 10
    ) -> list[ScoredChunk]:
        """``SupportsRetrieve`` over ``search_public_policy`` (always hybrid:
        the retrieval mode is the server's choice, not a tool argument)."""
        k = max(1, min(top_k, TOP_K_MAX))
        result = SearchResult.model_validate(
            await self._call(SEARCH_TOOL, {"query": query, "top_k": k})
        )
        self.calls.append(
            {
                "tool": SEARCH_TOOL,
                "arguments": {"query": query, "top_k": k},
                "results": [h.chunk_id for h in result.results],
            }
        )
        return [
            ScoredChunk(chunk=record_to_chunk(h), score=h.score, rank=h.rank)
            for h in result.results
        ]
