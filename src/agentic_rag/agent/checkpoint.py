"""SQLite checkpointer for the human review pause.

A graph that escalates stops at ``interrupt()`` inside the ``human_review``
node; LangGraph stores the state under the review id (the ``thread_id``) and
resumes from there with ``Command(resume=decision)``.

The state holds this project's frozen dataclasses. LangGraph's msgpack
serializer rebuilds them only from modules it is told to trust (unlisted types
warn now and will be refused later), so every type that can sit in
``AgentState`` is listed here; a test runs a round-trip in strict mode.
Tuples come back as lists — see ``state.concat``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

STATE_TYPES: tuple[tuple[str, str], ...] = (
    ("agentic_rag.agent.state", "Plan"),
    ("agentic_rag.agent.state", "PlanKind"),
    ("agentic_rag.agent.state", "SubQueryResult"),
    ("agentic_rag.agent.state", "Critique"),
    ("agentic_rag.agent.state", "CriticVerdict"),
    ("agentic_rag.agent.state", "CriticIssue"),
    ("agentic_rag.agent.state", "IssueKind"),
    ("agentic_rag.agent.state", "TraceEvent"),
    ("agentic_rag.agent.verifier", "Verification"),
    ("agentic_rag.agent.verifier", "ClaimCheck"),
    ("agentic_rag.agent.claims", "ClaimSpan"),
    ("agentic_rag.pipeline.context", "BuiltContext"),
    ("agentic_rag.retrieval.base", "ChunkRecord"),
    ("agentic_rag.retrieval.base", "ScoredChunk"),
    ("agentic_rag.providers.base", "Usage"),
)


def state_serde() -> JsonPlusSerializer:
    """Serializer that rebuilds exactly the listed state types."""
    return JsonPlusSerializer(allowed_msgpack_modules=list(STATE_TYPES))


@asynccontextmanager
async def open_checkpointer(path: Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Open (creating if needed) the review checkpoint database at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(str(path)) as conn:
        saver = AsyncSqliteSaver(conn, serde=state_serde())
        await saver.setup()
        yield saver
