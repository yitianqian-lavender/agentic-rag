"""Input/output schemas of the public policy MCP tools.

Shared by the server (which returns these models, so the SDK publishes their
JSON Schema as each tool's ``outputSchema``) and the agent-side client (which
validates what comes back). No schema here has a role, user or access field:
what a caller can see is fixed by which server it talks to.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ErrorCode = Literal["unknown_document", "invalid_clause", "clause_not_found"]

QUERY_MAX_CHARS = 500
TOP_K_MAX = 50  # >= the agent's candidate pool (rerank.candidate_pool = 30)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClauseRecord(_Strict):
    """One clause, with what a caller needs to cite it."""

    chunk_id: str
    doc_id: str
    title: str = Field(description="Full document title.")
    short_title: str = Field(description="Short title used in in-text citations.")
    clause: str = Field(description="Canonical clause id, e.g. 第十七条 / （八） / 二（二）.")
    citation_label: str = Field(description="Full citation, e.g. 《…（试行）》第十七条.")
    inline_label: str = Field(description="Short in-text citation, e.g. 《实施规范》第十七条.")
    source_url: str | None = Field(description="Official source page of the document.")
    issued_date: str | None = None
    published_date: str | None = None
    text: str = Field(description="Clause text, verbatim.")


class SearchHit(ClauseRecord):
    rank: int = Field(ge=1)
    score: float


class SearchResult(_Strict):
    query: str
    top_k: int
    results: list[SearchHit]


class ToolError(_Strict):
    code: ErrorCode
    message: str
    hint: str


class ClauseResult(_Strict):
    """``found`` is true with ``record`` set, or false with ``error`` set."""

    found: bool
    doc: str = Field(description="The document argument as given.")
    clause: str = Field(description="The clause argument as given.")
    record: ClauseRecord | None = None
    error: ToolError | None = None


class DocumentInfo(_Strict):
    doc_id: str
    title: str
    short_title: str
    aliases: list[str] = Field(description="Names accepted by get_policy_clause's doc argument.")
    clause_style: Literal["article", "item_global", "item_per_section"]
    clause_example: str
    source_url: str | None
    issued_date: str | None
    published_date: str | None
