# Chinese text: full-width punctuation is intentional.
"""Human review: tickets, reviewer permissions, decisions, feedback export.

The paused graph state lives in the LangGraph checkpoint (``checkpoint.py``);
this module keeps one row per escalated question in a ``reviews`` table of the
same SQLite file, so pending items can be listed by role without reading
every checkpoint.

Permissions (server-side, never from request text):

- A reviewer sees and decides only tickets whose asker role is at most the
  reviewer's role; anything else is reported as not found, so its existence
  does not leak.
- The detail view shows only what the asker's role could see: the paused
  state was built by the asker's role-scoped retriever, and every context
  chunk is checked again against the asker's role before it is shown.
- An edited answer may cite only the context the asker saw (``[n]`` within
  1..len(context)); the deterministic claim rules run on it and their
  findings come back as warnings (recorded, never blocking).

The answer the asker finally receives goes through the guarded pipeline's
output scan like any other answer (``GuardedPipeline.resume``).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_rag.agent.claims import rule_findings, split_claims
from agentic_rag.retrieval.base import ACCESS_RANK, ChunkRecord, ScoredChunk

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from agentic_rag.config import Settings
    from agentic_rag.guardrails.guarded import GuardedPipeline, GuardedResult
    from agentic_rag.providers.base import LLMProvider

ACTIONS = ("approve", "edit", "reject")
STATUS_BY_ACTION = {"approve": "approved", "edit": "edited", "reject": "rejected"}
_MARKER = re.compile(r"\[(\d+)\]")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    question TEXT NOT NULL,
    asker_role TEXT NOT NULL,
    asker_token_sha256 TEXT,
    reasons TEXT NOT NULL,
    mode TEXT NOT NULL,
    decided_at TEXT,
    reviewer TEXT,
    reviewer_role TEXT,
    action TEXT,
    reviewer_reason TEXT,
    edited_answer TEXT,
    warnings TEXT,
    result TEXT
)
"""


class ReviewError(Exception):
    """Base error; ``status`` is the HTTP status the API maps it to."""

    status = 400


class ReviewNotFoundError(ReviewError):
    status = 404


class ReviewConflictError(ReviewError):
    status = 409


class ReviewInvalidError(ReviewError):
    status = 422


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    review_id: str
    created_at: str
    status: str
    question: str
    asker_role: str
    asker_token_sha256: str | None
    reasons: tuple[str, ...]
    mode: str
    decided_at: str | None = None
    reviewer: str | None = None
    reviewer_role: str | None = None
    action: str | None = None
    reviewer_reason: str | None = None
    edited_answer: str | None = None
    warnings: tuple[dict[str, str], ...] = ()
    result: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "created_at": self.created_at,
            "status": self.status,
            "question": self.question,
            "asker_role": self.asker_role,
            "reasons": list(self.reasons),
        }


def token_sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def can_review(reviewer_role: str, asker_role: str) -> bool:
    """A reviewer's role must be at least the asker's role."""
    return ACCESS_RANK[reviewer_role] >= ACCESS_RANK[asker_role]


def _now() -> datetime:
    return datetime.now(UTC)


class ReviewStore:
    """The ``reviews`` table (plain sqlite3; one short transaction per call)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def create(
        self,
        review_id: str,
        *,
        question: str,
        asker_role: str,
        reasons: tuple[str, ...],
        mode: str,
        asker_token_sha256: str | None = None,
    ) -> ReviewRecord:
        rec = ReviewRecord(
            review_id=review_id,
            created_at=_now().isoformat(),
            status="pending",
            question=question,
            asker_role=asker_role,
            asker_token_sha256=asker_token_sha256,
            reasons=tuple(reasons),
            mode=mode,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO reviews (review_id, created_at, status, question, asker_role,"
                " asker_token_sha256, reasons, mode) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.review_id,
                    rec.created_at,
                    rec.status,
                    rec.question,
                    rec.asker_role,
                    rec.asker_token_sha256,
                    json.dumps(list(rec.reasons)),
                    rec.mode,
                ),
            )
        return rec

    def get(self, review_id: str) -> ReviewRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM reviews WHERE review_id = ?", (review_id,)).fetchone()
        return _record(row) if row else None

    def all(self, *, status: str | None = None) -> list[ReviewRecord]:
        query = "SELECT * FROM reviews"
        args: tuple[str, ...] = ()
        if status is not None:
            query += " WHERE status = ?"
            args = (status,)
        with self._connect() as conn:
            rows = conn.execute(query + " ORDER BY created_at", args).fetchall()
        return [_record(r) for r in rows]

    def decide(self, review_id: str, decision: dict[str, Any], result: dict[str, Any]) -> None:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE reviews SET status = ?, decided_at = ?, reviewer = ?, reviewer_role = ?,"
                " action = ?, reviewer_reason = ?, edited_answer = ?, warnings = ?, result = ?"
                " WHERE review_id = ? AND status = 'pending'",
                (
                    STATUS_BY_ACTION[decision["action"]],
                    _now().isoformat(),
                    decision["reviewer"],
                    decision["reviewer_role"],
                    decision["action"],
                    decision.get("reason", ""),
                    decision.get("answer"),
                    json.dumps(decision.get("warnings", []), ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    review_id,
                ),
            )
            if cur.rowcount != 1:
                raise ReviewConflictError(f"review {review_id} is no longer pending")


def _record(row: sqlite3.Row) -> ReviewRecord:
    return ReviewRecord(
        review_id=row["review_id"],
        created_at=row["created_at"],
        status=row["status"],
        question=row["question"],
        asker_role=row["asker_role"],
        asker_token_sha256=row["asker_token_sha256"],
        reasons=tuple(json.loads(row["reasons"])),
        mode=row["mode"],
        decided_at=row["decided_at"],
        reviewer=row["reviewer"],
        reviewer_role=row["reviewer_role"],
        action=row["action"],
        reviewer_reason=row["reviewer_reason"],
        edited_answer=row["edited_answer"],
        warnings=tuple(json.loads(row["warnings"])) if row["warnings"] else (),
        result=json.loads(row["result"]) if row["result"] else None,
    )


def edit_warnings(text: str, context: list[ChunkRecord]) -> list[dict[str, str]]:
    """Deterministic claim rules on a reviewer's text (numbers, internal-rule
    label, qualifiers, clause numbers): findings to show, not to block."""
    warnings: list[dict[str, str]] = []
    labelled: set[str] = set()
    for span in split_claims(text):
        cited = [context[m - 1] for m in span.markers if 1 <= m <= len(context)]
        for f in rule_findings(span, cited, context, labelled_docs=labelled):
            warnings.append({"claim": span.text, "rule": f.error_type, "detail": f.detail})
    return warnings


def _visible_chunks(chunks: list[Any], asker_role: str) -> list[ScoredChunk]:
    """Context the asker's role may see (all of it, unless state was tampered with)."""
    limit = ACCESS_RANK[asker_role]
    return [c for c in chunks if ACCESS_RANK[c.chunk.access_level or "public"] <= limit]


class ReviewService:
    """Reviewer-facing operations over the store and the checkpoint."""

    def __init__(self, store: ReviewStore, checkpointer: BaseCheckpointSaver[str]) -> None:
        self.store = store
        self.checkpointer = checkpointer

    def _for_reviewer(self, review_id: str, reviewer_role: str) -> ReviewRecord:
        rec = self.store.get(review_id)
        if rec is None or not can_review(reviewer_role, rec.asker_role):
            raise ReviewNotFoundError(f"review {review_id} not found")
        return rec

    def list(self, reviewer_role: str, *, status: str | None = "pending") -> list[ReviewRecord]:
        return [r for r in self.store.all(status=status) if can_review(reviewer_role, r.asker_role)]

    async def _state(self, review_id: str) -> dict[str, Any]:
        cp = await self.checkpointer.aget_tuple({"configurable": {"thread_id": review_id}})
        if cp is None:
            raise ReviewNotFoundError(f"no checkpoint for review {review_id}")
        return dict(cp.checkpoint["channel_values"])

    async def detail(self, review_id: str, reviewer_role: str) -> dict[str, Any]:
        """Question, drafts, verification record and context for one ticket."""
        rec = self._for_reviewer(review_id, reviewer_role)
        state = await self._state(review_id)
        chunks = list(state["context"].chunks)
        visible = _visible_chunks(chunks, rec.asker_role)
        if len(visible) != len(chunks):
            # Never expected: retrieval was scoped to the asker's role.
            raise ReviewInvalidError(f"review {review_id} holds context above the asker's role")
        verifications = state.get("verifications") or []
        last = verifications[-1] if verifications else None
        plan = state.get("plan")
        return {
            **rec.summary(),
            "plan": {"kind": str(plan.kind), "sub_queries": list(plan.sub_queries)}
            if plan
            else None,
            "draft": state.get("draft", ""),
            "answer": state.get("answer_text", ""),
            "refusal": state.get("answer_refusal", False),
            "pruned_claim_ids": list(state.get("pruned_claim_ids") or []),
            "verification": {
                "claims": [c.to_json() for c in last.checks],
                "coverage_complete": last.coverage_complete,
                "coverage_missing": last.coverage_missing,
            }
            if last
            else None,
            "context": [
                {
                    "marker": i,
                    "chunk_id": c.chunk.chunk_id,
                    "doc_id": c.chunk.doc_id,
                    "title": c.chunk.short_title or c.chunk.title,
                    "clause": c.chunk.clause,
                    "access_level": c.chunk.access_level,
                    "text": c.chunk.text,
                }
                for i, c in enumerate(visible, start=1)
            ],
            "decision": None
            if rec.status == "pending"
            else {
                "action": rec.action,
                "reviewer": rec.reviewer,
                "reviewer_role": rec.reviewer_role,
                "reason": rec.reviewer_reason,
                "warnings": list(rec.warnings),
                "result": rec.result,
            },
        }

    async def prepare(
        self,
        review_id: str,
        *,
        reviewer: str,
        reviewer_role: str,
        action: str,
        answer: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Validate a decision and build the ``Command(resume=...)`` payload."""
        rec = self._for_reviewer(review_id, reviewer_role)
        if rec.status != "pending":
            raise ReviewConflictError(f"review {review_id} is already {rec.status}")
        if action not in ACTIONS:
            raise ReviewInvalidError(f"action must be one of {', '.join(ACTIONS)}")
        reason = reason.strip()
        decision: dict[str, Any] = {
            "action": action,
            "reviewer": reviewer,
            "reviewer_role": reviewer_role,
            "reason": reason,
            "waited_seconds": round(
                (_now() - datetime.fromisoformat(rec.created_at)).total_seconds(), 1
            ),
            "warnings": [],
        }
        if action in ("edit", "reject") and not reason:
            raise ReviewInvalidError(f"{action} needs a reason")
        if action == "edit":
            text = (answer or "").strip()
            if not text:
                raise ReviewInvalidError("edit needs the revised answer")
            state = await self._state(review_id)
            context = [
                c.chunk for c in _visible_chunks(list(state["context"].chunks), rec.asker_role)
            ]
            bad = sorted({int(m) for m in _MARKER.findall(text) if not 1 <= int(m) <= len(context)})
            if bad:
                raise ReviewInvalidError(
                    f"citations {bad} are outside the context the asker saw (1..{len(context)})"
                )
            decision["answer"] = text
            decision["warnings"] = edit_warnings(text, context)
        elif answer:
            raise ReviewInvalidError(f"{action} takes no answer")
        return decision

    def record(self, review_id: str, decision: dict[str, Any], result: GuardedResult) -> None:
        answer = result.answer
        self.store.decide(
            review_id,
            decision,
            {
                "answer": answer.text,
                "refusal": answer.refusal,
                "refusal_reason": answer.refusal_reason,
                "citations": [
                    {
                        "marker": c.marker,
                        "chunk_id": c.chunk.chunk_id,
                        "doc_id": c.chunk.doc_id,
                        "clause": c.chunk.clause,
                    }
                    for c in answer.citations
                ],
                "request_id": result.request_id,
            },
        )

    def for_asker(self, review_id: str, token_hash: str) -> dict[str, Any]:
        """What the asker may read: status, then the final answer."""
        rec = self.store.get(review_id)
        if rec is None or rec.asker_token_sha256 != token_hash:
            raise ReviewNotFoundError(f"review {review_id} not found")
        if rec.status == "pending":
            return {"review_id": review_id, "status": "pending"}
        return {"review_id": review_id, "status": rec.status, **(rec.result or {})}


async def complete_review(
    service: ReviewService,
    guarded: GuardedPipeline,
    review_id: str,
    *,
    reviewer: str,
    reviewer_role: str,
    action: str,
    answer: str | None = None,
    reason: str = "",
) -> tuple[dict[str, Any], GuardedResult]:
    """Validate, resume the paused graph, record the outcome."""
    from agentic_rag.retrieval.base import RetrievalMode

    decision = await service.prepare(
        review_id,
        reviewer=reviewer,
        reviewer_role=reviewer_role,
        action=action,
        answer=answer,
        reason=reason,
    )
    rec = service.store.get(review_id)
    assert rec is not None
    result = await guarded.resume(
        review_id, decision, question=rec.question, mode=RetrievalMode(rec.mode)
    )
    service.record(review_id, decision, result)
    return decision, result


_STRIP_MARKERS = re.compile(r"\s*\[\d+\]")


def export_feedback(store: ReviewStore, *, include_approved: bool = False) -> list[dict[str, Any]]:
    """Reviewed answers as end-to-end eval candidates (to be checked by hand).

    Same fields as ``evals/golden/policy-zh-e2e-v1.jsonl``, plus ``source``,
    ``review_id``, ``reviewer_reason`` and ``needs_check``. Category, type,
    key points and notes are left for the person who checks them.
    """
    statuses = {"edited", "approved"} if include_approved else {"edited"}
    items = []
    for rec in store.all():
        if rec.status not in statuses or rec.result is None or rec.result.get("refusal"):
            continue
        cited = rec.result.get("citations", [])
        gold = []
        for c in cited:
            key = {"doc": c["doc_id"], "section": c["clause"]}
            if key not in gold:
                gold.append(key)
        items.append(
            {
                "id": f"hr-{rec.review_id[:8]}",
                "question": rec.question,
                "role": rec.asker_role,
                "category": None,
                "type": None,
                "expected": "answer",
                "reference_answer": _STRIP_MARKERS.sub("", rec.result["answer"]),
                "key_points": [],
                "gold_citations": gold,
                "acceptable_citations": [],
                "restricted_target": None,
                "note": "",
                "prompt_overlap": False,
                "optional_key_points": [],
                "judge_notes": "",
                "source": "human_review",
                "review_id": rec.review_id,
                "review_action": rec.action,
                "escalation_reasons": list(rec.reasons),
                "reviewer_reason": rec.reviewer_reason,
                "needs_check": True,
            }
        )
    return items


class _PausedRunRetriever:
    """Retriever for a pipeline that only resumes: everything before the
    pause is read from the checkpoint, so retrieval must never run."""

    async def retrieve(self, query: str, **_: Any) -> list[ScoredChunk]:
        msg = "a resumed review run must not retrieve"
        raise RuntimeError(msg)


def resume_pipeline(
    settings: Settings,
    checkpointer: BaseCheckpointSaver[str],
    llm: LLMProvider,
    *,
    source: str = "cli",
) -> GuardedPipeline:
    """Guarded agentic pipeline for ``complete_review`` outside the asking
    process (CLI): no index is loaded and no model is called on resume; the
    LLM only names the provider in the audit record."""
    from agentic_rag.agent.graph import AgenticPipeline
    from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model
    from agentic_rag.rerank.base import NoopReranker

    agent = AgenticPipeline(
        _PausedRunRetriever(), NoopReranker(), llm, settings, checkpointer=checkpointer
    )
    return GuardedPipeline(
        agent, settings, provider=llm.name, model=provider_model(llm.name, settings), source=source
    )
