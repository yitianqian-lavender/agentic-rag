"""Human review pause: interrupt in the agent graph, SQLite checkpoint, resume.

Scripted LLM (see test_verifier); each resume uses a fresh pipeline and a new
database connection, as a separate process would.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent.checkpoint import open_checkpointer
from agentic_rag.agent.escalation import HUMAN_REJECTED_TEXT, PENDING_REVIEW_TEXT
from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.state import AgentAnswer
from agentic_rag.guardrails.guarded import GuardedPipeline
from agentic_rag.rerank.base import NoopReranker

from .test_verifier import (
    BAD_TERM,
    GOOD_PRICE,
    GOOD_TERM,
    QUESTION,
    FixedRetriever,
    ScriptedLLM,
    settings,
    verdicts,
)

PRUNED = ScriptedLLM(
    [BAD_TERM + GOOD_PRICE] * 2,
    [verdicts(("unsupported", "qualifier_changed"), ("supported", None))] * 2,
)


def pruning_llm() -> ScriptedLLM:
    return ScriptedLLM(list(PRUNED.drafts), list(PRUNED.verifications))


def clean_llm() -> ScriptedLLM:
    return ScriptedLLM(
        [GOOD_TERM + GOOD_PRICE], [verdicts(("supported", None), ("supported", None))]
    )


def decision(action: str, **extra: Any) -> dict[str, Any]:
    return {
        "action": action,
        "reviewer": "rev-a",
        "reviewer_role": "confidential",
        "reason": "核对过条款",
        **extra,
    }


async def ask(tmp_path: Path, llm: ScriptedLLM, **kw: Any) -> AgentAnswer:
    async with open_checkpointer(tmp_path / "review.sqlite") as saver:
        p = AgenticPipeline(
            FixedRetriever(), NoopReranker(), llm, settings(tmp_path), checkpointer=saver
        )
        return await p.ask(QUESTION, **kw)


async def resume(tmp_path: Path, review_id: str, d: dict[str, Any]) -> AgentAnswer:
    async with open_checkpointer(tmp_path / "review.sqlite") as saver:
        p = AgenticPipeline(
            FixedRetriever(),
            NoopReranker(),
            ScriptedLLM([], []),  # no model call after the pause
            settings(tmp_path),
            checkpointer=saver,
        )
        return await p.resume(review_id, d)


async def test_pruned_answer_pauses_with_nothing_for_the_asker(tmp_path: Path) -> None:
    result = await ask(tmp_path, pruning_llm())
    assert result.pending_review is not None
    assert result.escalation == ("pruned",)
    assert result.answer.text == "" and result.answer.citations == []
    escalate = [e for e in result.trace if e.node == "escalate"]
    assert escalate[0].payload == {"reasons": ["pruned"]}
    assert [e.node for e in result.trace][-3:] == ["verify", "prune", "escalate"]


async def test_approve_ships_the_pruned_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paused = await ask(tmp_path, pruning_llm())
    assert paused.pending_review is not None
    with caplog.at_level(logging.WARNING):
        done = await resume(tmp_path, paused.pending_review, decision("approve"))
    # every state type is on the serializer's allowlist
    assert "unregistered type" not in caplog.text
    assert done.pending_review is None
    assert done.answer.text == GOOD_PRICE
    assert [c.chunk.chunk_id for c in done.answer.citations] == ["c5"]
    assert done.pruned_claim_ids == (1,)
    assert isinstance(done.trace, tuple) and isinstance(done.plan.sub_queries, tuple)
    review = done.trace[-1]
    assert review.node == "human_review"
    assert review.payload["action"] == "approve"
    assert review.payload["reasons"] == ["pruned"]
    assert done.review == review.payload


async def test_edit_replaces_the_answer(tmp_path: Path) -> None:
    paused = await ask(tmp_path, pruning_llm())
    assert paused.pending_review is not None
    edited = "运营期限原则上最长不超过5年[1]。" + GOOD_PRICE
    done = await resume(
        tmp_path,
        paused.pending_review,
        decision("edit", answer=edited, warnings=[{"rule": "number_mismatch"}]),
    )
    assert done.answer.text == edited
    assert not done.answer.refusal
    assert [c.chunk.chunk_id for c in done.answer.citations] == ["p14", "c5"]
    assert done.review is not None
    assert done.review["edited"] and done.review["warnings"] == [{"rule": "number_mismatch"}]


async def test_reject_is_a_human_rejected_refusal(tmp_path: Path) -> None:
    s = settings(tmp_path)
    async with open_checkpointer(tmp_path / "review.sqlite") as saver:
        guarded = GuardedPipeline(
            AgenticPipeline(FixedRetriever(), NoopReranker(), pruning_llm(), s, checkpointer=saver),
            s,
            provider="scripted",
            model="scripted",
        )
        pending = await guarded.ask(QUESTION)
        assert pending.agent is not None and pending.agent.pending_review is not None
        assert pending.answer.text == PENDING_REVIEW_TEXT
        assert pending.answer.context == [] and pending.audit_path is None
        done = await guarded.resume(
            pending.agent.pending_review, decision("reject"), question=QUESTION
        )
    assert done.answer.refusal
    assert done.answer.refusal_reason == "human_rejected"
    assert done.answer.text == HUMAN_REJECTED_TEXT


async def test_clean_answer_does_not_pause(tmp_path: Path) -> None:
    result = await ask(tmp_path, clean_llm())
    assert result.pending_review is None
    assert result.escalation == ()
    assert result.answer.text == GOOD_TERM + GOOD_PRICE


async def test_user_request_pauses_a_clean_answer(tmp_path: Path) -> None:
    result = await ask(tmp_path, clean_llm(), user_requested=True)
    assert result.pending_review is not None
    assert result.escalation == ("user_requested",)


async def test_user_request_on_a_plain_refusal_is_declined(tmp_path: Path) -> None:
    llm = ScriptedLLM(["[NO_ANSWER] 摘录没有提到这一点。"], [])
    result = await ask(tmp_path, llm, user_requested=True)
    assert result.pending_review is None
    assert result.answer.refusal
    assert result.handoff_declined
    assert result.trace[-1].payload == {"reasons": [], "handoff_declined": True}


async def test_review_off_records_reasons_without_pausing(tmp_path: Path) -> None:
    p = AgenticPipeline(FixedRetriever(), NoopReranker(), pruning_llm(), settings(tmp_path))
    result = await p.ask(QUESTION)
    assert result.pending_review is None
    assert result.escalation == ("pruned",)
    assert result.answer.text == GOOD_PRICE
    assert "escalate" not in [e.node for e in result.trace]


def test_human_review_needs_a_checkpointer() -> None:
    from agentic_rag.agent.graph import build_graph

    async def node(_: Any) -> dict[str, object]:
        return {}

    with pytest.raises(ValueError, match="checkpointer"):
        build_graph(
            planner=node,
            retrieve=node,
            synthesize=node,
            critic=node,
            max_revisions=1,
            finalize=node,
            human_review=node,
        )
