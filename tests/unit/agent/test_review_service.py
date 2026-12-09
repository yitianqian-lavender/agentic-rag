"""Review tickets: reviewer permissions, detail view, decisions, export."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent.checkpoint import open_checkpointer
from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.review import (
    ReviewConflictError,
    ReviewInvalidError,
    ReviewNotFoundError,
    ReviewService,
    ReviewStore,
    can_review,
    complete_review,
    edit_warnings,
    export_feedback,
    token_sha256,
)
from agentic_rag.guardrails.guarded import GuardedPipeline
from agentic_rag.rerank.base import NoopReranker

from .test_claims import PRICE, TERM
from .test_human_review import pruning_llm
from .test_verifier import GOOD_PRICE, QUESTION, FixedRetriever, settings


@dataclass
class Env:
    service: ReviewService
    guarded: GuardedPipeline
    store: ReviewStore


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    s = settings(tmp_path)
    async with open_checkpointer(tmp_path / "review.sqlite") as saver:
        store = ReviewStore(tmp_path / "review.sqlite")
        guarded = GuardedPipeline(
            AgenticPipeline(FixedRetriever(), NoopReranker(), pruning_llm(), s, checkpointer=saver),
            s,
            provider="scripted",
            model="scripted",
        )
        yield Env(ReviewService(store, saver), guarded, store)


async def escalate(env: Env, asker_role: str = "confidential") -> str:
    """Ask once; the scripted pruning answer escalates. FixedRetriever ignores
    roles and returns a confidential chunk, so the asker is confidential unless
    a test wants the out-of-role check."""
    pending = await env.guarded.ask(QUESTION)
    assert pending.agent is not None and pending.agent.pending_review is not None
    review_id = pending.agent.pending_review
    env.store.create(
        review_id,
        question=QUESTION,
        asker_role=asker_role,
        reasons=pending.agent.escalation,
        mode="hybrid",
        asker_token_sha256=token_sha256("asker-token"),
    )
    return review_id


def test_role_order() -> None:
    assert can_review("internal", "public")
    assert can_review("internal", "internal")
    assert not can_review("internal", "confidential")


async def test_lower_role_reviewer_cannot_see_or_decide(env: Env) -> None:
    rid = await escalate(env)
    assert [r.review_id for r in env.service.list("confidential")] == [rid]
    assert env.service.list("internal") == []
    with pytest.raises(ReviewNotFoundError):
        await env.service.detail(rid, "internal")
    with pytest.raises(ReviewNotFoundError):
        await env.service.prepare(rid, reviewer="r", reviewer_role="internal", action="approve")


async def test_detail_shows_draft_verification_and_context(env: Env) -> None:
    rid = await escalate(env)
    d = await env.service.detail(rid, "confidential")
    assert d["question"] == QUESTION
    assert d["reasons"] == ["pruned"]
    assert d["answer"] == GOOD_PRICE  # after pruning
    assert d["draft"].endswith(GOOD_PRICE) and d["draft"] != GOOD_PRICE
    assert d["pruned_claim_ids"] == [1]
    assert [c["verdict"] for c in d["verification"]["claims"]] == ["unsupported", "supported"]
    assert [(c["marker"], c["chunk_id"]) for c in d["context"]] == [(1, "p14"), (2, "c5")]
    assert d["decision"] is None


async def test_context_above_the_askers_role_is_never_shown(env: Env) -> None:
    # The stored context holds a confidential chunk but the ticket says the
    # asker was public: the detail view refuses instead of showing it.
    rid = await escalate(env, asker_role="public")
    with pytest.raises(ReviewInvalidError, match="above the asker's role"):
        await env.service.detail(rid, "confidential")


async def test_edit_must_cite_inside_the_askers_context(env: Env) -> None:
    rid = await escalate(env)
    with pytest.raises(ReviewInvalidError, match=r"\[3\]"):
        await env.service.prepare(
            rid,
            reviewer="r",
            reviewer_role="confidential",
            action="edit",
            answer="见第三条[3]。",
            reason="补充",
        )


@pytest.mark.parametrize(
    ("action", "kw", "match"),
    [
        ("edit", {"answer": "期限原则上最长不超过5年[1]。"}, "reason"),
        ("reject", {}, "reason"),
        ("edit", {"reason": "x"}, "revised answer"),
        ("approve", {"answer": "x"}, "no answer"),
        ("delete", {}, "action"),
    ],
)
async def test_decision_validation(env: Env, action: str, kw: dict[str, Any], match: str) -> None:
    rid = await escalate(env)
    with pytest.raises(ReviewInvalidError, match=match):
        await env.service.prepare(
            rid, reviewer="r", reviewer_role="confidential", action=action, **kw
        )


def test_edit_warnings_cover_the_four_rules() -> None:
    context = [TERM, PRICE]
    found = {
        w["rule"]
        for text in (
            "运营期限原则上最长不超过3年[1]。",  # number not in the clause
            "净收益的35%上缴集团[2]。",  # internal clause without the label
            "授权运营协议应当明确运营期限，最长不超过5年[1]。",  # 原则上 dropped
            "《星河集团定价与收益分配指引（模拟）》第六条规定，按内部规定35%上缴集团[2]。",
        )
        for w in edit_warnings(text, context)
    }
    assert found == {
        "number_mismatch",
        "missing_internal_label",
        "qualifier_changed",
        "wrong_clause",
    }
    assert edit_warnings("运营期限原则上最长不超过5年[1]。", context) == []


async def test_edit_with_a_warning_goes_through_and_is_recorded(env: Env) -> None:
    rid = await escalate(env)
    edited = "运营期限原则上最长不超过3年[1]。"
    decision, result = await complete_review(
        env.service,
        env.guarded,
        rid,
        reviewer="rev-a",
        reviewer_role="confidential",
        action="edit",
        answer=edited,
        reason="补回期限",
    )
    assert [w["rule"] for w in decision["warnings"]] == ["number_mismatch"]
    assert result.answer.text == edited
    assert result.agent is not None and result.agent.trace[-1].node == "human_review"
    assert result.agent.trace[-1].payload["warnings"] == decision["warnings"]
    rec = env.store.get(rid)
    assert rec is not None and rec.status == "edited"
    assert rec.warnings == tuple(decision["warnings"])
    # a second decision conflicts
    with pytest.raises(ReviewConflictError):
        await env.service.prepare(
            rid, reviewer="rev-b", reviewer_role="confidential", action="approve"
        )


async def test_asker_reads_only_their_own_result(env: Env) -> None:
    rid = await escalate(env)
    mine = token_sha256("asker-token")
    assert env.service.for_asker(rid, mine) == {"review_id": rid, "status": "pending"}
    with pytest.raises(ReviewNotFoundError):
        env.service.for_asker(rid, token_sha256("someone-else"))
    await complete_review(
        env.service, env.guarded, rid, reviewer="r", reviewer_role="confidential", action="approve"
    )
    got = env.service.for_asker(rid, mine)
    assert got["status"] == "approved"
    assert got["answer"] == GOOD_PRICE
    assert got["citations"][0]["chunk_id"] == "c5"


async def test_export_keeps_edits_marks_source(env: Env) -> None:
    edited_id = await escalate(env)
    await complete_review(
        env.service,
        env.guarded,
        edited_id,
        reviewer="r",
        reviewer_role="confidential",
        action="edit",
        answer="运营期限原则上最长不超过5年[1]。" + GOOD_PRICE,
        reason="补回期限",
    )
    env.guarded.inner.llm = pruning_llm()  # type: ignore[union-attr]
    approved_id = await escalate(env)
    await complete_review(
        env.service,
        env.guarded,
        approved_id,
        reviewer="r",
        reviewer_role="confidential",
        action="approve",
    )
    env.guarded.inner.llm = pruning_llm()  # type: ignore[union-attr]
    rejected_id = await escalate(env)
    await complete_review(
        env.service,
        env.guarded,
        rejected_id,
        reviewer="r",
        reviewer_role="confidential",
        action="reject",
        reason="依据不足",
    )

    items = export_feedback(env.store)
    assert [i["review_id"] for i in items] == [edited_id]
    item = items[0]
    assert item["source"] == "human_review" and item["needs_check"]
    assert item["reference_answer"].startswith("运营期限原则上最长不超过5年。")
    assert "[" not in item["reference_answer"]
    assert item["gold_citations"] == [
        {"doc": TERM.doc_id, "section": TERM.clause},
        {"doc": "sim-pricing-guideline", "section": "第五条"},
    ]
    assert item["reviewer_reason"] == "补回期限"
    assert item["escalation_reasons"] == ["pruned"]
    with_approved = export_feedback(env.store, include_approved=True)
    assert {i["review_id"] for i in with_approved} == {edited_id, approved_id}
