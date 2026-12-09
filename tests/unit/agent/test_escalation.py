"""Escalation triggers: which answers wait for a human reviewer."""

from __future__ import annotations

from typing import Any

from agentic_rag.agent.escalation import (
    EscalationReason as R,
)
from agentic_rag.agent.escalation import (
    cites_context,
    escalation_reasons,
    handoff_declined,
)


def reasons(**overrides: Any) -> tuple[R, ...]:
    kwargs: dict[str, Any] = {
        "verifier_on": True,
        "refusal": False,
        "verification_refusal": False,
        "pruned": False,
        "coverage_complete": True,
        "multi_hop": False,
        "text": "答案[1]。",
        "context_size": 3,
        "user_requested": False,
    }
    kwargs.update(overrides)
    return escalation_reasons(**kwargs)


def test_clean_answer_ships() -> None:
    assert reasons() == ()


def test_verifier_refusal_escalates() -> None:
    assert reasons(refusal=True, verification_refusal=True, pruned=True) == (R.UNVERIFIED,)


def test_pruned_answer_escalates() -> None:
    assert reasons(pruned=True) == (R.PRUNED,)


def test_incomplete_coverage_escalates_alongside_pruning() -> None:
    assert reasons(pruned=True, coverage_complete=False) == (R.PRUNED, R.COVERAGE_INCOMPLETE)


def test_partial_refusal_needs_multi_hop_and_a_context_citation() -> None:
    note = "摘录说明了开发利用环境[1]，但没有写明注册资本。"
    assert reasons(refusal=True, multi_hop=True, text=note) == (R.PARTIAL_REFUSAL,)
    # single sub-query: an out-of-corpus refusal that cites related text
    assert reasons(refusal=True, multi_hop=False, text=note) == ()
    # no citation at all, or a marker outside the context
    assert reasons(refusal=True, multi_hop=True, text="没有相关内容。") == ()
    assert reasons(refusal=True, multi_hop=True, text="见[9]。") == ()


def test_plain_refusal_never_escalates_even_on_request() -> None:
    got = reasons(refusal=True, text="知识库中没有。", user_requested=True)
    assert got == ()
    assert handoff_declined(user_requested=True, refusal=True, reasons=got)


def test_user_request_escalates_an_answer() -> None:
    assert reasons(user_requested=True) == (R.USER_REQUESTED,)
    assert not handoff_declined(user_requested=True, refusal=False, reasons=(R.USER_REQUESTED,))


def test_user_request_adds_to_a_partial_refusal() -> None:
    got = reasons(refusal=True, multi_hop=True, text="部分内容[2]。", user_requested=True)
    assert got == (R.PARTIAL_REFUSAL, R.USER_REQUESTED)


def test_without_verifier_only_user_request_counts() -> None:
    assert reasons(verifier_on=False, pruned=True, coverage_complete=False) == ()
    assert reasons(verifier_on=False, user_requested=True) == (R.USER_REQUESTED,)


def test_cites_context_bounds() -> None:
    assert cites_context("a[1]b[3]", 3)
    assert not cites_context("a[0]b[4]", 3)
