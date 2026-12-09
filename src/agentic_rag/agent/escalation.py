"""When an answer goes to a human reviewer instead of straight to the asker.

One pure function, shared by the agent graph (``human_review`` routing) and
``evals/estimate_escalations.py`` (re-scoring stored eval results), so the
estimate and the runtime cannot drift apart.

Triggers (verifier mode only, except ``user_requested``):

- ``unverified``: the verifier deleted every claim and the answer became a refusal.
- ``pruned``: an answer was given, but some claims were deleted.
- ``coverage_incomplete``: an answer was given, but the verifier judged that
  it does not cover every part of the question.
- ``partial_refusal``: the model refused, yet the plan split the question into
  several sub-queries and the refusal note cites the context. Heuristic drawn
  from the 48-question end-to-end results (it separates zh-p01 from the
  out-of-corpus and unauthorized refusals there); not validated on new questions.
- ``user_requested``: the asker asked for a human.

Never escalated: a plain refusal (out of corpus, or a question whose answer the
asker's role cannot see — the role-scoped retriever makes the two look the
same, and they must). A user request on a plain refusal is declined; the
caller explains why instead (``handoff_declined``).
"""

from __future__ import annotations

import re
from enum import StrEnum

_MARKER = re.compile(r"\[(\d+)\]")


class EscalationReason(StrEnum):
    UNVERIFIED = "unverified"
    PRUNED = "pruned"
    COVERAGE_INCOMPLETE = "coverage_incomplete"
    PARTIAL_REFUSAL = "partial_refusal"
    USER_REQUESTED = "user_requested"


HANDOFF_DECLINED_TEXT = (
    "这个问题在你可查看的资料范围内没有答案，转人工后复核员也只能看到同样的资料，因此未转人工。"
)


HUMAN_REJECTED_TEXT = "人工复核未通过，暂不能给出答案。"
PENDING_REVIEW_TEXT = "该问题已转人工复核，复核完成后可凭复核编号查询结果。"


def cites_context(text: str, context_size: int) -> bool:
    """True if ``text`` carries at least one ``[n]`` that points into the context."""
    return any(1 <= int(m) <= context_size for m in _MARKER.findall(text))


def escalation_reasons(
    *,
    verifier_on: bool,
    refusal: bool,
    verification_refusal: bool,
    pruned: bool,
    coverage_complete: bool,
    multi_hop: bool,
    text: str,
    context_size: int,
    user_requested: bool,
) -> tuple[EscalationReason, ...]:
    """Every reason this answer should wait for a reviewer (empty: ship it).

    Args:
        verifier_on: The claim verifier ran (policy-zh); the first four
            triggers need its record.
        refusal: The final answer is a refusal (model or verifier).
        verification_refusal: The verifier turned the answer into a refusal.
        pruned: The verifier deleted at least one claim.
        coverage_complete: The verifier's coverage verdict on the last round.
        multi_hop: The planner split the question into several sub-queries.
        text: The final answer text (for a refusal: the model's note).
        context_size: Number of context chunks (valid ``[n]`` are 1..size).
        user_requested: The asker asked for a human.
    """
    reasons: list[EscalationReason] = []
    if verifier_on:
        if verification_refusal:
            reasons.append(EscalationReason.UNVERIFIED)
        elif refusal:
            if multi_hop and cites_context(text, context_size):
                reasons.append(EscalationReason.PARTIAL_REFUSAL)
        else:
            if pruned:
                reasons.append(EscalationReason.PRUNED)
            if not coverage_complete:
                reasons.append(EscalationReason.COVERAGE_INCOMPLETE)
    plain_refusal = refusal and not reasons
    if user_requested and not plain_refusal:
        reasons.append(EscalationReason.USER_REQUESTED)
    return tuple(reasons)


def handoff_declined(*, user_requested: bool, refusal: bool, reasons: tuple[object, ...]) -> bool:
    """The asker asked for a human, but the answer is a plain refusal."""
    return user_requested and refusal and not reasons
