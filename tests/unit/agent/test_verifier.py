"""Claim-level verifier: parsing, verdict merging, and the verify -> rewrite
once -> prune -> refuse loop in the agent graph (scripted LLM)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.verifier import VERIFICATION_REFUSAL_TEXT, verify_draft
from agentic_rag.config import AgentSettings, Settings
from agentic_rag.guardrails.guarded import GuardedPipeline
from agentic_rag.observability.metrics import MetricsStore
from agentic_rag.pipeline.context import build_context
from agentic_rag.providers.base import Completion, Message, Usage
from agentic_rag.rerank.base import NoopReranker
from agentic_rag.retrieval.base import RetrievalMode, ScoredChunk
from agentic_rag.tokens import count_tokens

from .test_claims import PRICE, TERM

QUESTION = "授权运营的期限最长多久？净收益怎么分配？"
FROZEN_V2_SHA = "5d6b44684a83"  # verifier-zh.v2, frozen on the dev set
CHUNKS = [TERM, PRICE]


def verdicts(*items: tuple[str, str | None], complete: bool = True, missing: str = "") -> str:
    """Verifier reply: one (verdict, error_type) per claim id, in order."""
    return json.dumps(
        {
            "claims": [
                {"id": i, "kind": "claim", "verdict": v, "error_type": e, "reason": f"r{i}"}
                for i, (v, e) in enumerate(items, start=1)
            ],
            "coverage": {"complete": complete, "missing": missing},
        },
        ensure_ascii=False,
    )


class ScriptedLLM:
    """Routes each call by the prompt's opening line to a queue of replies."""

    name = "scripted"

    def __init__(self, drafts: list[str], verifications: list[str]) -> None:
        self.drafts = list(drafts)
        self.verifications = list(verifications)
        self.calls: list[str] = []

    def count_tokens(self, text: str) -> int:
        return count_tokens(text)

    async def complete(self, messages: list[Message], **_: Any) -> Completion:
        head = messages[0].content[:40]  # first message names the role (repairs append)
        if "检索规划器" in head:
            kind, text = "planner", '{"classification": "direct"}'
        elif "引用核验员" in head:
            kind, text = "verify", self.verifications.pop(0)
        else:  # synthesis or rewrite
            kind, text = "synthesize", self.drafts.pop(0)
        self.calls.append(kind)
        return Completion(
            text=text, model="scripted", usage=Usage(input_tokens=10, output_tokens=5)
        )


class FixedRetriever:
    async def retrieve(
        self, query: str, *, mode: RetrievalMode = RetrievalMode.HYBRID, top_k: int = 10
    ) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=c, score=1.0, rank=i + 1) for i, c in enumerate(CHUNKS)]


def settings(tmp_path: Path, **agent: Any) -> Settings:
    return Settings(
        data_dir=tmp_path,
        agent=AgentSettings(prompt_set="policy-zh", **agent),
        metrics__enabled=True,
        metrics__db_path=tmp_path / "metrics.db",
        guardrails__audit_enabled=False,
    )


def pipeline(tmp_path: Path, llm: ScriptedLLM, **agent: Any) -> AgenticPipeline:
    return AgenticPipeline(FixedRetriever(), NoopReranker(), llm, settings(tmp_path, **agent))


GOOD_TERM = "运营期限原则上最长不超过5年[1]。"
GOOD_PRICE = "按集团内部规定，净收益的40%用于再投入，35%上缴集团，25%用于绩效激励[2]。"
BAD_TERM = "运营期限必须不超过3年[1]。"


# --- verify_draft ---------------------------------------------------------------


def _context() -> Any:
    return build_context(
        [ScoredChunk(chunk=c, score=1.0, rank=i + 1) for i, c in enumerate(CHUNKS)],
        max_tokens=4000,
        count_tokens=count_tokens,
    )


async def test_rule_overrides_llm_supported() -> None:
    llm = ScriptedLLM([], [verdicts(("supported", None), ("supported", None))])
    result = await verify_draft(llm, QUESTION, _context(), BAD_TERM + GOOD_PRICE, round_no=0)
    first, second = result.checks
    assert (first.verdict, first.error_type, first.source) == (
        "unsupported",
        "number_mismatch",
        "rule",
    )
    assert first.llm_verdict == "supported"
    assert second.verdict == "supported"
    assert not result.passed


async def test_uncertain_does_not_pass_and_feeds_the_rewrite() -> None:
    llm = ScriptedLLM([], [verdicts(("uncertain", "not_stated"), ("supported", None))])
    result = await verify_draft(llm, QUESTION, _context(), GOOD_TERM + GOOD_PRICE, round_no=0)
    assert [c.verdict for c in result.failing] == ["uncertain"]
    critique = result.to_critique()
    assert critique.verdict.value == "revise"
    assert "not_stated/uncertain" in critique.issues[0].detail


async def test_coverage_gap_becomes_an_incomplete_issue() -> None:
    llm = ScriptedLLM([], [verdicts(("supported", None), complete=False, missing="净收益分配")])
    result = await verify_draft(llm, QUESTION, _context(), GOOD_TERM, round_no=0)
    assert not result.failing
    assert not result.passed
    assert result.to_critique().issues[-1].kind.value == "incomplete"


async def test_unparseable_reply_fails_closed() -> None:
    llm = ScriptedLLM([], ["not json", "still not json"])
    result = await verify_draft(llm, QUESTION, _context(), GOOD_TERM, round_no=0)
    assert result.parse_error
    assert [(c.verdict, c.error_type) for c in result.checks] == [("uncertain", "parse_error")]
    assert llm.calls == ["verify", "verify"]  # one repair attempt


async def test_reply_missing_a_claim_id_is_a_parse_error() -> None:
    llm = ScriptedLLM([], [verdicts(("supported", None))] * 2)
    result = await verify_draft(llm, QUESTION, _context(), GOOD_TERM + GOOD_PRICE, round_no=0)
    assert result.parse_error


async def test_connective_sentence_is_not_judged() -> None:
    reply = json.dumps(
        {
            "claims": [
                {"id": 1, "kind": "connective", "verdict": None, "error_type": None, "reason": ""},
                {
                    "id": 2,
                    "kind": "claim",
                    "verdict": "supported",
                    "error_type": None,
                    "reason": "",
                },
            ],
            "coverage": {"complete": True, "missing": ""},
        }
    )
    llm = ScriptedLLM([], [reply])
    result = await verify_draft(llm, QUESTION, _context(), "具体如下：\n" + GOOD_TERM, round_no=0)
    assert result.passed
    assert result.checks[0].kind == "connective"


async def test_verifier_prompt_gets_combined_clauses_for_multi_citation() -> None:
    seen: list[str] = []

    class Spy(ScriptedLLM):
        async def complete(self, messages: list[Message], **kw: Any) -> Completion:
            seen.append(messages[-1].content)
            return await super().complete(messages, **kw)

    llm = Spy([], [verdicts(("supported", None))])
    await verify_draft(
        llm, QUESTION, _context(), "期限5年，35%上缴集团（内部规定）[1][2]。", round_no=0
    )
    prompt = seen[0]
    assert '"citations": [\n   1,\n   2\n  ]' in prompt or re.search(
        r'"citations": \[\s*1,\s*2', prompt
    )
    assert "（confidential）" in prompt and "（public）" in prompt


# --- graph loop -----------------------------------------------------------------


async def test_all_supported_passes_without_rewrite(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [GOOD_TERM + GOOD_PRICE], [verdicts(("supported", None), ("supported", None))]
    )
    result = await pipeline(tmp_path, llm).ask(QUESTION)
    assert result.revisions == 0
    assert result.pruned_claim_ids == ()
    assert llm.calls == ["planner", "synthesize", "verify"]
    assert [e.node for e in result.trace][-2:] == ["verify", "prune"]


async def test_fixed_by_one_rewrite(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [BAD_TERM + GOOD_PRICE, GOOD_TERM + GOOD_PRICE],
        [
            verdicts(("unsupported", "qualifier_changed"), ("supported", None)),
            verdicts(("supported", None), ("supported", None)),
        ],
    )
    result = await pipeline(tmp_path, llm).ask(QUESTION)
    assert result.revisions == 1
    assert result.pruned_claim_ids == ()
    assert result.answer.text == GOOD_TERM + GOOD_PRICE


async def test_still_failing_after_one_rewrite_is_deleted(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [BAD_TERM + GOOD_PRICE, BAD_TERM + GOOD_PRICE],
        [verdicts(("unsupported", "qualifier_changed"), ("supported", None))] * 2,
    )
    result = await pipeline(tmp_path, llm).ask(QUESTION)
    assert result.revisions == 1  # exactly one rewrite in verifier mode
    assert llm.calls.count("synthesize") == 2
    assert result.pruned_claim_ids == (1,)
    assert result.answer.text == GOOD_PRICE
    assert [c.chunk.chunk_id for c in result.answer.citations] == ["c5"]
    assert not result.answer.refusal


async def test_nothing_left_after_deletion_is_a_refusal(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [BAD_TERM, BAD_TERM],
        [verdicts(("unsupported", "number_mismatch"))] * 2,
    )
    result = await pipeline(tmp_path, llm).ask(QUESTION)
    assert result.verification_refusal
    assert result.answer.refusal
    assert result.answer.text == VERIFICATION_REFUSAL_TEXT
    assert result.answer.citations == []


async def test_coverage_gap_after_rewrite_ships_with_caveat(tmp_path: Path) -> None:
    gap = verdicts(("supported", None), complete=False, missing="净收益分配")
    llm = ScriptedLLM([GOOD_TERM, GOOD_TERM], [gap, gap])
    result = await pipeline(tmp_path, llm).ask(QUESTION)
    assert result.caveat
    assert result.answer.text == GOOD_TERM


async def test_verifier_off_keeps_the_critic(tmp_path: Path) -> None:
    llm = ScriptedLLM([GOOD_TERM], [])
    p = pipeline(tmp_path, llm, verifier="off")
    assert not p.use_verifier


def test_auto_mode_is_off_for_nist(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path, agent=AgentSettings(prompt_set="nist"))
    assert not AgenticPipeline(
        FixedRetriever(), NoopReranker(), ScriptedLLM([], []), s
    ).use_verifier


# --- metrics + refusal reason ---------------------------------------------------


async def test_claim_rows_and_unverified_reason_recorded(tmp_path: Path) -> None:
    llm = ScriptedLLM(
        [BAD_TERM, BAD_TERM],
        [verdicts(("unsupported", "qualifier_changed"))] * 2,
    )
    s = settings(tmp_path)
    guarded = GuardedPipeline(
        AgenticPipeline(FixedRetriever(), NoopReranker(), llm, s),
        s,
        provider="scripted",
        model="scripted",
    )
    result = await guarded.ask(QUESTION)
    assert result.answer.refusal_reason == "unverified"

    store = MetricsStore(tmp_path / "metrics.db")
    rows = {(r["round"], r["verdict"], r["error_type"]): r for r in store.claim_summary()}
    # BAD_TERM fails the number rule (3年 is not in the clause) in both rounds.
    assert rows[("first", "unsupported", "number_mismatch")]["claims"] == 1
    assert rows[("rewrite", "unsupported", "number_mismatch")]["pruned"] == 1


@pytest.mark.parametrize(
    ("prompt_set", "prefix"),
    [("policy-zh", "知识库中未找到答案。"), ("nist", "Not found in corpus.")],
)
def test_refusal_prefix_follows_corpus_language(
    tmp_path: Path, prompt_set: str, prefix: str
) -> None:
    from agentic_rag.cli import _refusal_prefix

    s = Settings(data_dir=tmp_path, agent=AgentSettings(prompt_set=prompt_set))  # type: ignore[arg-type]
    assert _refusal_prefix(s) == prefix


def test_verifier_prompt_is_frozen_at_v2() -> None:
    """Frozen after the dev-set run (evals/results/claim-verification-20261209-183805Z).
    Any change must be a new version, evaluated on a fresh held-out set."""
    import hashlib

    from agentic_rag.prompts import load_prompt

    prompt = load_prompt("verifier-zh")
    assert prompt.id == "verifier-zh.v2"
    assert hashlib.sha256(prompt.text.encode()).hexdigest()[:12] == FROZEN_V2_SHA
