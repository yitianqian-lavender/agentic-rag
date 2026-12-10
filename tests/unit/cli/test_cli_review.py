"""CLI review commands: list/show/approve/edit/reject/export on a real ticket."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentic_rag import cli
from agentic_rag.agent.checkpoint import open_checkpointer
from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.review import ReviewStore
from agentic_rag.config import get_settings, review_db_path
from agentic_rag.guardrails.guarded import GuardedPipeline
from agentic_rag.rerank.base import NoopReranker

from ..agent.test_human_review import pruning_llm
from ..agent.test_verifier import GOOD_PRICE, QUESTION, FixedRetriever, settings

runner = CliRunner()


@pytest.fixture
def data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.setattr("agentic_rag.config.load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("AGENTIC_RAG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AGENTIC_RAG_PROVIDER", "stub")
    monkeypatch.setenv("AGENTIC_RAG_METRICS__ENABLED", "false")
    monkeypatch.setenv("AGENTIC_RAG_GUARDRAILS__AUDIT_ENABLED", "false")
    monkeypatch.setenv("AGENTIC_RAG_AGENT__PROMPT_SET", "policy-zh")
    monkeypatch.setenv("AGENTIC_RAG_AGENT__HUMAN_REVIEW", "on")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def escalate(asker_role: str = "confidential") -> str:
    """Ask once through the guarded agent (scripted answer that gets pruned)
    and store the ticket where the CLI looks for it."""
    s = settings(get_settings().data_dir)
    path = review_db_path(get_settings())

    async def _run() -> str:
        async with open_checkpointer(path) as saver:
            agent = AgenticPipeline(
                FixedRetriever(), NoopReranker(), pruning_llm(), s, checkpointer=saver
            )
            res = await GuardedPipeline(agent, s, provider="stub", model="stub").ask(QUESTION)
            assert res.agent is not None and res.agent.pending_review is not None
            rid = res.agent.pending_review
            ReviewStore(path).create(
                rid,
                question=QUESTION,
                asker_role=asker_role,
                reasons=res.agent.escalation,
                mode="hybrid",
            )
            return rid

    return asyncio.run(_run())


def test_list_respects_reviewer_role(data_dir: Path) -> None:
    rid = escalate()
    ok = runner.invoke(cli.app, ["review", "list", "--reviewer-role", "confidential", "--json"])
    assert ok.exit_code == 0, ok.output
    assert [r["review_id"] for r in json.loads(ok.stdout)] == [rid]
    low = runner.invoke(cli.app, ["review", "list", "--reviewer-role", "internal", "--json"])
    assert json.loads(low.stdout) == []


def test_show_hides_tickets_above_the_reviewer(data_dir: Path) -> None:
    rid = escalate()
    shown = runner.invoke(cli.app, ["review", "show", rid, "--reviewer-role", "confidential"])
    assert shown.exit_code == 0, shown.output
    assert "核验记录" in shown.stdout and "pruned" in shown.stdout
    hidden = runner.invoke(cli.app, ["review", "show", rid, "--reviewer-role", "internal"])
    assert hidden.exit_code == 1
    assert "not found" in hidden.output


def test_approve_then_second_decision_fails(data_dir: Path) -> None:
    rid = escalate()
    args = ["--reviewer", "li", "--reviewer-role", "confidential"]
    ok = runner.invoke(cli.app, ["review", "approve", rid, *args])
    assert ok.exit_code == 0, ok.output
    assert f"{rid}: approved" in ok.stdout and GOOD_PRICE in ok.stdout
    again = runner.invoke(cli.app, ["review", "reject", rid, *args, "--reason", "x"])
    assert again.exit_code == 1


def test_edit_warns_and_export_writes_candidate(data_dir: Path) -> None:
    rid = escalate()
    edited = runner.invoke(
        cli.app,
        [
            "review",
            "edit",
            rid,
            "--reviewer",
            "li",
            "--reviewer-role",
            "confidential",
            "--reason",
            "补回期限",
            "--answer",
            "运营期限原则上最长不超过3年[1]。",
        ],
    )
    assert edited.exit_code == 0, edited.output
    assert "number_mismatch" in edited.output  # warned, not blocked
    out = data_dir / "cand.jsonl"
    exp = runner.invoke(cli.app, ["review", "export", "--out", str(out)])
    assert exp.exit_code == 0, exp.output
    (item,) = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert item["source"] == "human_review" and item["review_id"] == rid
    assert item["needs_check"] is True


def test_reject_needs_a_reason(data_dir: Path) -> None:
    rid = escalate()
    res = runner.invoke(
        cli.app, ["review", "reject", rid, "--reviewer", "li", "--reviewer-role", "confidential"]
    )
    assert res.exit_code != 0


def test_handoff_needs_review_on(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_RAG_AGENT__HUMAN_REVIEW", "off")
    get_settings.cache_clear()
    res = runner.invoke(cli.app, ["ask", "问题", "--agentic", "--handoff"])
    assert res.exit_code != 0
    assert "human_review" in res.output
