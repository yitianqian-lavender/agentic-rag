"""Prompt-set selection: Chinese policy prompts vs. the NIST originals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag.agent.critic import critique_draft
from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.planner import plan_query
from agentic_rag.agent.prompt_sets import detect_prompt_set, prompt_name, resolve_prompt_set
from agentic_rag.agent.state import CriticIssue, CriticVerdict, Critique, IssueKind, PlanKind
from agentic_rag.agent.synthesizer import synthesize_draft
from agentic_rag.config import AgentSettings, Settings
from agentic_rag.pipeline.context import BuiltContext
from agentic_rag.prompts import load_prompt
from agentic_rag.providers.base import Completion, Message, Usage
from agentic_rag.rerank.base import NoopReranker

REPO_ROOT = Path(__file__).resolve().parents[3]
BASES = ("planner", "agent-synthesis", "critic", "agent-revise")


class RecordingLLM:
    """Returns canned replies in order and records every message list."""

    name = "recording"

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        system: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Completion:
        self.calls.append(list(messages))
        return Completion(text=self._replies.pop(0), model="m", usage=Usage.zero())


def _write_manifest(data_dir: Path, payload: object) -> None:
    corpus = data_dir / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")


# --- selection ------------------------------------------------------------------


def test_prompt_name_suffix() -> None:
    assert prompt_name("planner", "nist") == "planner"
    assert prompt_name("critic", "policy-zh") == "critic-zh"
    with pytest.raises(ValueError, match="unknown prompt set"):
        prompt_name("planner", "fr")


def test_detect_from_policy_manifest(tmp_path: Path) -> None:
    _write_manifest(tmp_path, {"corpus": "policy-zh", "documents": []})
    assert detect_prompt_set(tmp_path) == "policy-zh"


@pytest.mark.parametrize("payload", [{"documents": []}, {"corpus": "other"}, ["not", "a", "dict"]])
def test_detect_defaults_to_nist(tmp_path: Path, payload: object) -> None:
    _write_manifest(tmp_path, payload)
    assert detect_prompt_set(tmp_path) == "nist"


def test_detect_missing_or_broken_manifest(tmp_path: Path) -> None:
    assert detect_prompt_set(tmp_path) == "nist"
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "manifest.json").write_text("{broken", encoding="utf-8")
    assert detect_prompt_set(tmp_path) == "nist"


def test_explicit_setting_wins(tmp_path: Path) -> None:
    _write_manifest(tmp_path, {"corpus": "policy-zh"})
    assert resolve_prompt_set("nist", tmp_path) == "nist"
    assert resolve_prompt_set(None, tmp_path) == "policy-zh"


def test_pipeline_resolves_prompt_set_from_data_dir(tmp_path: Path) -> None:
    _write_manifest(tmp_path, {"corpus": "policy-zh"})
    settings = Settings(data_dir=tmp_path)
    pipeline = AgenticPipeline(object(), NoopReranker(), RecordingLLM([]), settings)  # type: ignore[arg-type]
    assert pipeline.prompt_set == "policy-zh"
    pinned = Settings(data_dir=tmp_path, agent=AgentSettings(prompt_set="nist"))
    assert AgenticPipeline(object(), NoopReranker(), RecordingLLM([]), pinned).prompt_set == "nist"  # type: ignore[arg-type]


# --- prompt files -----------------------------------------------------------------


def test_english_defaults_unchanged() -> None:
    """The zh prompts are separate names, so 'latest' for NIST is untouched."""
    assert [load_prompt(b).id for b in BASES] == [
        "planner.v1",
        "agent-synthesis.v2",
        "critic.v1",
        "agent-revise.v1",
    ]


def test_zh_prompts_render_and_keep_output_contracts() -> None:
    planner = load_prompt("planner-zh").render(question="问题")
    assert '{"classification": "direct"}' in planner and '"sub_queries"' in planner

    synthesis = load_prompt("agent-synthesis-zh").render(context="<excerpt/>", question="问题")
    assert "[NO_ANSWER]" in synthesis and "<excerpt/>" in synthesis

    critic = load_prompt("critic-zh").render(question="q", context="c", draft="d")
    for kind in IssueKind:
        assert kind.value in critic
    assert '{"verdict": "pass"}' in critic and '"revise"' in critic

    revise = load_prompt("agent-revise-zh").render(issues="- 问题")
    assert "- 问题" in revise and "[NO_ANSWER]" in revise


def test_planner_examples_do_not_leak_golden_questions() -> None:
    planner = load_prompt("planner-zh").text
    golden = REPO_ROOT / "evals" / "golden" / "policy-zh-v1.jsonl"
    for line in golden.read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["question"] not in planner


# --- nodes use the selected set ---------------------------------------------------


async def test_planner_uses_zh_prompt() -> None:
    llm = RecordingLLM(['{"classification": "direct"}'])
    result = await plan_query(llm, "数据二十条讲了什么？", prompt_set="policy-zh")  # type: ignore[arg-type]
    assert result.prompt_id == "planner-zh.v1"
    assert result.plan.kind == PlanKind.DIRECT
    assert "检索规划器" in llm.calls[0][0].content


async def test_synthesis_and_revise_use_zh_prompts() -> None:
    context = BuiltContext(
        text='<excerpt id=1 source="《文件》第一条">x</excerpt>', chunks=[], token_count=0
    )
    llm = RecordingLLM(["回答[1]。", "修改后的回答[1]。"])
    first = await synthesize_draft(llm, "问题", context, prompt_set="policy-zh")  # type: ignore[arg-type]
    assert first.prompt_id == "agent-synthesis-zh.v1"

    critique = Critique(
        verdict=CriticVerdict.REVISE,
        issues=(CriticIssue(kind=IssueKind.INCOMPLETE, detail="缺第二问", fix="补上"),),
    )
    await synthesize_draft(
        llm,  # type: ignore[arg-type]
        "问题",
        context,
        prior_draft=first.text,
        critique=critique,
        prompt_set="policy-zh",
    )
    revise_message = llm.calls[1][-1].content
    assert revise_message.startswith("审稿人对照摘录检查了你的草稿")
    assert "缺第二问" in revise_message


async def test_critic_uses_zh_prompt() -> None:
    context = BuiltContext(text="x", chunks=[], token_count=0)
    llm = RecordingLLM(['{"verdict": "pass"}'])
    result = await critique_draft(llm, "问题", context, "回答[1]。", prompt_set="policy-zh")  # type: ignore[arg-type]
    assert result.prompt_id == "critic-zh.v1"
    assert result.critique.verdict == CriticVerdict.PASS


def test_zh_prompts_contain_no_restricted_corpus_text() -> None:
    """Prompts reach every role, so they must not quote internal/confidential docs."""
    from agentic_rag.ingest.policy import load_policy_doc

    prompts = "".join(load_prompt(prompt_name(b, "policy-zh")).text for b in BASES)
    prompts += load_prompt("verifier-zh").text
    docs = [load_policy_doc(p) for p in (REPO_ROOT / "corpus" / "policy").glob("*.md")]
    # Restricted docs quote public titles; those fragments are public anyway.
    public_text = "".join(
        f"《{d.meta.title}》{d.body}" for d in docs if d.meta.access_level == "public"
    )
    for doc in docs:
        if doc.meta.access_level == "public":
            continue
        assert doc.meta.short_title not in prompts
        assert doc.meta.issuer.split("（")[0] not in prompts
        for clause in doc.clauses:
            text = clause.text
            for i in range(len(text) - 9):
                window = text[i : i + 10]
                if window in public_text:
                    continue
                assert window not in prompts, (doc.meta.doc_id, window)
