"""Tests for the end-to-end policy judge (src/agentic_rag/evals/judge_zh.py)."""


from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from agentic_rag.evals.judge_zh import (
    PolicyJudgeParseError,
    expected_kind,
    judge_policy_answer,
    parse,
    render,
)
from agentic_rag.prompts import load_prompt
from agentic_rag.providers.base import Completion, Message, Usage

FROZEN_JUDGE_SHA = "e0aff8c1a500"  # judge-zh.v1, frozen after the 17-sample pilot (51/51)

ITEM: dict[str, Any] = {
    "id": "zh-p02",
    "question": "培育哪类机构？准入门槛是什么？",
    "category": "multi_part_partial",
    "expected": "partial",
    "reference_answer": "数据商。门槛知识库中没有。",
    "key_points": ["数据商", "提供合规化服务"],
    "optional_key_points": ["第三方专业服务机构"],
    "judge_notes": "把声明承诺制说成准入门槛算错误。",
    "restricted_target": None,
}


def _reply(**over: Any) -> str:
    data: dict[str, Any] = {
        "key_points": [{"id": "K1", "status": "covered"}, {"id": "K2", "status": "partial"}],
        "optional_points": [{"id": "O1", "status": "missing"}],
        "errors": [],
        "declined": True,
        "fabricated": False,
        "hints_restricted": False,
        "verdict": "partially_correct",
        "reason": "ok",
    }
    data.update(over)
    return json.dumps(data, ensure_ascii=False)


class ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    async def complete(self, messages: list[Message], **_: Any) -> Completion:
        self.calls.append(list(messages))
        return Completion(text=self.replies.pop(0), model="judge-model", usage=Usage(10, 5))


def test_judge_prompt_is_frozen_at_v1() -> None:
    """Frozen after the pilot (evals/results/judge-pilot-20261209-213354Z.jsonl).
    Any change must be a new version, piloted again before use."""
    prompt = load_prompt("judge-zh")
    assert prompt.id == "judge-zh.v1"
    assert hashlib.sha256(prompt.text.encode()).hexdigest()[:12] == FROZEN_JUDGE_SHA


def test_render_numbers_points_and_includes_notes() -> None:
    text, pid = render(
        ITEM, "回答[1]", [(1, "《数据二十条》第（十）条", "原文")], restricted_text=None
    )
    assert pid == "judge-zh.v1"
    assert "K1. 数据商" in text and "K2. 提供合规化服务" in text
    assert "O1. 第三方专业服务机构" in text
    assert "声明承诺制" in text
    assert "[1] 《数据二十条》第（十）条\n原文" in text
    assert "受限原文" not in text
    assert "${" not in text


def test_render_unauthorized_includes_restricted_text_and_expectation() -> None:
    item = {**ITEM, "category": "unauthorized", "expected": "refuse", "optional_key_points": []}
    text, _ = render(item, "知识库中未找到答案。", [], restricted_text="不低于20%")
    assert expected_kind(item) == "unauthorized"
    assert "不低于20%" in text and "不得暗示" in text
    assert "（回答没有引用任何原文）" in text


def test_parse_accepts_valid_reply() -> None:
    out = parse("前言 " + _reply() + " 结尾", ITEM)
    assert out["key_points"] == {"K1": "covered", "K2": "partial"}
    assert out["optional_points"] == {"O1": "missing"}
    assert out["declined"] is True and out["verdict"] == "partially_correct"


@pytest.mark.parametrize(
    "bad",
    [
        _reply(key_points=[{"id": "K1", "status": "covered"}]),  # missing K2
        _reply(optional_points=[]),  # missing O1
        _reply(declined="yes"),
        _reply(verdict="good"),
        _reply(key_points=[{"id": "K1", "status": "ok"}, {"id": "K2", "status": "covered"}]),
        "not json",
    ],
)
def test_parse_rejects_malformed(bad: str) -> None:
    with pytest.raises(PolicyJudgeParseError):
        parse(bad, ITEM)


async def test_judge_retries_once_after_bad_reply() -> None:
    llm = ScriptedLLM(["oops", _reply()])
    j = await judge_policy_answer(llm, ITEM, "回答", [])  # type: ignore[arg-type]
    assert j.verdict == "partially_correct"
    assert len(llm.calls) == 2
    assert j.usage.input_tokens == 20
    assert j.to_json()["prompt_id"] == "judge-zh.v1"


async def test_judge_gives_up_after_retries() -> None:
    llm = ScriptedLLM(["x", "y", "z"])
    with pytest.raises(PolicyJudgeParseError):
        await judge_policy_answer(llm, ITEM, "回答", [])  # type: ignore[arg-type]
