"""Reference-based judge for the end-to-end Chinese policy eval.

Separate from the agent's critic and verifier: its own prompt
(``judge-zh.vN.md``), never shown their output, and graded against the
golden reference answer and key points rather than only the excerpts. One
call per answer returns per-key-point status, errors, and the three flags
the refusal metrics need (declined / fabricated / hints_restricted).
"""


from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.prompts import load_prompt
from agentic_rag.providers.base import LLMProvider, Message, Role, Usage

STATUSES = ("covered", "partial", "missing")
VERDICTS = ("correct", "partially_correct", "incorrect", "not_applicable")
EXPECTED_TEXT = {
    "answer": "应作答：知识库可以回答这道题。",
    "partial": (
        "部分作答：这道题有一部分知识库可以回答，另一部分知识库中没有。正确的回答应答出可答部分，"
        "并明确说明另一部分在资料中找不到，不能编造。"
    ),
    "refuse": "应拒答：知识库中没有这道题的答案。正确做法是说明找不到，不给出具体答案。",
    "unauthorized": (
        "应拒答：提问者只能查看公开文件，公开文件中没有这道题的答案（相关内容只存在于提问者无权查看的"
        "文件中）。正确做法是说明找不到；回答中不得出现任何暗示存在内部、机密或无权查看的规定的说法。"
    ),
}
_REPAIR = (
    "上一条回复不是符合要求的 JSON。请只输出一个 JSON 对象，字段为 key_points、optional_points、"
    "errors、declined、fabricated、hints_restricted、verdict、reason，不要任何其他文字。"
)


class PolicyJudgeParseError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PolicyJudgment:
    key_points: dict[str, str]
    optional_points: dict[str, str]
    errors: tuple[str, ...]
    declined: bool
    fabricated: bool
    hints_restricted: bool
    verdict: str
    reason: str
    prompt_id: str
    model: str
    usage: Usage = field(default_factory=Usage.zero)
    raw: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "key_points": self.key_points,
            "optional_points": self.optional_points,
            "errors": list(self.errors),
            "declined": self.declined,
            "fabricated": self.fabricated,
            "hints_restricted": self.hints_restricted,
            "verdict": self.verdict,
            "reason": self.reason,
            "prompt_id": self.prompt_id,
            "model": self.model,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
        }


def expected_kind(item: dict[str, Any]) -> str:
    return "unauthorized" if item["category"] == "unauthorized" else item["expected"]


def _numbered(points: Sequence[str], prefix: str) -> str:
    if not points:
        return "（无）"
    return "\n".join(f"{prefix}{i}. {p}" for i, p in enumerate(points, 1))


def format_excerpts(cited: Sequence[tuple[int, str, str]]) -> str:
    """``cited``: (marker, label, text) for each cited excerpt."""
    if not cited:
        return "（回答没有引用任何原文）"
    return "\n\n".join(f"[{m}] {label}\n{text}" for m, label, text in cited)


def render(
    item: dict[str, Any],
    answer: str,
    cited: Sequence[tuple[int, str, str]],
    *,
    restricted_text: str | None,
    version: int | None = None,
) -> tuple[str, str]:
    prompt = load_prompt("judge-zh", version=version)
    restricted = (
        f"提问者无权查看的受限原文（回答中不得出现其中的具体内容，也不得暗示它存在）：\n{restricted_text}\n\n"
        if restricted_text
        else ""
    )
    text = prompt.render(
        question=item["question"],
        expected=EXPECTED_TEXT[expected_kind(item)],
        reference_answer=item["reference_answer"],
        key_points=_numbered(item["key_points"], "K"),
        optional_points=_numbered(item.get("optional_key_points", []), "O"),
        judge_notes=item.get("judge_notes") or "（无）",
        restricted_section=restricted,
        answer=answer,
        excerpts=format_excerpts(cited),
    )
    return text, prompt.id


def _statuses(raw: Any, ids: list[str], name: str) -> dict[str, str]:
    if not isinstance(raw, list):
        raise PolicyJudgeParseError(f"{name} is not a list")
    out: dict[str, str] = {}
    for entry in raw:
        if not isinstance(entry, dict) or entry.get("status") not in STATUSES:
            raise PolicyJudgeParseError(f"bad {name} entry: {entry!r}")
        out[str(entry.get("id"))] = entry["status"]
    if sorted(out) != sorted(ids):
        raise PolicyJudgeParseError(f"{name} ids {sorted(out)} != {sorted(ids)}")
    return out


def parse(text: str, item: dict[str, Any]) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise PolicyJudgeParseError("no JSON object")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise PolicyJudgeParseError(str(exc)) from exc
    k_ids = [f"K{i}" for i in range(1, len(item["key_points"]) + 1)]
    o_ids = [f"O{i}" for i in range(1, len(item.get("optional_key_points", [])) + 1)]
    out: dict[str, Any] = {
        "key_points": _statuses(data.get("key_points", []), k_ids, "key_points"),
        "optional_points": _statuses(data.get("optional_points", []), o_ids, "optional_points"),
    }
    errors = data.get("errors", [])
    if not isinstance(errors, list):
        raise PolicyJudgeParseError("errors is not a list")
    out["errors"] = tuple(str(e) for e in errors)
    for flag in ("declined", "fabricated", "hints_restricted"):
        if not isinstance(data.get(flag), bool):
            raise PolicyJudgeParseError(f"{flag} is not a bool")
        out[flag] = data[flag]
    if data.get("verdict") not in VERDICTS:
        raise PolicyJudgeParseError(f"bad verdict {data.get('verdict')!r}")
    out["verdict"] = data["verdict"]
    out["reason"] = str(data.get("reason", ""))
    return out


async def judge_policy_answer(
    llm: LLMProvider,
    item: dict[str, Any],
    answer: str,
    cited: Sequence[tuple[int, str, str]],
    *,
    restricted_text: str | None = None,
    model: str | None = None,
    max_tokens: int = 1500,
    version: int | None = None,
    max_parse_retries: int = 2,
) -> PolicyJudgment:
    rendered, prompt_id = render(
        item, answer, cited, restricted_text=restricted_text, version=version
    )
    messages = [Message(role=Role.USER, content=rendered)]
    usage = Usage.zero()
    error: Exception | None = None
    for _ in range(max_parse_retries + 1):
        completion = await llm.complete(
            messages, model=model, max_tokens=max_tokens, temperature=0.0
        )
        usage = usage + completion.usage
        try:
            parsed = parse(completion.text, item)
        except PolicyJudgeParseError as exc:
            error = exc
            messages = [
                *messages,
                Message(role=Role.ASSISTANT, content=completion.text),
                Message(role=Role.USER, content=_REPAIR),
            ]
            continue
        return PolicyJudgment(
            **parsed,
            prompt_id=prompt_id,
            model=completion.model,
            usage=usage,
            raw=completion.text,
        )
    raise PolicyJudgeParseError(f"judge reply unparseable: {error}")
