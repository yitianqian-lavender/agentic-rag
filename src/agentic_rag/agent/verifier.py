"""Claim-level citation verifier (policy-zh): replaces the critic.

One round = split the draft into units (``claims.split_claims``), run the
deterministic rule checks, then ONE LLM call that judges every unit against
the clauses it cites (several citations on one sentence are judged together)
and also judges whether the answer covers every part of the question.

Verdicts per claim: supported / unsupported / uncertain. ``uncertain`` does
not pass (it triggers the rewrite and, if it persists, deletion) but is
counted separately. A rule finding overrides an LLM "supported".

Unlike the upstream critic, which fails *open* to PASS on unparseable output,
the verifier fails *closed*: if the reply cannot be parsed, every claim is
``uncertain`` with error_type ``parse_error``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.agent.claims import ClaimSpan, RuleFinding, rule_findings, split_claims
from agentic_rag.agent.state import CriticIssue, CriticVerdict, Critique, IssueKind
from agentic_rag.pipeline.context import BuiltContext
from agentic_rag.prompts import load_prompt
from agentic_rag.providers.base import LLMProvider, Message, Role, Usage

VERDICTS = ("supported", "unsupported", "uncertain")
# Answer text when deleting the failing claims leaves nothing.
VERIFICATION_REFUSAL_TEXT = "回答中的主张都未能由所引条款支撑，已全部删除。"
ERROR_TYPES = (
    "qualifier_changed",
    "number_mismatch",
    "wrong_clause",
    "not_stated",
    "internal_as_national",
    "missing_internal_label",
    "uncited",
    "parse_error",
)

_REPAIR = (
    "你上一条回复不是要求的 JSON 对象。只回复一个 JSON 对象，形如 "
    '{"claims": [{"id": 1, "kind": "claim", "verdict": "supported", "error_type": null, '
    '"reason": "……"}], "coverage": {"complete": true, "missing": ""}}，'
    "claims 必须包含每个待核验句子的 id。不要代码块，不要其他文字。"
)

# Fixed revision instructions per error type (sent to the rewrite prompt).
_FIX = {
    "qualifier_changed": "恢复原文的限定程度（原则上 / 鼓励 / 探索 / 可以 等），不要写成硬性要求。",
    "number_mismatch": "数字、比例、期限按所引条款原文改正；原文没有的数字删去。",
    "wrong_clause": "改引真正写了这句话的条款；摘录中没有的，删去这句话。",
    "not_stated": "只写所引条款明确写了的内容；条款没写的，删去或换成真正写了的条款。",
    "internal_as_national": "写明这是机构内部规定，不得说成国家政策或普遍要求。",
    "missing_internal_label": "在这句话中注明所引文件是机构内部规定。",
    "uncited": "为这句话加上支撑它的条款引用；摘录中找不到依据的，删去这句话。",
    "parse_error": "核验未能完成；只保留能由所引条款原文直接支撑的内容。",
}
_ISSUE_KIND = {"uncited": IssueKind.UNCITED_CLAIM}


@dataclass(frozen=True, slots=True)
class ClaimCheck:
    """Verdict for one unit. ``kind`` connective units carry ``verdict=None``."""

    claim_id: int
    text: str
    markers: tuple[int, ...]
    chunk_ids: tuple[str, ...]
    labels: tuple[str, ...]
    kind: str  # claim | connective
    verdict: str | None
    error_type: str | None
    reason: str
    source: str  # rule | llm | rule+llm
    llm_verdict: str | None = None
    rule_findings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.kind == "connective" or self.verdict == "supported"

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.claim_id,
            "text": self.text,
            "markers": list(self.markers),
            "chunk_ids": list(self.chunk_ids),
            "labels": list(self.labels),
            "kind": self.kind,
            "verdict": self.verdict,
            "error_type": self.error_type,
            "reason": self.reason,
            "source": self.source,
            "llm_verdict": self.llm_verdict,
            "rule_findings": list(self.rule_findings),
        }


@dataclass(frozen=True, slots=True)
class Verification:
    """One verification round over one draft."""

    round_no: int
    checks: tuple[ClaimCheck, ...]
    spans: tuple[ClaimSpan, ...]
    coverage_complete: bool
    coverage_missing: str
    usage: Usage
    prompt_id: str
    parse_error: bool
    raw: str = field(repr=False, default="")

    @property
    def failing(self) -> tuple[ClaimCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)

    @property
    def passed(self) -> bool:
        return not self.failing and self.coverage_complete

    def to_critique(self) -> Critique:
        """Per-claim feedback in the shape the rewrite prompt already consumes."""
        if self.passed:
            return Critique(verdict=CriticVerdict.PASS)
        issues: list[CriticIssue] = []
        for c in self.failing:
            error = c.error_type or "not_stated"
            issues.append(
                CriticIssue(
                    kind=_ISSUE_KIND.get(error, IssueKind.UNSUPPORTED_CITATION),
                    detail=f"[{error}/{c.verdict}] 第{c.claim_id}句「{c.text}」：{c.reason}",
                    fix=_FIX.get(error, _FIX["not_stated"]),
                )
            )
        if not self.coverage_complete:
            issues.append(
                CriticIssue(
                    kind=IssueKind.INCOMPLETE,
                    detail=f"[coverage] 回答没有覆盖问题的这一部分：{self.coverage_missing}",
                    fix="补充回答这一部分；摘录中没有相关规定的，明确说明摘录未涉及。",
                )
            )
        return Critique(verdict=CriticVerdict.REVISE, issues=tuple(issues))

    def to_json(self) -> dict[str, Any]:
        return {
            "round": self.round_no,
            "claims": [c.to_json() for c in self.checks],
            "coverage": {"complete": self.coverage_complete, "missing": self.coverage_missing},
            "parse_error": self.parse_error,
            "prompt_id": self.prompt_id,
        }


def _clauses_block(context: BuiltContext, markers: list[int]) -> str:
    parts: list[str] = []
    for n in markers:
        chunk = context.chunks[n - 1].chunk
        level = chunk.access_level or "public"
        parts.append(f"[{n}] {chunk.citation_label}（{level}）\n{chunk.text}")
    return "\n\n".join(parts) if parts else "（无）"


def _parse(text: str, ids: set[int]) -> tuple[dict[int, dict[str, Any]], bool, str]:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise ValueError("missing claims list")
    out: dict[int, dict[str, Any]] = {}
    for item in data["claims"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), int):
            raise ValueError("bad claim item")
        kind = item.get("kind")
        verdict = item.get("verdict")
        if kind not in ("claim", "connective"):
            raise ValueError(f"bad kind {kind!r}")
        if kind == "claim" and verdict not in VERDICTS:
            raise ValueError(f"bad verdict {verdict!r}")
        error = item.get("error_type")
        if error is not None and error not in ERROR_TYPES:
            error = "not_stated"
        out[item["id"]] = {**item, "error_type": error}
    if set(out) != ids:
        raise ValueError(f"claim ids {sorted(out)} != expected {sorted(ids)}")
    coverage = data.get("coverage")
    if not isinstance(coverage, dict) or not isinstance(coverage.get("complete"), bool):
        raise ValueError("missing coverage")
    return out, coverage["complete"], str(coverage.get("missing") or "")


def _merge(
    span: ClaimSpan,
    context: BuiltContext,
    findings: list[RuleFinding],
    judged: dict[str, Any] | None,
) -> ClaimCheck:
    valid = [n for n in span.markers if 1 <= n <= len(context.chunks)]
    chunks = [context.chunks[n - 1].chunk for n in valid]

    def make(
        *,
        kind: str,
        verdict: str | None,
        error_type: str | None,
        reason: str,
        source: str,
        llm_verdict: str | None = None,
    ) -> ClaimCheck:
        return ClaimCheck(
            claim_id=span.claim_id,
            text=span.text,
            markers=tuple(valid),
            chunk_ids=tuple(c.chunk_id for c in chunks),
            labels=tuple(c.inline_label for c in chunks),
            kind=kind,
            verdict=verdict,
            error_type=error_type,
            reason=reason,
            source=source,
            llm_verdict=llm_verdict,
            rule_findings=tuple(f"{f.error_type}: {f.detail}" for f in findings),
        )

    if judged is None:  # parse failure: fail closed
        return make(
            kind="claim",
            verdict="uncertain",
            error_type="parse_error",
            reason="核验输出无法解析",
            source="llm",
        )
    kind = "claim" if span.markers else str(judged["kind"])
    llm_verdict = judged.get("verdict") if kind == "claim" else None
    if kind == "claim" and llm_verdict not in VERDICTS:
        llm_verdict = "uncertain"
    if findings:
        first = findings[0]
        return make(
            kind="claim",
            verdict="unsupported",
            error_type=first.error_type,
            reason="；".join(f.detail for f in findings),
            source="rule+llm" if llm_verdict in ("unsupported", "uncertain") else "rule",
            llm_verdict=llm_verdict,
        )
    if kind == "connective":
        return make(
            kind="connective",
            verdict=None,
            error_type=None,
            reason=str(judged.get("reason") or ""),
            source="llm",
        )
    error = judged.get("error_type") if llm_verdict != "supported" else None
    if llm_verdict != "supported" and error is None:
        error = "uncited" if not span.markers else "not_stated"
    return make(
        kind="claim",
        verdict=llm_verdict,
        error_type=error,
        reason=str(judged.get("reason") or ""),
        source="llm",
        llm_verdict=llm_verdict,
    )


async def verify_draft(
    llm: LLMProvider,
    question: str,
    context: BuiltContext,
    draft: str,
    *,
    round_no: int,
    model: str | None = None,
    max_tokens: int = 2048,
    prompt_version: int | None = None,
    max_parse_retries: int = 1,
) -> Verification:
    """Verify every claim of ``draft`` against the clauses it cites."""
    prompt = load_prompt("verifier-zh", version=prompt_version)
    spans = split_claims(draft)
    context_chunks = [s.chunk for s in context.chunks]

    labelled: set[str] = set()
    findings: dict[int, list[RuleFinding]] = {}
    for span in spans:
        cited = [context.chunks[n - 1].chunk for n in span.markers if 1 <= n <= len(context.chunks)]
        findings[span.claim_id] = rule_findings(span, cited, context_chunks, labelled_docs=labelled)

    if not spans:
        return Verification(
            round_no=round_no,
            checks=(),
            spans=(),
            coverage_complete=False,
            coverage_missing="回答为空",
            usage=Usage.zero(),
            prompt_id=prompt.id,
            parse_error=False,
        )

    # All excerpts are shown (so a misattributed claim can be pointed at the
    # clause that does say it); each sentence is judged on its own citations.
    used = list(range(1, len(context.chunks) + 1))
    claims_json = json.dumps(
        [{"id": s.claim_id, "text": s.text, "citations": list(s.markers)} for s in spans],
        ensure_ascii=False,
        indent=1,
    )
    rendered = prompt.render(
        question=question,
        clauses=_clauses_block(context, used),
        claims=claims_json,
        answer=draft,
    )
    messages: list[Message] = [Message(role=Role.USER, content=rendered)]
    usage = Usage.zero()
    raw = ""
    parsed: tuple[dict[int, dict[str, Any]], bool, str] | None = None
    ids = {s.claim_id for s in spans}
    for _ in range(max_parse_retries + 1):
        completion = await llm.complete(
            messages, model=model, max_tokens=max_tokens, temperature=0.0
        )
        usage = usage + completion.usage
        raw = completion.text
        try:
            parsed = _parse(raw, ids)
            break
        except (ValueError, json.JSONDecodeError):
            messages = [
                *messages,
                Message(role=Role.ASSISTANT, content=raw),
                Message(role=Role.USER, content=_REPAIR),
            ]

    if parsed is None:
        checks = tuple(_merge(s, context, findings[s.claim_id], None) for s in spans)
        return Verification(
            round_no=round_no,
            checks=checks,
            spans=tuple(spans),
            coverage_complete=False,
            coverage_missing="核验输出无法解析",
            usage=usage,
            prompt_id=prompt.id,
            parse_error=True,
            raw=raw,
        )

    judged, complete, missing = parsed
    checks = tuple(_merge(s, context, findings[s.claim_id], judged[s.claim_id]) for s in spans)
    return Verification(
        round_no=round_no,
        checks=checks,
        spans=tuple(spans),
        coverage_complete=complete,
        coverage_missing=missing,
        usage=usage,
        prompt_id=prompt.id,
        parse_error=False,
        raw=raw,
    )
