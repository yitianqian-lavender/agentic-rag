# Chinese text processing: full-width punctuation and digits are intentional.
# ruff: noqa: RUF001, RUF002
"""Deterministic half of claim-level citation verification (policy-zh).

* ``split_claims``: cut an answer into sentence-level units, each with the
  ``[n]`` markers it carries. The LLM verifier judges these units; pruning
  deletes them by span, so every unit keeps its exact position in the text.
* ``normalize_numbers`` / ``number_tokens``: Chinese numerals and percentages
  in a canonical form (五年 -> 5年, 百分之二十五 -> 25%) so a claim's figures
  can be matched against the cited clauses' figures.
* ``rule_findings``: checks that need no model and are reproducible:
  numbers must appear in the cited clauses, non-public clauses must be
  labelled as internal rules, and a 《简称》第X条 written in the sentence must
  be one of the clauses the sentence's markers point to.

Known limitation: a figure the answer *derives* (e.g. "合计 75%" from 40% +
35%) is not in any clause and is flagged as number_mismatch.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from agentic_rag.retrieval.base import ChunkRecord, clause_display

# --- splitting ------------------------------------------------------------------

_TERMINATORS = "。！？；!?;\n"
_MARKER = re.compile(r"\[(\d+)\]")
# After a terminator: closing quotes/brackets and citation markers still
# belong to the sentence ("……分配。[1]").
_TRAIL = re.compile(r"[”’」』）)]*(?:[ \t]*\[\d+\])*")
_CONTENT = re.compile(r"[一-鿿A-Za-z0-9]")


@dataclass(frozen=True, slots=True)
class ClaimSpan:
    """One sentence-level unit of an answer. ``end`` is exclusive."""

    claim_id: int
    start: int
    end: int
    text: str
    markers: tuple[int, ...]


def _content_len(segment: str) -> int:
    return len(_CONTENT.findall(_MARKER.sub("", segment)))


def split_claims(text: str) -> list[ClaimSpan]:
    """Split ``text`` into units ending at 。！？；/newline (markers kept).

    A unit with no marker is merged with the next one when it ends in ；
    ("A；B[1]。": the trailing marker covers both halves) or is a short bare
    answer such as "不可以。" (backed by the cited sentence after it).
    """
    raw: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        j = i
        while j < n and text[j] not in _TERMINATORS:
            j += 1
        if j < n:
            j += 1
        match = _TRAIL.match(text, j)
        j = match.end() if match else j
        raw.append((i, j))
        i = j

    merged: list[tuple[int, int]] = []
    carry: int | None = None
    for start, end in raw:
        if carry is not None:
            start = carry
            carry = None
        segment = text[start:end]
        unmarked = not _MARKER.search(segment) and end < n
        stripped = segment.rstrip()
        # "A；B[1]。": the trailing marker covers both halves.
        # "不可以。理由[1]。": a short bare answer is backed by what follows.
        if unmarked and (
            stripped.endswith(("；", ";"))
            or (stripped.endswith(("。", "！", "？")) and _content_len(segment) <= 4)
        ):
            carry = start
            continue
        merged.append((start, end))
    if carry is not None:
        merged.append((carry, n))

    spans: list[ClaimSpan] = []
    for start, end in merged:
        segment = text[start:end]
        if _content_len(segment) < 2:
            continue
        markers = tuple(dict.fromkeys(int(m) for m in _MARKER.findall(segment)))
        spans.append(
            ClaimSpan(
                claim_id=len(spans) + 1,
                start=start,
                end=end,
                text=segment.strip(),
                markers=markers,
            )
        )
    return spans


def prune_claims(text: str, spans: Sequence[ClaimSpan], drop: set[int]) -> str:
    """Delete the units whose ``claim_id`` is in ``drop``; tidy blank lines."""
    out: list[str] = []
    pos = 0
    for span in spans:
        if span.claim_id in drop:
            out.append(text[pos : span.start])
            pos = span.end
            # A whole line was removed: drop its line break too.
            at_line_start = span.start == 0 or text[span.start - 1] == "\n"
            if at_line_start and text[pos : pos + 1] == "\n":
                pos += 1
    out.append(text[pos:])
    pruned = "".join(out)
    pruned = re.sub(r"[ \t]+\n", "\n", pruned)
    pruned = re.sub(r"\n{3,}", "\n\n", pruned)
    # Bullet lines left with no content ("- " / "1. ")
    pruned = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.、])\s*$\n?", "", pruned)
    return pruned.strip()


# --- numbers --------------------------------------------------------------------

_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}  # fmt: skip
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
_CN_NUM = "零〇一二两三四五六七八九十百千万"
_UNITS = "个工作日|工作日|个月|小时|万元|亿元|年|月|日|天|周|倍|次|元|名|人|家|项|岁|%"


def cn_to_int(s: str) -> int:
    """Convert a Chinese numeral (up to 万) to int: 二十五 -> 25, 十 -> 10."""
    if "万" in s:
        high, _, low = s.partition("万")
        return cn_to_int(high or "一") * 10000 + (cn_to_int(low) if low else 0)
    total, digit = 0, 0
    for ch in s:
        if ch in _CN_DIGIT:
            digit = _CN_DIGIT[ch]
        elif ch in _CN_UNIT:
            total += (digit or 1) * _CN_UNIT[ch]
            digit = 0
        else:
            raise ValueError(f"not a Chinese numeral: {s!r}")
    return total + digit


def _cn_decimal(s: str) -> str:
    whole, _, frac = s.partition("点")
    value = str(cn_to_int(whole)) if whole else "0"
    if frac:
        value += "." + "".join(str(_CN_DIGIT[c]) for c in frac)
    return value


_PERCENT = re.compile(rf"百分之([{_CN_NUM}点]+)")
# Lazy, so 八十万元 reads as 80 + 万元 rather than 800000 + 元.
# A numeral starts with a digit or 十 (never a bare 百/千/万).
_CN_WITH_UNIT = re.compile(rf"([零〇一二两三四五六七八九十][{_CN_NUM}]*?)(?=(?:{_UNITS}))")


def normalize_numbers(text: str) -> str:
    """百分之二十五 -> 25%, 五年 -> 5年, 三个月 -> 3个月, 全角数字 -> 半角.

    Only numerals followed by a unit (or after 百分之) are converted, so words
    like 统一 / 进一步 stay as they are.
    """
    text = text.translate(str.maketrans("０１２３４５６７８９％．", "0123456789%."))
    text = _PERCENT.sub(lambda m: _cn_decimal(m.group(1)) + "%", text)

    def _unit(m: re.Match[str]) -> str:
        try:
            return str(cn_to_int(m.group(1)))
        except (ValueError, KeyError):
            return m.group(1)

    return _CN_WITH_UNIT.sub(_unit, text)


# Things that contain digits but are not figures: citation markers, titles,
# document numbers, clause numbers and list enumerations.
_NOT_FIGURES = re.compile(
    r"\[\d+\]"
    r"|《[^》]*》"
    r"|〔[^〕]*〕"
    r"|第[0-9一二三四五六七八九十百（）()]+(?:条|款|项|部分|章|节)"
    r"|[（(][0-9一二三四五六七八九十]+[）)]"
)
_FIGURE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNITS})?")


def number_tokens(text: str) -> set[str]:
    """Figures in ``text`` as value+unit strings, e.g. {"5年", "25%", "80万元"}."""
    cleaned = _NOT_FIGURES.sub(" ", normalize_numbers(text))
    tokens: set[str] = set()
    for value, unit in _FIGURE.findall(cleaned):
        value = value.rstrip("0").rstrip(".") if "." in value else value
        tokens.add(value + (unit or ""))
    return tokens


def _missing_figures(claim: str, sources: Sequence[str]) -> list[str]:
    available = set().union(*(number_tokens(s) for s in sources)) if sources else set()
    available_values = {re.match(r"\d+(?:\.\d+)?", t).group(0) for t in available}  # type: ignore[union-attr]
    missing: list[str] = []
    for token in sorted(number_tokens(claim)):
        if token in available:
            continue
        value = re.match(r"\d+(?:\.\d+)?", token).group(0)  # type: ignore[union-attr]
        if token == value and value in available_values:  # unit-less figure
            continue
        missing.append(token)
    return missing


# --- rule checks ----------------------------------------------------------------

_INTERNAL_LABEL = re.compile(r"内部规定|内部制度|内部文件")
# "第X部分第（Y）条" (items numbered per section) must be tried before the bare
# "第X部分", or the lazy match stops at "部分" and a correct label reads as wrong.
_LABEL_CHARS = r"[^，,。；;、\s《\[]"
_CLAUSE_REF = re.compile(
    rf"《([^》]+)》\s*(第{_LABEL_CHARS}*?部分第{_LABEL_CHARS}*?条|第{_LABEL_CHARS}*?(?:条|部分))"
)


@dataclass(frozen=True, slots=True)
class RuleFinding:
    error_type: str  # number_mismatch | missing_internal_label | wrong_clause | uncited
    detail: str


def rule_findings(
    span: ClaimSpan,
    cited: Sequence[ChunkRecord],
    context: Sequence[ChunkRecord],
    *,
    labelled_docs: set[str],
) -> list[RuleFinding]:
    """Deterministic checks for one unit.

    Args:
        span: The unit under test.
        cited: Chunks its valid markers point to (in marker order).
        context: Every chunk shown to the model (to recognise document titles).
        labelled_docs: doc_ids already labelled as internal earlier in the
            answer; updated in place, so call this in answer order.
    """
    findings: list[RuleFinding] = []
    if span.markers and not cited:
        findings.append(RuleFinding("uncited", "引用标记不指向任何摘录"))
        return findings
    if not cited:
        return findings  # marker-less units: the LLM decides claim vs connective

    missing = _missing_figures(span.text, [c.text for c in cited])
    if missing:
        findings.append(RuleFinding("number_mismatch", f"数字 {'、'.join(missing)} 不在所引条款中"))

    restricted = {c.doc_id for c in cited if (c.access_level or "public") != "public"}
    if restricted:
        if _INTERNAL_LABEL.search(span.text):
            labelled_docs.update(restricted)
        unlabelled = restricted - labelled_docs
        if unlabelled:
            names = "、".join(
                sorted({c.short_title or c.doc_id for c in cited if c.doc_id in unlabelled})
            )
            findings.append(
                RuleFinding("missing_internal_label", f"引用内部文件{names}，但未注明是内部规定")
            )

    titles: dict[str, str] = {}
    for c in context:
        for name in (c.short_title, c.title):
            if name:
                titles[name] = c.doc_id
    cited_labels = {(c.doc_id, clause_display(c.clause)) for c in cited if c.clause is not None}
    for name, clause in _CLAUSE_REF.findall(span.text):
        doc_id = titles.get(name)
        if doc_id is None:
            continue
        if (doc_id, clause) not in cited_labels:
            findings.append(
                RuleFinding("wrong_clause", f"正文写的是《{name}》{clause}，但引用标记指向别的条款")
            )

    findings.extend(_dropped_qualifiers(span.text, cited))
    return findings


# --- dropped qualifiers -----------------------------------------------------------

# (group, triggers found in the clause, wordings that keep it in the sentence).
# A trigger "modifies" the text that follows it up to the next punctuation mark.
QUALIFIERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("原则上", ("原则上",), ("原则上", "一般情况下", "通常情况下")),
    # The clause's scope is "授权范围内已交付的…"; keeping "交付" keeps the scope.
    ("授权范围", ("授权范围内",), ("授权范围", "交付")),
    ("有条件", ("有条件",), ("有条件", "一定条件", "符合条件", "附条件")),
    ("探索", ("探索",), ("探索", "试点", "尝试")),
    ("鼓励", ("鼓励",), ("鼓励", "支持", "倡导", "提倡")),
    ("可", ("可参考", "可申请"), ("可", "允许")),
    ("一般", ("一般",), ("一般", "通常", "原则上")),
    (
        "上限",
        ("不得超过", "不超过"),
        ("不得超过", "不超过", "不高于", "以内", "以下", "最多", "至多", "上限"),
    ),
)
_SEGMENT_END = re.compile(r"[，,。；;：:、\n（(]")
_CLAUSE_START = re.compile(r"[，,。；;：:\n]")
_NEGATION = re.compile(r"不得|不能|不可|不应|禁止|严禁|不予")
_MIN_SEGMENT = 4  # content chars; shorter modified text is too generic to match
_OVERLAP = 0.6  # share of the segment's character bigrams the sentence must repeat


def _bigrams(text: str) -> set[str]:
    chars = _CONTENT.findall(_MARKER.sub("", text))
    return {a + b for a, b in pairwise(chars)}


def _restates(sentence: str, segment: str, local: str) -> bool:
    """Does ``sentence`` repeat the text a qualifier modifies?

    ``local`` is the clause text from the previous punctuation mark to the end
    of ``segment``. The sentence must have the same polarity (a prohibition
    restates a prohibition, not an encouragement). Then, with figures: one of
    the segment's figures appears in the sentence; without: at least 60% of
    the segment's character bigrams appear in it.
    """
    if bool(_NEGATION.search(sentence)) != bool(_NEGATION.search(local)):
        return False
    figures = number_tokens(segment)
    if figures:
        return bool(figures & number_tokens(sentence))
    if _content_len(segment) < _MIN_SEGMENT:
        return False
    grams = _bigrams(segment)
    return bool(grams) and len(grams & _bigrams(sentence)) / len(grams) >= _OVERLAP


def _dropped_qualifiers(sentence: str, cited: Sequence[ChunkRecord]) -> list[RuleFinding]:
    """qualifier_changed when a cited clause qualifies some text, the sentence
    restates that text, and the sentence has no wording of the qualifier."""
    findings: list[RuleFinding] = []
    for group, triggers, keeps in QUALIFIERS:
        if any(k in sentence for k in keeps):
            continue
        for chunk in cited:
            text = normalize_numbers(chunk.text)
            hit = None
            for trigger in triggers:
                for m in re.finditer(re.escape(trigger), text):
                    rest = text[m.end() :]
                    end = _SEGMENT_END.search(rest)
                    segment = rest[: end.start()] if end else rest
                    starts = list(_CLAUSE_START.finditer(text, 0, m.start()))
                    local = text[starts[-1].end() if starts else 0 : m.end() + len(segment)]
                    if _restates(normalize_numbers(sentence), segment, local):
                        hit = (trigger, segment)
                        break
                if hit:
                    break
            if hit:
                trigger, segment = hit
                findings.append(
                    RuleFinding(
                        "qualifier_changed",
                        f"所引条款写的是“{trigger}{segment}”，句子复述了这部分却没有“{group}”的限定",
                    )
                )
                break
    return findings
