"""Direct clause lookup over the public corpus (no retrieval involved).

``PolicyCatalog`` maps (document, clause id) to the clause text. It accepts a
document by doc_id, full title, short title, or full title without its
trailing parenthetical (e.g. "（试行）"), with or without 《》, and normalizes
clause numbers per document style:

- ``article`` (实施规范): 第十七条 / 第17条 / 17 / 十七 -> 第十七条
- ``item_global`` (数据二十条): （八） / (8) / 第（八）条 / 第八条 / 八 -> （八）;
  第三部分 -> 三 (section lead-in)
- ``item_per_section`` (数据产业指导意见): 二（二） / 第二部分第（二）条 / 2(2)
  -> 二（二）; 第二部分 / 二 -> 二

Every failure is a ``ClauseResult`` with a structured error, never an
exception. The catalog only ever holds public rows (checked on construction),
so a non-public document is indistinguishable from one that does not exist.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agentic_rag.agent.claims import cn_to_int
from agentic_rag.mcp.public_index import assert_public_only
from agentic_rag.mcp.schemas import ClauseRecord, ClauseResult, DocumentInfo, ToolError
from agentic_rag.retrieval.base import clause_display

ClauseStyle = Literal["article", "item_global", "item_per_section"]

_NUM = r"[0-9]+|[零〇一二两三四五六七八九十百]+"
_SPECIAL = ("序言", "结语")
_EXAMPLE: dict[ClauseStyle, str] = {
    "article": "第十七条",
    "item_global": "（八）",
    "item_per_section": "二（二）",
}
_STYLE_HELP: dict[ClauseStyle, str] = {
    "article": "条款号写作“第十七条”或“17”",
    "item_global": "条款号写作“（八）”“第八条”或“8”；部分导语写作“第三部分”",
    "item_per_section": "条款号写作“二（二）”或“第二部分第（二）条”；部分导语写作“第二部分”",
}
_ARTICLE = re.compile(rf"^第?({_NUM})条?$")
_ITEM = re.compile(rf"^第?\(({_NUM})\)条?$|^第({_NUM})条$|^({_NUM})$")
_SECTION = re.compile(rf"^第({_NUM})部分$")
_SECTION_ITEM = re.compile(rf"^第?({_NUM})(?:部分)?第?\(({_NUM})\)条?$")


class InvalidClauseError(ValueError):
    pass


def _to_int(token: str) -> int:
    if token.isdigit():
        return int(token)
    return cn_to_int(token.replace("〇", "零").replace("两", "二"))


def int_to_cn(n: int) -> str:
    """1..999 -> 一 .. 九百九十九, in the form clause ids use (十七, 二十, 一百零五)."""
    digits = "零一二三四五六七八九"
    if not 1 <= n <= 999:
        raise InvalidClauseError(f"条款号超出范围：{n}")
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    out = f"{digits[hundreds]}百" if hundreds else ""
    if tens:
        out += ("" if tens == 1 and not hundreds else digits[tens]) + "十"
    elif hundreds and ones:
        out += "零"
    if ones:
        out += digits[ones]
    return out


def _number(token: str) -> str:
    try:
        value = _to_int(token)
    except ValueError as exc:
        raise InvalidClauseError(f"无法识别的数字：{token}") from exc
    if value <= 0:
        raise InvalidClauseError("条款号必须是正整数")
    return int_to_cn(value)


def _clean(raw: str) -> str:
    text = re.sub(r"\s+", "", raw)
    text = text.translate(str.maketrans("０１２３４５６７８９（）", "0123456789()"))
    return text


def canonical_clause(style: ClauseStyle, raw: str) -> str:
    """Normalize ``raw`` to the corpus clause id for ``style``.

    Raises ``InvalidClauseError`` when ``raw`` is not a clause number at all.
    """
    text = _clean(raw)
    if text in _SPECIAL:
        return text
    if style == "article":
        if m := _ARTICLE.match(text):
            return f"第{_number(m.group(1))}条"
    elif style == "item_global":
        if m := _SECTION.match(text):
            return _number(m.group(1))
        if m := _ITEM.match(text):
            token = next(g for g in m.groups() if g)
            return f"（{_number(token)}）"
    else:
        if m := _SECTION_ITEM.match(text):
            return f"{_number(m.group(1))}（{_number(m.group(2))}）"
        if m := _SECTION.match(text) or re.match(rf"^({_NUM})$", text):
            return _number(m.group(1))
    raise InvalidClauseError(f"“{raw}”不是有效的条款号")


def _infer_style(clauses: Sequence[str]) -> ClauseStyle:
    body = [c for c in clauses if c not in _SPECIAL]
    if body and all(re.fullmatch(r"第.+条", c) for c in body):
        return "article"
    if any(re.fullmatch(r".+（.+）", c) for c in body):
        return "item_per_section"
    return "item_global"


def normalize_name(name: str) -> str:
    return re.sub(r"[\s《》<>]", "", name)


@dataclass(frozen=True, slots=True)
class _Doc:
    info: DocumentInfo
    clauses: dict[str, dict[str, Any]]


class PolicyCatalog:
    """Public clauses indexed by (document, clause id)."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        assert_public_only(rows, where="PolicyCatalog")
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(row["doc_id"], []).append(row)
        self._docs: dict[str, _Doc] = {}
        self._alias: dict[str, str] = {}
        for doc_id, doc_rows in grouped.items():
            first = doc_rows[0]
            title, short = first.get("title") or doc_id, first.get("short_title") or doc_id
            aliases = [doc_id, title, short]
            trimmed = re.sub(r"[（(][^）)]*[）)]$", "", title)
            if trimmed != title:
                aliases.append(trimmed)
            style = _infer_style([r["clause"] for r in doc_rows])
            info = DocumentInfo(
                doc_id=doc_id,
                title=title,
                short_title=short,
                aliases=list(dict.fromkeys(aliases)),
                clause_style=style,
                clause_example=_EXAMPLE[style],
                source_url=first.get("source_url"),
                issued_date=first.get("issued_date"),
                published_date=first.get("published_date"),
            )
            self._docs[doc_id] = _Doc(info, {r["clause"]: r for r in doc_rows})
            for alias in info.aliases:
                self._alias[normalize_name(alias)] = doc_id

    @property
    def documents(self) -> list[DocumentInfo]:
        return [d.info for d in self._docs.values()]

    def resolve(self, name: str) -> str | None:
        """doc_id for a document name or alias, or None."""
        return self._alias.get(normalize_name(name))

    def _unknown(self, doc: str, clause: str) -> ClauseResult:
        listing = "、".join(f"《{d.short_title}》（{d.doc_id}）" for d in self.documents)
        return ClauseResult(
            found=False,
            doc=doc,
            clause=clause,
            error=ToolError(
                code="unknown_document",
                message=f"知识库中没有名为“{doc}”的文件。",
                hint=f"可查询的文件：{listing}。可用简称、全称或 doc_id。",
            ),
        )

    def get(self, doc: str, clause: str) -> ClauseResult:
        doc_id = self.resolve(doc)
        if doc_id is None:
            return self._unknown(doc, clause)
        entry = self._docs[doc_id]
        style = entry.info.clause_style
        try:
            canonical = canonical_clause(style, clause)
        except InvalidClauseError as exc:
            return ClauseResult(
                found=False,
                doc=doc,
                clause=clause,
                error=ToolError(
                    code="invalid_clause",
                    message=str(exc),
                    hint=f"《{entry.info.short_title}》的{_STYLE_HELP[style]}。",
                ),
            )
        row = entry.clauses.get(canonical)
        if row is None:
            return ClauseResult(
                found=False,
                doc=doc,
                clause=clause,
                error=ToolError(
                    code="clause_not_found",
                    message=f"《{entry.info.short_title}》中没有{clause_display(canonical)}。",
                    hint=f"《{entry.info.short_title}》共收录 {len(entry.clauses)} 个条款，"
                    f"{_STYLE_HELP[style]}。",
                ),
            )
        return ClauseResult(found=True, doc=doc, clause=clause, record=to_record(row))


def to_record(row: dict[str, Any]) -> ClauseRecord:
    clause = row["clause"]
    title = row.get("title") or row["doc_id"]
    short = row.get("short_title") or title
    return ClauseRecord(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        title=title,
        short_title=short,
        clause=clause,
        citation_label=f"《{title}》{clause_display(clause)}",
        inline_label=f"《{short}》{clause_display(clause)}",
        source_url=row.get("source_url"),
        issued_date=row.get("issued_date"),
        published_date=row.get("published_date"),
        text=row["text"],
    )
