"""Recognise "document + clause number" references in a question.

Three spellings of the document are recognised:

- with 书名号: 《公共数据资源授权运营实施规范（试行）》第十七条 (any name inside 《》,
  so an unknown or non-public title still yields a reference; the lookup
  tool then answers "not found" and the agent falls back to retrieval);
- full title without 书名号: 公共数据资源授权运营实施规范第十七条;
- short title: 实施规范第十七条.

Clauses joined by 和 / 与 / 及 / 以及 / 、 / 或 after one document all belong
to it ("《实施规范》第十七条和第十八条" -> two references).

The result is only usable when it is *complete*: every clause-number
expression in the question was attributed to a document. Otherwise (a range
like 第十七条至第十九条, a clause with no document) the agent must not fetch a
subset; it falls back to normal planning and retrieval.

Pure and deterministic: no LLM call, no I/O.
"""

# ruff: noqa: RUF001

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_N = "[0-9０-９零〇一二两三四五六七八九十百]+"
_OPEN, _CLOSE = "[（(]", "[）)]"
# Longest alternatives first: finditer takes the first alternative that
# matches at a position.
CLAUSE = re.compile(
    rf"第{_N}部分第?{_OPEN}{_N}{_CLOSE}条?"
    rf"|第{_N}部分"
    rf"|{_N}{_OPEN}{_N}{_CLOSE}"
    rf"|第?{_OPEN}{_N}{_CLOSE}条?"
    rf"|第{_N}条"
)
_JOIN = re.compile(rf"\s*(?:以及|和|与|及|、|或)\s*({CLAUSE.pattern})")


@dataclass(frozen=True, slots=True)
class ClauseRef:
    doc: str  # as written (without 《》)
    clause: str  # as written


@dataclass(frozen=True, slots=True)
class ClauseRefs:
    refs: tuple[ClauseRef, ...]
    clause_mentions: int  # every clause-number expression in the question

    @property
    def complete(self) -> bool:
        """Every clause mention was attributed to a document (and there is one)."""
        return bool(self.refs) and len(self.refs) == self.clause_mentions


def find_clause_refs(question: str, document_names: Iterable[str]) -> ClauseRefs:
    names = sorted({n for n in document_names if len(n) >= 2}, key=len, reverse=True)
    doc_alt = r"《(?P<quoted>[^》]{1,80})》"
    if names:
        doc_alt += "|(?P<bare>" + "|".join(re.escape(n) for n in names) + ")"
    head = re.compile(rf"(?:{doc_alt})\s*(?:的)?\s*(?P<clause>{CLAUSE.pattern})")

    refs: list[ClauseRef] = []
    pos = 0
    while m := head.search(question, pos):
        doc = m.group("quoted") or m.group("bare")
        refs.append(ClauseRef(doc, m.group("clause")))
        pos = m.end()
        while more := _JOIN.match(question, pos):
            refs.append(ClauseRef(doc, more.group(1)))
            pos = more.end()
    mentions = sum(1 for _ in CLAUSE.finditer(question))
    return ClauseRefs(tuple(refs), mentions)
