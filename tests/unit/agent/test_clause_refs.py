"""Clause-reference recognition: which questions go straight to get_policy_clause."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag.agent.clause_refs import find_clause_refs
from agentic_rag.mcp.catalog import PolicyCatalog
from agentic_rag.mcp.public_index import select_public
from tests.unit.mcp.conftest import all_rows

REPO = Path(__file__).resolve().parents[3]
NAMES = [a for d in PolicyCatalog(select_public(all_rows())).documents for a in d.aliases]


def refs(question: str) -> tuple[bool, list[tuple[str, str]]]:
    r = find_clause_refs(question, NAMES)
    return r.complete, [(x.doc, x.clause) for x in r.refs]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # 书名号, full title / short title without 书名号
        ("《公共数据资源授权运营实施规范（试行）》第十七条规定了什么？",
         [("公共数据资源授权运营实施规范（试行）", "第十七条")]),
        ("公共数据资源授权运营实施规范第十七条规定了什么",
         [("公共数据资源授权运营实施规范", "第十七条")]),
        ("实施规范第十七条规定了什么", [("实施规范", "第十七条")]),
        ("实施规范的第17条", [("实施规范", "第17条")]),
        ("《数据二十条》第（八）条讲了什么", [("数据二十条", "第（八）条")]),
        ("数据产业指导意见第二部分第（二）条是什么", [("数据产业指导意见", "第二部分第（二）条")]),
        # several clauses: all of them, in order
        ("《实施规范》第十七条和第十八条有什么区别",
         [("实施规范", "第十七条"), ("实施规范", "第十八条")]),
        ("《实施规范》第十七条、第十八条以及第十九条",
         [("实施规范", "第十七条"), ("实施规范", "第十八条"), ("实施规范", "第十九条")]),
        # across documents: each clause goes to the document written before it
        ("《数据二十条》第（四）条和《实施规范》第二十一条有什么关系",
         [("数据二十条", "第（四）条"), ("实施规范", "第二十一条")]),
        ("《数据二十条》第（四）条和第（五）条，以及《实施规范》第二十一条",
         [("数据二十条", "第（四）条"), ("数据二十条", "第（五）条"), ("实施规范", "第二十一条")]),
        ("实施规范第十七条和数据二十条第（八）条有什么关系",
         [("实施规范", "第十七条"), ("数据二十条", "第（八）条")]),
        # unknown title inside 书名号 still yields a reference (the tool says not found)
        ("《星河集团定价与收益分配指引（模拟）》第六条是什么",
         [("星河集团定价与收益分配指引（模拟）", "第六条")]),
    ],
)  # fmt: skip
def test_complete_references(question: str, expected: list[tuple[str, str]]) -> None:
    assert refs(question) == (True, expected)


@pytest.mark.parametrize(
    "question",
    [
        "数据二十条一共有几条",  # the title contains 二十条, not a clause number
        "数据二十条讲了什么",
        "运营期限最长是几年？",
        "授权运营协议一般要写哪些内容",
    ],
)
def test_no_reference(question: str) -> None:
    r = find_clause_refs(question, NAMES)
    assert r.refs == () and r.clause_mentions == 0 and not r.complete


@pytest.mark.parametrize(
    "question",
    [
        "第十七条规定了什么",  # no document
        "实施规范第十七条至第十九条讲什么",  # range: only one end attributed
        "实施规范第十七条跟数据二十条比，哪个更早，第三条呢",  # stray clause
    ],
)
def test_incomplete_reference_is_not_usable(question: str) -> None:
    assert not find_clause_refs(question, NAMES).complete


def test_golden_set_only_q14_triggers() -> None:
    rows = [json.loads(line) for line in (REPO / "evals/golden/policy-zh-v1.jsonl").open()]
    triggered = [r["id"] for r in rows if find_clause_refs(r["question"], NAMES).complete]
    assert triggered == ["zh-q14"]
