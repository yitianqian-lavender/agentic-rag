"""Deterministic claim checks: splitting, number normalization, rules, pruning."""

from __future__ import annotations

import pytest

from agentic_rag.agent.claims import (
    ClaimSpan,
    cn_to_int,
    normalize_numbers,
    number_tokens,
    prune_claims,
    rule_findings,
    split_claims,
)
from agentic_rag.retrieval.base import ChunkRecord


def chunk(
    cid: str,
    text: str,
    *,
    level: str = "public",
    short: str = "实施规范",
    clause: str = "第十四条",
    doc: str = "zh-public-data-authop",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        doc_id=doc,
        section_id=clause,
        section_ids=[clause],
        section_path="",
        heading="",
        page_start=0,
        page_end=0,
        token_count=10,
        text=text,
        title=f"{short}全称",
        short_title=short,
        clause=clause,
        access_level=level,
    )


TERM = chunk("p14", "第十四条 授权运营协议应当明确运营期限，原则上最长不超过5年。")
PRICE = chunk(
    "c5",
    "第五条 授权运营项目净收益按以下比例分配：40%用于项目再投入和数据治理，35%上缴集团，"
    "25%用于项目团队绩效激励。",
    level="confidential",
    short="星河集团定价与收益分配指引（模拟）",
    clause="第五条",
    doc="sim-pricing-guideline",
)


# --- numbers --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cn", "value"),
    [
        ("五", 5),
        ("十", 10),
        ("十二", 12),
        ("二十五", 25),
        ("一百零八", 108),
        ("三万", 30000),
        ("两千", 2000),
    ],
)
def test_cn_to_int(cn: str, value: int) -> None:
    assert cn_to_int(cn) == value


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("期限不超过五年", "期限不超过5年"),
        ("百分之二十五", "25%"),
        ("百分之十二点五", "12.5%"),
        ("三个月内", "3个月内"),
        ("八十万元", "80万元"),
        ("２５％", "25%"),  # noqa: RUF001
        ("进一步统一标准", "进一步统一标准"),  # numerals without a unit stay
    ],
)
def test_normalize_numbers(text: str, expected: str) -> None:
    assert normalize_numbers(text) == expected


def test_number_tokens_skip_clause_numbers_titles_and_markers() -> None:
    text = "根据《实施规范（2025年版）》第十七条和第（三）条[12]，期限五年，比例百分之四十。"
    assert number_tokens(text) == {"5年", "40%"}


# --- splitting ------------------------------------------------------------------


def test_split_keeps_trailing_markers_and_merges_unmarked_semicolon_half() -> None:
    text = "运营期限原则上不超过5年。[1] 甲；乙方承担责任[2]。具体如下：\n- 40%用于再投入[3]"
    spans = split_claims(text)
    assert [s.text for s in spans] == [
        "运营期限原则上不超过5年。[1]",
        "甲；乙方承担责任[2]。",
        "具体如下：",
        "- 40%用于再投入[3]",
    ]
    assert [s.markers for s in spans] == [(1,), (2,), (), (3,)]


def test_prune_removes_spans_and_empty_bullets() -> None:
    text = "要点如下：\n- 期限5年[1]；\n- 比例40%[2]。\n以上。"
    spans = split_claims(text)
    bad = next(s.claim_id for s in spans if "40%" in s.text)
    assert prune_claims(text, spans, {bad}) == "要点如下：\n- 期限5年[1]；\n以上。"


# --- rules ----------------------------------------------------------------------


def _span(text: str, markers: tuple[int, ...]) -> ClaimSpan:
    return ClaimSpan(claim_id=1, start=0, end=len(text), text=text, markers=markers)


def test_number_rule_accepts_chinese_numerals_and_flags_wrong_figure() -> None:
    ok = rule_findings(
        _span("运营期限原则上最长不超过五年[1]。", (1,)), [TERM], [TERM], labelled_docs=set()
    )
    assert ok == []
    bad = rule_findings(
        _span("运营期限原则上最长不超过3年[1]。", (1,)), [TERM], [TERM], labelled_docs=set()
    )
    assert [f.error_type for f in bad] == ["number_mismatch"]
    assert "3年" in bad[0].detail


def test_number_rule_uses_all_citations_of_the_sentence_together() -> None:
    claim = _span("期限原则上不超过5年，净收益的35%上缴集团（内部规定）[1][2]。", (1, 2))
    assert rule_findings(claim, [TERM, PRICE], [TERM, PRICE], labelled_docs=set()) == []


def test_internal_label_required_once_per_document() -> None:
    labelled: set[str] = set()
    first = rule_findings(
        _span("净收益的35%上缴集团[1]。", (1,)), [PRICE], [PRICE], labelled_docs=labelled
    )
    assert [f.error_type for f in first] == ["missing_internal_label"]

    labelled = set()
    rule_findings(
        _span("按集团内部规定，40%用于再投入[1]。", (1,)), [PRICE], [PRICE], labelled_docs=labelled
    )
    later = rule_findings(
        _span("另有25%用于绩效激励[1]。", (1,)), [PRICE], [PRICE], labelled_docs=labelled
    )
    assert later == []


def test_wrong_clause_label_is_flagged() -> None:
    claim = _span("《实施规范》第十七条规定运营期限原则上不超过5年[1]。", (1,))
    findings = rule_findings(claim, [TERM], [TERM], labelled_docs=set())
    assert [f.error_type for f in findings] == ["wrong_clause"]
    right = _span("《实施规范》第十四条规定运营期限原则上不超过5年[1]。", (1,))
    assert rule_findings(right, [TERM], [TERM], labelled_docs=set()) == []


INDUSTRY_93 = chunk(
    "i93",
    "（三）鼓励有条件的企业设立首席数据官。",
    short="数据产业指导意见",
    clause="九（三）",
    doc="zh-data-industry",
)
INDUSTRY_9 = chunk(
    "i9", "九、保障措施", short="数据产业指导意见", clause="九", doc="zh-data-industry"
)


def test_section_item_label_is_read_whole() -> None:
    """Found by the end-to-end eval: "第九部分第（三）条" was cut at "第九部分"."""
    right = _span(
        "根据《数据产业指导意见》第九部分第（三）条，鼓励有条件的企业设立首席数据官[1]。", (1,)
    )
    assert rule_findings(right, [INDUSTRY_93], [INDUSTRY_93], labelled_docs=set()) == []
    wrong = _span(
        "根据《数据产业指导意见》第八部分第（三）条，鼓励有条件的企业设立首席数据官[1]。", (1,)
    )
    findings = rule_findings(wrong, [INDUSTRY_93], [INDUSTRY_93], labelled_docs=set())
    assert [f.error_type for f in findings] == ["wrong_clause"]
    assert "第八部分第（三）条" in findings[0].detail
    other_item = _span(
        "《数据产业指导意见》第九部分第（二）条鼓励有条件的企业设立首席数据官[1]。", (1,)
    )
    findings = rule_findings(other_item, [INDUSTRY_93], [INDUSTRY_93], labelled_docs=set())
    assert [f.error_type for f in findings] == ["wrong_clause"]


def test_bare_section_label_still_matches_section_lead_in() -> None:
    claim = _span("《数据产业指导意见》第九部分，列出了保障措施[1]。", (1,))
    assert rule_findings(claim, [INDUSTRY_9], [INDUSTRY_9], labelled_docs=set()) == []
    # Bare section label while the marker points at an item of that section.
    claim = _span("《数据产业指导意见》第九部分鼓励有条件的企业设立首席数据官[1]。", (1,))
    findings = rule_findings(claim, [INDUSTRY_93], [INDUSTRY_93], labelled_docs=set())
    assert [f.error_type for f in findings] == ["wrong_clause"]


def test_marker_pointing_nowhere_is_uncited() -> None:
    findings = rule_findings(_span("期限5年[9]。", (9,)), [], [TERM], labelled_docs=set())
    assert [f.error_type for f in findings] == ["uncited"]


def test_short_bare_answer_merges_with_the_cited_sentence() -> None:
    spans = split_claims("不可以。不得采取“一揽子授权”方式收集个人信息[1]。")
    assert [(s.text, s.markers) for s in spans] == [
        ("不可以。不得采取“一揽子授权”方式收集个人信息[1]。", (1,))
    ]


# --- dropped qualifiers -----------------------------------------------------------


def test_dropped_qualifier_with_figure_is_flagged() -> None:
    findings = rule_findings(
        _span("运营期限最长不超过5年[1]。", (1,)), [TERM], [TERM], labelled_docs=set()
    )
    assert [f.error_type for f in findings] == ["qualifier_changed"]
    assert "原则上" in findings[0].detail


def test_kept_or_synonymous_qualifier_passes() -> None:
    for text in ("运营期限原则上最长不超过5年[1]。", "运营期限一般情况下最长不超过五年[1]。"):
        assert rule_findings(_span(text, (1,)), [TERM], [TERM], labelled_docs=set()) == []


def test_unrelated_sentence_is_not_a_restatement() -> None:
    # Cites the clause but does not restate what 原则上 modifies (the 5-year term).
    text = "授权运营协议应当明确运营期限[1]。"
    assert rule_findings(_span(text, (1,)), [TERM], [TERM], labelled_docs=set()) == []


def test_opposite_polarity_is_not_a_restatement() -> None:
    clause = chunk(
        "p6",
        "第六条 运营机构不得直接或间接参与授权范围内已交付的公共数据产品和服务再开发。"
        "鼓励其他经营主体对运营机构交付的公共数据产品和服务再开发。",
        clause="第六条",
    )
    prohibition = "运营机构不得直接或间接参与授权范围内已交付的公共数据产品和服务再开发[1]。"
    assert rule_findings(_span(prohibition, (1,)), [clause], [clause], labelled_docs=set()) == []
    dropped_scope = "运营机构不得直接或间接参与公共数据产品和服务的再开发[1]。"
    found = rule_findings(_span(dropped_scope, (1,)), [clause], [clause], labelled_docs=set())
    assert [f.error_type for f in found] == ["qualifier_changed"]


def _corpus_chunks() -> dict[str, ChunkRecord]:
    from pathlib import Path

    from agentic_rag.ingest.policy import build_chunk_rows, load_policy_doc

    root = Path(__file__).resolve().parents[3] / "corpus" / "policy"
    docs = [load_policy_doc(p) for p in sorted(root.glob("*.md"))]
    return {
        c.chunk_id: c for c in (ChunkRecord.from_json(r) for d in docs for r in build_chunk_rows(d))
    }


def _qualifier_hits(draft: str, ctx: list[ChunkRecord]) -> list[str]:
    labelled: set[str] = set()
    hits: list[str] = []
    for s in split_claims(draft):
        cited = [ctx[n - 1] for n in s.markers if 1 <= n <= len(ctx)]
        hits += [
            f.detail
            for f in rule_findings(s, cited, ctx, labelled_docs=labelled)
            if f.error_type == "qualifier_changed"
        ]
    return hits


def test_no_qualifier_false_positive_on_any_correct_draft_or_reference_answer() -> None:
    """Zero-false-positive gate the rule was tuned against: every correct
    adversarial draft (dev + old held-out) and every golden reference answer."""
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[3]
    chunks = _corpus_chunks()
    by_clause = {(c.doc_id, c.clause): c for c in chunks.values()}

    for line in (repo / "evals/adversarial/policy-claims-v1.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["label"] == "correct":
            ctx = [chunks[c] for c in item["context"]]
            assert _qualifier_hits(item["draft"], ctx) == [], item["id"]

    for line in (repo / "evals/golden/policy-zh-v1.jsonl").read_text().splitlines():
        row = json.loads(line)
        ctx = [by_clause[(c["doc"], c["section"])] for c in row["source_citations"]]
        marks = "".join(f"[{i + 1}]" for i in range(len(ctx)))
        draft = row["reference_answer"].rstrip("。") + marks + "。"
        assert _qualifier_hits(draft, ctx) == [], row["id"]
