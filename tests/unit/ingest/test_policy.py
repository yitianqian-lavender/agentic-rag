"""Tests for the Chinese policy corpus parser (clause-level chunking)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag.ingest.policy import (
    build_chunk_rows,
    load_policy_doc,
    parse_front_matter,
    run_policy_ingest,
    split_clauses,
)
from agentic_rag.retrieval.base import ChunkRecord

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY_DIR = REPO_ROOT / "corpus" / "policy"

UPSTREAM_KEYS = [
    "chunk_id",
    "doc_id",
    "section_id",
    "section_ids",
    "section_path",
    "heading",
    "page_start",
    "page_end",
    "char_start",
    "char_end",
    "token_count",
    "content_type",
    "text",
]

ARTICLE_BODY = """
第一章 总 则

第一条 为规范某事，制定本规范。

第二条 方案应包括以下内容：

（一）名称；

（二）期限。

第二章 附则

第三条 本规范自印发之日起施行。
"""

ITEM_GLOBAL_BODY = """
序言段落，说明背景。

一、总体要求

（一）指导思想。坚持某原则。

（二）工作原则

——第一条原则。

二、产权制度

本部分导语。

（三）探索分置制度。建立分置机制。
"""

ITEM_PER_SECTION_BODY = """
一、总体要求

总体要求正文。

二、规划布局

（一）优化结构

优化结构正文。

（二）协同发展

协同发展正文。

三、经营主体

（一）培育企业

培育企业正文。

<!-- 结语 -->

各部门要认真组织实施。
"""


def _write_doc(tmp_path: Path, doc_id: str, body: str, **overrides: object) -> Path:
    meta: dict[str, object] = {
        "doc_id": doc_id,
        "title": "测试文件",
        "short_title": "测试",
        "issuer": "测试机关",
        "access_level": "public",
        "simulated": False,
        "clause_style": "article",
    }
    meta.update(overrides)
    lines = [f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items()]
    path = tmp_path / f"{doc_id}.md"
    path.write_text("---\n" + "\n".join(lines) + "\n---\n" + body, encoding="utf-8")
    return path


# --- clause splitting ---------------------------------------------------------


def test_article_style_splits_on_articles_and_keeps_list_items_inside() -> None:
    clauses = split_clauses(ARTICLE_BODY, "article")
    assert [c.clause_id for c in clauses] == ["第一条", "第二条", "第三条"]
    second = clauses[1]
    assert "（一）名称；" in second.text and "（二）期限。" in second.text
    # Chapter title whitespace (总 则) is normalised in the path.
    assert clauses[0].path == ("第一章 总则", "第一条")
    assert clauses[2].path == ("第二章 附则", "第三条")


def test_item_global_ids_preamble_and_section_lead_in() -> None:
    clauses = split_clauses(ITEM_GLOBAL_BODY, "item_global")
    ids = [c.clause_id for c in clauses]
    assert ids == ["序言", "（一）", "（二）", "二", "（三）"]
    by_id = {c.clause_id: c for c in clauses}
    assert by_id["（一）"].title == "指导思想"
    assert "——第一条原则。" in by_id["（二）"].text  # dash bullets stay in their item
    assert by_id["二"].text == "本部分导语。"
    assert by_id["（三）"].path == ("二、产权制度", "（三）")


def test_section_without_lead_in_produces_no_empty_clause() -> None:
    clauses = split_clauses(ITEM_GLOBAL_BODY, "item_global")
    assert "一" not in {c.clause_id for c in clauses}


def test_item_per_section_prefixes_section_number_and_marker_clause() -> None:
    clauses = split_clauses(ITEM_PER_SECTION_BODY, "item_per_section")
    ids = [c.clause_id for c in clauses]
    assert ids == ["一", "二（一）", "二（二）", "三（一）", "结语"]
    by_id = {c.clause_id: c for c in clauses}
    assert by_id["二（一）"].title == "优化结构"
    assert by_id["二（一）"].text == "（一）优化结构\n优化结构正文。"
    # The closing paragraph does not leak into the last item.
    assert "认真组织实施" not in by_id["三（一）"].text
    assert by_id["结语"].text == "各部门要认真组织实施。"


def test_wrong_style_is_caught_by_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate clause id"):
        split_clauses(ITEM_PER_SECTION_BODY, "item_global")


def test_offsets_point_into_body() -> None:
    for style, body in [
        ("article", ARTICLE_BODY),
        ("item_global", ITEM_GLOBAL_BODY),
        ("item_per_section", ITEM_PER_SECTION_BODY),
    ]:
        for c in split_clauses(body, style):  # type: ignore[arg-type]
            first_para = c.text.split("\n", 1)[0]
            assert body[c.char_start :].startswith(first_para)
            last_para = c.text.rsplit("\n", 1)[-1]
            assert body[: c.char_end].endswith(last_para)


# --- front matter ---------------------------------------------------------------


def test_front_matter_required() -> None:
    with pytest.raises(ValueError, match="front matter"):
        parse_front_matter("第一条 没有元数据。")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"access_level": "secret"}, "access_level"),
        ({"access_level": "confidental"}, "access_level"),  # typo must not pass
        ({"access_level": None}, "access_level"),  # missing must not default to public
        ({"access_level": ""}, "access_level"),
        ({"clause_style": "paragraph"}, "clause_style"),
        ({"title": ""}, "title"),
    ],
)
def test_invalid_metadata_rejected(
    tmp_path: Path, override: dict[str, object], message: str
) -> None:
    path = _write_doc(tmp_path, "doc-a", ARTICLE_BODY, **override)
    with pytest.raises(ValueError, match=message):
        load_policy_doc(path)


def test_doc_id_must_match_file_name(tmp_path: Path) -> None:
    path = _write_doc(tmp_path, "doc-a", ARTICLE_BODY)
    renamed = path.rename(tmp_path / "doc-b.md")
    with pytest.raises(ValueError, match="must match file name"):
        load_policy_doc(renamed)


# --- chunk rows -------------------------------------------------------------------


def test_rows_keep_upstream_format_and_add_policy_metadata(tmp_path: Path) -> None:
    path = _write_doc(
        tmp_path,
        "doc-a",
        ARTICLE_BODY,
        access_level="internal",
        simulated=True,
        source_url="https://example.gov.cn/a",
        issued_date="2025-01-08",
    )
    rows = build_chunk_rows(load_policy_doc(path))
    assert len(rows) == 3
    row = rows[1]
    assert list(row)[: len(UPSTREAM_KEYS)] == UPSTREAM_KEYS
    assert row["section_id"] == row["clause"] == "第二条"
    assert row["section_ids"] == ["第二条"]
    assert row["heading"] == "测试 第二条"
    assert row["short_title"] == "测试"
    assert row["access_level"] == "internal"
    assert row["simulated"] is True
    assert row["source_url"] == "https://example.gov.cn/a"
    assert row["issued_date"] == "2025-01-08"
    # The upstream loader accepts the row and ignores the extra keys.
    record = ChunkRecord.from_json(row)
    assert record.section_id == "第二条"
    assert record.text == row["text"]


def test_chunk_ids_unique_and_stable(tmp_path: Path) -> None:
    path = _write_doc(tmp_path, "doc-a", ARTICLE_BODY)
    first = [r["chunk_id"] for r in build_chunk_rows(load_policy_doc(path))]
    second = [r["chunk_id"] for r in build_chunk_rows(load_policy_doc(path))]
    assert first == second
    assert len(set(first)) == len(first)


# --- run_policy_ingest --------------------------------------------------------------


def test_ingest_writes_chunks_and_manifest(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    _write_doc(src, "doc-a", ARTICLE_BODY)
    _write_doc(src, "doc-b", ITEM_PER_SECTION_BODY, clause_style="item_per_section")
    chunks_path, _docs_out, total = run_policy_ingest(src, tmp_path / "data")
    assert total == 3 + 5
    lines = chunks_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == total
    manifest = json.loads((chunks_path.parent / "manifest.json").read_text(encoding="utf-8"))
    assert [d["doc_id"] for d in manifest["documents"]] == ["doc-a", "doc-b"]
    assert manifest["total_chunks"] == total


def test_ingest_refuses_to_overwrite_foreign_corpus(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    _write_doc(src, "doc-a", ARTICLE_BODY)
    corpus = tmp_path / "data" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "chunks.jsonl").write_text(json.dumps({"doc_id": "sp800-53r5"}) + "\n")
    with pytest.raises(FileExistsError, match="sp800-53r5"):
        run_policy_ingest(src, tmp_path / "data")
    # --force overrides; re-running over our own output is always allowed.
    run_policy_ingest(src, tmp_path / "data", force=True)
    run_policy_ingest(src, tmp_path / "data")


# --- the real corpus in corpus/policy -----------------------------------------------

_CN = "一二三四五六七八九十"


def _cn(n: int) -> str:
    """1..29 as Chinese numerals (一 … 二十九)."""
    if n <= 10:
        return _CN[n - 1]
    tens, ones = divmod(n, 10)
    return ("" if tens == 1 else _CN[tens - 1]) + "十" + (_CN[ones - 1] if ones else "")


def _docs() -> dict[str, list[dict[str, object]]]:
    return {p.stem: build_chunk_rows(load_policy_doc(p)) for p in sorted(POLICY_DIR.glob("*.md"))}


def test_real_corpus_documents_present() -> None:
    assert set(_docs()) == {
        "zh-data20",
        "zh-data-industry",
        "zh-public-data-authop",
        "sim-authop-ops-manual",
        "sim-pricing-guideline",
    }


def test_data20_has_twenty_items_in_order() -> None:
    ids = [r["section_id"] for r in _docs()["zh-data20"]]
    items = [i for i in ids if str(i).startswith("（")]
    assert items == [f"（{_cn(n)}）" for n in range(1, 21)]


def test_authop_has_27_sequential_articles() -> None:
    ids = [r["section_id"] for r in _docs()["zh-public-data-authop"]]
    assert ids == [f"第{_cn(n)}条" for n in range(1, 28)]


def test_industry_items_restart_per_section() -> None:
    ids = [str(r["section_id"]) for r in _docs()["zh-data-industry"]]
    assert ids[0] == "序言" and ids[-1] == "结语"
    assert "二（一）" in ids and "九（三）" in ids


def test_access_levels_and_simulated_flags() -> None:
    for doc_id, rows in _docs().items():
        for row in rows:
            if doc_id.startswith("sim-"):
                assert row["simulated"] is True
                assert row["access_level"] in {"internal", "confidential"}
                assert "模拟" in str(row["title"])
                assert row["source_url"] is None
            else:
                assert row["simulated"] is False
                assert row["access_level"] == "public"
                assert str(row["source_url"]).startswith("https://www.gov.cn/")


def test_real_clauses_fit_chunk_budget() -> None:
    # One chunk per clause only works while every clause fits the 512-token target.
    for rows in _docs().values():
        for row in rows:
            assert 0 < int(str(row["token_count"])) <= 512, row["section_id"]


def test_ingest_with_misspelled_level_writes_nothing(tmp_path: Path) -> None:
    """Fail closed at ingest: one bad document aborts the run before any output."""
    src = tmp_path / "src"
    src.mkdir()
    _write_doc(src, "doc-a", ARTICLE_BODY)
    _write_doc(src, "doc-b", ARTICLE_BODY, access_level="confidental")
    data_dir = tmp_path / "data"
    with pytest.raises(ValueError, match="confidental"):
        run_policy_ingest(src, data_dir, force=False)
    assert not (data_dir / "corpus" / "chunks.jsonl").exists()
