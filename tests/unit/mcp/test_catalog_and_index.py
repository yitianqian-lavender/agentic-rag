"""Clause normalization, structured lookup errors, and the fail-closed public index."""

# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.mcp.catalog import PolicyCatalog, canonical_clause, int_to_cn
from agentic_rag.mcp.public_index import (
    NonPublicContentError,
    assert_public_only,
    build_public_index,
    load_public_corpus,
    select_public,
)
from agentic_rag.retrieval.base import ChunkRecord
from agentic_rag.retrieval.bm25 import BM25Index
from tests.unit.agent.test_access_e2e import HashEmbedder
from tests.unit.mcp.conftest import all_rows, source_manifest


@pytest.mark.parametrize(
    ("n", "cn"),
    [
        (1, "一"),
        (10, "十"),
        (11, "十一"),
        (17, "十七"),
        (20, "二十"),
        (27, "二十七"),
        (105, "一百零五"),
    ],
)
def test_int_to_cn(n: int, cn: str) -> None:
    assert int_to_cn(n) == cn


@pytest.mark.parametrize(
    ("style", "raw", "canonical"),
    [
        ("article", "第十七条", "第十七条"),
        ("article", "第17条", "第十七条"),
        ("article", "17", "第十七条"),
        ("article", " 第 １７ 条 ", "第十七条"),
        ("item_global", "（八）", "（八）"),
        ("item_global", "(8)", "（八）"),
        ("item_global", "第（八）条", "（八）"),
        ("item_global", "第八条", "（八）"),
        ("item_global", "第三部分", "三"),
        ("item_per_section", "二（二）", "二（二）"),
        ("item_per_section", "第二部分第（二）条", "二（二）"),
        ("item_per_section", "2(2)", "二（二）"),
        ("item_per_section", "第九部分", "九"),
        ("article", "序言", "序言"),
    ],
)
def test_canonical_clause(style: Any, raw: str, canonical: str) -> None:
    assert canonical_clause(style, raw) == canonical


@pytest.fixture(scope="module")
def catalog() -> PolicyCatalog:
    return PolicyCatalog(select_public(all_rows()))


@pytest.mark.parametrize(
    "doc",
    [
        "实施规范",
        "《实施规范》",
        "zh-public-data-authop",
        "公共数据资源授权运营实施规范（试行）",
        "《公共数据资源授权运营实施规范》",
    ],
)
def test_document_aliases(catalog: PolicyCatalog, doc: str) -> None:
    result = catalog.get(doc, "第十七条")
    assert result.found and result.record is not None
    assert result.record.inline_label == "《实施规范》第十七条"
    assert result.record.citation_label == "《公共数据资源授权运营实施规范（试行）》第十七条"
    assert result.record.source_url and result.record.source_url.startswith("https://www.gov.cn/")


@pytest.mark.parametrize(
    ("doc", "clause", "code"),
    [
        ("实施规范", "第abc条", "invalid_clause"),
        ("实施规范", "第0条", "invalid_clause"),
        ("实施规范", "（八）", "invalid_clause"),
        ("实施规范", "第九十九条", "clause_not_found"),
        ("数据产业指导意见", "二（九十）", "clause_not_found"),
        ("数据二十条", "第二十一条", "clause_not_found"),
        ("不存在的文件", "第一条", "unknown_document"),
    ],
)
def test_bad_lookups_are_structured_errors(
    catalog: PolicyCatalog, doc: str, clause: str, code: str
) -> None:
    result = catalog.get(doc, clause)  # never raises
    assert not result.found and result.record is None
    assert result.error is not None and result.error.code == code
    assert result.error.message and result.error.hint


def _without_echo(result: Any, doc: str) -> str:
    """Response with the caller's own ``doc`` argument masked."""
    return result.model_dump_json(exclude={"doc"}).replace(doc, "<DOC>")


def test_non_public_document_looks_exactly_like_a_missing_one(catalog: PolicyCatalog) -> None:
    for row in all_rows():
        missing = _without_echo(catalog.get("不存在的文件", row["clause"]), "不存在的文件")
        if row["access_level"] == "public":
            continue
        for name in (row["doc_id"], row["title"], row["short_title"], f"《{row['short_title']}》"):
            got = catalog.get(name, row["clause"])
            assert got.error is not None and got.error.code == "unknown_document"
            assert _without_echo(got, name) == missing
            assert row["text"] not in got.model_dump_json()


# --- public index: fail closed ------------------------------------------------------


def test_assert_public_only_rejects_missing_misspelled_and_restricted() -> None:
    for level in (None, "Public", "internal", "confidential"):
        with pytest.raises(NonPublicContentError):
            assert_public_only([{"doc_id": "d", "clause": "c", "access_level": level}], where="t")
    assert_public_only([{"access_level": "public"}], where="t")


def test_builder_refuses_mixed_input_before_writing(tmp_path: Path) -> None:
    rows = all_rows()
    out = tmp_path / "out"
    with pytest.raises(NonPublicContentError, match="non-public"):
        asyncio.run(
            build_public_index(rows, source_manifest(rows), out, HashEmbedder(), model="hash")
        )
    assert not out.exists()


def test_server_load_refuses_tampered_corpus(public_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(public_dir, copy)
    load_public_corpus(copy)  # intact copy loads
    secret = next(r for r in all_rows() if r["access_level"] == "confidential")
    with (copy / "corpus" / "chunks.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(secret, ensure_ascii=False) + "\n")
    with pytest.raises(NonPublicContentError):
        load_public_corpus(copy)


def test_server_load_refuses_index_with_non_public_rows(public_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(public_dir, copy)
    rows = all_rows()  # every level
    BM25Index.build([ChunkRecord.from_json(r) for r in rows], copy / "index" / "bm25.db").close()
    with pytest.raises(NonPublicContentError, match="non-public"):
        load_public_corpus(copy)


def test_server_load_refuses_a_non_public_only_manifest(public_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(public_dir, copy)
    manifest = json.loads((copy / "corpus" / "manifest.json").read_text("utf-8"))
    manifest.pop("scope")
    (copy / "corpus" / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(NonPublicContentError):
        load_public_corpus(copy)


def test_public_dir_holds_only_public_clauses(public_rows: list[dict[str, Any]]) -> None:
    rows = all_rows()
    assert {r["chunk_id"] for r in public_rows} == {
        r["chunk_id"] for r in rows if r["access_level"] == "public"
    }
    assert len(public_rows) < len(rows)
