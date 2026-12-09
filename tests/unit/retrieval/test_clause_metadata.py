"""Clause metadata (title / clause) survives every storage path and renders
as "《文件名》第X条" without a page; NIST chunks are unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from agentic_rag.pipeline.context import build_context
from agentic_rag.providers.base import EmbeddingResult, Usage
from agentic_rag.retrieval.base import ChunkRecord, ScoredChunk, clause_display
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.dense import DenseIndex
from agentic_rag.retrieval.embed import EmbeddingMatrix

NIST = ChunkRecord(
    chunk_id="n1",
    doc_id="sp800-53r5",
    section_id="AC-2",
    section_ids=["AC-2"],
    section_path="AC > AC-2",
    heading="AC-2 ACCOUNT MANAGEMENT",
    page_start=36,
    page_end=37,
    token_count=10,
    text="Define and document account types.",
)
POLICY = ChunkRecord(
    chunk_id="p1",
    doc_id="zh-public-data-authop",
    section_id="第十七条",
    section_ids=["第十七条"],
    section_path="第五章 运营实施 > 第十七条",
    heading="公共数据授权运营实施规范 第十七条",
    page_start=0,
    page_end=0,
    token_count=18,
    text="第十七条 公共数据产品和服务价格按照国家有关价格政策执行。",
    title="公共数据资源授权运营实施规范（试行）",
    short_title="实施规范",
    clause="第十七条",
    access_level="public",
)

NIST_KEYS = [
    "chunk_id",
    "doc_id",
    "section_id",
    "section_ids",
    "section_path",
    "heading",
    "page_start",
    "page_end",
    "token_count",
    "text",
]


def test_json_roundtrip_keeps_clause_and_nist_rows_unchanged() -> None:
    assert list(NIST.to_json()) == NIST_KEYS
    assert ChunkRecord.from_json(NIST.to_json()) == NIST
    row = POLICY.to_json()
    assert row["title"] == POLICY.title and row["clause"] == "第十七条"
    assert row["short_title"] == "实施规范"
    assert ChunkRecord.from_json(row) == POLICY


@pytest.mark.parametrize(
    ("clause", "shown"),
    [
        ("第九条", "第九条"),
        ("（三）", "第（三）条"),
        ("（十二）", "第（十二）条"),
        ("二（一）", "第二部分第（一）条"),
        ("二", "第二部分"),
        ("序言", "序言"),
    ],
)
def test_clause_display(clause: str, shown: str) -> None:
    assert clause_display(clause) == shown


def test_citation_labels() -> None:
    assert NIST.citation_label == "sp800-53r5 §AC-2 (p.36)"
    assert POLICY.citation_label == "《公共数据资源授权运营实施规范（试行）》第十七条"
    assert POLICY.inline_label == "《实施规范》第十七条"
    assert NIST.inline_label == NIST.citation_label


def test_context_source_has_no_page_for_clause_chunks() -> None:
    built = build_context(
        [ScoredChunk(chunk=POLICY, score=1.0, rank=1), ScoredChunk(chunk=NIST, score=0.5, rank=2)],
        max_tokens=10_000,
        count_tokens=len,
    )
    # Excerpts use the short in-text form; the reference list uses the full title.
    assert 'source="《实施规范》第十七条"' in built.text
    assert "(p.0)" not in built.text
    # NIST excerpt format is exactly the upstream one.
    assert 'source="sp800-53r5 §AC-2 — AC-2 ACCOUNT MANAGEMENT (p.36)"' in built.text


def test_bm25_roundtrip(tmp_path: Path) -> None:
    index = BM25Index.build([NIST, POLICY], tmp_path / "bm25.db")
    hit = index.search("价格政策", top_k=1)[0].chunk
    assert hit == POLICY
    assert index.search("account", top_k=1)[0].chunk == NIST


class _Embedder:
    name = "fake"

    async def embed_batch(self, texts: list[str], *, model: str | None = None) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[1.0, 0.0]], model="fake", dimensions=2, usage=Usage.zero())


def _build_dense(tmp_path: Path) -> DenseIndex:
    matrix = EmbeddingMatrix(
        chunk_ids=[NIST.chunk_id, POLICY.chunk_id],
        vectors=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        model="fake",
        dimensions=2,
        usage=Usage.zero(),
    )
    return DenseIndex.build(matrix, [NIST, POLICY], tmp_path)


async def test_dense_roundtrip(tmp_path: Path) -> None:
    _build_dense(tmp_path)
    results = await DenseIndex.load(tmp_path).search("q", _Embedder(), top_k=2)
    assert results[0].chunk == POLICY
    assert results[1].chunk == NIST


async def test_dense_loads_index_built_before_clause_columns(tmp_path: Path) -> None:
    _build_dense(tmp_path)
    id_map = tmp_path / "id_map.parquet"
    legacy = ["title", "short_title", "clause", "access_level"]
    pq.write_table(pq.read_table(id_map).drop_columns(legacy), id_map)
    results = await DenseIndex.load(tmp_path).search("q", _Embedder(), top_k=1)
    assert results[0].chunk.clause is None
    assert results[0].chunk.chunk_id == POLICY.chunk_id
