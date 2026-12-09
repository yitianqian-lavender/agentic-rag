"""Access control at retrieval time: validation (fail closed) and filtering
inside BM25 / FAISS search, before fusion and before any top_k cut."""

from __future__ import annotations

import inspect
import json
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentic_rag.providers.base import EmbeddingResult, Usage
from agentic_rag.retrieval.base import (
    AccessLevelError,
    ChunkRecord,
    RetrievalMode,
    load_chunks,
)
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.dense import DenseIndex
from agentic_rag.retrieval.embed import EmbeddingMatrix
from agentic_rag.retrieval.retriever import Retriever, RoleScopedRetriever


def chunk(i: int, level: str | None, text: str, *, clause: str | None = "第一条") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=f"c{i}",
        doc_id=f"doc-{level}",
        section_id=f"s{i}",
        section_ids=[f"s{i}"],
        section_path="",
        heading="",
        page_start=0,
        page_end=0,
        token_count=5,
        text=text,
        title="文件",
        clause=clause,
        access_level=level,
    )


# Confidential chunks match the query terms MORE strongly than public ones,
# so "retrieve top_k, then filter" would return fewer than top_k results.
CONF = [chunk(i, "confidential", "净收益 分配 比例 净收益 分配 比例") for i in range(3)]
INTERNAL = [chunk(10 + i, "internal", "净收益 分配 比例 内部") for i in range(2)]
PUBLIC = [chunk(20 + i, "public", f"净收益 分配 公开 条款 {i}") for i in range(3)]
ALL = CONF + INTERNAL + PUBLIC


# --- validation: fail closed ------------------------------------------------------


def test_policy_chunk_without_level_is_rejected() -> None:
    with pytest.raises(AccessLevelError, match="no access_level"):
        chunk(1, None, "x")


@pytest.mark.parametrize("bad", ["confidental", "Public", "admin", ""])
def test_invalid_level_is_rejected(bad: str) -> None:
    with pytest.raises(AccessLevelError, match="invalid access_level"):
        chunk(1, bad, "x")


def test_nist_chunk_without_level_is_public() -> None:
    nist = chunk(1, None, "x", clause=None)
    assert nist.access_rank == 0
    assert "access_level" not in nist.to_json()


def test_nist_chunk_with_invalid_level_is_still_rejected() -> None:
    with pytest.raises(AccessLevelError):
        chunk(1, "confidental", "x", clause=None)


def test_load_chunks_fails_on_typo(tmp_path: Path) -> None:
    row = chunk(1, "public", "x").to_json()
    row["access_level"] = "confidental"
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(AccessLevelError, match="confidental"):
        load_chunks(path)


# --- BM25 ---------------------------------------------------------------------------


@pytest.fixture
def bm25(tmp_path: Path) -> BM25Index:
    return BM25Index.build(ALL, tmp_path / "bm25.db")


def _levels(results: list) -> set[str]:  # type: ignore[type-arg]
    return {r.chunk.access_level for r in results}


def test_bm25_public_fills_top_k_from_public_only(bm25: BM25Index) -> None:
    results = bm25.search("净收益分配比例", top_k=3, max_access="public")
    assert len(results) == 3  # not 0: filtering happens before LIMIT
    assert _levels(results) == {"public"}


def test_bm25_default_role_is_public(bm25: BM25Index) -> None:
    assert _levels(bm25.search("净收益分配比例", top_k=10)) == {"public"}


def test_bm25_levels_are_cumulative(bm25: BM25Index) -> None:
    internal = bm25.search("净收益分配比例", top_k=10, max_access="internal")
    assert _levels(internal) == {"public", "internal"}
    everything = bm25.search("净收益分配比例", top_k=10, max_access="confidential")
    assert _levels(everything) == {"public", "internal", "confidential"}
    assert everything[0].chunk.access_level == "confidential"  # control: they DO rank first


def test_bm25_unknown_role_raises(bm25: BM25Index) -> None:
    with pytest.raises(ValueError, match="unknown access level"):
        bm25.search("净收益", max_access="admin")  # type: ignore[arg-type]


def test_bm25_index_without_access_column_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, json TEXT NOT NULL)")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="predates access control"):
        BM25Index(db)


# --- dense --------------------------------------------------------------------------


class _QueryEmbedder:
    """Query vector [1, 0]: nearest rows are the confidential ones below."""

    name = "fake"

    async def embed_batch(self, texts: list[str], *, model: str | None = None) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[1.0, 0.0]], model="fake", dimensions=2, usage=Usage.zero())


def _vectors() -> np.ndarray:
    rows = []
    for c in ALL:
        if c.access_level == "confidential":
            rows.append([1.0, 0.0])
        elif c.access_level == "internal":
            rows.append([0.8, 0.6])
        else:
            rows.append([0.6, 0.8])
    return np.array(rows, dtype=np.float32)


@pytest.fixture
def dense_dir(tmp_path: Path) -> Path:
    matrix = EmbeddingMatrix(
        chunk_ids=[c.chunk_id for c in ALL],
        vectors=_vectors(),
        model="fake",
        dimensions=2,
        usage=Usage.zero(),
    )
    DenseIndex.build(matrix, ALL, tmp_path)
    return tmp_path


async def test_dense_public_fills_top_k_from_public_only(dense_dir: Path) -> None:
    index = DenseIndex.load(dense_dir)
    results = await index.search("q", _QueryEmbedder(), top_k=3, max_access="public")
    assert len(results) == 3
    assert _levels(results) == {"public"}
    assert [r.rank for r in results] == [1, 2, 3]


async def test_dense_levels_are_cumulative(dense_dir: Path) -> None:
    index = DenseIndex.load(dense_dir)
    internal = await index.search("q", _QueryEmbedder(), top_k=10, max_access="internal")
    assert _levels(internal) == {"public", "internal"}
    everything = await index.search("q", _QueryEmbedder(), top_k=10, max_access="confidential")
    assert everything[0].chunk.access_level == "confidential"
    assert len(everything) == len(ALL)


def _rewrite_id_map(index_dir: Path, column: str, values: list[object]) -> None:
    path = index_dir / "id_map.parquet"
    table = pq.read_table(path)
    idx = table.column_names.index(column)
    table = table.set_column(idx, column, pa.array(values, type=pa.string()))
    pq.write_table(table, path)


def test_dense_load_rejects_typo(dense_dir: Path) -> None:
    levels: list[object] = [c.access_level for c in ALL]
    levels[0] = "confidental"
    _rewrite_id_map(dense_dir, "access_level", levels)
    with pytest.raises(AccessLevelError, match="confidental"):
        DenseIndex.load(dense_dir)


def test_dense_load_rejects_missing_level_on_policy_row(dense_dir: Path) -> None:
    levels: list[object] = [c.access_level for c in ALL]
    levels[0] = None
    _rewrite_id_map(dense_dir, "access_level", levels)
    with pytest.raises(AccessLevelError, match="no access_level"):
        DenseIndex.load(dense_dir)


async def test_dense_legacy_nist_index_loads_as_public(tmp_path: Path) -> None:
    nist = [chunk(i, None, "x", clause=None) for i in range(2)]
    matrix = EmbeddingMatrix(
        chunk_ids=[c.chunk_id for c in nist],
        vectors=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        model="fake",
        dimensions=2,
        usage=Usage.zero(),
    )
    DenseIndex.build(matrix, nist, tmp_path)
    path = tmp_path / "id_map.parquet"
    legacy = ["title", "short_title", "clause", "access_level"]
    pq.write_table(pq.read_table(path).drop_columns(legacy), path)
    results = await DenseIndex.load(tmp_path).search("q", _QueryEmbedder(), top_k=2)
    assert len(results) == 2


# --- Retriever / role scoping -------------------------------------------------------


@pytest.fixture
def retriever(tmp_path: Path, dense_dir: Path) -> Retriever:
    return Retriever(
        BM25Index.build(ALL, tmp_path / "bm25.db"), DenseIndex.load(dense_dir), _QueryEmbedder()
    )


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_scoped_public_sees_only_public_in_every_mode(
    retriever: Retriever, mode: RetrievalMode
) -> None:
    results = await retriever.for_role("public").retrieve("净收益分配比例", mode=mode, top_k=3)
    assert len(results) == 3
    assert _levels(results) == {"public"}


async def test_scoped_confidential_sees_confidential(retriever: Retriever) -> None:
    results = await retriever.for_role("confidential").retrieve("净收益分配比例", top_k=3)
    assert "confidential" in _levels(results)


async def test_unscoped_retrieve_defaults_to_public(retriever: Retriever) -> None:
    assert _levels(await retriever.retrieve("净收益分配比例", top_k=10)) == {"public"}


def test_unknown_role_is_rejected(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="unknown access level"):
        retriever.for_role("admin")


def test_scoped_retrieve_cannot_widen_access() -> None:
    params = inspect.signature(RoleScopedRetriever.retrieve).parameters
    assert "max_access" not in params
