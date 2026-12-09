"""Chinese retrieval tests for the BM25 index (jieba segmentation)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_rag.retrieval.base import ChunkRecord
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.zh_tokenize import (
    has_cjk,
    query_terms_zh,
    segment_for_index,
)
from tests.unit.retrieval.conftest import make_chunk


@pytest.fixture()
def zh_corpus() -> list[ChunkRecord]:
    """Short paraphrased policy-style chunks with distinct vocabulary."""
    return [
        make_chunk(
            "zh-property",
            doc_id="data-20",
            section_id="二-3",
            heading="建立保障权益、合规使用的数据产权制度",
            text="探索数据产权结构性分置制度，建立数据资源持有权、数据加工使用权、"
            "数据产品经营权等分置的产权运行机制。",
        ),
        make_chunk(
            "zh-public-ops",
            doc_id="public-data-ops",
            section_id="第五条",
            heading="公共数据授权运营的基本原则",
            text="公共数据授权运营应当坚持依法合规、安全可控、公平公正的原则，"
            "实施单位不得超出授权范围使用数据。",
        ),
        make_chunk(
            "zh-industry",
            doc_id="data-industry",
            section_id="三",
            heading="培育数据产业生态",
            text="支持数据标注、数据治理等企业发展，壮大数据服务业，推动数据产业高质量发展。",
        ),
        make_chunk(
            "en-access",
            heading="AC-2 ACCOUNT MANAGEMENT",
            text="Account management requires defining authorized users.",
        ),
    ]


@pytest.fixture()
def zh_index(tmp_path: Path, zh_corpus: list[ChunkRecord]) -> BM25Index:
    return BM25Index.build(zh_corpus, tmp_path / "zh.db")


class TestSegmentation:
    def test_has_cjk(self) -> None:
        assert has_cjk("公共数据")
        assert has_cjk("AC-2 账户")
        assert not has_cjk("AC-2 account")

    def test_index_segmentation_splits_cjk_runs(self) -> None:
        out = segment_for_index("公共数据授权运营")
        words = out.split()
        assert "公共" in words
        assert "公共数据" in words
        assert "授权" in words

    def test_index_segmentation_leaves_english_untouched(self) -> None:
        text = "AC-2 ACCOUNT MANAGEMENT, see SP 800-53."
        assert segment_for_index(text) == text

    def test_query_terms_drop_stopwords_and_punctuation(self) -> None:
        terms = query_terms_zh("公共数据授权运营有哪些原则？")
        assert "哪些" not in terms
        assert "有" not in terms
        assert "？" not in terms
        assert "原则" in terms
        assert "授权" in terms

    def test_query_terms_are_unique(self) -> None:
        terms = query_terms_zh("数据产权和数据产权")
        assert len(terms) == len(set(terms))

    def test_query_terms_empty_for_english(self) -> None:
        assert query_terms_zh("account management") == []


class TestChineseSearch:
    def test_chinese_question_finds_public_data_clause(self, zh_index: BM25Index) -> None:
        results = zh_index.search("公共数据授权运营要遵循什么原则？")
        assert results
        assert results[0].chunk.chunk_id == "zh-public-ops"

    def test_chinese_question_finds_property_clause(self, zh_index: BM25Index) -> None:
        results = zh_index.search("数据产权怎么分置")
        assert results
        assert results[0].chunk.chunk_id == "zh-property"

    def test_sub_word_matches_compound(self, zh_index: BM25Index) -> None:
        # Index-side search mode emits 数据 inside 数据产业; query for 产业 alone.
        results = zh_index.search("产业生态")
        assert results
        assert results[0].chunk.chunk_id == "zh-industry"

    def test_stopword_only_query_returns_empty(self, zh_index: BM25Index) -> None:
        assert zh_index.search("是什么呢？") == []

    def test_english_still_works_in_mixed_index(self, zh_index: BM25Index) -> None:
        results = zh_index.search("AC-2")
        assert results
        assert results[0].chunk.chunk_id == "en-access"

    def test_mixed_language_query(self, zh_index: BM25Index) -> None:
        results = zh_index.search("AC-2 账户管理")
        assert results
        assert results[0].chunk.chunk_id == "en-access"

    def test_stored_text_is_original(self, zh_index: BM25Index) -> None:
        results = zh_index.search("公共数据")
        top = next(r for r in results if r.chunk.chunk_id == "zh-public-ops")
        # Segmentation is only for the FTS columns; returned text is unmodified.
        assert "依法合规、安全可控" in top.chunk.text
