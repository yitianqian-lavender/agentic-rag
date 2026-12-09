"""Shared retrieval contracts: chunk records, scored results, and modes.

This module is the frozen contract between the index implementations
(``bm25.py``, ``dense.py``), fusion (``fusion.py``), the unified
``Retriever``, and the eval harness. Downstream code depends only on these
types — never on index internals.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal


class RetrievalMode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


AccessLevel = Literal["public", "internal", "confidential"]
# Ordered: a role sees every level whose rank is <= its own.
ACCESS_LEVELS: tuple[AccessLevel, ...] = ("public", "internal", "confidential")
ACCESS_RANK: dict[str, int] = {level: rank for rank, level in enumerate(ACCESS_LEVELS)}


def access_rank(level: str) -> int:
    """Rank of an access level / role; raises ValueError on anything unknown."""
    if level not in ACCESS_RANK:
        msg = f"unknown access level {level!r}; expected one of {ACCESS_LEVELS}"
        raise ValueError(msg)
    return ACCESS_RANK[level]


class AccessLevelError(ValueError):
    """A chunk's access level is missing (where required) or invalid."""


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """One retrievable chunk, mirroring the fields of ``chunks.jsonl``.

    ``section_id`` is the primary section; ``section_ids`` carries every
    section merged into the chunk and is the key citation matching operates on.
    """

    chunk_id: str
    doc_id: str
    section_id: str
    section_ids: list[str]
    section_path: str
    heading: str
    page_start: int
    page_end: int
    token_count: int
    text: str
    # Set only for clause-structured corpora (Chinese policy): citations render
    # as "《文件名》第X条" with no page. NIST chunks leave them None and
    # serialize exactly as before.
    title: str | None = None
    short_title: str | None = None
    clause: str | None = None
    # Access control. Clause (policy) chunks MUST declare a valid level: a
    # missing or misspelled level fails closed (AccessLevelError) instead of
    # silently becoming public. Non-clause (NIST) chunks may omit it -> public.
    access_level: str | None = None

    def __post_init__(self) -> None:
        if self.access_level is None:
            if self.clause is not None:
                msg = f"chunk {self.chunk_id} ({self.doc_id}) has no access_level"
                raise AccessLevelError(msg)
        elif self.access_level not in ACCESS_RANK:
            msg = (
                f"chunk {self.chunk_id} ({self.doc_id}) has invalid access_level "
                f"{self.access_level!r}; expected one of {ACCESS_LEVELS}"
            )
            raise AccessLevelError(msg)

    @property
    def access_rank(self) -> int:
        """Rank of this chunk's level (NIST chunks without a level are public)."""
        return ACCESS_RANK[self.access_level or "public"]

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> ChunkRecord:
        """Build a record from one parsed JSONL row, ignoring unknown keys."""
        return cls(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            section_id=row["section_id"],
            section_ids=list(row["section_ids"]),
            section_path=row["section_path"],
            heading=row["heading"],
            page_start=row["page_start"],
            page_end=row["page_end"],
            token_count=row["token_count"],
            text=row["text"],
            title=row.get("title"),
            short_title=row.get("short_title"),
            clause=row.get("clause"),
            access_level=row.get("access_level"),
        )

    def to_json(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "section_id": self.section_id,
            "section_ids": self.section_ids,
            "section_path": self.section_path,
            "heading": self.heading,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "token_count": self.token_count,
            "text": self.text,
        }
        # Only clause chunks carry these, so NIST rows stay byte-identical.
        if self.title is not None:
            row["title"] = self.title
        if self.short_title is not None:
            row["short_title"] = self.short_title
        if self.clause is not None:
            row["clause"] = self.clause
        if self.access_level is not None:
            row["access_level"] = self.access_level
        return row

    @property
    def citation_label(self) -> str:
        """Reference-list label with the full title.

        E.g. "《公共数据资源授权运营实施规范（试行）》第十七条".

        Non-clause (NIST) chunks keep the upstream "doc §sec (p.N)" form.
        """
        if self.clause is None:
            return f"{self.doc_id} §{self.section_id} (p.{self.page_start})"
        return f"《{self.title or self.doc_id}》{clause_display(self.clause)}"

    @property
    def inline_label(self) -> str:
        """In-text label: short title, e.g. "《实施规范》第十七条" / "《数据二十条》第（三）条"."""
        if self.clause is None:
            return self.citation_label
        name = self.short_title or self.title or self.doc_id
        return f"《{name}》{clause_display(self.clause)}"


_ZH_NUMERAL = re.compile(r"^[一二三四五六七八九十百零]+$")


_ITEM = re.compile(r"^([一二三四五六七八九十百零]*)(（[一二三四五六七八九十百零]+）)$")


def clause_display(clause: str) -> str:
    """Render a clause id for citations.

    - ``第九条`` / ``序言`` / ``结语``: as is.
    - ``（三）`` (numbered item): ``第（三）条``.
    - ``二（一）`` (item numbered per section): ``第二部分第（一）条``.
    - ``二`` (section lead-in paragraph): ``第二部分``.
    """
    if _ZH_NUMERAL.match(clause):
        return f"第{clause}部分"
    if item := _ITEM.match(clause):
        section, number = item.groups()
        prefix = f"第{section}部分" if section else ""
        return f"{prefix}第{number}条"
    return clause


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A chunk with its retrieval score.

    ``rank`` is 1-based within the result list. ``source_scores`` maps mode
    name -> that mode's raw score; hybrid results carry one entry per mode
    that surfaced the chunk, single-mode results carry their own raw score.
    """

    chunk: ChunkRecord
    score: float
    rank: int
    source_scores: dict[str, float] = field(default_factory=dict)


def load_chunks(path: Path) -> list[ChunkRecord]:
    """Load all chunks from a JSONL corpus, preserving file order."""
    if not path.exists():
        msg = f"Chunk corpus not found at {path}. Run `agentic-rag ingest` first."
        raise FileNotFoundError(msg)
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(ChunkRecord.from_json(json.loads(line)))
    return records
