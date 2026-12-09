"""SQLite FTS5 BM25 sparse retrieval index.

Persists chunks as JSON in a single SQLite database with an FTS5 virtual
table over heading and body text. Query preprocessing neutralizes FTS5
operator injection and handles control IDs (AC-2) via phrase queries.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from agentic_rag.retrieval.base import AccessLevel, ChunkRecord, ScoredChunk, access_rank
from agentic_rag.retrieval.zh_tokenize import query_terms_zh, segment_for_index


class BM25Index:
    """BM25 retrieval index backed by SQLite FTS5."""

    def __init__(self, db_path: Path) -> None:
        """Open an existing BM25 index.

        Args:
            db_path: Path to the SQLite database.

        Raises:
            FileNotFoundError: If the database does not exist.
        """
        if not db_path.exists():
            msg = f"BM25 index not found at {db_path}. Run `agentic-rag index` first."
            raise FileNotFoundError(msg)
        self._db_path = db_path
        self._conn = sqlite3.connect(str(db_path))
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(chunks)")}
        if "access_rank" not in columns:
            self._conn.close()
            msg = (
                f"BM25 index at {db_path} predates access control (no access_rank "
                "column); rerun `agentic-rag index`."
            )
            raise RuntimeError(msg)

    @classmethod
    def build(cls, chunks: Sequence[ChunkRecord], db_path: Path) -> BM25Index:
        """Build a new BM25 index from chunks.

        Deletes any existing file, creates parent directories, and inserts
        chunks in the given order (deterministic indexing).

        Args:
            chunks: Sequence of ChunkRecord objects in desired order.
            db_path: Path where the database will be created.

        Returns:
            A new BM25Index instance.

        Raises:
            RuntimeError: If FTS5 is unavailable.
        """
        db_path.unlink(missing_ok=True)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(
                """
                CREATE TABLE chunks (
                    rowid INTEGER PRIMARY KEY,
                    json TEXT NOT NULL,
                    access_rank INTEGER NOT NULL
                )
                """
            )

            try:
                conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(heading, body)")
            except sqlite3.OperationalError as e:
                msg = (
                    "FTS5 not available in this SQLite build. "
                    "Please rebuild SQLite with --enable-fts5."
                )
                raise RuntimeError(msg) from e

            for idx, chunk in enumerate(chunks, start=1):
                chunk_json = json.dumps(chunk.to_json())
                conn.execute(
                    "INSERT INTO chunks (rowid, json, access_rank) VALUES (?, ?, ?)",
                    (idx, chunk_json, chunk.access_rank),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, heading, body)
                    VALUES (?, ?, ?)
                    """,
                    (idx, segment_for_index(chunk.heading), segment_for_index(chunk.text)),
                )

            conn.commit()
        finally:
            conn.close()

        return cls(db_path)

    def search(
        self, query: str, top_k: int = 10, *, max_access: AccessLevel = "public"
    ) -> list[ScoredChunk]:
        """Search the index for chunks matching the query.

        Access control is part of the SQL: rows above ``max_access`` are
        excluded in the same statement that ranks and LIMITs, so ``top_k``
        is always filled from permitted chunks (never "top_k, then filter").

        Args:
            query: User query string.
            top_k: Maximum number of results to return.
            max_access: Highest access level the caller may see. Defaults to
                ``public`` so a caller that forgets to pass a role fails closed.

        Returns:
            List of ScoredChunk objects ranked by BM25 score.
        """
        fts5_query = self._preprocess_query(query)
        if not fts5_query:
            return []

        cursor = self._conn.execute(
            """
            SELECT c.rowid, c.json, bm25(chunks_fts) as bm25_score
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.rowid
            WHERE chunks_fts MATCH ? AND c.access_rank <= ?
            ORDER BY bm25_score ASC, c.rowid ASC
            LIMIT ?
            """,
            (fts5_query, access_rank(max_access), top_k),
        )

        results = []
        raw_scores = []
        for _rowid, chunk_json, bm25_score in cursor:
            chunk_data = json.loads(chunk_json)
            chunk = ChunkRecord.from_json(chunk_data)
            raw_score = -bm25_score  # FTS5 bm25() is smaller-is-better; flip to positive
            raw_scores.append(raw_score)
            results.append((chunk, raw_score))

        if not raw_scores:
            return []

        max_raw = max(raw_scores)
        scored_chunks = []
        for rank, (chunk, raw_score) in enumerate(results, start=1):
            normalized_score = raw_score / max_raw if max_raw > 0 else 0.0

            scored_chunk = ScoredChunk(
                chunk=chunk,
                score=normalized_score,
                rank=rank,
                source_scores={"bm25": raw_score},
            )
            scored_chunks.append(scored_chunk)

        return scored_chunks

    @property
    def size(self) -> int:
        """Return the number of chunks in the index."""
        cursor = self._conn.execute("SELECT COUNT(*) FROM chunks")
        count = cursor.fetchone()
        return count[0] if count else 0

    def max_access_rank(self) -> int:
        """Highest access rank stored in the index (-1 when empty)."""
        row = self._conn.execute("SELECT MAX(access_rank) FROM chunks").fetchone()
        return -1 if row is None or row[0] is None else int(row[0])

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def _preprocess_query(self, query: str) -> str:
        """Preprocess query for FTS5 matching.

        Algorithm:
        1. Lowercase the query.
        2. Extract token groups with regex [a-z0-9]+(?:-[a-z0-9]+)*.
        3. Each group becomes a double-quoted FTS5 string.
        4. Groups containing hyphens have them replaced by spaces inside
           the quotes, making them phrase queries.
        5. Chinese runs are segmented with jieba (stop words dropped) and
           each word becomes a double-quoted FTS5 string as well. The index
           stores the same segmentation, see ``zh_tokenize``.
        6. Join all terms with ` OR `.
        7. Empty term list returns empty string.

        Args:
            query: User query string.

        Returns:
            FTS5 query string or empty string if no tokens.
        """
        query_lower = query.lower()
        token_groups = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", query_lower)

        fts5_terms = [f'"{group.replace("-", " ")}"' for group in token_groups]
        # Chinese terms contain only CJK ideographs, so quoting them is safe.
        fts5_terms += [f'"{term}"' for term in query_terms_zh(query)]

        if not fts5_terms:
            return ""
        return " OR ".join(fts5_terms)
