"""Public-only corpus and index for the public MCP service.

The public MCP server never opens the full policy index. It loads a separate
corpus + index directory (default ``data/policy-public``) that contains only
``access_level == "public"`` clauses. Every step fails closed:

- ``build_public_index`` refuses its input if any row is not public, then
  checks the BM25 and dense indexes it just wrote;
- ``load_public_corpus`` / ``verify_public_index`` run again when the server
  starts, so a hand-edited or stale directory stops the server instead of
  being served.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from agentic_rag.providers.base import EmbeddingProvider
from agentic_rag.retrieval.base import ChunkRecord
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.dense import DenseIndex
from agentic_rag.retrieval.embed import embed_corpus

PUBLIC = "public"
MARKER = "public-only"  # written to manifest.json["max_access"] scope marker


class NonPublicContentError(RuntimeError):
    """Something other than a public clause reached the public index or server."""


def assert_public_only(rows: Iterable[dict[str, Any]], *, where: str) -> None:
    """Raise unless every row declares ``access_level == "public"`` exactly.

    A missing, misspelled or non-public level is an error: nothing is
    assumed public by default here.
    """
    bad = [
        f"{r.get('doc_id')}/{r.get('clause')}={r.get('access_level')!r}"
        for r in rows
        if r.get("access_level") != PUBLIC
    ]
    if bad:
        shown = ", ".join(bad[:5]) + (" ..." if len(bad) > 5 else "")
        raise NonPublicContentError(f"{where}: {len(bad)} non-public row(s): {shown}")


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Chunk corpus not found at {path}.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def select_public(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("access_level") == PUBLIC]


def verify_public_index(index_dir: Path, public_ids: set[str]) -> None:
    """Both indexes hold only public rows, and only rows of the public corpus."""
    bm25 = BM25Index(index_dir / "bm25.db")
    try:
        if bm25.max_access_rank() > 0:
            raise NonPublicContentError(f"{index_dir / 'bm25.db'} holds non-public rows")
        if bm25.size != len(public_ids):
            raise NonPublicContentError(
                f"{index_dir / 'bm25.db'} has {bm25.size} rows, public corpus has {len(public_ids)}"
            )
    finally:
        bm25.close()
    dense = DenseIndex.load(index_dir)
    if dense.max_access_rank > 0:
        raise NonPublicContentError(f"dense index at {index_dir} holds non-public rows")
    if set(dense.chunk_ids) != public_ids:
        raise NonPublicContentError(f"dense index at {index_dir} does not match the public corpus")


def load_public_corpus(data_dir: Path) -> list[dict[str, Any]]:
    """Rows of a public-only data dir, verified (corpus and both indexes)."""
    manifest_path = data_dir / "corpus" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("scope") != MARKER:
        raise NonPublicContentError(f"{manifest_path} is not a public-only corpus")
    rows = read_rows(data_dir / "corpus" / "chunks.jsonl")
    assert_public_only(rows, where=str(data_dir / "corpus" / "chunks.jsonl"))
    verify_public_index(data_dir / "index", {r["chunk_id"] for r in rows})
    return rows


async def build_public_index(
    rows: Sequence[dict[str, Any]],
    source_manifest: dict[str, Any],
    out_dir: Path,
    embedder: EmbeddingProvider,
    *,
    model: str,
    force: bool = False,
) -> int:
    """Write ``out_dir/corpus`` and ``out_dir/index`` from public ``rows``.

    ``rows`` must already be public-only; anything else is refused before a
    single file is written.
    """
    assert_public_only(rows, where="build_public_index input")
    if not rows:
        raise NonPublicContentError("build_public_index: no public rows")
    corpus_dir = out_dir / "corpus"
    index_dir = out_dir / "index"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    with (corpus_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    doc_ids = {r["doc_id"] for r in rows}
    manifest = {
        **{k: v for k, v in source_manifest.items() if k != "documents"},
        "scope": MARKER,
        "documents": [d for d in source_manifest.get("documents", []) if d["doc_id"] in doc_ids],
    }
    assert_public_only(manifest["documents"], where="public manifest documents")
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    chunks = [ChunkRecord.from_json(r) for r in rows]
    BM25Index.build(chunks, index_dir / "bm25.db").close()
    matrix = await embed_corpus(
        chunks,
        embedder,
        model=model,
        checkpoint_path=index_dir / "embeddings.checkpoint.jsonl",
        force=force,
    )
    DenseIndex.build(matrix, chunks, index_dir)
    verify_public_index(index_dir, {c.chunk_id for c in chunks})
    return len(chunks)
