"""Shared fixtures: a public-only data dir built from the real policy corpus."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.ingest.policy import build_chunk_rows, load_policy_doc
from agentic_rag.mcp.public_index import build_public_index, select_public
from agentic_rag.mcp.server import StrictMCPServer, build_server
from agentic_rag.retrieval.retriever import Retriever
from tests.unit.agent.test_access_e2e import HashEmbedder

REPO_ROOT = Path(__file__).resolve().parents[3]


def all_rows() -> list[dict[str, Any]]:
    docs = [load_policy_doc(p) for p in sorted((REPO_ROOT / "corpus" / "policy").glob("*.md"))]
    return [row for d in docs for row in build_chunk_rows(d)]


def source_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    docs: dict[str, dict[str, Any]] = {}
    for r in rows:
        docs.setdefault(
            r["doc_id"],
            {"doc_id": r["doc_id"], "title": r["title"], "access_level": r["access_level"]},
        )
    return {"corpus": "policy-zh", "documents": list(docs.values())}


def build_public_dir(out: Path, embedder: Any = None) -> list[dict[str, Any]]:
    rows = all_rows()
    public = select_public(rows)
    asyncio.run(
        build_public_index(
            public, source_manifest(rows), out, embedder or HashEmbedder(), model="hash"
        )
    )
    return public


@pytest.fixture(scope="session")
def public_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("policy-public")
    build_public_dir(out)
    return out


@pytest.fixture(scope="session")
def public_rows(public_dir: Path) -> list[dict[str, Any]]:
    text = (public_dir / "corpus" / "chunks.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


@pytest.fixture()
def server(public_dir: Path, public_rows: list[dict[str, Any]]) -> StrictMCPServer:
    retriever = Retriever.load(public_dir / "index", HashEmbedder()).for_role("public")
    return build_server(public_rows, retriever)
