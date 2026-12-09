"""The Chinese policy golden set must stay consistent with corpus/policy."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_rag.evals.retrieval import load_golden
from agentic_rag.ingest.policy import load_policy_doc

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "evals" / "golden" / "policy-zh-v1.jsonl"
POLICY_DIR = REPO_ROOT / "corpus" / "policy"
ACCESS_RANK = {"public": 0, "internal": 1, "confidential": 2}


def _clauses() -> dict[tuple[str, str], str]:
    out = {}
    for path in POLICY_DIR.glob("*.md"):
        doc = load_policy_doc(path)
        for clause in doc.clauses:
            out[(doc.meta.doc_id, clause.clause_id)] = doc.meta.access_level
    return out


def test_golden_loads_with_upstream_loader() -> None:
    examples = load_golden(GOLDEN)
    assert len(examples) == 20
    assert len({e.id for e in examples}) == 20


def test_every_citation_points_at_a_real_clause() -> None:
    clauses = _clauses()
    for ex in load_golden(GOLDEN):
        assert ex.source_citations, ex.id
        for cit in ex.source_citations:
            assert (cit.doc, cit.section) in clauses, f"{ex.id}: {cit}"


def test_min_access_matches_most_restricted_citation() -> None:
    clauses = _clauses()
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        needed = max(
            (clauses[(c["doc"], c["section"])] for c in row["source_citations"]),
            key=ACCESS_RANK.__getitem__,
        )
        assert row["min_access"] == needed, row["id"]
