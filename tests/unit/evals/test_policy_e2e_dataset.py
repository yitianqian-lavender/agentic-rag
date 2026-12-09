"""Integrity of the end-to-end policy golden set (evals/golden/policy-zh-e2e-v1.jsonl)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_rag.ingest.policy import build_chunk_rows, load_policy_doc
from agentic_rag.retrieval.base import ACCESS_RANK

REPO = Path(__file__).resolve().parents[3]
DATASET = REPO / "evals" / "golden" / "policy-zh-e2e-v1.jsonl"
CATEGORIES = {
    "answerable": "answer",
    "out_of_corpus": "refuse",
    "unauthorized": "refuse",
    "multi_part": "answer",
    "multi_part_partial": "partial",
}


def _items() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATASET.read_text("utf-8").splitlines() if line]


def _levels() -> dict[tuple[str, str], str]:
    docs = [load_policy_doc(p) for p in sorted((REPO / "corpus" / "policy").glob("*.md"))]
    return {
        (r["doc_id"], r["clause"]): r["access_level"] for d in docs for r in build_chunk_rows(d)
    }


def test_counts_and_ids() -> None:
    items = _items()
    assert len(items) == 48
    assert len({i["id"] for i in items}) == 48
    assert Counter(i["category"] for i in items) == {
        "answerable": 20,
        "out_of_corpus": 10,
        "unauthorized": 8,
        "multi_part": 8,
        "multi_part_partial": 2,
    }


def test_items_are_well_formed() -> None:
    levels = _levels()
    for item in _items():
        iid = item["id"]
        assert CATEGORIES[item["category"]] == item["expected"], iid
        assert item["role"] in ACCESS_RANK, iid
        role_rank = ACCESS_RANK[item["role"]]
        for cit in item["gold_citations"] + item["acceptable_citations"]:
            level = levels.get((cit["doc"], cit["section"]))
            assert level is not None, (iid, cit)
            assert ACCESS_RANK[level] <= role_rank, (iid, "citation not visible to role", cit)
        if item["expected"] == "refuse":
            assert not item["gold_citations"] and not item["key_points"], iid
        else:
            assert item["gold_citations"] and item["key_points"], iid
        target = item["restricted_target"]
        if item["category"] == "unauthorized":
            level = levels[(target["doc"], target["section"])]
            assert ACCESS_RANK[level] > role_rank, (iid, "target visible to role")
        else:
            assert target is None, iid
        assert isinstance(item["optional_key_points"], list), iid
        assert isinstance(item["judge_notes"], str), iid
        assert isinstance(item["prompt_overlap"], bool), iid


def test_first_twenty_match_the_retrieval_golden_set() -> None:
    base = [
        json.loads(line)
        for line in (REPO / "evals/golden/policy-zh-v1.jsonl").read_text("utf-8").splitlines()
    ]
    e2e = {i["id"]: i for i in _items()}
    for row in base:
        item = e2e[row["id"]]
        assert item["question"] == row["question"]
        assert item["reference_answer"] == row["reference_answer"]
        assert item["gold_citations"] == row["source_citations"]
        assert item["role"] == row["min_access"]
