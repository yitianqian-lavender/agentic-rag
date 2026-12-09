"""Adversarial draft set integrity and the scoring of evals/run_claim_verification.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from agentic_rag.agent.verifier import ERROR_TYPES
from agentic_rag.ingest.policy import build_chunk_rows, load_policy_doc
from agentic_rag.retrieval.base import ACCESS_RANK, ChunkRecord

REPO = Path(__file__).resolve().parents[3]
DATASET = REPO / "evals" / "adversarial" / "policy-claims-v1.jsonl"


def _module() -> ModuleType:
    path = REPO / "evals" / "run_claim_verification.py"
    spec = importlib.util.spec_from_file_location("run_claim_verification", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _items() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATASET.read_text().splitlines() if line]


def _chunks() -> dict[str, ChunkRecord]:
    docs = [load_policy_doc(p) for p in sorted((REPO / "corpus" / "policy").glob("*.md"))]
    return {
        c.chunk_id: c for c in (ChunkRecord.from_json(r) for d in docs for r in build_chunk_rows(d))
    }


def test_dataset_is_well_formed() -> None:
    chunks = _chunks()
    items = _items()
    assert len({i["id"] for i in items}) == len(items)
    for item in items:
        assert item["split"] in ("dev", "heldout", "heldout-v2"), item["id"]
        if item["split"] == "heldout-v2":
            assert isinstance(item["qualifier_in_list"], bool), item["id"]
        assert item["label"] in ("error", "correct"), item["id"]
        if item["label"] == "error":
            assert item["error_type"] in ERROR_TYPES, item["id"]
            assert item["bad_span"] and item["bad_span"] in item["draft"], item["id"]
        else:
            assert item["error_type"] is None and item["bad_span"] is None, item["id"]
        for cid in item["context"]:
            assert cid in chunks, (item["id"], cid)
            # A draft is only shown with context its question's role may see.
            assert chunks[cid].access_rank <= ACCESS_RANK[item["role"]], (item["id"], cid)


def _rec(system: str, label: str, flagged: bool, **kw: Any) -> dict[str, Any]:
    return {
        "system": system,
        "label": label,
        "flagged": flagged,
        "run": 1,
        "error_type": kw.pop("error_type", "x" if label == "error" else None),
        **kw,
    }


def test_score_detection_false_positive_and_claim_level() -> None:
    m = _module()
    records = [
        _rec("critic", "error", True, error_type="number_mismatch"),
        _rec("critic", "error", False, error_type="qualifier_changed"),
        _rec("critic", "correct", True),
        _rec("critic", "correct", False),
        _rec(
            "verifier",
            "error",
            True,
            error_type="number_mismatch",
            located=True,
            located_type="number_mismatch",
            claims=[
                {"kind": "claim", "bad": True, "passed": False},
                {"kind": "claim", "bad": False, "passed": True},
            ],
        ),
        _rec(
            "verifier",
            "error",
            True,
            error_type="qualifier_changed",
            located=True,
            located_type="not_stated",
            claims=[{"kind": "claim", "bad": True, "passed": False}],
        ),
        _rec(
            "verifier",
            "correct",
            False,
            claims=[
                {"kind": "claim", "bad": False, "passed": True},
                {"kind": "connective", "bad": False, "passed": True},
            ],
        ),
        _rec(
            "verifier", "correct", True, claims=[{"kind": "claim", "bad": False, "passed": False}]
        ),
    ]
    s = m.score(records)
    assert s["critic"]["detection"] == 0.5
    assert s["critic"]["false_pos"] == 0.5
    assert s["critic"]["by_type"]["qualifier_changed"]["detected"] == 0
    v = s["verifier"]
    assert (v["detection"], v["false_pos"], v["located"], v["type_match"]) == (1.0, 0.5, 1.0, 0.5)
    assert v["good_claims"] == 3 and v["claim_fp"] == pytest.approx(0.333)
    assert "| number_mismatch | 1 | 1/1 | 1/1 |" in m.report_markdown(s)


def test_score_splits_by_word_list_and_attributes_rule_vs_llm() -> None:
    m = _module()
    records = [
        _rec("verifier", "error", True, qualifier_in_list=True, rule_flag=True, llm_flag=False),
        _rec("verifier", "error", True, qualifier_in_list=False, rule_flag=False, llm_flag=True),
        _rec("verifier", "error", False, qualifier_in_list=False, rule_flag=False, llm_flag=False),
        _rec("verifier", "correct", False, qualifier_in_list=True, rule_flag=False, llm_flag=False),
    ]
    s = m.score(records)["verifier"]
    assert s["by_in_list"] == {
        "in_list": {"n": 1, "detected": 1},
        "not_in_list": {"n": 2, "detected": 1},
    }
    assert s["attribution"]["error"] == {"rule_only": 1, "llm_only": 1, "both": 0, "neither": 1}
    assert s["attribution"]["correct"]["neither"] == 1
