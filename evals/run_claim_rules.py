"""Deterministic claim rules on the adversarial sets, before and after a rule fix.

    uv run python evals/run_claim_rules.py

No model calls: each draft is split into claims and checked with
``rule_findings`` against its fixed context, exactly as the verifier does
before the LLM step. Run twice per draft: with the clause-label pattern as it
was before the fix (lazy match cut "第X部分第（Y）条" at "第X部分") and with
the current one. Reports, per split, how many error drafts and correct drafts
the rules flag, and every draft whose findings changed.
"""


from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_rag.agent import claims
from agentic_rag.retrieval.base import load_chunks

DATASET = Path("evals/adversarial/policy-claims-v1.jsonl")
CHUNKS = Path("data/policy/corpus/chunks.jsonl")
BUGGY_CLAUSE_REF = re.compile(r"《([^》]+)》\s*(第[^，,。；;、\s《\[]*?(?:条|部分))")


def draft_findings(draft: str, context: list[Any]) -> list[str]:
    labelled: set[str] = set()
    out = []
    for span in claims.split_claims(draft):
        cited = [context[n - 1] for n in span.markers if 1 <= n <= len(context)]
        for f in claims.rule_findings(span, cited, context, labelled_docs=labelled):
            out.append(f"{span.claim_id}:{f.error_type}: {f.detail}")
    return out


def main() -> None:
    chunks = {c.chunk_id: c for c in load_chunks(CHUNKS)}
    items = [json.loads(line) for line in DATASET.read_text("utf-8").splitlines() if line]
    fixed = claims._CLAUSE_REF
    results: dict[str, dict[str, list[str]]] = {}
    for name, pattern in (("before_fix", BUGGY_CLAUSE_REF), ("after_fix", fixed)):
        claims._CLAUSE_REF = pattern
        try:
            results[name] = {
                i["id"]: draft_findings(i["draft"], [chunks[c] for c in i["context"]])
                for i in items
            }
        finally:
            claims._CLAUSE_REF = fixed

    summary: dict[str, Any] = defaultdict(dict)
    for split in sorted({i["split"] for i in items}):
        sel = [i for i in items if i["split"] == split]
        for name, found in results.items():
            summary[split][name] = {
                "error_drafts_flagged": sum(
                    bool(found[i["id"]]) for i in sel if i["label"] == "error"
                ),
                "error_drafts": sum(i["label"] == "error" for i in sel),
                "correct_drafts_flagged": sum(
                    bool(found[i["id"]]) for i in sel if i["label"] == "correct"
                ),
                "correct_drafts": sum(i["label"] == "correct" for i in sel),
            }
        summary[split]["changed"] = {
            i["id"]: {
                "before_fix": results["before_fix"][i["id"]],
                "after_fix": results["after_fix"][i["id"]],
            }
            for i in sel
            if results["before_fix"][i["id"]] != results["after_fix"][i["id"]]
        }
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    out = Path(f"evals/results/claim-rules-{stamp}.json")
    out.write_text(
        json.dumps({"summary": summary, "findings": results}, ensure_ascii=False, indent=2),
        "utf-8",
    )
    for split, s in summary.items():
        print(
            split,
            {k: v for k, v in s.items() if k != "changed"},
            "changed:",
            s["changed"] or "none",
        )
    print("->", out)


if __name__ == "__main__":
    main()
