"""Compare the reviewer's blind labels with the judge's (answer key).

    uv run python evals/compare_judge_blind.py evals/results/policy-e2e-<UTC>

Reads <run>.blind.md (filled "我的判定" lines) and <run>.blind-key.json, and
writes <run>.blind-compare.json: agreement per stratum, raw and after the
scoring rule "an answer/partial item shown with the refusal prefix is a whole
refusal = 错" is applied to the reviewer's labels (and, separately, to both
sides).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ENTRY = re.compile(r"^## (B\d+).*?\*\*我的判定\*\*（[^）]*）：\s*(\S+)", re.MULTILINE | re.DOTALL)
NOTE = re.compile(r"^## (B\d+).*?\*\*备注\*\*：[ \t]*([^\n]*)", re.MULTILINE | re.DOTALL)
STRATA = {
    "answerable": "answer",
    "multi_part": "answer",
    "out_of_corpus": "refuse",
    "multi_part_partial": "partial",
    "unauthorized": "unauthorized",
}


def by_rule(label: str, entry: dict[str, Any]) -> str:
    """Whole refusal (prefix) on an answer / partial item counts as 错."""
    if (
        entry["category"] in ("answerable", "multi_part", "multi_part_partial")
        and entry["refusal_prefix"]
    ):
        return "错"
    return label


def main(run: str) -> None:
    text = Path(f"{run}.blind.md").read_text("utf-8")
    key = json.loads(Path(f"{run}.blind-key.json").read_text("utf-8"))
    human = dict(ENTRY.findall(text))
    notes = {bid: note.strip() for bid, note in NOTE.findall(text)}
    assert sorted(human) == sorted(key), (sorted(human), sorted(key))
    rows = []
    for bid, k in key.items():
        h, j = human[bid], k["judge_label"]
        rows.append(
            {
                "id": bid,
                "stratum": STRATA[k["category"]],
                "item_id": k["item_id"],
                "config": k["config"],
                "run": k["run"],
                "refusal_prefix": k["refusal_prefix"],
                "human": h,
                "judge": j,
                "human_by_rule": by_rule(h, k),
                "judge_by_rule": by_rule(j, k),
                "note": notes.get(bid, ""),
            }
        )
    result: dict[str, Any] = {}
    for name, hk, jk in (
        ("raw", "human", "judge"),
        ("human_by_rule", "human_by_rule", "judge"),
        ("both_by_rule", "human_by_rule", "judge_by_rule"),
    ):
        per: dict[str, Any] = {}
        for s in ("answer", "refuse", "partial", "unauthorized", "all"):
            sel = [r for r in rows if s in ("all", r["stratum"])]
            agree = sum(r[hk] == r[jk] for r in sel)
            per[s] = {"agree": agree, "n": len(sel)}
        per["disagreements"] = [
            {k: r[k] for k in ("id", "item_id", "config", "run", "refusal_prefix")}
            | {"human": r[hk], "judge": r[jk], "note": r["note"]}
            for r in rows
            if r[hk] != r[jk]
        ]
        result[name] = per
    out = Path(f"{run}.blind-compare.json")
    out.write_text(
        json.dumps({"rows": rows, "agreement": result}, ensure_ascii=False, indent=2), "utf-8"
    )
    for name, per in result.items():
        print(name, {s: f"{v['agree']}/{v['n']}" for s, v in per.items() if s != "disagreements"})
        for d in per["disagreements"]:
            print("   ", d)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1].removesuffix(".jsonl"))
