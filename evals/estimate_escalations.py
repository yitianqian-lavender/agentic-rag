"""Estimate how many end-to-end eval answers would go to a human reviewer.

No model calls: stored rows from ``run_policy_e2e.py`` are re-scored with the
same ``escalation_reasons`` the agent graph uses. Only verifier-config rows
count (the automatic triggers need the verifier's record); no eval question
asks for a human, so ``user_requested`` never fires here.

    uv run python evals/estimate_escalations.py evals/results/policy-e2e-20261209-215638Z.jsonl

Writes ``<input stem>.escalations.json`` and ``.escalations.md`` next to the input.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from agentic_rag.agent.escalation import escalation_reasons


def row_reasons(row: dict[str, Any]) -> list[str]:
    return [
        r.value
        for r in escalation_reasons(
            verifier_on=True,
            refusal=row["refusal"],
            verification_refusal=row["verification_refusal"],
            pruned=bool(row["pruned_claim_ids"]),
            # verifier config: caveat is set exactly when coverage is incomplete
            coverage_complete=not row["caveat"],
            multi_hop=row["plan"] == "multi_hop",
            text=row["answer"],
            context_size=len(row["context_chunk_ids"]),
            user_requested=False,
        )
    ]


def estimate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in rows if r["config"] == "verifier"]
    escalated = []
    for r in rows:
        reasons = row_reasons(r)
        if reasons:
            escalated.append(
                {
                    "item_id": r["item_id"],
                    "run": r["run"],
                    "category": r["category"],
                    "reasons": reasons,
                    "refusal_reason": r["refusal_reason"],
                    "judge_verdict": r["judge"]["verdict"],
                    "correct": r["outcome"].get("correct"),
                }
            )
    per_run: dict[int, list[str]] = defaultdict(list)
    for e in escalated:
        per_run[e["run"]].append(e["item_id"])
    runs = sorted({r["run"] for r in rows})
    return {
        "rows": len(rows),
        "escalated": len(escalated),
        "items": sorted({e["item_id"] for e in escalated}),
        "per_run": {str(k): per_run.get(k, []) for k in runs},
        "per_run_rows": {str(k): sum(r["run"] == k for r in rows) for k in runs},
        "details": escalated,
    }


def to_markdown(source: str, est: dict[str, Any]) -> str:
    lines = [
        f"# 转人工推算：{source}",
        "",
        "不调模型：用 `agentic_rag.agent.escalation.escalation_reasons` 重算已有结果，"
        "只算核验器配置。`partial_refusal` 是从这 48 题结果里归纳的启发式，"
        "本推算属于样本内，未在新题上验证。",
        "",
        f"- 转人工：{est['escalated']}/{est['rows']}，涉及 {len(est['items'])} 题："
        f"{', '.join(est['items']) or '无'}",
    ]
    for run, ids in est["per_run"].items():
        total = est["per_run_rows"][run]
        lines.append(f"- 第 {run} 次：{len(ids)}/{total}（{', '.join(ids) or '无'}）")
    lines += [
        "",
        "| 题 | 次 | 类别 | 原因 | 拒答原因 | judge | 按口径正确 |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in est["details"]:
        lines.append(
            f"| {e['item_id']} | {e['run']} | {e['category']} | {', '.join(e['reasons'])} | "
            f"{e['refusal_reason'] or '-'} | {e['judge_verdict']} | {e['correct']} |"
        )
    correct = sorted({e["item_id"] for e in est["details"] if e["correct"]})
    if correct:
        lines += ["", f"答对了也被转人工的题：{', '.join(correct)}（删句后的回答 judge 判对）。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    for path in map(Path, parser.parse_args().results):
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
        est = estimate(rows)
        stem = path.with_suffix("")
        Path(f"{stem}.escalations.json").write_text(
            json.dumps(est, ensure_ascii=False, indent=1) + "\n", "utf-8"
        )
        Path(f"{stem}.escalations.md").write_text(to_markdown(path.name, est), "utf-8")
        print(f"{path.name}: {est['escalated']}/{est['rows']} -> {est['per_run']}")


if __name__ == "__main__":
    main()
