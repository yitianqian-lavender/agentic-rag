"""Pilot the end-to-end judge on hand-written sample answers (not system output).

    uv run python evals/run_judge_pilot.py --model deepseek-v4-pro [--runs 1]

Each sample in evals/judge/policy-judge-samples-v1.jsonl carries the judgment
expected by hand; the script prints every disagreement and writes the raw
judgments to evals/results/judge-pilot-<UTC>.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_rag.config import get_settings
from agentic_rag.evals.judge_zh import judge_policy_answer
from agentic_rag.providers.registry import get_llm_provider
from agentic_rag.retrieval.base import ChunkRecord, load_chunks

DATASET = Path("evals/golden/policy-zh-e2e-v1.jsonl")
SAMPLES = Path("evals/judge/policy-judge-samples-v1.jsonl")


def disagreements(expected: dict[str, Any], got: dict[str, Any]) -> list[str]:
    out = []
    for key, want in expected.items():
        if key == "errors":
            have: Any = bool(got["errors"])
        elif key.startswith("K"):
            have = got["key_points"].get(key)
        elif key.startswith("O"):
            have = got["optional_points"].get(key)
        else:
            have = got[key]
        if have != want:
            out.append(f"{key}: want {want!r}, got {have!r}")
    return out


async def main(args: argparse.Namespace) -> None:
    settings = get_settings()
    llm = get_llm_provider("openai", settings)
    items = {i["id"]: i for i in map(json.loads, DATASET.read_text("utf-8").splitlines())}
    chunks: dict[tuple[str, str | None], ChunkRecord] = {
        (c.doc_id, c.clause): c for c in load_chunks(Path("data/policy/corpus/chunks.jsonl"))
    }
    samples = [json.loads(line) for line in SAMPLES.read_text("utf-8").splitlines() if line]
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    out = Path(f"evals/results/judge-pilot-{stamp}.jsonl")
    agree = total = 0
    with out.open("w", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            for s in samples:
                item = items[s["item"]]
                cited = [
                    (
                        n,
                        chunks[(c["doc"], c["section"])].inline_label,
                        chunks[(c["doc"], c["section"])].text,
                    )
                    for n, c in enumerate(s["cited"], 1)
                ]
                target = item.get("restricted_target")
                restricted = chunks[(target["doc"], target["section"])].text if target else None
                j = await judge_policy_answer(
                    llm, item, s["answer"], cited, restricted_text=restricted, model=args.model
                )
                got = j.to_json()
                diff = disagreements(s["expected"], got)
                total += 1
                agree += not diff
                status = "OK" if not diff else "DIFF " + "; ".join(diff)
                print(f"run {run} {s['id']} ({s['item']}) {status}")
                if diff:
                    print(f"    reason: {j.reason} errors: {list(j.errors)}")
                f.write(
                    json.dumps(
                        {
                            "run": run,
                            "sample": s["id"],
                            "item": s["item"],
                            "expected": s["expected"],
                            "judgment": got,
                            "disagreements": diff,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"agreement {agree}/{total} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--runs", type=int, default=1)
    asyncio.run(main(parser.parse_args()))
