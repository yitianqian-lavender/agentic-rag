"""Check that a refactor leaves the agent's answers unchanged.

    # before the change: live model, record every LLM call per question
    uv run python evals/run_behavior_check.py --ids zh-q01,zh-q14 --record DIR
    # after the change: live model again (new cassettes), and a replay of the
    # old cassettes through the new code (same model output, so any
    # difference comes from the code)
    uv run python evals/run_behavior_check.py --ids ... --record DIR2
    uv run python evals/run_behavior_check.py --ids ... --replay DIR
    uv run python evals/run_behavior_check.py --compare DIR/results.json DIR2/results.json

Each run uses the verifier configuration of the end-to-end eval (no judge).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_policy_e2e import CONFIGS, DATA_DIR, DATASET, config_settings, shown_text

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.agent.replay import (
    PlaybackLLM,
    RecordingLLM,
    load_cassette,
    save_cassette,
)
from agentic_rag.config import get_settings
from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model
from agentic_rag.providers.registry import get_embedding_provider, get_llm_provider
from agentic_rag.rerank.base import NoopReranker
from agentic_rag.retrieval.base import RetrievalMode
from agentic_rag.retrieval.retriever import Retriever

COMPARED = ("answer", "citations", "refusal", "refusal_reason", "pruned_claim_ids")


async def run_item(item: dict[str, Any], llm: Any, retriever: Retriever) -> dict[str, Any]:
    settings = config_settings(get_settings(), CONFIGS["verifier"])
    agent = AgenticPipeline(retriever.for_role(item["role"]), NoopReranker(), llm, settings)
    guarded = GuardedPipeline(
        agent, settings, provider="openai", model=provider_model("openai", settings), source="eval"
    )
    result = await guarded.ask(item["question"], mode=RetrievalMode.HYBRID)
    answer = result.answer
    meta = result.agent
    return {
        "item_id": item["id"],
        "answer": shown_text(answer),
        "citations": [[c.marker, c.chunk.chunk_id] for c in answer.citations],
        "refusal": answer.refusal,
        "refusal_reason": answer.refusal_reason,
        "pruned_claim_ids": list(meta.pruned_claim_ids) if meta else [],
        "verification_refusal": bool(meta and meta.verification_refusal),
        "trace_nodes": [e.node for e in meta.trace] if meta else [],
        "escalation": list(getattr(meta, "escalation", ())) if meta else [],
    }


async def main(args: argparse.Namespace) -> None:
    if args.compare:
        a, b = (json.loads(Path(p).read_text("utf-8")) for p in args.compare)
        by_id = {r["item_id"]: r for r in b}
        same = 0
        for r in a:
            other = by_id[r["item_id"]]
            diffs = [k for k in COMPARED if r[k] != other[k]]
            same += not diffs
            print(f"{r['item_id']}: {'same' if not diffs else 'DIFF ' + ','.join(diffs)}")
            for k in diffs:
                print(f"  {k}:\n    before: {r[k]}\n    after:  {other[k]}")
        print(f"{same}/{len(a)} identical on {', '.join(COMPARED)}")
        return

    base = get_settings()
    items = [json.loads(line) for line in DATASET.read_text("utf-8").splitlines() if line]
    wanted = args.ids.split(",")
    items = sorted((i for i in items if i["id"] in wanted), key=lambda i: wanted.index(i["id"]))
    retriever = Retriever.load(
        DATA_DIR / "index",
        get_embedding_provider(base.embedding.provider, base),
        rrf_k=base.retrieval.rrf_k,
        candidate_pool=base.retrieval.candidate_pool,
    )
    out_dir = Path(args.record or args.replay)
    rows = []
    for item in items:
        cassette = out_dir / f"{item['id']}.cassette.jsonl"
        if args.record:
            out_dir.mkdir(parents=True, exist_ok=True)
            llm: Any = RecordingLLM(get_llm_provider("openai", base))
            rows.append(await run_item(item, llm, retriever))
            save_cassette(cassette, llm.calls)
        else:
            llm = PlaybackLLM(load_cassette(cassette), name="openai")
            rows.append(await run_item(item, llm, retriever))
        print(f"{item['id']}: refusal={rows[-1]['refusal_reason']} nodes={rows[-1]['trace_nodes']}")
    name = args.out or ("results.json" if args.record else "replay-results.json")
    (out_dir / name).write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    print(f"wrote {out_dir / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default="zh-q01,zh-q14,zh-q18,zh-m08,zh-p01")
    parser.add_argument("--out", default="", help="Result file name inside the run directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", default="")
    group.add_argument("--replay", default="")
    group.add_argument("--compare", nargs=2)
    asyncio.run(main(parser.parse_args()))
