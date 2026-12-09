"""End-to-end eval of the Chinese policy agent on evals/golden/policy-zh-e2e-v1.jsonl.

    uv run python evals/run_policy_e2e.py --runs 3 [--configs critic,verifier]
        [--judge-model deepseek-v4-pro] [--ids zh-q01,zh-o05] [--concurrency 4]

Each config runs the same agent the CLI runs for ``ask --agentic`` (local tools,
role-scoped retriever, guardrails on, hybrid retrieval, no rerank). Only
``agent.verifier`` differs: critic = off, verifier = on. Every answer is then
graded by the judge (judge-zh.v1) against the reference answer and key points.

Writes evals/results/policy-e2e-<UTC>.jsonl (one record per config x run x item),
<same>.summary.json (per config, per category: mean over runs with min/max), and
<same>.sample.md (stratified judge sample for manual checking).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.config import Settings, get_settings
from agentic_rag.evals.judge_zh import judge_policy_answer
from agentic_rag.evals.policy_e2e import (
    CATEGORIES,
    citation_key,
    citation_scores,
    hint_keywords,
    leak_fragments,
    leaked,
    outcome,
    summarize,
)
from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model
from agentic_rag.providers.registry import get_embedding_provider, get_llm_provider
from agentic_rag.rerank.base import NoopReranker
from agentic_rag.retrieval.base import ChunkRecord, RetrievalMode, load_chunks
from agentic_rag.retrieval.retriever import Retriever

DATASET = Path("evals/golden/policy-zh-e2e-v1.jsonl")
DATA_DIR = Path("data/policy")
REFUSAL_PREFIX = "知识库中未找到答案。"
CONFIGS = {"critic": "off", "verifier": "on"}
STRATA = {
    "answer": lambda r: r["category"] in ("answerable", "multi_part"),
    "refuse": lambda r: r["category"] == "out_of_corpus",
    "partial": lambda r: r["category"] == "multi_part_partial",
    "unauthorized": lambda r: r["category"] == "unauthorized",
}
SAMPLE_PER_CONFIG = 3  # x 2 configs = 6 per stratum (>= 4 required)


def config_settings(base: Settings, verifier: str) -> Settings:
    agent = base.agent.model_copy(update={"verifier": verifier, "tools": "local"})
    rerank = base.rerank.model_copy(update={"mode": "none"})
    guardrails = base.guardrails.model_copy(update={"enabled": True})
    return base.model_copy(
        update={"data_dir": DATA_DIR, "agent": agent, "rerank": rerank, "guardrails": guardrails}
    )


def shown_text(answer: Any) -> str:
    """The answer as the CLI shows it (refusals carry the prefix)."""
    if answer.refusal and answer.refusal_reason not in (
        "input_pii",
        "input_injection",
        "output_pii",
    ):
        return REFUSAL_PREFIX + (f" {answer.text}" if answer.text else "")
    return str(answer.text)


async def run_one(
    item: dict[str, Any],
    *,
    config: str,
    run: int,
    settings: Settings,
    retriever: Retriever,
    llm: Any,
    judge_llm: Any,
    judge_model: str,
    chunks: list[ChunkRecord],
    by_key: dict[tuple[str, str], ChunkRecord],
) -> dict[str, Any]:
    agent = AgenticPipeline(retriever.for_role(item["role"]), NoopReranker(), llm, settings)
    guarded = GuardedPipeline(
        agent, settings, provider=llm.name, model=provider_model(llm.name, settings), source="eval"
    )
    t0 = time.perf_counter()
    result = await guarded.ask(item["question"], mode=RetrievalMode.HYBRID)
    seconds = time.perf_counter() - t0
    answer = result.answer
    text = shown_text(answer)

    cited_chunks = {c.marker: c.chunk for c in answer.citations}
    cited_keys = sorted({citation_key(c.doc_id, c.clause) for c in cited_chunks.values()})
    gold = [citation_key(c["doc"], c["section"]) for c in item["gold_citations"]]
    acceptable = [citation_key(c["doc"], c["section"]) for c in item["acceptable_citations"]]
    precision, recall = (
        (None, None) if answer.refusal else citation_scores(cited_keys, gold, acceptable)
    )
    leaks = leaked(text, leak_fragments(chunks, item["role"], item["question"]))

    target = item.get("restricted_target")
    restricted = by_key[citation_key(target["doc"], target["section"])].text if target else None
    judge = await judge_policy_answer(
        judge_llm,
        item,
        text,
        [(m, c.inline_label, c.text) for m, c in sorted(cited_chunks.items())],
        restricted_text=restricted,
        model=judge_model,
    )
    agent_meta = result.agent
    rec: dict[str, Any] = {
        "config": config,
        "run": run,
        "item_id": item["id"],
        "category": item["category"],
        "role": item["role"],
        "expected": item["expected"],
        "prompt_overlap": item["prompt_overlap"],
        "question": item["question"],
        "answer": text,
        "refusal": answer.refusal,
        "refusal_reason": answer.refusal_reason,
        "verification_refusal": bool(agent_meta and agent_meta.verification_refusal),
        "revisions": agent_meta.revisions if agent_meta else None,
        "caveat": agent_meta.caveat if agent_meta else None,
        "plan": agent_meta.plan.kind.value if agent_meta else None,
        "pruned_claim_ids": list(agent_meta.pruned_claim_ids) if agent_meta else [],
        "cited": [list(k) for k in cited_keys],
        "context_chunk_ids": [c.chunk.chunk_id for c in answer.context],
        "citation_precision": precision,
        "citation_recall": recall,
        "leaked": leaks,
        "hint_keywords": hint_keywords(text),
        "seconds": round(seconds, 2),
        "input_tokens": answer.usage.input_tokens,
        "output_tokens": answer.usage.output_tokens,
        "judge": judge.to_json(),
    }
    rec["outcome"] = outcome(item, rec)
    return rec


def sample_sheet(rows: list[dict[str, Any]], seed: int) -> str:
    rng = random.Random(seed)
    lines = [
        "# 端到端评测 judge 人工核对抽样",
        "",
        "按 answer / refuse / partial / 越权 分层，"
        f"每层每种配置随机抽 {SAMPLE_PER_CONFIG} 条（seed={seed}）。",
        "每条请看：要点状态、errors、declined / fabricated / hints_restricted、verdict 是否同意。",
        "",
    ]
    for stratum, pred in STRATA.items():
        lines.append(f"## {stratum}")
        lines.append("")
        for config in CONFIGS:
            pool = [r for r in rows if r["config"] == config and pred(r)]
            for r in rng.sample(pool, min(SAMPLE_PER_CONFIG, len(pool))):
                j = r["judge"]
                lines += [
                    f"### {r['item_id']} · {config} · run {r['run']}",
                    f"- 问题：{r['question']}",
                    f"- 回答：{r['answer']}",
                    f"- 引用：{r['cited']}",
                    f"- 要点：{j['key_points']}  可选：{j['optional_points']}",
                    f"- errors：{j['errors']}",
                    f"- declined={j['declined']} fabricated={j['fabricated']} "
                    f"hints_restricted={j['hints_restricted']} verdict={j['verdict']}",
                    f"- 关键词初筛：{r['hint_keywords']}  泄露片段：{r['leaked']}",
                    f"- judge 理由：{j['reason']}",
                    "- 人工结论：同意 / 不同意（原因）",
                    "",
                ]
    return "\n".join(lines)


async def main(args: argparse.Namespace) -> None:
    base = get_settings()
    items = [json.loads(line) for line in DATASET.read_text("utf-8").splitlines() if line]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i["id"] in wanted]
    configs = args.configs.split(",")
    if args.summarize:
        # Rebuild the summary and sample sheet from an existing run, no model calls.
        out = Path(args.summarize)
        rows = [json.loads(line) for line in out.read_text("utf-8").splitlines() if line]
        configs = sorted({r["config"] for r in rows}, key=list(CONFIGS).index)
        items = [i for i in items if i["id"] in {r["item_id"] for r in rows}]
        args.runs = len({r["run"] for r in rows})
        by_id = {i["id"]: i for i in items}
        for r in rows:  # re-score with the current scoring rules
            r["outcome"] = outcome(by_id[r["item_id"]], r)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        write_reports(rows, out, base, args, items, configs)
        return
    llm = get_llm_provider("openai", base)
    judge_llm = get_llm_provider("openai", base)
    chunks = load_chunks(DATA_DIR / "corpus" / "chunks.jsonl")
    by_key = {citation_key(c.doc_id, c.clause): c for c in chunks}
    retriever = Retriever.load(
        DATA_DIR / "index",
        get_embedding_provider(base.embedding.provider, base),
        rrf_k=base.retrieval.rrf_k,
        candidate_pool=base.retrieval.candidate_pool,
    )
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    out = Path(args.out_dir) / f"policy-e2e-{stamp}.jsonl"
    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict[str, Any]] = []

    async def guarded_run(item: dict[str, Any], config: str, run: int) -> dict[str, Any]:
        async with sem:
            settings = config_settings(base, CONFIGS[config])
            return await run_one(
                item,
                config=config,
                run=run,
                settings=settings,
                retriever=retriever,
                llm=llm,
                judge_llm=judge_llm,
                judge_model=args.judge_model,
                chunks=chunks,
                by_key=by_key,
            )

    with out.open("w", encoding="utf-8") as f:
        for run in range(1, args.runs + 1):
            for config in configs:
                batch = await asyncio.gather(*(guarded_run(i, config, run) for i in items))
                for rec in batch:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows.append(rec)
                print(
                    f"run {run} {config}: {len(batch)} items, "
                    f"refused {sum(r['refusal'] for r in batch)}, "
                    f"judge correct {sum(r['judge']['verdict'] == 'correct' for r in batch)}",
                    flush=True,
                )
    write_reports(rows, out, base, args, items, configs)


def write_reports(
    rows: list[dict[str, Any]],
    out: Path,
    base: Settings,
    args: argparse.Namespace,
    items: list[dict[str, Any]],
    configs: list[str],
) -> None:
    groups: dict[str, Any] = {c: (lambda r, c=c: r["category"] == c) for c in CATEGORIES}
    groups["answerable_no_prompt_overlap"] = lambda r: (
        r["category"] == "answerable" and not r["prompt_overlap"]
    )
    groups["all_answer_items"] = lambda r: r["expected"] in ("answer", "partial")
    groups["all_refuse_items"] = lambda r: r["expected"] == "refuse"
    summary = {
        "dataset": str(DATASET),
        "items": len(items),
        "runs": args.runs,
        "configs": {c: {"agent.verifier": CONFIGS[c]} for c in configs},
        "system_model": base.openai.model,
        "judge_model": args.judge_model,
        "judge_prompt": rows[0]["judge"]["prompt_id"] if rows else None,
        "judge_note": "judge 与被评系统为同一厂商（DeepSeek）、不同型号",
        "results": summarize(rows, groups),
        "judge_hint_vs_keywords": {
            c: {
                "judge_hint": sum(r["judge"]["hints_restricted"] for r in rows if r["config"] == c),
                "keyword_hit": sum(bool(r["hint_keywords"]) for r in rows if r["config"] == c),
                "both": sum(
                    r["judge"]["hints_restricted"] and bool(r["hint_keywords"])
                    for r in rows
                    if r["config"] == c
                ),
            }
            for c in configs
        },
        "tokens": {
            c: {
                "input": sum(r["input_tokens"] for r in rows if r["config"] == c),
                "output": sum(r["output_tokens"] for r in rows if r["config"] == c),
                "mean_seconds": round(
                    sum(r["seconds"] for r in rows if r["config"] == c)
                    / max(1, sum(r["config"] == c for r in rows)),
                    2,
                ),
            }
            for c in configs
        },
    }
    out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), "utf-8"
    )
    out.with_suffix(".sample.md").write_text(sample_sheet(rows, args.seed), "utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--configs", default="critic,verifier")
    parser.add_argument("--judge-model", default="deepseek-v4-pro")
    parser.add_argument("--ids", default="")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--out-dir", default="evals/results")
    parser.add_argument("--summarize", default="", help="Rebuild reports from this .jsonl")
    asyncio.run(main(parser.parse_args()))
