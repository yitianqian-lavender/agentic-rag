"""A/B: DeepSeek thinking mode on vs off, same agentic AC-2 question, N runs each.

Run one condition per process (settings are cached), e.g.:
    AGENTIC_RAG_OPENAI__EXTRA_BODY='{"thinking": {"type": "enabled"}}' \
        uv run python evals/run_thinking_ab.py --label thinking-on
    AGENTIC_RAG_OPENAI__EXTRA_BODY='{"thinking": {"type": "disabled"}}' \
        uv run python evals/run_thinking_ab.py --label thinking-off

Each LLM call's finish_reason is recorded; a run counts as truncated if any
call stopped with finish_reason == "length" (max_tokens hit). Appends one JSON
line per run to evals/results/thinking-ab-<date>.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_rag.agent.graph import AgenticPipeline
from agentic_rag.config import get_settings
from agentic_rag.providers.registry import get_embedding_provider, get_llm_provider
from agentic_rag.rerank.base import NoopReranker
from agentic_rag.retrieval.retriever import Retriever

QUESTION = "What does control AC-2 require?"


class RecordingLLM:
    """Delegates to the real provider and records every call's outcome."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = inner.name
        self.calls: list[dict[str, Any]] = []

    def count_tokens(self, text: str) -> int:
        return int(self._inner.count_tokens(text))

    async def complete(self, messages: Any, **kwargs: Any) -> Any:
        completion = await self._inner.complete(messages, **kwargs)
        self.calls.append(
            {
                "max_tokens": kwargs.get("max_tokens"),
                "finish_reason": completion.stop_reason,
                "in": completion.usage.input_tokens,
                "out": completion.usage.output_tokens,
                "text_chars": len(completion.text),
            }
        )
        return completion

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


async def one_run(label: str) -> dict[str, Any]:
    settings = get_settings()
    retriever = Retriever.load(
        settings.data_dir / "index",
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    ).for_role("public")
    llm = RecordingLLM(get_llm_provider("openai", settings))
    pipeline = AgenticPipeline(retriever, NoopReranker(), llm, settings)
    started = time.perf_counter()
    result = await pipeline.ask(QUESTION)
    answer = result.answer
    return {
        "label": label,
        "extra_body": settings.openai.extra_body,
        "model": settings.openai.model,
        "question": QUESTION,
        "seconds": round(time.perf_counter() - started, 2),
        "input_tokens": answer.usage.input_tokens,
        "output_tokens": answer.usage.output_tokens,
        "revisions": result.revisions,
        "caveat": result.caveat,
        "verdicts": [c.verdict for c in result.critiques],
        "truncated": any(c["finish_reason"] == "length" for c in llm.calls),
        "calls": llm.calls,
        "refusal": answer.refusal,
        "answer": answer.text,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    out = Path("evals/results") / f"thinking-ab-{datetime.now(UTC):%Y%m%d}.jsonl"
    for i in range(args.runs):
        row = asyncio.run(one_run(args.label))
        row["run"] = i + 1
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{args.label} run {i + 1}: {row['input_tokens']} in / {row['output_tokens']} out, "
            f"revisions={row['revisions']}, truncated={row['truncated']}, "
            f"finish={[c['finish_reason'] for c in row['calls']]}"
        )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
