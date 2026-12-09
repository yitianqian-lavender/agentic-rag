#!/usr/bin/env python
"""Compare Chinese retrieval strategies on the policy golden set.

Four runs, all scored with the upstream ``evaluate_ranking``:

- ``bm25-bigram``: BM25 over overlapping character bigrams (no dictionary).
  Built in a temp dir by swapping the two tokenizer hooks that ``bm25.py``
  calls (``segment_for_index`` / ``query_terms_zh``) for the duration of the
  run only. Source code and the on-disk index are untouched.
- ``bm25-jieba``: the committed jieba BM25 index.
- ``dense``: bge-m3 vectors.
- ``hybrid``: jieba BM25 + dense fused with RRF (the production path).

Hit@5 = at least one labelled clause in the top 5 (equivalently MRR >= 1/5).
Recall@5 = labelled clauses found in the top 5 / labelled clauses.

Usage:
    AGENTIC_RAG_DATA_DIR=data/policy uv run python evals/run_policy_retrieval_compare.py
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import typer

from agentic_rag.config import get_settings
from agentic_rag.evals.retrieval import GoldenExample, load_golden, run_eval
from agentic_rag.providers.registry import get_embedding_provider
from agentic_rag.retrieval import bm25 as bm25_module
from agentic_rag.retrieval.base import load_chunks
from agentic_rag.retrieval.bm25 import BM25Index
from agentic_rag.retrieval.dense import DenseIndex
from agentic_rag.retrieval.retriever import Retriever

_CJK_RUN = re.compile(r"[㐀-䶿一-鿿]+")
GROUPS = ("all", "lookup", "paraphrase", "multi_doc")
RUNS = ("bm25-bigram", "bm25-jieba", "dense", "hybrid")


def _bigrams(run: str) -> list[str]:
    return [run] if len(run) < 2 else [run[i : i + 2] for i in range(len(run) - 1)]


def bigram_segment_for_index(text: str) -> str:
    return _CJK_RUN.sub(lambda m: " " + " ".join(_bigrams(m.group(0))) + " ", text)


def bigram_query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for run in _CJK_RUN.findall(query):
        for gram in _bigrams(run):
            if gram not in terms:
                terms.append(gram)
    return terms


@contextmanager
def bigram_tokenizer() -> Iterator[None]:
    with (
        mock.patch.object(bm25_module, "segment_for_index", bigram_segment_for_index),
        mock.patch.object(bm25_module, "query_terms_zh", bigram_query_terms),
    ):
        yield


def summarize(
    per_query: dict[str, dict[str, float]], golden: list[GoldenExample]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for group in GROUPS:
        ids = [ex.id for ex in golden if group == "all" or ex.type == group]
        recall = [per_query[i]["recall@5"] for i in ids]
        hit = [1.0 if per_query[i]["mrr"] >= 0.2 else 0.0 for i in ids]
        out[group] = {
            "n": len(ids),
            "recall@5": sum(recall) / len(ids),
            "hit@5": sum(hit) / len(ids),
            "mrr": sum(per_query[i]["mrr"] for i in ids) / len(ids),
        }
    return out


def main(dataset: str = "evals/golden/policy-zh-v1.jsonl", top_k: int = 20) -> None:
    settings = get_settings()
    index_dir = settings.data_dir / "index"
    golden = load_golden(Path(dataset))
    embedder = get_embedding_provider(settings.embedding.provider, settings)
    rk = {"rrf_k": settings.retrieval.rrf_k, "candidate_pool": settings.retrieval.candidate_pool}
    dense = DenseIndex.load(index_dir)

    async def _run() -> dict[str, dict[str, dict[str, float]]]:
        per_query: dict[str, dict[str, dict[str, float]]] = {}

        # 1) bigram BM25, built and queried with the hooks swapped.
        chunks = load_chunks(settings.data_dir / "corpus" / "chunks.jsonl")
        with tempfile.TemporaryDirectory() as tmp, bigram_tokenizer():
            bigram = BM25Index.build(chunks, Path(tmp) / "bm25.db")
            sample = bigram.search("营期", top_k=1)  # a bigram jieba never emits
            assert sample, "bigram hooks were not applied to the index"
            report = await run_eval(
                Retriever(bigram, dense, embedder, **rk), golden, modes=["bm25"], top_k=top_k
            )
            bigram.close()
        per_query["bm25-bigram"] = report.modes[0].per_query
        # Hooks restored: the real tokenizer is back.
        assert bm25_module.query_terms_zh.__name__ == "query_terms_zh"

        # 2-4) the committed jieba index + dense + hybrid.
        retriever = Retriever.load(index_dir, embedder, **rk)
        report = await run_eval(retriever, golden, modes=["bm25", "dense", "hybrid"], top_k=top_k)
        names = {"bm25": "bm25-jieba", "dense": "dense", "hybrid": "hybrid"}
        for mode_report in report.modes:
            per_query[names[mode_report.mode]] = mode_report.per_query
        return per_query

    per_query = asyncio.run(_run())
    summary = {run: summarize(per_query[run], golden) for run in RUNS}

    for metric in ("recall@5", "hit@5"):
        header = " | ".join(f"{g} (n={summary['hybrid'][g]['n']:.0f})" for g in GROUPS)
        print(f"\n### {metric}\n\n| run | {header} |\n|---|{'---|' * len(GROUPS)}")
        for run in RUNS:
            cells = " | ".join(f"{summary[run][g][metric]:.2f}" for g in GROUPS)
            print(f"| {run} | {cells} |")

    print("\n### per-question rank of first labelled clause (0 = not in top 20)\n")
    print(f"| id | type | {' | '.join(RUNS)} |\n|---|---|{'---|' * len(RUNS)}")
    for ex in golden:
        ranks = []
        for run in RUNS:
            mrr = per_query[run][ex.id]["mrr"]
            ranks.append(str(round(1 / mrr)) if mrr else "0")
        print(f"| {ex.id} | {ex.type} | {' | '.join(ranks)} |")

    manifest = json.loads((index_dir / "manifest.json").read_text())
    out = {
        "dataset": dataset,
        "top_k": top_k,
        "embedding_model": manifest["model"],
        "corpus_fingerprint": manifest["fingerprint"],
        **rk,
        "summary": summary,
        "per_query": per_query,
    }
    results = Path("evals/results")
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    path = results / f"policy-retrieval-compare-{stamp}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults written to {path}")


if __name__ == "__main__":
    typer.run(main)
