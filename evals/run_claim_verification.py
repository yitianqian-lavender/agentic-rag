"""Adversarial comparison: upstream critic vs claim-level verifier.

Every draft in the set has a fixed context (chunk ids in marker order), so both
systems judge exactly the same input; no retrieval or synthesis is involved.

    AGENTIC_RAG_DATA_DIR=data/policy uv run python evals/run_claim_verification.py \
        --dataset evals/adversarial/policy-claims-v1.jsonl --split dev --runs 3 \
        [--verifier-model deepseek-v4-pro]

Metrics (draft level, both systems):
  detection  = flagged error drafts / error drafts   (critic: verdict revise;
               verifier: any failing claim or coverage gap)
  false_pos  = flagged correct drafts / correct drafts
  per-type detection over the injected error types.
Verifier only (claim level):
  located    = error drafts whose bad sentence (contains ``bad_span``) failed
  type_match = located drafts whose error_type equals the injected one
  claim_fp   = failing claims among sentences that are not the bad one
Results: evals/results/claim-verification-<UTC>.jsonl (+ .summary.json).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SYSTEMS = ("critic", "verifier")


# --- scoring (pure; unit-tested) ----------------------------------------------------


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def score(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-draft records into per-system metrics (all runs pooled)."""
    out: dict[str, Any] = {}
    for system in SYSTEMS:
        rows = [r for r in records if r["system"] == system]
        if not rows:
            continue
        errors = [r for r in rows if r["label"] == "error"]
        correct = [r for r in rows if r["label"] == "correct"]
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in errors:
            by_type[r["error_type"]].append(r)
        summary: dict[str, Any] = {
            "runs": len({r["run"] for r in rows}),
            "error_drafts": len(errors),
            "correct_drafts": len(correct),
            "detection": _rate(sum(r["flagged"] for r in errors), len(errors)),
            "false_pos": _rate(sum(r["flagged"] for r in correct), len(correct)),
            "by_type": {
                t: {
                    "n": len(rs),
                    "detected": sum(r["flagged"] for r in rs),
                    "detection": _rate(sum(r["flagged"] for r in rs), len(rs)),
                }
                for t, rs in sorted(by_type.items())
            },
            "per_run": {
                run: {
                    "detection": _rate(
                        sum(r["flagged"] for r in errors if r["run"] == run),
                        sum(1 for r in errors if r["run"] == run),
                    ),
                    "false_pos": _rate(
                        sum(r["flagged"] for r in correct if r["run"] == run),
                        sum(1 for r in correct if r["run"] == run),
                    ),
                }
                for run in sorted({r["run"] for r in rows})
            },
            "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
            "output_tokens": sum(r.get("output_tokens", 0) for r in rows),
        }
        flagged_in_list = [r for r in errors if r.get("qualifier_in_list") is not None]
        if flagged_in_list:
            summary["by_in_list"] = {
                key: {
                    "n": len(rs),
                    "detected": sum(r["flagged"] for r in rs),
                }
                for key, want in (("in_list", True), ("not_in_list", False))
                if (rs := [r for r in flagged_in_list if r["qualifier_in_list"] is want])
            }
        if system == "verifier":
            located = [r for r in errors if r.get("located")]
            good_claims = [
                c
                for r in rows
                for c in r.get("claims", [])
                if not c["bad"] and c["kind"] == "claim"
            ]
            summary.update(
                {
                    "located": _rate(len(located), len(errors)),
                    "type_match": _rate(
                        sum(1 for r in located if r.get("located_type") == r["error_type"]),
                        len(located),
                    ),
                    "claim_fp": _rate(
                        sum(1 for c in good_claims if not c["passed"]), len(good_claims)
                    ),
                    "good_claims": len(good_claims),
                    "coverage_flags": sum(1 for r in rows if not r.get("coverage_complete", True)),
                    "parse_errors": sum(1 for r in rows if r.get("parse_error")),
                    # Which half of the verifier fired, per draft-run.
                    "attribution": {
                        label: {
                            "rule_only": sum(1 for r in rs if r["rule_flag"] and not r["llm_flag"]),
                            "llm_only": sum(1 for r in rs if r["llm_flag"] and not r["rule_flag"]),
                            "both": sum(1 for r in rs if r["rule_flag"] and r["llm_flag"]),
                            "neither": sum(
                                1 for r in rs if not r["rule_flag"] and not r["llm_flag"]
                            ),
                        }
                        for label, rs in (("error", errors), ("correct", correct))
                        if rs and all("rule_flag" in r for r in rs)
                    },
                }
            )
        out[system] = summary
    return out


def verifier_record(item: dict[str, Any], verification: Any) -> dict[str, Any]:
    """Per-draft record from a ``Verification`` (claims tagged bad/good)."""
    bad_span = item.get("bad_span")
    claims = [
        {
            "id": c.claim_id,
            "text": c.text,
            "kind": c.kind,
            "verdict": c.verdict,
            "error_type": c.error_type,
            "source": c.source,
            "passed": c.passed,
            "bad": bool(bad_span) and bad_span in c.text,
            "reason": c.reason,
        }
        for c in verification.checks
    ]
    bad_failing = [c for c in claims if c["bad"] and not c["passed"]]
    checks = [c for c in verification.checks if c.kind == "claim"]
    return {
        "rule_flag": any(c.rule_findings for c in checks),
        "llm_flag": any(c.llm_verdict in ("unsupported", "uncertain") for c in checks),
        "flagged": not verification.passed,
        "located": bool(bad_failing),
        "located_type": bad_failing[0]["error_type"] if bad_failing else None,
        "claims": claims,
        "coverage_complete": verification.coverage_complete,
        "coverage_missing": verification.coverage_missing,
        "parse_error": verification.parse_error,
        "input_tokens": verification.usage.input_tokens,
        "output_tokens": verification.usage.output_tokens,
    }


def report_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| system | detection | false_pos | located | type_match | claim_fp |",
        "|---|---|---|---|---|---|",
    ]
    for system, s in summary.items():
        lines.append(
            f"| {system} | {s['detection']} | {s['false_pos']} | {s.get('located', '-')} | "
            f"{s.get('type_match', '-')} | {s.get('claim_fp', '-')} |"
        )
    types = sorted({t for s in summary.values() for t in s["by_type"]})
    lines += [
        "",
        "| error_type | n | " + " | ".join(summary) + " |",
        "|---|---|" + "---|" * len(summary),
    ]
    for t in types:
        cells = [
            f"{s['by_type'][t]['detected']}/{s['by_type'][t]['n']}" if t in s["by_type"] else "-"
            for s in summary.values()
        ]
        n = next(s["by_type"][t]["n"] for s in summary.values() if t in s["by_type"])
        lines.append(f"| {t} | {n} | " + " | ".join(cells) + " |")
    for system, s in summary.items():
        for key, v in s.get("by_in_list", {}).items():
            lines.append(f"{system} {key}: {v['detected']}/{v['n']}")
        for label, a in s.get("attribution", {}).items():
            lines.append(f"{system} attribution ({label}): {a}")
    return "\n".join(lines)


# --- running ------------------------------------------------------------------------


async def _run(args: argparse.Namespace) -> Path:
    from agentic_rag.agent.critic import critique_draft
    from agentic_rag.agent.verifier import verify_draft
    from agentic_rag.config import get_settings
    from agentic_rag.pipeline.context import build_context
    from agentic_rag.providers.registry import get_llm_provider
    from agentic_rag.retrieval.base import ScoredChunk, load_chunks
    from agentic_rag.tokens import count_tokens

    settings = get_settings()
    chunks = {c.chunk_id: c for c in load_chunks(settings.data_dir / "corpus" / "chunks.jsonl")}
    items = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line]
    if args.split:
        items = [i for i in items if i["split"] == args.split]
    llm = get_llm_provider("openai", settings)
    systems = args.systems.split(",")

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    out = Path("evals/results") / f"claim-verification-{stamp}.jsonl"
    records: list[dict[str, Any]] = []
    for run in range(1, args.runs + 1):
        for item in items:
            context = build_context(
                [
                    ScoredChunk(chunk=chunks[cid], score=1.0, rank=i + 1)
                    for i, cid in enumerate(item["context"])
                ],
                max_tokens=100_000,
                count_tokens=count_tokens,
            )
            base = {k: item[k] for k in ("id", "split", "label", "error_type", "question_id")}
            base["qualifier_in_list"] = item.get("qualifier_in_list")
            if "critic" in systems:
                result = await critique_draft(
                    llm,
                    item["question"],
                    context,
                    item["draft"],
                    max_tokens=settings.agent.critic_max_tokens,
                    prompt_set="policy-zh",
                )
                records.append(
                    {
                        **base,
                        "run": run,
                        "system": "critic",
                        "flagged": result.critique.verdict.value == "revise",
                        "issues": [
                            {"kind": i.kind.value, "detail": i.detail}
                            for i in result.critique.issues
                        ],
                        "fallback": result.fallback,
                        "input_tokens": result.usage.input_tokens,
                        "output_tokens": result.usage.output_tokens,
                    }
                )
            if "verifier" in systems:
                verification = await verify_draft(
                    llm,
                    item["question"],
                    context,
                    item["draft"],
                    round_no=0,
                    model=args.verifier_model,
                    max_tokens=settings.agent.verifier_max_tokens,
                )
                records.append(
                    {
                        **base,
                        "run": run,
                        "system": "verifier",
                        "model": args.verifier_model or settings.openai.model,
                        "prompt_id": verification.prompt_id,
                        **verifier_record(item, verification),
                    }
                )
            print(f"run {run} {item['id']} done", flush=True)

    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "runs": args.runs,
        "critic_model": settings.openai.model,
        "verifier_model": args.verifier_model or settings.openai.model,
        "metrics": score(records),
    }
    out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report_markdown(summary["metrics"]))
    print(f"-> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evals/adversarial/policy-claims-v1.jsonl")
    parser.add_argument("--split", default=None, help="dev | heldout | heldout-v2 (default: all)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--systems", default="critic,verifier")
    parser.add_argument("--verifier-model", default=None)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
