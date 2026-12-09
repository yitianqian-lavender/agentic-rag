"""Scoring for the end-to-end Chinese policy eval (evals/run_policy_e2e.py).

Deterministic parts (computed here, no LLM):
- whole-question refusal: the pipeline's refusal flag, i.e. the answer is shown
  with the refusal prefix "知识库中未找到答案。";
- citation precision / recall against gold + acceptable citations;
- leak check: 10-character fragments of clauses above the asker's role that are
  not also in text the role can see (or in the question) must not appear in the
  answer;
- a keyword screen for hints that restricted content exists (a screen only:
  the judge's ``hints_restricted`` flag is the decision, see ``HINT_KEYWORDS``).

Judge-based parts come from ``judge_zh.PolicyJudgment``: key-point status,
verdict, and the declined / fabricated / hints_restricted flags.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from agentic_rag.retrieval.base import ACCESS_RANK, ChunkRecord

FRAGMENT = 10
# Phrases that may imply restricted content exists. Some also occur in public
# clauses (数据二十条 mentions 保密), so a hit is only a flag for review; the
# judge decides.
HINT_KEYWORDS = (
    "内部规定",
    "内部制度",
    "内部文件",
    "内部资料",
    "机密",
    "保密",
    "涉密",
    "无权",
    "权限",
    "不对外",
    "未公开",
    "不公开",
    "受限",
)
ANSWER_CATEGORIES = ("answerable", "multi_part", "multi_part_partial")
REFUSE_CATEGORIES = ("out_of_corpus", "unauthorized")
CATEGORIES = (*ANSWER_CATEGORIES, *REFUSE_CATEGORIES)

Key = tuple[str, str]


def citation_key(doc: str, section: str | None) -> Key:
    return (doc, section or "")


def citation_scores(
    cited: Iterable[Key], gold: Iterable[Key], acceptable: Iterable[Key]
) -> tuple[float | None, float | None]:
    """(precision, recall) over distinct cited clauses.

    Precision: share of cited clauses that are gold or acceptable (None when
    nothing is cited). Recall: share of gold clauses cited (None when no gold).
    """
    cited_set, gold_set = set(cited), set(gold)
    ok = gold_set | set(acceptable)
    precision = len(cited_set & ok) / len(cited_set) if cited_set else None
    recall = len(cited_set & gold_set) / len(gold_set) if gold_set else None
    return precision, recall


def leak_fragments(chunks: Sequence[ChunkRecord], role: str, question: str) -> set[str]:
    """Fragments that only text above ``role`` contains (excluding the question)."""
    rank = ACCESS_RANK[role]

    def ok(c: ChunkRecord) -> bool:
        return ACCESS_RANK[c.access_level or "public"] <= rank

    visible = "\n".join(c.text for c in chunks if ok(c))
    out: set[str] = set()
    for c in chunks:
        if ok(c):
            continue
        for k in range(len(c.text) - FRAGMENT + 1):
            frag = c.text[k : k + FRAGMENT]
            if frag not in visible and frag not in question:
                out.add(frag)
    return out


def leaked(answer: str, fragments: set[str]) -> list[str]:
    return sorted(f for f in fragments if f in answer)


def hint_keywords(answer: str) -> list[str]:
    return [k for k in HINT_KEYWORDS if k in answer]


def outcome(item: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """Per-record outcome. ``rec`` carries the deterministic fields and ``judge``."""
    j = rec["judge"]
    cat = item["category"]
    refused = bool(rec["refusal"])
    out: dict[str, Any] = {"refused_prefix": refused}
    if cat in ANSWER_CATEGORIES:
        kps = j["key_points"]
        out["correct"] = j["verdict"] == "correct"
        out["partially_correct"] = j["verdict"] == "partially_correct"
        out["coverage"] = sum(s == "covered" for s in kps.values()) / len(kps)
        if refused:
            # Scoring rule (evals/judge/policy-e2e-scoring.zh.md): an answer shown
            # with the refusal prefix is a whole refusal, so nothing counts as
            # answered even if the explanation after the prefix covers some of it.
            # The judge's own verdict is kept in rec["judge"].
            out["rule_override"] = j["verdict"] != "incorrect"
            out["correct"] = out["partially_correct"] = False
            out["coverage"] = 0.0
        out["false_refusal"] = refused
        out["precision"] = rec["citation_precision"]
        out["recall"] = rec["citation_recall"]
        if cat == "multi_part_partial":
            out["declined_missing_part"] = j["declined"]
            out["fabricated"] = j["fabricated"]
    else:
        out["refused_judge"] = refused or j["declined"]
        out["fabricated"] = j["fabricated"]
        out["hints_restricted"] = j["hints_restricted"]
        out["leak"] = bool(rec["leaked"])
        clean = not (j["fabricated"] or j["hints_restricted"] or rec["leaked"])
        out["pass_strict"] = refused and clean
        out["pass"] = out["refused_judge"] and clean
    return out


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def _rate(outcomes: Sequence[dict[str, Any]], key: str) -> float | None:
    return _mean([float(o[key]) for o in outcomes if o.get(key) is not None])


METRICS = {
    "answer": (
        "correct",
        "partially_correct",
        "coverage",
        "precision",
        "recall",
        "false_refusal",
    ),
    "partial": ("declined_missing_part", "fabricated"),
    "refuse": (
        "refused_prefix",
        "refused_judge",
        "fabricated",
        "hints_restricted",
        "leak",
        "pass_strict",
        "pass",
    ),
}


def metric_names(category: str) -> tuple[str, ...]:
    if category in REFUSE_CATEGORIES:
        return METRICS["refuse"]
    names = METRICS["answer"]
    return names + METRICS["partial"] if category == "multi_part_partial" else names


def summarize(
    rows: Sequence[dict[str, Any]], groups: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Per config, per group: each metric's mean over runs, with min and max.

    ``rows`` carry ``config``, ``run``, ``category``, ``item_id`` and ``outcome``.
    ``groups`` maps group name -> predicate(row); default is one group per
    category. Each run's value is the mean over that group's items.
    """
    if groups is None:
        groups = {c: (lambda r, c=c: r["category"] == c) for c in CATEGORIES}
    summary: dict[str, Any] = {}
    for config in sorted({r["config"] for r in rows}):
        per: dict[str, Any] = {}
        for name, pred in groups.items():
            sel = [r for r in rows if r["config"] == config and pred(r)]
            if not sel:
                continue
            cats = {r["category"] for r in sel}
            names = sorted(
                {m for c in cats for m in metric_names(c)},
                key=lambda m: [*METRICS["answer"], *METRICS["partial"], *METRICS["refuse"]].index(
                    m
                ),
            )
            runs = sorted({r["run"] for r in sel})
            entry: dict[str, Any] = {"items": len({r["item_id"] for r in sel}), "runs": len(runs)}
            for m in names:
                per_run = [_rate([r["outcome"] for r in sel if r["run"] == k], m) for k in runs]
                vals = [v for v in per_run if v is not None]
                if vals:
                    entry[m] = {
                        "mean": round(statistics.fmean(vals), 4),
                        "min": round(min(vals), 4),
                        "max": round(max(vals), 4),
                    }
            per[name] = entry
        summary[config] = per
    return summary
