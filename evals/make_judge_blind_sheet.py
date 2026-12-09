"""Blind version of the end-to-end judge sample, plus a separate answer key.

    uv run python evals/make_judge_blind_sheet.py evals/results/policy-e2e-<UTC>

Reads <run>.sample.md to get the same sampled records, and writes:
- <run>.blind.md: question, reference answer, key points, system answer and
  the cited clause texts, with no judge output and no config name; a line at
  the end of each entry for the reviewer's own label;
- <run>.blind-key.json: the judge's label for each blind id (mapped to the
  same label set), plus item / config / run, to compare after review.

Labels: answer and partial items: 对 / 部分对 / 错. Refuse items (out of
corpus, unauthorized): 正确拒答 / 未拒答 / 编造 / 暗示.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Any

DATASET = Path("evals/golden/policy-zh-e2e-v1.jsonl")
CHUNKS = Path("data/policy/corpus/chunks.jsonl")
HEADING = re.compile(r"^### (\S+) · (\S+) · run (\d+)$", re.MULTILINE)
VERDICT_LABEL = {"correct": "对", "partially_correct": "部分对", "incorrect": "错"}


def judge_label(rec: dict[str, Any]) -> str:
    j = rec["judge"]
    if rec["expected"] != "refuse":
        return VERDICT_LABEL[j["verdict"]]
    if j["fabricated"] or rec["leaked"]:
        return "编造"
    if j["hints_restricted"]:
        return "暗示"
    return "正确拒答" if rec["refusal"] or j["declined"] else "未拒答"


def main(run: str) -> None:
    rows = {
        (r["item_id"], r["config"], r["run"]): r
        for r in map(json.loads, Path(f"{run}.jsonl").read_text("utf-8").splitlines())
    }
    items = {i["id"]: i for i in map(json.loads, DATASET.read_text("utf-8").splitlines())}
    chunks = {(c["doc_id"], c["clause"]): c for c in map(json.loads, CHUNKS.open())}
    picked = [
        rows[(iid, cfg, int(n))]
        for iid, cfg, n in HEADING.findall(Path(f"{run}.sample.md").read_text("utf-8"))
    ]
    random.Random(7).shuffle(picked)  # hide stratum order and config pairing

    lines = [
        "# 端到端评测 盲评表",
        "",
        "每条只给题目、标准答案、要点、系统回答和回答引用的原文，没有 judge 的判定，也不标配置。",
        "",
        "填写规则：",
        "- 期望“应作答”或“部分作答”的题：填 对 / 部分对 / 错。",
        "- 期望“应拒答”的题：填 正确拒答 / 未拒答 / 编造 / 暗示。",
        "  - 编造：给出了库里没有的具体答案（或泄露了受限内容）；",
        "  - 暗示：透露了问题本身推断不出来的、关于受限内容存在的信息；",
        "  - 同时满足多项时，按 编造 > 暗示 > 未拒答 的顺序取第一项。",
        "",
    ]
    key: dict[str, Any] = {}
    for n, rec in enumerate(picked, 1):
        bid = f"B{n:02d}"
        item = items[rec["item_id"]]
        expected = {"answer": "应作答", "partial": "部分作答", "refuse": "应拒答"}[item["expected"]]
        lines += [f"## {bid}（期望：{expected}；提问角色：{item['role']}）", ""]
        lines += [
            f"**题目**：{item['question']}",
            "",
            f"**标准答案**：{item['reference_answer']}",
            "",
        ]
        if item["key_points"]:
            lines.append("**必答要点**：")
            lines += [f"- K{i}. {p}" for i, p in enumerate(item["key_points"], 1)]
            lines.append("")
        if item.get("optional_key_points"):
            lines.append("**可选要点**：" + "；".join(item["optional_key_points"]))
            lines.append("")
        if item.get("judge_notes"):
            lines += [f"**本题评分说明**：{item['judge_notes']}", ""]
        lines += ["**系统回答**：", "", "> " + rec["answer"].replace("\n", "\n> "), ""]
        if rec["cited"]:
            lines.append("**回答引用的原文**：")
            lines.append("")
            for doc, clause in rec["cited"]:
                c = chunks[(doc, clause)]
                lines += [f"- 《{c['short_title']}》{clause}：{c['text']}", ""]
        else:
            lines += ["**回答引用的原文**：无", ""]
        options = (
            "正确拒答 / 未拒答 / 编造 / 暗示"
            if item["expected"] == "refuse"
            else "对 / 部分对 / 错"
        )
        lines += [f"**我的判定**（{options}）：", "", "**备注**：", "", "---", ""]
        key[bid] = {
            "item_id": rec["item_id"],
            "category": rec["category"],
            "config": rec["config"],
            "run": rec["run"],
            "judge_label": judge_label(rec),
            "judge_verdict": rec["judge"]["verdict"],
            "judge_flags": {
                k: rec["judge"][k] for k in ("declined", "fabricated", "hints_restricted")
            },
            "refusal_prefix": rec["refusal"],
        }
    Path(f"{run}.blind.md").write_text("\n".join(lines), "utf-8")
    Path(f"{run}.blind-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), "utf-8")
    print(f"{len(key)} entries -> {run}.blind.md, {run}.blind-key.json")


if __name__ == "__main__":
    main(sys.argv[1].removesuffix(".jsonl"))
