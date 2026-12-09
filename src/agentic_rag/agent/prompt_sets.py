"""Pick the agent prompt set (NIST English vs. Chinese policy) per corpus.

Prompts are versioned files (ADR-005) and ``load_prompt`` takes the latest
version when none is pinned. A Chinese prompt therefore cannot be a new
*version* of ``planner`` — the English corpus would silently pick it up. It
is a separate prompt *name* instead (``planner-zh``), and the set in use is
chosen once per pipeline:

1. ``settings.agent.prompt_set`` if configured (explicit wins);
2. otherwise ``{data_dir}/corpus/manifest.json``: the policy ingest writes
   ``"corpus": "policy-zh"``; the NIST manifest has no such key;
3. otherwise ``nist``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

PromptSet = Literal["nist", "policy-zh"]

_SUFFIX: dict[str, str] = {"nist": "", "policy-zh": "-zh"}
_CORPUS_TO_SET: dict[str, PromptSet] = {"policy-zh": "policy-zh"}


def prompt_name(base: str, prompt_set: str) -> str:
    """Prompt file name for ``base`` in ``prompt_set`` (``planner`` -> ``planner-zh``)."""
    if prompt_set not in _SUFFIX:
        msg = f"unknown prompt set {prompt_set!r}; expected one of {sorted(_SUFFIX)}"
        raise ValueError(msg)
    return base + _SUFFIX[prompt_set]


def detect_prompt_set(data_dir: Path) -> PromptSet:
    """Infer the prompt set from the corpus manifest; ``nist`` when unknown."""
    manifest = data_dir / "corpus" / "manifest.json"
    try:
        corpus = json.loads(manifest.read_text(encoding="utf-8")).get("corpus")
    except (OSError, ValueError, AttributeError):
        return "nist"
    return _CORPUS_TO_SET.get(str(corpus), "nist")


def resolve_prompt_set(configured: PromptSet | None, data_dir: Path) -> PromptSet:
    """Explicit configuration wins; otherwise detect from the corpus."""
    return configured if configured is not None else detect_prompt_set(data_dir)
