"""Chinese word segmentation for the BM25 index.

SQLite FTS5's default ``unicode61`` tokenizer splits on whitespace and
punctuation, so an unbroken run of Chinese characters becomes one giant
token and never matches a query. We fix this outside SQLite:

* Index side: every CJK run in heading/body is replaced by its jieba
  "search mode" segmentation joined with spaces (fine-grained words plus
  their compounds, e.g. 公共 / 数据 / 公共数据). Non-CJK text is left
  untouched, so English behaviour (and the AC-2 phrase matching) is
  exactly as before.
* Query side: CJK runs are segmented in jieba's precise mode, stop words
  and punctuation are dropped. Precise-mode words are a subset of what
  search mode emits at index time, so they can match.

The original chunk text is stored separately and is never modified.
"""

from __future__ import annotations

import logging
import re
import warnings
from functools import lru_cache
from types import ModuleType
from typing import cast

# CJK Unified Ideographs (basic + extension A). Enough for policy text.
_CJK_RUN = re.compile(r"[㐀-䶿一-鿿]+")
_CJK_ONLY = re.compile(r"^[㐀-䶿一-鿿]+$")

# Function words and question words that carry no retrieval signal.
# Kept deliberately small: domain words such as 要求 / 规定 stay searchable.
ZH_STOPWORDS: frozenset[str] = frozenset(
    {
        "的",
        "了",
        "着",
        "是",
        "在",
        "和",
        "与",
        "及",
        "或",
        "等",
        "对",
        "把",
        "被",
        "为",
        "将",
        "其",
        "之",
        "而",
        "并",
        "也",
        "都",
        "就",
        "还",
        "又",
        "从",
        "向",
        "由",
        "以",
        "于",
        "中",
        "里",
        "上",
        "下",
        "有",
        "没有",
        "吗",
        "呢",
        "吧",
        "啊",
        "什么",
        "哪些",
        "哪个",
        "如何",
        "怎么",
        "怎样",
        "为什么",
        "是否",
        "多少",
        "一个",
        "这个",
        "那个",
        "这些",
        "那些",
        "我们",
        "你们",
        "他们",
        "可以",
        "关于",
        "以及",
        "请问",
        "一下",
    }
)


@lru_cache(maxsize=1)
def _jieba() -> ModuleType:
    """Import jieba lazily and silence its start-up chatter."""
    with warnings.catch_warnings():
        # jieba 0.42 ships regexes with invalid escapes (SyntaxWarning on 3.12+).
        warnings.simplefilter("ignore", SyntaxWarning)
        import jieba

    jieba.setLogLevel(logging.WARNING)
    return cast(ModuleType, jieba)


def has_cjk(text: str) -> bool:
    """Return True if ``text`` contains at least one CJK ideograph."""
    return _CJK_RUN.search(text) is not None


def segment_for_index(text: str) -> str:
    """Rewrite CJK runs as space-separated words; leave everything else as is.

    Args:
        text: Heading or body text of a chunk.

    Returns:
        Text suitable for the FTS5 ``unicode61`` tokenizer.
    """
    if not has_cjk(text):
        return text
    jieba = _jieba()

    def _expand(match: re.Match[str]) -> str:
        words = jieba.lcut_for_search(match.group(0))
        return " " + " ".join(words) + " "

    return _CJK_RUN.sub(_expand, text)


def query_terms_zh(query: str) -> list[str]:
    """Extract Chinese search terms from a query.

    Args:
        query: Raw user query (may mix Chinese and English).

    Returns:
        Unique Chinese words in first-seen order, stop words removed.
        Non-CJK tokens are not returned; the caller handles those.
    """
    if not has_cjk(query):
        return []
    jieba = _jieba()
    terms: list[str] = []
    seen: set[str] = set()
    for run in _CJK_RUN.findall(query):
        for word in jieba.lcut(run):
            if word in ZH_STOPWORDS or word in seen or not _CJK_ONLY.match(word):
                continue
            seen.add(word)
            terms.append(word)
    return terms
