"""Chinese policy corpus: parse clause-structured documents into chunks.jsonl.

The upstream ``ingest`` pipeline is built for NIST PDFs (page-based extraction,
numbered sections, fixed token windows). Policy documents are different: the
natural citation unit is a clause, so each clause becomes exactly one chunk
and carries the metadata later stages need (source URL, dates, clause number,
access level).

Source files live in ``corpus/policy/*.md``: YAML front matter followed by the
official text, one paragraph per block. Two numbering styles are recognised:

- ``article``: 第X章 / 第X条 (regulations). Lines like ``（一）…`` inside an
  article are list items and stay in that article.
- ``item_global`` / ``item_per_section``: 一、… / （一）… (opinions). In
  ``item_global`` the （X） numbers run through the whole document (数据二十条),
  so ``（三）`` is unique; in ``item_per_section`` they restart in every
  section, so the clause id is prefixed with the section number (``二（一）``).

Text before the first numbered unit becomes ``序言``; paragraphs between a
section heading and its first item become the section-level clause (``二``);
a ``<!-- 名称 -->`` line starts an unnumbered clause (e.g. ``结语``).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from agentic_rag import tokens

ClauseStyle = Literal["article", "item_global", "item_per_section"]
AccessLevel = Literal["public", "internal", "confidential"]

CLAUSE_STYLES: tuple[str, ...] = ("article", "item_global", "item_per_section")
ACCESS_LEVELS: tuple[str, ...] = ("public", "internal", "confidential")

_NUM = "一二三四五六七八九十百零"
_CHAPTER_RE = re.compile(rf"^(第[{_NUM}]+章)\s*(.*)$")
_ARTICLE_RE = re.compile(rf"^(第[{_NUM}]+条)[\s　]*")
_SECTION_RE = re.compile(rf"^([{_NUM}]+)、(.+)$")
_ITEM_RE = re.compile(rf"^（([{_NUM}]+)）(.*)$", re.DOTALL)
_MARKER_RE = re.compile(r"^<!--\s*(.+?)\s*-->$")
_FRONT_MATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)

_TITLE_MAX_CHARS = 40
PREAMBLE_ID = "序言"


@dataclass(frozen=True)
class PolicyMeta:
    """Document-level metadata from the source file's front matter."""

    doc_id: str
    title: str
    short_title: str
    issuer: str
    access_level: AccessLevel
    simulated: bool
    clause_style: ClauseStyle
    doc_number: str | None = None
    issued_date: str | None = None
    published_date: str | None = None
    effective_date: str | None = None
    source_url: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Clause:
    """One citable unit of a policy document. Offsets index the document body."""

    clause_id: str
    title: str
    path: tuple[str, ...]
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class PolicyDoc:
    meta: PolicyMeta
    body: str
    source_sha256: str
    clauses: list[Clause] = field(default_factory=list)


def parse_front_matter(raw: str) -> tuple[dict[str, Any], str]:
    """Split ``---``-delimited YAML front matter from the body."""
    match = _FRONT_MATTER_RE.match(raw)
    if match is None:
        msg = "policy source must start with '---' YAML front matter"
        raise ValueError(msg)
    data = yaml.safe_load(match.group(1)) or {}
    if not isinstance(data, dict):
        msg = "front matter must be a mapping"
        raise ValueError(msg)
    return data, raw[match.end() :]


def _meta_from_dict(data: dict[str, Any]) -> PolicyMeta:
    for key in ("doc_id", "title", "short_title", "issuer", "access_level", "clause_style"):
        if not data.get(key):
            msg = f"front matter missing required field {key!r}"
            raise ValueError(msg)
    if data["clause_style"] not in CLAUSE_STYLES:
        msg = f"clause_style must be one of {CLAUSE_STYLES}, got {data['clause_style']!r}"
        raise ValueError(msg)
    if data["access_level"] not in ACCESS_LEVELS:
        msg = f"access_level must be one of {ACCESS_LEVELS}, got {data['access_level']!r}"
        raise ValueError(msg)

    def opt(key: str) -> str | None:
        value = data.get(key)
        return None if value is None else str(value)

    return PolicyMeta(
        doc_id=str(data["doc_id"]),
        title=str(data["title"]),
        short_title=str(data["short_title"]),
        issuer=str(data["issuer"]),
        access_level=data["access_level"],
        simulated=bool(data.get("simulated", False)),
        clause_style=data["clause_style"],
        doc_number=opt("doc_number"),
        issued_date=opt("issued_date"),
        published_date=opt("published_date"),
        effective_date=opt("effective_date"),
        source_url=opt("source_url"),
        note=opt("note"),
    )


def _paragraphs(body: str) -> list[tuple[int, int, str]]:
    """Non-empty paragraphs (blank-line separated) with body-relative offsets."""
    out = []
    for match in re.finditer(r"[^\n]+(?:\n[^\n]+)*", body):
        text = match.group(0).strip()
        if text:
            start = match.start() + (len(match.group(0)) - len(match.group(0).lstrip()))
            out.append((start, start + len(text), text))
    return out


def _item_title(rest: str) -> str:
    """Item heading: text up to the first 。 (or the whole line if short)."""
    first = rest.split("。", 1)[0].strip()
    return first[:_TITLE_MAX_CHARS]


def split_clauses(body: str, style: ClauseStyle) -> list[Clause]:
    """Split a policy body into clauses according to its numbering style.

    Raises:
        ValueError: If two clauses get the same id, which almost always means
            the declared ``clause_style`` does not match the document.
    """
    clauses: list[Clause] = []
    # Current open clause, accumulated as (id, title, path, paragraphs).
    cur_id: str | None = None
    cur_title = ""
    cur_path: tuple[str, ...] = ()
    cur_paras: list[tuple[int, int, str]] = []
    chapter: str | None = None
    section_num: str | None = None
    section_label: str | None = None

    def flush() -> None:
        nonlocal cur_id, cur_paras
        if cur_id is not None and cur_paras:
            clauses.append(
                Clause(
                    clause_id=cur_id,
                    title=cur_title,
                    path=cur_path,
                    text="\n".join(p[2] for p in cur_paras),
                    char_start=cur_paras[0][0],
                    char_end=cur_paras[-1][1],
                )
            )
        cur_id, cur_paras = None, []

    def open_clause(cid: str, title: str, path: tuple[str, ...]) -> None:
        nonlocal cur_id, cur_title, cur_path
        flush()
        cur_id, cur_title, cur_path = cid, title, path

    for para in _paragraphs(body):
        text = para[2]

        if marker := _MARKER_RE.match(text):
            open_clause(marker.group(1), marker.group(1), (marker.group(1),))
            continue

        if style == "article":
            if chap := _CHAPTER_RE.match(text):
                flush()
                chapter_title = re.sub(r"\s+", "", chap.group(2))
                chapter = f"{chap.group(1)} {chapter_title}".strip()
                continue
            if art := _ARTICLE_RE.match(text):
                cid = art.group(1)
                open_clause(cid, "", (chapter, cid) if chapter else (cid,))
                cur_paras.append(para)
                continue
        else:
            if sec := _SECTION_RE.match(text):
                section_num = sec.group(1)
                section_label = f"{section_num}、{sec.group(2).strip()}"
                # Section-level clause collects any lead-in paragraphs.
                open_clause(section_num, sec.group(2).strip(), (section_label,))
                continue
            if item := _ITEM_RE.match(text):
                num = f"（{item.group(1)}）"
                cid = f"{section_num}{num}" if style == "item_per_section" and section_num else num
                path = (section_label, cid) if section_label else (cid,)
                open_clause(cid, _item_title(item.group(2)), path)
                cur_paras.append(para)
                continue

        if cur_id is None:
            open_clause(PREAMBLE_ID, "", (PREAMBLE_ID,))
        cur_paras.append(para)

    flush()

    seen: set[str] = set()
    for clause in clauses:
        if clause.clause_id in seen:
            msg = (
                f"duplicate clause id {clause.clause_id!r}; "
                f"check that clause_style={style!r} matches the document"
            )
            raise ValueError(msg)
        seen.add(clause.clause_id)
    return clauses


def load_policy_doc(path: Path) -> PolicyDoc:
    """Read and parse one policy source file."""
    raw_bytes = path.read_bytes()
    data, body = parse_front_matter(raw_bytes.decode("utf-8"))
    meta = _meta_from_dict(data)
    if meta.doc_id != path.stem:
        msg = f"doc_id {meta.doc_id!r} must match file name {path.name!r}"
        raise ValueError(msg)
    return PolicyDoc(
        meta=meta,
        body=body,
        source_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        clauses=split_clauses(body, meta.clause_style),
    )


def _chunk_id(doc_id: str, clause_id: str) -> str:
    # Clause ids are unique per document (enforced), so no ordinal is needed:
    # ids stay stable when unrelated clauses are added or removed.
    return hashlib.sha1(f"{doc_id}:{clause_id}".encode()).hexdigest()[:16]


def clause_label(clause: Clause) -> str:
    """Human-readable clause reference, e.g. ``第九条`` or ``（三）探索…``."""
    if clause.title and clause.title != clause.clause_id:
        return f"{clause.clause_id} {clause.title}"
    return clause.clause_id


def build_chunk_rows(doc: PolicyDoc) -> list[dict[str, Any]]:
    """One chunks.jsonl row per clause.

    The first 13 keys match the upstream format exactly (``ChunkRecord`` reads
    them and ignores the rest). Policy metadata follows. Pages do not exist
    for HTML sources, so ``page_start``/``page_end`` are 0.
    """
    m = doc.meta
    rows = []
    for clause in doc.clauses:
        rows.append(
            {
                "chunk_id": _chunk_id(m.doc_id, clause.clause_id),
                "doc_id": m.doc_id,
                "section_id": clause.clause_id,
                "section_ids": [clause.clause_id],
                "section_path": " > ".join(clause.path),
                "heading": f"{m.short_title} {clause_label(clause)}",
                "page_start": 0,
                "page_end": 0,
                "char_start": clause.char_start,
                "char_end": clause.char_end,
                "token_count": tokens.count_tokens(clause.text),
                "content_type": "text",
                "text": clause.text,
                # --- policy metadata ---
                "lang": "zh",
                "title": m.title,
                "short_title": m.short_title,
                "issuer": m.issuer,
                "doc_number": m.doc_number,
                "issued_date": m.issued_date,
                "published_date": m.published_date,
                "effective_date": m.effective_date,
                "source_url": m.source_url,
                "clause": clause.clause_id,
                "access_level": m.access_level,
                "simulated": m.simulated,
            }
        )
    return rows


def run_policy_ingest(
    source_dir: Path, data_dir: Path, *, force: bool = False
) -> tuple[Path, list[PolicyDoc], int]:
    """Parse every ``*.md`` in ``source_dir`` and write ``{data_dir}/corpus/chunks.jsonl``.

    Refuses to overwrite a chunks.jsonl containing documents that are not in
    ``source_dir`` (e.g. the NIST corpus under the default ``data/``) unless
    ``force`` is set.

    Returns:
        (chunks path, parsed documents, total chunk count).
    """
    paths = sorted(source_dir.glob("*.md"))
    if not paths:
        msg = f"no policy sources (*.md) in {source_dir}"
        raise FileNotFoundError(msg)
    docs = [load_policy_doc(p) for p in paths]
    doc_ids = {d.meta.doc_id for d in docs}

    corpus_dir = data_dir / "corpus"
    chunks_path = corpus_dir / "chunks.jsonl"
    if chunks_path.exists() and not force:
        foreign = _foreign_doc_ids(chunks_path, doc_ids)
        if foreign:
            msg = (
                f"{chunks_path} already holds other documents ({', '.join(sorted(foreign))}); "
                "point AGENTIC_RAG_DATA_DIR at a separate directory or pass --force"
            )
            raise FileExistsError(msg)

    corpus_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    with chunks_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            for row in build_chunk_rows(doc):
                json.dump(row, f, ensure_ascii=False)
                f.write("\n")
                total += 1

    manifest = {
        "corpus": "policy-zh",
        "source_dir": str(source_dir),
        "documents": [
            {
                "doc_id": d.meta.doc_id,
                "title": d.meta.title,
                "sha256": d.source_sha256,
                "access_level": d.meta.access_level,
                "simulated": d.meta.simulated,
                "clauses": len(d.clauses),
                "chunks": len(d.clauses),
            }
            for d in docs
        ],
        "total_chunks": total,
        "chunking": "one chunk per clause",
        "tokenizer": "o200k_base",
    }
    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return chunks_path, docs, total


def _foreign_doc_ids(chunks_path: Path, allowed: set[str]) -> set[str]:
    found: set[str] = set()
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                found.add(json.loads(line)["doc_id"])
    return found - allowed
