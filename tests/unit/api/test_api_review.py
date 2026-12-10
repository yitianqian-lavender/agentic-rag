"""API human review: held answers, reviewer tokens, decisions, asker polling."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from agentic_rag.api import create_app
from agentic_rag.config import AgentSettings, ApiSettings, ReviewerToken, Settings
from agentic_rag.retrieval.base import RetrievalMode, ScoredChunk, access_rank

from ..agent.test_human_review import clean_llm, pruning_llm
from ..agent.test_verifier import CHUNKS, GOOD_PRICE, QUESTION

ASKER = "tok-asker-conf"
OTHER_ASKER = "tok-asker-conf-2"
REV_CONF = "tok-rev-conf"
REV_INTERNAL = "tok-rev-internal"


class ScopedRetriever:
    """The verifier test chunks, filtered by the token's role like the real index."""

    async def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 10,
        max_access: str = "public",
    ) -> list[ScoredChunk]:
        visible = [c for c in CHUNKS if access_rank(c.access_level) <= access_rank(max_access)]
        return [ScoredChunk(chunk=c, score=1.0, rank=i + 1) for i, c in enumerate(visible)]


def _settings(tmp_path: Path, review: str = "on") -> Settings:
    return Settings(
        provider="stub",
        embedding__provider="stub",
        data_dir=tmp_path,
        agent=AgentSettings(prompt_set="policy-zh", human_review=review),  # type: ignore[arg-type]
        guardrails__enabled=True,
        guardrails__audit_enabled=False,
        metrics__enabled=False,
        api=ApiSettings(
            token=ASKER,
            token_role="confidential",
            rate_limit="1000/minute",
            role_tokens={OTHER_ASKER: "confidential"},
            reviewer_tokens={
                REV_CONF: ReviewerToken(name="wang", role="confidential"),
                REV_INTERNAL: ReviewerToken(name="li", role="internal"),
            },
        ),
    )


def _h(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, llm: Any, review: str = "on"):
    # /ask builds its LLM per request; hand it the scripted one.
    monkeypatch.setattr("agentic_rag.api.app.get_llm_provider", lambda *a, **k: llm)
    app = create_app(_settings(tmp_path, review), retriever=ScopedRetriever())
    return app


@pytest.fixture
async def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    app = await _client(tmp_path, monkeypatch, pruning_llm())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c,
    ):
        yield c


async def _ask(client: AsyncClient, **extra: Any) -> dict[str, Any]:
    resp = await client.post(
        "/ask",
        json={"question": QUESTION, "pipeline": "agentic", "rerank": "none", **extra},
        headers=_h(ASKER),
    )
    assert resp.status_code == 200, resp.text
    data: dict[str, Any] = resp.json()
    return data


async def test_escalated_answer_is_held_without_the_draft(client: AsyncClient) -> None:
    data = await _ask(client)
    assert data["status"] == "pending_review"
    assert data["review_id"]
    assert data["citations"] == []
    assert GOOD_PRICE not in data["answer"]
    assert data["agent"]["escalation"] == ["pruned"]


async def test_asker_token_cannot_review_and_reviewer_token_cannot_ask(
    client: AsyncClient,
) -> None:
    assert (await client.get("/reviews", headers=_h(ASKER))).status_code == 401
    resp = await client.post("/ask", json={"question": QUESTION}, headers=_h(REV_CONF))
    assert resp.status_code == 401


async def test_lower_role_reviewer_gets_404(client: AsyncClient) -> None:
    rid = (await _ask(client))["review_id"]
    listed = await client.get("/reviews", headers=_h(REV_INTERNAL))
    assert listed.json() == []
    assert (await client.get(f"/reviews/{rid}", headers=_h(REV_INTERNAL))).status_code == 404
    resp = await client.post(
        f"/reviews/{rid}/decision", json={"action": "approve"}, headers=_h(REV_INTERNAL)
    )
    assert resp.status_code == 404


async def test_reviewer_role_is_not_taken_from_the_body(client: AsyncClient) -> None:
    rid = (await _ask(client))["review_id"]
    resp = await client.post(
        f"/reviews/{rid}/decision",
        json={"action": "approve", "reviewer_role": "confidential"},
        headers=_h(REV_INTERNAL),
    )
    assert resp.status_code == 422  # unknown field


async def test_review_flow_edit_then_asker_reads_it(client: AsyncClient) -> None:
    rid = (await _ask(client))["review_id"]
    detail = (await client.get(f"/reviews/{rid}", headers=_h(REV_CONF))).json()
    assert detail["reasons"] == ["pruned"]
    assert [c["chunk_id"] for c in detail["context"]] == ["p14", "c5"]

    pending = await client.get(f"/answers/{rid}", headers=_h(ASKER))
    assert pending.json() == {"review_id": rid, "status": "pending"}
    assert (await client.get(f"/answers/{rid}", headers=_h(OTHER_ASKER))).status_code == 404

    bad = await client.post(
        f"/reviews/{rid}/decision",
        json={"action": "edit", "answer": "见[5]。", "reason": "x"},
        headers=_h(REV_CONF),
    )
    assert bad.status_code == 422

    edited = "运营期限原则上最长不超过3年[1]。"
    resp = await client.post(
        f"/reviews/{rid}/decision",
        json={"action": "edit", "answer": edited, "reason": "补回期限"},
        headers=_h(REV_CONF),
    )
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert out["status"] == "edited"
    assert [w["rule"] for w in out["warnings"]] == ["number_mismatch"]

    final = (await client.get(f"/answers/{rid}", headers=_h(ASKER))).json()
    assert final["status"] == "edited" and final["answer"] == edited
    assert final["citations"][0]["chunk_id"] == "p14"

    again = await client.post(
        f"/reviews/{rid}/decision", json={"action": "approve"}, headers=_h(REV_CONF)
    )
    assert again.status_code == 409


async def test_reject_gives_fixed_text(client: AsyncClient) -> None:
    rid = (await _ask(client))["review_id"]
    resp = await client.post(
        f"/reviews/{rid}/decision",
        json={"action": "reject", "reason": "依据不足，内部说明"},
        headers=_h(REV_CONF),
    )
    out = resp.json()
    assert out["refusal"] and out["refusal_reason"] == "human_rejected"
    final = (await client.get(f"/answers/{rid}", headers=_h(ASKER))).json()
    assert "内部说明" not in str(final)


async def test_clean_answer_is_returned_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = await _client(tmp_path, monkeypatch, clean_llm())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c,
    ):
        data = await _ask(c)
    assert data["status"] == "answered" and data["review_id"] is None
    assert data["agent"]["escalation"] == []


async def test_review_off_handoff_is_422_and_endpoints_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = await _client(tmp_path, monkeypatch, pruning_llm(), review="off")
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c,
    ):
        resp = await c.post(
            "/ask",
            json={"question": QUESTION, "pipeline": "agentic", "handoff": True},
            headers=_h(ASKER),
        )
        assert resp.status_code == 422
        assert (await c.get("/reviews", headers=_h(REV_CONF))).status_code == 404
        # escalation reasons are still reported, nothing is held
        data = await _ask(c)
        assert data["status"] == "answered" and data["agent"]["escalation"] == ["pruned"]


def test_overlapping_tokens_are_refused(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    s.api.reviewer_tokens[ASKER] = ReviewerToken(name="x", role="public")
    with pytest.raises(RuntimeError, match="both"):
        create_app(s, retriever=ScopedRetriever())
