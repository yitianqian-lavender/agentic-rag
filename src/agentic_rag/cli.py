"""Typer CLI. Thin by design: commands parse arguments and delegate to library
modules so the API service can reuse the same code paths. Imports of library
modules stay inside command bodies to keep CLI startup fast."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast

import typer

import agentic_rag

if TYPE_CHECKING:
    from agentic_rag.guardrails.guarded import GuardedResult

app = typer.Typer(
    name="agentic-rag",
    help="Provider-agnostic agentic RAG reference system.",
    no_args_is_help=True,
)


def _refusal_prefix(settings: Any) -> str:
    """Refusal lead-in in the corpus language (policy-zh: Chinese)."""
    from agentic_rag.agent.prompt_sets import resolve_prompt_set

    prompt_set = resolve_prompt_set(settings.agent.prompt_set, settings.data_dir)
    return "知识库中未找到答案。" if prompt_set == "policy-zh" else "Not found in corpus."


def _verify_line(agent: Any) -> str:
    """One-line summary of claim verification, e.g. per round supported/total."""
    rounds = []
    for v in agent.verifications:
        claims = [c for c in v.checks if c.kind == "claim"]
        ok = sum(1 for c in claims if c.verdict == "supported")
        errors = sorted({c.error_type for c in claims if c.error_type})
        cover = "" if v.coverage_complete else ", coverage incomplete"
        rounds.append(
            f"round {v.round_no}: {ok}/{len(claims)} supported{cover}"
            + (f" ({', '.join(errors)})" if errors else "")
        )
    pruned = f" | pruned {list(agent.pruned_claim_ids)}" if agent.pruned_claim_ids else ""
    refused = " | refused: nothing verified" if agent.verification_refusal else ""
    return "[verify " + " ; ".join(rounds) + pruned + refused + "]"


def _check_role(role: str) -> None:
    from agentic_rag.retrieval.base import ACCESS_LEVELS

    if role not in ACCESS_LEVELS:
        raise typer.BadParameter(f"--role must be one of {', '.join(ACCESS_LEVELS)}; got {role!r}")


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    if version:
        typer.echo(agentic_rag.__version__)
        raise typer.Exit()


@app.command()
def chat(
    prompt: str = typer.Argument(..., help="Prompt to send to the model."),
    provider: str | None = typer.Option(None, help="Provider: anthropic|openai|google|ollama."),
    model: str | None = typer.Option(None, help="Model override for the chosen provider."),
    stream: bool = typer.Option(False, "--stream", help="Stream tokens as they arrive."),
) -> None:
    """Send a single (non-RAG) prompt to a configured provider."""
    from agentic_rag.config import get_settings
    from agentic_rag.providers import Message, Role
    from agentic_rag.providers.registry import get_llm_provider

    settings = get_settings()
    llm = get_llm_provider(provider or settings.provider, settings)
    messages = [Message(role=Role.USER, content=prompt)]

    async def _run() -> None:
        if stream:
            usage_line = ""
            async for event in llm.stream(messages, model=model):
                if event.completion is not None:
                    u = event.completion.usage
                    usage_line = _usage_line(event.completion.model, u)
                else:
                    typer.echo(event.delta, nl=False)
            typer.echo()
            typer.secho(usage_line, fg="bright_black", err=True)
        else:
            completion = await llm.complete(messages, model=model)
            typer.echo(completion.text)
            typer.secho(
                _usage_line(completion.model, completion.usage), fg="bright_black", err=True
            )

    asyncio.run(_run())


def _usage_line(model: str, u: agentic_rag.providers.Usage) -> str:
    cost = f"${u.cost_usd:.4f}" if u.cost_usd is not None else "n/a"
    return f"[{model}] {u.input_tokens} in / {u.output_tokens} out / cost {cost}"


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer from the indexed corpus."),
    provider: str | None = typer.Option(None, help="Provider: anthropic|openai|google|ollama."),
    mode: str = typer.Option("hybrid", help="Retrieval mode: bm25|dense|hybrid."),
    rerank: str | None = typer.Option(
        None, help="Rerank stage: none|llm|cross-encoder (default: config)."
    ),
    stream: bool = typer.Option(False, "--stream", help="Stream tokens as they arrive."),
    json_out: bool = typer.Option(False, "--json", help="Emit a JSON record for scripting."),
    agentic: bool = typer.Option(
        False,
        "--agentic",
        help="Run the planner/critic agent loop instead of the vanilla pipeline.",
    ),
    trace: bool = typer.Option(
        False, "--trace", help="With --agentic: dump every graph node's input/output as JSON."
    ),
    no_guardrails: bool = typer.Option(
        False,
        "--no-guardrails",
        help="Bypass guardrails and audit logging (benchmarking escape hatch).",
    ),
    role: str = typer.Option(
        "public",
        "--role",
        help="Access role: public|internal|confidential. Decided by whoever runs the "
        "command, never read from the question.",
    ),
    handoff: bool = typer.Option(
        False,
        "--handoff",
        help="With --agentic and agent.human_review=on: ask for a human reviewer.",
    ),
) -> None:
    """Answer a question from the corpus with inline citations."""
    import json

    from agentic_rag.config import get_settings
    from agentic_rag.observability import setup_tracing
    from agentic_rag.pipeline.base import Answer
    from agentic_rag.pipeline.pipeline import RAGPipeline
    from agentic_rag.providers.registry import get_embedding_provider, get_llm_provider
    from agentic_rag.rerank.base import NoopReranker, Reranker
    from agentic_rag.retrieval.base import RetrievalMode
    from agentic_rag.retrieval.retriever import Retriever

    settings = get_settings()
    setup_tracing(settings)
    refusal_prefix = _refusal_prefix(settings)

    if stream and json_out:
        raise typer.BadParameter("--stream and --json are mutually exclusive.")
    if trace and not agentic:
        raise typer.BadParameter("--trace requires --agentic (only the graph is traceable).")
    if agentic and stream:
        raise typer.BadParameter("--agentic does not stream (the critic gates the final answer).")
    _check_role(role)
    review_on = agentic and settings.agent.human_review == "on"
    if handoff and not review_on:
        raise typer.BadParameter("--handoff needs --agentic and agent.human_review=on.")
    if review_on and (no_guardrails or not settings.guardrails.enabled):
        raise typer.BadParameter(
            "human review resumes through the guarded pipeline; guardrails must stay on."
        )

    llm = get_llm_provider(provider or settings.provider, settings)

    rerank_mode = rerank if rerank is not None else settings.rerank.mode
    reranker: Reranker
    if rerank_mode == "none":
        reranker = NoopReranker()
    elif rerank_mode == "llm":
        from agentic_rag.rerank.llm import LLMReranker

        reranker = LLMReranker(llm, model=settings.rerank.model)
    elif rerank_mode == "cross-encoder":
        from agentic_rag.rerank.cross_encoder import CrossEncoderReranker

        reranker = CrossEncoderReranker(model=settings.rerank.model)
    else:
        raise typer.BadParameter(
            f"Unknown rerank mode: {rerank_mode}. Valid options: none|llm|cross-encoder."
        )

    # Every pipeline below gets the role-scoped view, never the raw retriever.
    retriever = Retriever.load(
        settings.data_dir / "index",
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    ).for_role(role)
    pipeline = RAGPipeline(retriever, reranker, llm, settings)
    retrieval_mode = RetrievalMode(mode)

    def _record(
        answer: Answer,
        *,
        request_id: str | None = None,
        guardrails: dict[str, object] | None = None,
    ) -> dict[str, object]:
        record = {
            "question": question,
            "role": role,
            "provider": llm.name,
            "mode": retrieval_mode.value,
            "rerank": reranker.name,
            "answer": answer.text,
            "refusal": answer.refusal,
            "refusal_reason": answer.refusal_reason,
            "citations": [
                {
                    "marker": c.marker,
                    "chunk_id": c.chunk.chunk_id,
                    "doc_id": c.chunk.doc_id,
                    "section_id": c.chunk.section_id,
                    "heading": c.chunk.heading,
                    "page_start": c.chunk.page_start,
                    "label": c.chunk.citation_label,
                }
                for c in answer.citations
            ],
            "invalid_citations": answer.invalid_citations,
            "usage": {
                "input_tokens": answer.usage.input_tokens,
                "output_tokens": answer.usage.output_tokens,
                "cost_usd": answer.usage.cost_usd,
            },
            "timings": {t.stage: t.seconds for t in answer.timings},
        }
        if request_id is not None:
            record["request_id"] = request_id
        if guardrails is not None:
            record["guardrails"] = guardrails
        return record

    def _guardrails_json(result: object) -> dict[str, object]:
        """Serialize a GuardedResult's verdicts for --json output."""
        from agentic_rag.guardrails.audit import ScanSummary

        res = cast("GuardedResult", result)
        return {
            "input": ScanSummary(res.input_verdict.applied, res.input_verdict.blocked).to_json(),
            "output": (
                ScanSummary(res.output_verdict.applied, res.output_verdict.blocked).to_json()
                if res.output_verdict is not None
                else None
            ),
            "retrieved_flagged_chunk_ids": list(res.retrieved_flagged_chunk_ids),
        }

    def _guardrail_notices(result: object) -> None:
        """Print redaction counts, request id, and audit path to stderr."""
        res = cast("GuardedResult", result)
        input_redacted = sum(1 for a in res.input_verdict.applied if a.action.value == "redact")
        output_redacted = (
            sum(1 for a in res.output_verdict.applied if a.action.value == "redact")
            if res.output_verdict
            else 0
        )
        if input_redacted or output_redacted:
            typer.secho(
                f"guardrails: redacted {input_redacted} input / {output_redacted} output "
                "detection(s)",
                fg="bright_black",
                err=True,
            )
        typer.secho(f"[request {res.request_id}]", fg="bright_black", err=True)
        if res.audit_path:
            typer.secho(f"[audit {res.audit_path}]", fg="bright_black", err=True)

    def _footer(answer: Answer) -> None:
        if answer.citations:
            typer.echo()
            for c in answer.citations:
                typer.echo(f"[{c.marker}] {c.chunk.citation_label}")
        if answer.invalid_citations:
            typer.secho(
                f"warning: stripped invalid citation markers {answer.invalid_citations}",
                fg="yellow",
                err=True,
            )
        timings = " | ".join(f"{t.stage} {t.seconds:.2f}s" for t in answer.timings)
        typer.secho(f"[{timings}]", fg="bright_black", err=True)
        typer.secho(_usage_line(llm.name, answer.usage), fg="bright_black", err=True)
        typer.secho(f"[role {role}]", fg="bright_black", err=True)

    async def _run_agentic() -> None:
        from contextlib import AsyncExitStack

        from agentic_rag.agent.graph import AgenticPipeline
        from agentic_rag.agent.state import trace_to_json

        async with AsyncExitStack() as stack:
            checkpointer = None
            if review_on:
                from agentic_rag.agent.checkpoint import open_checkpointer
                from agentic_rag.config import review_db_path

                checkpointer = await stack.enter_async_context(
                    open_checkpointer(review_db_path(settings))
                )
            if settings.agent.tools == "mcp":
                # The public MCP server holds public clauses only; other roles
                # keep the in-process role-scoped retriever.
                if role != "public":
                    raise typer.BadParameter(
                        "agent.tools=mcp uses the public policy MCP server; only --role public."
                    )
                from agentic_rag.mcp.client import PolicyMcpClient

                tools = await stack.enter_async_context(PolicyMcpClient.connect())
                agent_pipeline = AgenticPipeline(
                    tools, reranker, llm, settings, tools=tools, checkpointer=checkpointer
                )
                await _run_agent_pipeline(agent_pipeline, trace_to_json)
                if not json_out:
                    for call in tools.calls:
                        args = ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items())
                        outcome = (
                            f"found={call['found']}"
                            if "found" in call
                            else f"{len(call['results'])} results"
                        )
                        typer.secho(
                            f"[mcp] {call['tool']}({args}) -> {outcome}",
                            fg="bright_black",
                            err=True,
                        )
            else:
                agent_pipeline = AgenticPipeline(
                    retriever, reranker, llm, settings, checkpointer=checkpointer
                )
                await _run_agent_pipeline(agent_pipeline, trace_to_json)

    async def _run_agent_pipeline(agent_pipeline: Any, trace_to_json: Any) -> None:

        use_guardrails = settings.guardrails.enabled and not no_guardrails
        if use_guardrails:
            from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model

            guarded = GuardedPipeline(
                agent_pipeline,
                settings,
                provider=llm.name,
                model=provider_model(llm.name, settings),
            )
            result = await guarded.ask(question, mode=retrieval_mode, handoff=handoff)
            answer = result.answer
            agent_meta_obj = result.agent
            request_id = result.request_id
            guardrails_data = _guardrails_json(result)
        else:
            result = await agent_pipeline.ask(question, mode=retrieval_mode)
            answer = result.answer
            agent_meta_obj = result
            request_id = None
            guardrails_data = None

        agent_meta: dict[str, object] = {
            "plan": agent_meta_obj.plan.kind.value,
            "sub_queries": list(agent_meta_obj.plan.sub_queries),
            "revisions": agent_meta_obj.revisions,
            "caveat": agent_meta_obj.caveat,
        }
        if agent_meta_obj.verifications:
            agent_meta["verification"] = {
                "rounds": [v.to_json() for v in agent_meta_obj.verifications],
                "pruned_claim_ids": list(agent_meta_obj.pruned_claim_ids),
                "verification_refusal": agent_meta_obj.verification_refusal,
            }
        agent_meta["escalation"] = list(agent_meta_obj.escalation)
        review_id = agent_meta_obj.pending_review
        if review_id is not None:
            from agentic_rag.agent.review import ReviewStore
            from agentic_rag.config import review_db_path

            ReviewStore(review_db_path(settings)).create(
                review_id,
                question=question,
                asker_role=role,
                reasons=agent_meta_obj.escalation,
                mode=retrieval_mode.value,
            )
            agent_meta["review"] = {"status": "pending", "review_id": review_id}
        if agent_meta_obj.handoff_declined:
            agent_meta["handoff_declined"] = True
        if json_out:
            record = _record(answer, request_id=request_id, guardrails=guardrails_data)
            record["pipeline"] = "agentic"
            record["agent"] = agent_meta
            if trace:
                record["trace"] = trace_to_json(agent_meta_obj.trace)
            typer.echo(json.dumps(record, indent=2))
            return

        # Print answer
        if answer.refusal_reason in ("input_pii", "input_injection", "output_pii"):
            typer.secho(answer.text, fg="yellow")
        elif answer.refusal:
            msg = refusal_prefix + (f" {answer.text}" if answer.text else "")
            typer.secho(msg, fg="yellow")
        else:
            typer.echo(answer.text)
        if agent_meta_obj.handoff_declined:
            from agentic_rag.agent.escalation import HANDOFF_DECLINED_TEXT

            typer.secho(HANDOFF_DECLINED_TEXT, fg="yellow")
        if review_id is not None:
            typer.secho(
                f"[review {review_id} | {', '.join(agent_meta_obj.escalation)}]",
                fg="cyan",
                err=True,
            )

        if agent_meta_obj.caveat:
            typer.secho(
                "warning: revision cap reached with unresolved critique — answer may be incomplete",
                fg="yellow",
                err=True,
            )

        # Print guardrails notices
        if use_guardrails:
            _guardrail_notices(result)

        _footer(answer)
        plan_msg = (
            f"[plan {agent_meta_obj.plan.kind.value} | "
            f"{len(agent_meta_obj.plan.sub_queries)} sub-queries | "
            f"{agent_meta_obj.revisions} revisions]"
        )
        typer.secho(plan_msg, fg="bright_black", err=True)
        if agent_meta_obj.verifications:
            typer.secho(_verify_line(agent_meta_obj), fg="bright_black", err=True)
        if trace:
            typer.echo(json.dumps(trace_to_json(agent_meta_obj.trace), indent=2))

    async def _run() -> None:
        if agentic:
            await _run_agentic()
        elif stream:
            use_guardrails = settings.guardrails.enabled and not no_guardrails
            if use_guardrails:
                from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model

                guarded = GuardedPipeline(
                    pipeline, settings, provider=llm.name, model=provider_model(llm.name, settings)
                )
                final_result = None
                input_blocked = False
                output_acted = False
                async for event in guarded.ask_stream(question, mode=retrieval_mode):
                    if event.result is not None:
                        final_result = event.result
                        input_blocked = event.result.input_verdict.blocked
                        output_acted = bool(
                            event.result.output_verdict and event.result.output_verdict.applied
                        )
                    elif not input_blocked:
                        typer.echo(event.delta, nl=False)
                typer.echo()
                if final_result is None:
                    return
                final = final_result.answer
                if final.refusal_reason in ("input_pii", "input_injection", "output_pii"):
                    typer.secho(final.text, fg="yellow")
                elif final.refusal:
                    typer.secho(refusal_prefix, fg="yellow")
                if output_acted:
                    typer.secho(
                        "guardrails: output guardrail acted after streaming; "
                        "final stored answer differs",
                        fg="bright_black",
                        err=True,
                    )
                _guardrail_notices(final_result)
            else:
                final: Answer | None = None
                async for event in pipeline.ask_stream(question, mode=retrieval_mode):
                    if event.answer is not None:
                        final = event.answer
                    else:
                        typer.echo(event.delta, nl=False)
                typer.echo()
                if final is None:
                    return
                if final.refusal:
                    typer.secho(refusal_prefix, fg="yellow")

            _footer(final)
        else:
            use_guardrails = settings.guardrails.enabled and not no_guardrails
            if use_guardrails:
                from agentic_rag.guardrails.guarded import GuardedPipeline, provider_model

                guarded = GuardedPipeline(
                    pipeline, settings, provider=llm.name, model=provider_model(llm.name, settings)
                )
                result = await guarded.ask(question, mode=retrieval_mode)
                answer = result.answer
                request_id = result.request_id
                guardrails_data = _guardrails_json(result)
            else:
                answer = await pipeline.ask(question, mode=retrieval_mode)
                request_id = None
                guardrails_data = None

            if json_out:
                record = _record(answer, request_id=request_id, guardrails=guardrails_data)
                typer.echo(json.dumps(record, indent=2))
                return

            if answer.refusal_reason in ("input_pii", "input_injection", "output_pii"):
                typer.secho(answer.text, fg="yellow")
            elif answer.refusal:
                msg = refusal_prefix + (f" {answer.text}" if answer.text else "")
                typer.secho(msg, fg="yellow")
            else:
                typer.echo(answer.text)

            if use_guardrails:
                _guardrail_notices(result)

            _footer(answer)

    asyncio.run(_run())


@app.command()
def index(
    force: bool = typer.Option(False, "--force", help="Re-embed and rebuild everything."),
) -> None:
    """Build the BM25 and dense indexes from the chunked corpus."""
    from agentic_rag.config import get_settings
    from agentic_rag.providers.registry import get_embedding_provider
    from agentic_rag.retrieval.base import load_chunks
    from agentic_rag.retrieval.bm25 import BM25Index
    from agentic_rag.retrieval.dense import DenseIndex
    from agentic_rag.retrieval.embed import embed_corpus

    settings = get_settings()
    index_dir = settings.data_dir / "index"
    chunks = load_chunks(settings.data_dir / "corpus" / "chunks.jsonl")

    bm25 = BM25Index.build(chunks, index_dir / "bm25.db")
    typer.echo(f"BM25 index: {bm25.size} chunks -> {index_dir / 'bm25.db'}")
    bm25.close()

    embedder = get_embedding_provider(settings.embedding.provider, settings)

    async def _embed() -> None:
        matrix = await embed_corpus(
            chunks,
            embedder,
            model=settings.embedding.model,
            checkpoint_path=index_dir / "embeddings.checkpoint.jsonl",
            force=force,
        )
        dense = DenseIndex.build(matrix, chunks, index_dir)
        typer.echo(
            f"Dense index: {dense.size} chunks, {dense.manifest.dimensions} dims "
            f"({dense.manifest.model}) -> {index_dir}"
        )

    asyncio.run(_embed())


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query."),
    mode: str = typer.Option("hybrid", help="Retrieval mode: bm25|dense|hybrid."),
    top_k: int = typer.Option(None, "--top-k", help="Number of results."),
    role: str = typer.Option(
        "public",
        "--role",
        help="Access role: public|internal|confidential. Decided by whoever runs the "
        "command, never read from the question.",
    ),
) -> None:
    """Search the indexed corpus and print ranked chunks."""
    from agentic_rag.config import get_settings
    from agentic_rag.providers.registry import get_embedding_provider
    from agentic_rag.retrieval.base import RetrievalMode
    from agentic_rag.retrieval.retriever import Retriever

    _check_role(role)
    settings = get_settings()
    retriever = Retriever.load(
        settings.data_dir / "index",
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    )
    k = top_k if top_k is not None else settings.retrieval.top_k
    scoped = retriever.for_role(role)

    async def _run() -> None:
        results = await scoped.retrieve(query, mode=RetrievalMode(mode), top_k=k)
        for r in results:
            typer.echo(
                f"{r.rank:>2}. [{r.score:.4f}] {r.chunk.doc_id}:{r.chunk.section_id} "
                + ("" if r.chunk.clause is not None else f"(p.{r.chunk.page_start}) ")
                + r.chunk.heading[:60]
            )
            typer.secho(f"    {r.chunk.text[:160]}", fg="bright_black")

    asyncio.run(_run())


eval_app = typer.Typer(help="Evaluation harnesses.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


@eval_app.command("retrieval")
def eval_retrieval(
    dataset: str = typer.Option("evals/golden/v1.jsonl", help="Golden dataset JSONL path."),
) -> None:
    """Run the retrieval-only eval over the golden dataset."""
    import json
    from pathlib import Path

    from agentic_rag.config import get_settings
    from agentic_rag.evals.retrieval import (
        load_golden,
        report_markdown,
        run_eval,
        write_results,
    )
    from agentic_rag.providers.registry import get_embedding_provider
    from agentic_rag.retrieval.retriever import Retriever

    settings = get_settings()
    index_dir = settings.data_dir / "index"
    retriever = Retriever.load(
        index_dir,
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    )
    golden = load_golden(Path(dataset))
    manifest = json.loads((index_dir / "manifest.json").read_text())

    async def _run() -> None:
        report = await run_eval(
            retriever,
            golden,
            modes=["bm25", "dense", "hybrid"],
            config={
                "dataset": dataset,
                "n_questions": len(golden),
                "corpus_fingerprint": manifest["fingerprint"],
                "embedding_model": manifest["model"],
                "rrf_k": settings.retrieval.rrf_k,
                "candidate_pool": settings.retrieval.candidate_pool,
                "top_k": 20,
            },
        )
        typer.echo(report_markdown(report))
        path = write_results(report, Path("evals/results"))
        typer.echo(f"Results written to {path}")

    asyncio.run(_run())


@eval_app.command("rerank")
def eval_rerank(
    dataset: str = typer.Option("evals/golden/v1.jsonl", help="Golden dataset JSONL path."),
    provider: str | None = typer.Option(None, help="LLM provider for the llm reranker."),
    reranker: str = typer.Option("llm", help="Reranker to evaluate: llm|cross-encoder."),
    pool: int = typer.Option(30, help="Candidate pool retrieved per query."),
    top_k: int = typer.Option(10, help="Ranking depth for metrics and rerank cut."),
) -> None:
    """Run the rerank on/off eval over the golden dataset."""
    import json
    from pathlib import Path

    from agentic_rag.config import get_settings
    from agentic_rag.evals.rerank import run_rerank_eval
    from agentic_rag.evals.retrieval import load_golden, report_markdown, write_results
    from agentic_rag.prompts import load_prompt
    from agentic_rag.providers.registry import get_embedding_provider, get_llm_provider
    from agentic_rag.rerank.base import Reranker
    from agentic_rag.retrieval.retriever import Retriever

    settings = get_settings()
    provider_name = provider or settings.provider

    rr: Reranker
    config: dict[str, object] = {}
    if reranker == "llm":
        from agentic_rag.rerank.llm import LLMReranker

        rr = LLMReranker(get_llm_provider(provider_name, settings), model=settings.rerank.model)
        config["reranker_provider"] = provider_name
        config["rerank_prompt"] = load_prompt("rerank").id
    elif reranker == "cross-encoder":
        from agentic_rag.rerank.cross_encoder import CrossEncoderReranker

        rr = CrossEncoderReranker(model=settings.rerank.model)
    else:
        raise typer.BadParameter(f"Unknown reranker: {reranker}. Valid: llm|cross-encoder.")

    index_dir = settings.data_dir / "index"
    retriever = Retriever.load(
        index_dir,
        get_embedding_provider(settings.embedding.provider, settings),
        rrf_k=settings.retrieval.rrf_k,
        candidate_pool=settings.retrieval.candidate_pool,
    )
    golden = load_golden(Path(dataset))
    manifest = json.loads((index_dir / "manifest.json").read_text())
    config.update(
        {
            "dataset": dataset,
            "n_questions": len(golden),
            "corpus_fingerprint": manifest["fingerprint"],
            "embedding_model": manifest["model"],
            "rrf_k": settings.retrieval.rrf_k,
        }
    )

    async def _run() -> None:
        report = await run_rerank_eval(
            retriever,
            rr,
            golden,
            modes=["bm25", "dense", "hybrid"],
            pool=pool,
            top_k=top_k,
            config=config,
        )
        typer.echo(report_markdown(report))
        path = write_results(report, Path("evals/results"), prefix="rerank")
        typer.echo(f"Results written to {path}")

    asyncio.run(_run())


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Server host."),
    port: int = typer.Option(8000, help="Server port."),
) -> None:
    """Start the FastAPI server."""
    import uvicorn

    from agentic_rag.api import create_app
    from agentic_rag.config import get_settings

    settings = get_settings()

    if settings.api.token is None:
        typer.secho(
            "Error: AGENTIC_RAG_API__TOKEN must be set",
            fg="red",
            err=True,
        )
        raise typer.Exit(code=1)

    app_instance = create_app(settings)
    uvicorn.run(app_instance, host=host, port=port)


@app.command()
def ingest(
    doc: list[str] = typer.Option(  # noqa: B008
        None, "--doc", help="Restrict to specific doc ids (default: full corpus)."
    ),
    force: bool = typer.Option(False, "--force", help="Re-download and re-chunk everything."),
) -> None:
    """Download the NIST corpus, extract text, and write chunked JSONL."""
    from agentic_rag.config import get_settings
    from agentic_rag.ingest.pipeline import run_ingest

    settings = get_settings()
    manifest = run_ingest(settings, doc_ids=doc or None, force=force)
    typer.echo(
        f"Ingested {len(manifest.documents)} documents, "
        f"{manifest.total_chunks} chunks -> {manifest.output_path}"
    )


@app.command("ingest-policy")
def ingest_policy(
    source_dir: str = typer.Option(
        "corpus/policy", "--source-dir", help="Directory of policy *.md source files."
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite a chunks.jsonl that holds other documents."
    ),
) -> None:
    """Parse the Chinese policy corpus (one chunk per clause) into chunks.jsonl.

    Writes to {data_dir}/corpus; use AGENTIC_RAG_DATA_DIR=data/policy to keep
    it apart from the NIST corpus, then run `agentic-rag index` with the same
    variable.
    """
    from pathlib import Path

    from agentic_rag.config import get_settings
    from agentic_rag.ingest.policy import run_policy_ingest

    settings = get_settings()
    try:
        chunks_path, docs, total = run_policy_ingest(
            Path(source_dir), settings.data_dir, force=force
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for doc in docs:
        flag = " [模拟]" if doc.meta.simulated else ""
        typer.echo(
            f"  {doc.meta.doc_id}: {len(doc.clauses)} clauses, access={doc.meta.access_level}{flag}"
        )
    typer.echo(f"Ingested {len(docs)} policy documents, {total} chunks -> {chunks_path}")


@app.command("index-public")
def index_public(
    out_dir: str = typer.Option(
        "", "--out", help="Output data dir (default: mcp.data_dir, i.e. data/policy-public)."
    ),
    force: bool = typer.Option(False, "--force", help="Re-embed everything."),
) -> None:
    """Build the public-only corpus + index the public MCP server loads.

    Reads {data_dir}/corpus (use AGENTIC_RAG_DATA_DIR=data/policy), keeps only
    access_level == "public" clauses, and writes {out}/corpus and {out}/index.
    Fails closed: the builder refuses any non-public row and re-checks both
    indexes after writing them.
    """
    import json
    from pathlib import Path

    from agentic_rag.config import get_settings
    from agentic_rag.mcp.public_index import (
        NonPublicContentError,
        build_public_index,
        read_rows,
        select_public,
    )
    from agentic_rag.providers.registry import get_embedding_provider

    settings = get_settings()
    out = Path(out_dir) if out_dir else Path(settings.mcp.data_dir)
    if out.resolve() == settings.data_dir.resolve():
        raise typer.BadParameter("--out must differ from the source data dir.")
    rows = read_rows(settings.data_dir / "corpus" / "chunks.jsonl")
    manifest = json.loads((settings.data_dir / "corpus" / "manifest.json").read_text("utf-8"))
    public = select_public(rows)
    embedder = get_embedding_provider(settings.embedding.provider, settings)
    try:
        n = asyncio.run(
            build_public_index(
                public, manifest, out, embedder, model=settings.embedding.model, force=force
            )
        )
    except NonPublicContentError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Public index: {n} of {len(rows)} chunks (public only) -> {out}")


@app.command("mcp-serve")
def mcp_serve() -> None:
    """Run the public policy MCP server over stdio (tools: search_public_policy,
    get_policy_clause). Loads mcp.data_dir and refuses to start if it holds
    anything non-public."""
    from agentic_rag.mcp.server import main

    main()


@app.command()
def stats(
    by: str = typer.Option("provider", help="Group by: provider|model|day|source|pipeline."),
    since: str | None = typer.Option(None, help="Filter to ts >= YYYY-MM-DD (optional)."),
    stages: bool = typer.Option(False, "--stages", help="Also show per-stage latency table."),
    claims: bool = typer.Option(
        False, "--claims", help="Also show claim-verification counts by verdict and error type."
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of markdown."),
) -> None:
    """Display aggregated metrics from the SQLite ledger."""
    import json

    from agentic_rag.config import get_settings
    from agentic_rag.observability.metrics import metrics_store_for

    settings = get_settings()
    store = metrics_store_for(settings)

    if store is None:
        typer.secho("metrics are disabled (settings.metrics.enabled = false)", fg="red", err=True)
        raise typer.Exit(1)

    if not store.db_path.exists():
        typer.secho(
            f"no metrics database found at {store.db_path}; run some queries first",
            fg="yellow",
            err=True,
        )
        raise typer.Exit(1)

    summary_rows = store.summary(since=since, group=by)
    stage_rows = store.stage_summary(since=since) if stages else []
    claim_rows = store.claim_summary(since=since) if claims else []

    if json_out:
        output = {
            "summary": summary_rows,
            "stages": stage_rows if stages else None,
            "claims": claim_rows if claims else None,
        }
        typer.echo(json.dumps(output, indent=2))
    else:
        typer.echo(store.format_summary(summary_rows, group=by))
        if stages:
            typer.echo()
            typer.echo(store.format_stages(stage_rows))
        if claims:
            typer.echo()
            typer.echo(store.format_claims(claim_rows))


# --- human review -------------------------------------------------------------------

review_app = typer.Typer(
    help="Human review of escalated answers (agent.human_review=on). The reviewer's "
    "role is decided by whoever runs the command and must be at least the asker's role.",
    no_args_is_help=True,
)
app.add_typer(review_app, name="review")

_REVIEWER_ROLE = typer.Option(..., "--reviewer-role", help="public|internal|confidential.")
_REVIEWER = typer.Option(..., "--reviewer", help="Reviewer name, recorded with the decision.")


def _review_call(fn: Any) -> Any:
    """Run an async review operation; map review errors to a clean exit."""
    from agentic_rag.agent.review import ReviewError

    try:
        return asyncio.run(fn())
    except ReviewError as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise typer.Exit(1) from e


def _review_service(stack: Any) -> Any:
    """Open the checkpoint and the ticket store (inside ``stack``)."""

    async def _open() -> Any:
        from agentic_rag.agent.checkpoint import open_checkpointer
        from agentic_rag.agent.review import ReviewService, ReviewStore
        from agentic_rag.config import get_settings, review_db_path

        settings = get_settings()
        path = review_db_path(settings)
        saver = await stack.enter_async_context(open_checkpointer(path))
        return settings, ReviewService(ReviewStore(path), saver)

    return _open()


@review_app.command("list")
def review_list(
    reviewer_role: str = _REVIEWER_ROLE,
    all_: bool = typer.Option(False, "--all", help="Include decided tickets."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List tickets this reviewer role may handle (pending only by default)."""
    import json

    from agentic_rag.agent.review import ReviewStore
    from agentic_rag.config import get_settings, review_db_path

    _check_role(reviewer_role)
    from agentic_rag.agent.review import can_review

    store = ReviewStore(review_db_path(get_settings()))
    rows = [
        r.summary()
        for r in store.all(status=None if all_ else "pending")
        if can_review(reviewer_role, r.asker_role)
    ]
    if json_out:
        typer.echo(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not rows:
        typer.echo("no tickets")
    for r in rows:
        typer.echo(
            f"{r['review_id']}  {r['status']:<8} {r['asker_role']:<12} "
            f"{','.join(r['reasons']):<28} {r['question']}"
        )


@review_app.command("show")
def review_show(
    review_id: str = typer.Argument(...),
    reviewer_role: str = _REVIEWER_ROLE,
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Question, draft, verification record and context of one ticket."""
    import json
    from contextlib import AsyncExitStack

    _check_role(reviewer_role)

    async def _run() -> dict[str, Any]:
        async with AsyncExitStack() as stack:
            _, service = await _review_service(stack)
            detail: dict[str, Any] = await service.detail(review_id, reviewer_role)
            return detail

    d = _review_call(_run)
    if json_out:
        typer.echo(json.dumps(d, ensure_ascii=False, indent=2))
        return
    typer.echo(f"复核编号：{d['review_id']}（{d['status']}）")
    typer.echo(f"提问者角色：{d['asker_role']}    转人工原因：{', '.join(d['reasons'])}")
    typer.echo(f"问题：{d['question']}")
    typer.echo(f"\n草稿（删句前）：\n{d['draft']}")
    typer.echo(f"\n待发回答（删句后）{'（拒答）' if d['refusal'] else ''}：\n{d['answer']}")
    if d["verification"]:
        typer.echo("\n核验记录：")
        for c in d["verification"]["claims"]:
            if c["kind"] != "claim":
                continue
            err = f" {c['error_type']}" if c["error_type"] else ""
            typer.echo(f"  #{c['id']} {c['verdict']}{err}：{c['text']}")
        if not d["verification"]["coverage_complete"]:
            typer.echo(f"  未覆盖：{d['verification']['coverage_missing']}")
    typer.echo("\n上下文（提问者角色可见）：")
    for c in d["context"]:
        title = c["title"] or c["doc_id"]
        typer.echo(f"  [{c['marker']}] 《{title}》{c['clause'] or ''}（{c['access_level']}）")
        typer.echo(f"      {c['text']}")
    if d["decision"]:
        typer.echo(f"\n处理结果：{json.dumps(d['decision'], ensure_ascii=False)}")


def _decide(
    review_id: str,
    *,
    reviewer: str,
    reviewer_role: str,
    action: str,
    answer: str | None,
    reason: str,
) -> None:
    from contextlib import AsyncExitStack

    from agentic_rag.agent.review import complete_review, resume_pipeline
    from agentic_rag.providers.registry import get_llm_provider

    _check_role(reviewer_role)

    async def _run() -> tuple[dict[str, Any], Any]:
        async with AsyncExitStack() as stack:
            settings, service = await _review_service(stack)
            llm = get_llm_provider(settings.provider, settings)
            guarded = resume_pipeline(settings, service.checkpointer, llm)
            return await complete_review(
                service,
                guarded,
                review_id,
                reviewer=reviewer,
                reviewer_role=reviewer_role,
                action=action,
                answer=answer,
                reason=reason,
            )

    decision, result = _review_call(_run)
    for w in decision["warnings"]:
        typer.secho(f"warning [{w['rule']}] {w['detail']}：{w['claim']}", fg="yellow", err=True)
    status = {"approve": "approved", "edit": "edited", "reject": "rejected"}[action]
    typer.echo(f"{review_id}: {status}")
    typer.echo(result.answer.text)
    typer.secho(f"[request {result.request_id}]", fg="bright_black", err=True)


@review_app.command("approve")
def review_approve(
    review_id: str = typer.Argument(...),
    reviewer: str = _REVIEWER,
    reviewer_role: str = _REVIEWER_ROLE,
    reason: str = typer.Option("", "--reason"),
) -> None:
    """Send the answer as it stands (after claim pruning)."""
    _decide(
        review_id,
        reviewer=reviewer,
        reviewer_role=reviewer_role,
        action="approve",
        answer=None,
        reason=reason,
    )


@review_app.command("edit")
def review_edit(
    review_id: str = typer.Argument(...),
    reviewer: str = _REVIEWER,
    reviewer_role: str = _REVIEWER_ROLE,
    reason: str = typer.Option(..., "--reason", help="Why the answer was changed."),
    answer: str | None = typer.Option(None, "--answer", help="Revised answer text."),
    answer_file: str | None = typer.Option(None, "--answer-file", help="Read it from a file."),
) -> None:
    """Send a revised answer. [n] must point into the context the asker saw;
    claim-rule findings are shown as warnings and recorded, not blocking."""
    from pathlib import Path

    if (answer is None) == (answer_file is None):
        raise typer.BadParameter("give exactly one of --answer / --answer-file.")
    text = answer if answer is not None else Path(cast(str, answer_file)).read_text("utf-8")
    _decide(
        review_id,
        reviewer=reviewer,
        reviewer_role=reviewer_role,
        action="edit",
        answer=text,
        reason=reason,
    )


@review_app.command("reject")
def review_reject(
    review_id: str = typer.Argument(...),
    reviewer: str = _REVIEWER,
    reviewer_role: str = _REVIEWER_ROLE,
    reason: str = typer.Option(..., "--reason", help="Kept internal; the asker gets a fixed text."),
) -> None:
    """Refuse the question (refusal_reason human_rejected)."""
    _decide(
        review_id,
        reviewer=reviewer,
        reviewer_role=reviewer_role,
        action="reject",
        answer=None,
        reason=reason,
    )


@review_app.command("export")
def review_export(
    out: str = typer.Option(..., "--out", help="JSONL file to write (eval-set format)."),
    include_approved: bool = typer.Option(
        False, "--include-approved", help="Also export answers approved unchanged."
    ),
) -> None:
    """Export reviewed answers as eval-set candidates (source=human_review,
    needs_check=true). Check them before adding any to the golden set."""
    import json
    from pathlib import Path

    from agentic_rag.agent.review import ReviewStore, export_feedback
    from agentic_rag.config import get_settings, review_db_path

    items = export_feedback(
        ReviewStore(review_db_path(get_settings())), include_approved=include_approved
    )
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    typer.echo(f"wrote {len(items)} item(s) to {path}")
