"""Application settings: code defaults < config.yaml < environment variables.

API keys are never part of this config — vendor SDKs read them from standard
environment variables (``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY``,
``GOOGLE_API_KEY``). A local ``.env`` is loaded into the process environment
for convenience; it is gitignored.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class AnthropicSettings(BaseModel):
    """``backend``: api | bedrock. Bedrock model IDs differ from API ones
    (e.g. ``us.anthropic.claude-...``), so ``bedrock_model`` must be set when
    ``backend`` is ``bedrock``. Auth uses the standard AWS credential chain."""

    model: str = "claude-sonnet-5"
    backend: str = "api"
    bedrock_model: str | None = None
    aws_region: str = "us-east-1"


class OpenAISettings(BaseModel):
    """``extra_body`` is merged into every Chat Completions request body. It lets
    OpenAI-compatible endpoints (set ``OPENAI_BASE_URL``) receive vendor-specific
    fields, e.g. ``{"thinking": {"type": "disabled"}}`` for DeepSeek, whose
    thinking mode is on by default and spends ``max_tokens`` on reasoning."""

    model: str = "gpt-5.4"
    extra_body: dict[str, Any] = Field(default_factory=dict)


class GoogleSettings(BaseModel):
    """``backend``: api | vertex. Vertex authenticates via Application Default
    Credentials; ``vertex_project`` falls back to the ADC project when unset.
    Current Gemini models are served from the ``global`` endpoint, not regional
    ones (gemini-3.5-flash 404s in us-central1)."""

    model: str = "gemini-3.5-flash"
    backend: str = "api"
    vertex_project: str | None = None
    vertex_location: str = "global"


class OllamaSettings(BaseModel):
    model: str = "llama3.1:8b"
    host: str = "http://localhost:11434"


class EmbeddingSettings(BaseModel):
    provider: str = "ollama"
    model: str = "nomic-embed-text"


class ChunkingSettings(BaseModel):
    target_tokens: int = 512
    overlap_tokens: int = 64


class RetrievalSettings(BaseModel):
    """``candidate_pool`` is the per-mode depth fed into RRF before the final cut."""

    top_k: int = 10
    candidate_pool: int = 50
    rrf_k: int = 60


class RerankSettings(BaseModel):
    """``mode``: none | llm | cross-encoder. ``model`` overrides the backend default."""

    mode: str = "none"
    candidate_pool: int = 30
    top_k: int = 8
    model: str | None = None


class SynthesisSettings(BaseModel):
    max_context_tokens: int = 6000
    max_answer_tokens: int = 1024


class AgentSettings(BaseModel):
    """Agentic loop bounds (ADR-007). ``max_revisions`` caps critic-triggered
    rewrites before the answer is finalized with a caveat; ``max_sub_queries``
    caps planner decomposition. Prompt version pins mirror ``JudgeSettings`` so
    benchmark rows stay attributable to exact prompt text."""

    max_revisions: int = 2
    max_sub_queries: int = 4
    # Prompt set: "nist" (English originals) or "policy-zh" (Chinese policy
    # prompts). None = detect from {data_dir}/corpus/manifest.json.
    prompt_set: Literal["nist", "policy-zh"] | None = None
    planner_prompt_version: int | None = None
    critic_prompt_version: int | None = None
    synthesis_prompt_version: int | None = None
    planner_max_tokens: int = 512
    critic_max_tokens: int = 1024
    # Claim-level citation verifier (replaces the critic). "auto" = on for the
    # policy-zh prompt set, off for NIST (which keeps the upstream critic).
    verifier: Literal["auto", "on", "off"] = "auto"
    # Verifier mode allows exactly one rewrite; claims still failing after it
    # are deleted (and the answer refused if nothing is left).
    verify_max_revisions: int = 1
    verifier_max_tokens: int = 2048
    verifier_model: str | None = None  # None = provider default model
    verifier_prompt_version: int | None = None
    # "mcp": the agent reaches the corpus through the public policy MCP server
    # (search_public_policy / get_policy_clause) and looks up clauses the
    # question names directly. Only for the public role; see mcp/server.py.
    tools: Literal["local", "mcp"] = "local"
    # Human review (agent/escalation.py, agent/review.py): "on" pauses escalated
    # answers in a SQLite checkpoint until a reviewer decides. Evals keep it off
    # and only record the escalation reasons.
    human_review: Literal["on", "off"] = "off"
    review_db: Path | None = None  # None = {data_dir}/review/review.sqlite


class McpSettings(BaseModel):
    """Public policy MCP server (``agentic-rag mcp-serve``).

    ``data_dir`` is a public-only corpus + index built by ``agentic-rag
    index-public``; the server refuses to start on anything else. ``tier`` is
    fixed to public: an internal service would be a separate server process
    with its own data dir and tool names, never a parameter of these tools.
    """

    tier: Literal["public"] = "public"
    data_dir: Path = Path("data/policy-public")


class GuardrailsSettings(BaseModel):
    """Input/output guardrails and audit logging (ADR-008).

    ``policy_file`` optionally overrides the built-in conservative policy
    (see ``guardrails.yaml`` at the repo root for the reference copy);
    ``ner`` enables the spaCy NER layer (requires the [guardrails-ner]
    extra plus ``python -m spacy download en_core_web_sm``). ``log_raw_query``
    writes the raw query into audit records — off by default, the record
    carries only a SHA-256; see docs/audit-log.md for the tradeoff.
    ``audit_dir`` defaults to ``{data_dir}/audit``.
    """

    enabled: bool = True
    ner: bool = False
    policy_file: Path | None = None
    audit_enabled: bool = True
    audit_dir: Path | None = None
    log_raw_query: bool = False


class JudgeSettings(BaseModel):
    """LLM-as-judge scoring (ADR-006). An answer is scored by the first entry in
    ``providers`` that differs from the provider that generated it, so headline
    numbers never come from a self-judging model."""

    providers: list[str] = ["anthropic", "google"]
    prompt_version: int | None = None
    max_tokens: int = 768
    max_parse_retries: int = 2


class RetrySettings(BaseModel):
    max_attempts: int = 5
    initial_backoff_s: float = 1.0
    max_backoff_s: float = 30.0


class ObservabilitySettings(BaseModel):
    """OpenTelemetry tracing configuration.

    Instrumentation is always compiled in; spans are no-ops until setup_tracing()
    installs a real TracerProvider. ``exporter`` determines the backend: "console"
    emits to stderr (debugging); "otlp" exports to an OTLP/HTTP endpoint (Jaeger
    integration via ``otlp_endpoint``). ``sample_ratio`` controls head sampling
    via ParentBased(TraceIdRatioBased); ``service_name`` tags all traces.
    """

    enabled: bool = False
    exporter: str = "console"
    otlp_endpoint: str = "http://localhost:4318"
    sample_ratio: float = 1.0
    service_name: str = "agentic-rag"


class MetricsSettings(BaseModel):
    """Per-request metrics recording to SQLite ledger.

    One SQLite row per request (CLI/API) or eval LLM interaction; aggregation
    happens at query time via ``agentic-rag stats``. The ledger lives under
    ``data_dir`` by default, is append-only, and uses WAL + busy_timeout for
    safe concurrent writes from multiple API workers (no in-process state lost
    on crash).
    """

    enabled: bool = True
    db_path: Path | None = None


class ReviewerToken(BaseModel):
    name: str
    role: Literal["public", "internal", "confidential"]


class ApiSettings(BaseModel):
    """FastAPI service configuration.

    Static bearer token (no user accounts — reference system). Serve refuses
    to start when token is unset. Rate limiting is per-token via slowapi.
    Set via AGENTIC_RAG_API__TOKEN environment variable.
    """

    token: str | None = None
    rate_limit: str = "60/minute"
    # Access control (server-side only). `token_role` is the role of the
    # single `token`; `role_tokens` maps further tokens to roles, e.g.
    # AGENTIC_RAG_API__ROLE_TOKENS='{"tok-a": "internal"}'. A request's role
    # comes solely from which token it presented; the request body has no
    # role field. Default role is the least privileged one.
    token_role: Literal["public", "internal", "confidential"] = "public"
    role_tokens: dict[str, Literal["public", "internal", "confidential"]] = Field(
        default_factory=dict
    )

    # Reviewer tokens, separate from asker tokens: token -> {"name", "role"},
    # e.g. AGENTIC_RAG_API__REVIEWER_TOKENS='{"tok-r": {"name": "li", "role": "internal"}}'.
    # A reviewer token cannot ask, and an asker token cannot review.
    reviewer_tokens: dict[str, ReviewerToken] = Field(default_factory=dict)

    def token_roles(self) -> dict[str, str]:
        """All accepted tokens with their roles; raises on conflicting entries."""
        roles: dict[str, str] = dict(self.role_tokens)
        if self.token is not None:
            if self.token in roles and roles[self.token] != self.token_role:
                msg = "api.token also appears in api.role_tokens with a different role"
                raise ValueError(msg)
            roles[self.token] = self.token_role
        return roles


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTIC_RAG_",
        env_nested_delimiter="__",
        yaml_file="config.yaml",
        extra="ignore",
    )

    provider: str = "ollama"
    anthropic: AnthropicSettings = AnthropicSettings()
    openai: OpenAISettings = OpenAISettings()
    google: GoogleSettings = GoogleSettings()
    ollama: OllamaSettings = OllamaSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    rerank: RerankSettings = RerankSettings()
    synthesis: SynthesisSettings = SynthesisSettings()
    agent: AgentSettings = AgentSettings()
    guardrails: GuardrailsSettings = GuardrailsSettings()
    judge: JudgeSettings = JudgeSettings()
    retry: RetrySettings = RetrySettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    metrics: MetricsSettings = MetricsSettings()
    api: ApiSettings = ApiSettings()
    mcp: McpSettings = McpSettings()
    data_dir: Path = Path("data")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings()


def review_db_path(settings: Settings) -> Path:
    """Where review tickets and paused graph state are stored."""
    return settings.agent.review_db or settings.data_dir / "review" / "review.sqlite"
