"""Pydantic data models shared across ingestion, RAG, evaluation, and UI."""

from pydantic import BaseModel, Field


class ChatResponse(BaseModel):
    """Required structured answer format returned by the RAG chatbot."""

    answer: str = Field(..., description="Answer grounded in retrieved chunks.")
    citations: list[str] = Field(
        default_factory=list,
        description="List of stable chunk IDs used to support the answer.",
    )
    refused: bool = Field(
        ...,
        description="True when the bot declines to answer the question.",
    )
    refusal_reason: str | None = Field(
        default=None,
        description="Short reason when refused is True; otherwise None.",
    )


class ChunkRecord(BaseModel):
    """One document chunk written to data/processed/chunks.jsonl."""

    chunk_id: str
    source_file: str
    section: str
    chunk_index: int
    text: str
    char_count: int


class RetrievedChunk(BaseModel):
    """A chunk returned by vector search with its cosine similarity score."""

    chunk_id: str
    source_file: str
    section: str
    text: str
    score: float = Field(..., description="Cosine similarity (higher is better).")


class LLMResult(BaseModel):
    """Standardized response metadata returned by any LLM provider wrapper."""

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


class GuardrailDecision(BaseModel):
    """Structured record of one guardrail check (used for audit & UI)."""

    stage: str  # "input" | "retrieval" | "output_format" | "output_citations" | "output_grounding"
    name: str
    passed: bool
    reason: str


class RAGRunResult(BaseModel):
    """Full record of a single RAG call (used for evaluation & tracing)."""

    question: str
    response: ChatResponse | None = None
    schema_valid: bool = True
    parse_error: str | None = None
    raw_output: str = ""
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    guardrails_enabled: bool = False
    guardrail_events: list[GuardrailDecision] = Field(default_factory=list)
    blocked_by: str | None = None
    format_retried: bool = False
    provider: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
