"""Central configuration for the Evaluation and Guardrails Platform.

All provider names, model IDs, file paths, retrieval settings, and the
guardrails flag live here so switching models or reproducing runs is simple.
Secrets are loaded from environment variables (via `.env` locally).
"""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API keys (read from .env / environment; never hard-coded) ---
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com", alias="LANGFUSE_BASE_URL"
    )

    # --- Answering LLM (primary: Gemini Flash-Lite free tier) ---
    llm_provider: str = Field(default="gemini", alias="LLM_PROVIDER")
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite", alias="GEMINI_MODEL"
    )

    # --- Judge & Phase 5 second model (Groq free tier) ---
    judge_provider: str = Field(default="groq", alias="JUDGE_PROVIDER")
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")

    # --- Optional local fallback (Ollama) ---
    ollama_model: str = Field(default="llama3.2:3b", alias="OLLAMA_MODEL")
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )

    # --- Embeddings & ChromaDB ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_collection: str = "sklearn_user_guide"
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200
    top_k: int = 5

    # --- Generation ---
    temperature: float = 0.0
    max_output_tokens: int = 512

    # --- Rate-limit pacing (safe defaults; update from live dashboards) ---
    gemini_min_interval_seconds: float = Field(
        default=4.5, alias="GEMINI_MIN_INTERVAL_SECONDS"
    )
    groq_min_interval_seconds: float = Field(
        default=7.0, alias="GROQ_MIN_INTERVAL_SECONDS"
    )
    groq_max_daily_calls: int = Field(
        default=100, alias="GROQ_MAX_DAILY_CALLS"
    )

    # --- Guardrails toggles (ALL False by default for baseline reproducibility) ---
    # Setting GUARDRAILS_ENABLED=true turns on all 4 layers at once.
    guardrails_enabled: bool = Field(default=False, alias="GUARDRAILS_ENABLED")
    guardrail_format_retry: bool = Field(default=False, alias="GUARDRAIL_FORMAT_RETRY")
    guardrail_input_filter: bool = Field(default=False, alias="GUARDRAIL_INPUT_FILTER")
    guardrail_retrieval_threshold: bool = Field(
        default=False, alias="GUARDRAIL_RETRIEVAL_THRESHOLD"
    )
    guardrail_output_verify: bool = Field(default=False, alias="GUARDRAIL_OUTPUT_VERIFY")
    # Data-driven from dev retrieval distribution (min answerable=0.4291 -> 0.40 leaves ~0.03 margin)
    retrieval_min_score: float = Field(default=0.40, alias="RETRIEVAL_MIN_SCORE")
    grounding_provider: str = Field(default="groq", alias="GROUNDING_PROVIDER")
    grounding_model: str = Field(default="openai/gpt-oss-120b", alias="GROUNDING_MODEL")

    # --- Paths ---
    raw_docs_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    chunks_path: Path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma_db"
    results_dir: Path = PROJECT_ROOT / "results"
    cache_path: Path = PROJECT_ROOT / "results" / "cache" / "llm_cache.sqlite"


settings = Settings()
