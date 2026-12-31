"""Centralized application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_API_KEY = "your_openrouter_api_key_here"
DEFAULT_LLM_MODEL_ID = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_DUCKDB_PATH = Path("data/knowledge.duckdb")
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MIN_SIMILARITY_SCORE = 0.65
DEFAULT_TRACE_LOG_PATH = Path("logs/traces.jsonl")
DEFAULT_SESSION_DB_PATH = Path("data/sessions.db")
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class Settings(BaseSettings):
    """Validated runtime settings for the AI Research Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: SecretStr
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    fallback_llm_model_id: str | None = None
    duckdb_path: Path = DEFAULT_DUCKDB_PATH
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)
    rag_top_k: int = Field(default=4, ge=1, le=20)
    min_similarity_score: float = Field(default=DEFAULT_MIN_SIMILARITY_SCORE, ge=0.0, le=1.0)
    log_level: str = "INFO"
    enable_tracing: bool = True
    trace_log_path: Path = DEFAULT_TRACE_LOG_PATH
    session_db_path: Path = DEFAULT_SESSION_DB_PATH

    @field_validator("openrouter_api_key")
    @classmethod
    def validate_openrouter_api_key(cls, value: SecretStr) -> SecretStr:
        """Reject empty or placeholder API keys."""
        stripped = value.get_secret_value().strip()
        if not stripped:
            raise ValueError("OPENROUTER_API_KEY must not be empty.")
        if stripped == PLACEHOLDER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is still set to the placeholder value; "
                "set a real key in your local .env file."
            )
        return SecretStr(stripped)

    @field_validator("llm_model_id", "embedding_model")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        """Ensure required string settings contain non-whitespace text."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Value must not be empty or whitespace.")
        return stripped

    @field_validator("fallback_llm_model_id", mode="before")
    @classmethod
    def normalize_fallback_model(cls, value: object) -> str | None:
        """Treat empty or whitespace-only fallback model values as unset."""
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return str(value)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize log level to uppercase and reject unknown names."""
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ValueError(f"LOG_LEVEL must be one of: {allowed}.")
        return normalized

    @model_validator(mode="after")
    def validate_chunk_overlap_bounds(self) -> "Settings":
        """Ensure chunk overlap stays strictly smaller than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be less than "
                f"CHUNK_SIZE ({self.chunk_size})."
            )
        return self


def load_settings() -> Settings:
    """Load and validate application settings from environment variables and `.env`."""
    return Settings()
