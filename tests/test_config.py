"""Offline unit tests for centralized configuration validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from research_assistant.config import (
    DEFAULT_DUCKDB_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL_ID,
    DEFAULT_MIN_SIMILARITY_SCORE,
    PLACEHOLDER_API_KEY,
    Settings,
    load_settings,
)

PROJECT_ENV_VARS = (
    "OPENROUTER_API_KEY",
    "LLM_MODEL_ID",
    "FALLBACK_LLM_MODEL_ID",
    "DUCKDB_PATH",
    "EMBEDDING_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "RAG_TOP_K",
    "MIN_SIMILARITY_SCORE",
    "LOG_LEVEL",
)
DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00001"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent local `.env` or host environment variables from leaking into tests."""
    for name in PROJECT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_load_settings_applies_expected_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", DUMMY_API_KEY)

    settings = load_settings()

    assert settings.openrouter_api_key.get_secret_value() == DUMMY_API_KEY
    assert settings.llm_model_id == DEFAULT_LLM_MODEL_ID
    assert settings.fallback_llm_model_id is None
    assert settings.duckdb_path == DEFAULT_DUCKDB_PATH
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.rag_top_k == 4
    assert settings.min_similarity_score == DEFAULT_MIN_SIMILARITY_SCORE
    assert settings.min_similarity_score == 0.65
    assert settings.log_level == "INFO"


def test_missing_api_key_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("bad_key", ["", "   ", PLACEHOLDER_API_KEY])
def test_blank_or_placeholder_api_key_raises_validation_error(bad_key: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=bad_key)


def test_blank_llm_model_id_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, llm_model_id="   ")


@pytest.mark.parametrize("overlap", [800, 900])
def test_chunk_overlap_not_less_than_chunk_size_raises_validation_error(overlap: int) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openrouter_api_key=DUMMY_API_KEY,
            chunk_size=800,
            chunk_overlap=overlap,
        )


def test_non_positive_chunk_size_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, chunk_size=0)


def test_negative_chunk_overlap_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, chunk_overlap=-1)


@pytest.mark.parametrize("score", [-0.1, 1.01])
def test_out_of_range_min_similarity_score_raises_validation_error(score: float) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openrouter_api_key=DUMMY_API_KEY,
            min_similarity_score=score,
        )


@pytest.mark.parametrize("top_k", [0, 21])
def test_out_of_range_rag_top_k_raises_validation_error(top_k: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, rag_top_k=top_k)


def test_invalid_log_level_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, log_level="VERBOSE")


def test_lowercase_log_level_normalizes_to_uppercase() -> None:
    settings = Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY, log_level="debug")

    assert settings.log_level == "DEBUG"


def test_str_and_repr_do_not_expose_raw_api_key() -> None:
    settings = Settings(_env_file=None, openrouter_api_key=DUMMY_API_KEY)

    assert DUMMY_API_KEY not in str(settings)
    assert DUMMY_API_KEY not in repr(settings)


@pytest.mark.parametrize("empty_fallback", ["", "   "])
def test_empty_fallback_model_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch, empty_fallback: str
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", DUMMY_API_KEY)
    monkeypatch.setenv("FALLBACK_LLM_MODEL_ID", empty_fallback)

    settings = load_settings()

    assert settings.fallback_llm_model_id is None
