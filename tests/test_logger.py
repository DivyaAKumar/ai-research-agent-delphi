"""Offline unit tests for structured logging and secret redaction."""

import logging

import pytest

from research_assistant.logger import REDACTED_PLACEHOLDER, configure_logging, get_logger


def test_explicit_secret_in_message_is_redacted(caplog: pytest.LogCaptureFixture) -> None:
    explicit_secret = "super-secret-value-12345"
    configure_logging(level="INFO", secrets=[explicit_secret])
    logger = get_logger("test_explicit_secret")

    with caplog.at_level(logging.INFO):
        logger.info("Connecting with credential %s", explicit_secret)

    assert explicit_secret not in caplog.text
    assert REDACTED_PLACEHOLDER in caplog.text


def test_openrouter_key_pattern_in_args_is_redacted(caplog: pytest.LogCaptureFixture) -> None:
    dummy_key = "sk-or-v1-unit_test_dummy_token_abc123"
    configure_logging(level="INFO")
    logger = get_logger("test_pattern_redaction")

    with caplog.at_level(logging.INFO):
        logger.info("token=%s", dummy_key)

    assert dummy_key not in caplog.text
    assert f"token={REDACTED_PLACEHOLDER}" in caplog.text


def test_non_sensitive_message_remains_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging(level="INFO", secrets=["unrelated-secret"])
    logger = get_logger("test_clean_message")

    with caplog.at_level(logging.INFO):
        logger.info("Loaded %d documents from %s", 3, "local_store")

    assert "Loaded 3 documents from local_store" in caplog.text
    assert REDACTED_PLACEHOLDER not in caplog.text


def test_configure_logging_does_not_duplicate_handlers() -> None:
    logger = configure_logging(level="INFO")
    initial_handler_count = len(logger.handlers)

    logger = configure_logging(level="DEBUG")

    assert len(logger.handlers) == initial_handler_count
    assert logger.level == logging.DEBUG
