"""Offline unit test and live OpenRouter smoke tests for `research_assistant.llm`."""

import pytest
from agno.agent import Agent
from agno.models.openrouter import OpenRouter
from agno.run.base import RunStatus
from pydantic import ValidationError

from research_assistant.config import Settings, load_settings
from research_assistant.llm import get_llm

DUMMY_API_KEY = "sk-or-v1-unit_test_dummy_key_00002"


def _load_live_settings() -> Settings:
    try:
        return load_settings()
    except ValidationError as exc:
        pytest.skip(f"Skipping live OpenRouter test: no valid API key configured ({exc})")


def test_get_llm_returns_configured_openrouter_instance() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=DUMMY_API_KEY,
        llm_model_id="nvidia/nemotron-3-ultra-550b-a55b:free",
        fallback_llm_model_id="nvidia/nemotron-3.5-lightning:free",
    )

    llm = get_llm(settings)

    assert isinstance(llm, OpenRouter)
    assert llm.id == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert llm.api_key == DUMMY_API_KEY
    assert llm.models == ["nvidia/nemotron-3.5-lightning:free"]


@pytest.mark.live
def test_live_openrouter_basic_completion() -> None:
    settings = _load_live_settings()
    agent = Agent(model=get_llm(settings))

    response = agent.run("Reply with one short sentence confirming you are ready.")

    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert isinstance(response.content, str)
    assert response.content.strip() != ""


@pytest.mark.live
def test_live_openrouter_tool_calling() -> None:
    settings = _load_live_settings()
    recorded_calls: list[tuple[int, int]] = []

    def add_numbers(a: int, b: int) -> int:
        """Add two integers and return their sum."""
        recorded_calls.append((a, b))
        return a + b

    agent = Agent(model=get_llm(settings), tools=[add_numbers])

    response = agent.run("Use the add_numbers tool to calculate 17 + 25.")

    assert response is not None
    assert response.status == RunStatus.completed, f"Run failed: {response.content}"
    assert len(recorded_calls) >= 1, "Expected the model to invoke add_numbers tool."
    assert "42" in str(response.content)
