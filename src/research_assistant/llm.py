"""Single boundary for creating Agno OpenRouter LLM instances."""

import inspect
from typing import Any

from agno.models.openrouter import OpenRouter

from research_assistant.config import Settings
from research_assistant.logger import get_logger

logger = get_logger(__name__)


def get_llm(settings: Settings) -> OpenRouter:
    """Create a configured Agno `OpenRouter` model from application settings."""
    init_kwargs: dict[str, Any] = {
        "id": settings.llm_model_id,
        "api_key": settings.openrouter_api_key.get_secret_value(),
    }

    if settings.fallback_llm_model_id:
        supported_params = inspect.signature(OpenRouter).parameters
        if "models" in supported_params:
            init_kwargs["models"] = [settings.fallback_llm_model_id]
        else:
            logger.warning(
                "Installed Agno OpenRouter does not support fallback models; "
                "ignoring FALLBACK_LLM_MODEL_ID=%s.",
                settings.fallback_llm_model_id,
            )

    return OpenRouter(**init_kwargs)
