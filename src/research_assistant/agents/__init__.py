"""Specialist agent builders for the AI Research Assistant (Module 5)."""

from research_assistant.agents.coordinator import (
    COORDINATOR_NAME,
    build_coordinator,
    run_query,
)
from research_assistant.agents.general import (
    GENERAL_AGENT_NAME,
    GENERAL_AGENT_ROLE,
    GENERAL_INSTRUCTIONS,
    build_general_agent,
)
from research_assistant.agents.retriever import (
    RETRIEVER_AGENT_NAME,
    RETRIEVER_AGENT_ROLE,
    RETRIEVER_INSTRUCTIONS,
    build_retriever_agent,
)

__all__ = [
    "COORDINATOR_NAME",
    "GENERAL_AGENT_NAME",
    "GENERAL_AGENT_ROLE",
    "GENERAL_INSTRUCTIONS",
    "RETRIEVER_AGENT_NAME",
    "RETRIEVER_AGENT_ROLE",
    "RETRIEVER_INSTRUCTIONS",
    "build_coordinator",
    "build_general_agent",
    "build_retriever_agent",
    "run_query",
]
