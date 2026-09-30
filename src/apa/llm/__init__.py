"""Pick an LLM provider from the environment.

    APA_PROVIDER = replay (default) | anthropic | openai | gemini | ollama
    APA_MODEL    = optional model override
    APA_RECORD   = 1 to save live turns as fixtures (see replay.py)

Example::

    from apa.llm import get_client
    llm = get_client(fixture="ch02_first_call")
"""

from __future__ import annotations

import os

from .base import LLMClient, RefusalError, ToolCall, ToolResult, ToolSpec, Turn
from .replay import RecordingClient, ReplayClient

PROVIDERS = ("replay", "anthropic", "openai", "gemini", "ollama")


def get_client(fixture: str | None = None, provider: str | None = None) -> LLMClient:
    provider = (provider or os.environ.get("APA_PROVIDER", "replay")).lower()
    if provider == "replay":
        if fixture is None:
            raise ValueError("Replay mode needs a fixture name.")
        return ReplayClient.from_fixture(fixture)
    if provider == "anthropic":
        from .anthropic_client import AnthropicClient
        client = AnthropicClient()
    elif provider == "openai":
        from .openai_client import OpenAIClient
        client = OpenAIClient()
    elif provider == "ollama":
        from .openai_client import OpenAIClient
        client = OpenAIClient.ollama()
    elif provider == "gemini":
        from .gemini_client import GeminiClient
        client = GeminiClient()
    else:
        raise ValueError(f"Unknown provider {provider!r}; choose one of {PROVIDERS}")
    if fixture and os.environ.get("APA_RECORD") == "1":
        client = RecordingClient(client, fixture)
    return client


__all__ = ["get_client", "LLMClient", "ToolSpec", "ToolCall", "ToolResult", "Turn",
           "RefusalError", "PROVIDERS"]
