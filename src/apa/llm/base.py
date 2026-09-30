"""Provider-neutral types for talking to an LLM.

The book's examples never import a vendor SDK directly. They talk to an
``LLMClient``, and a small adapter per provider translates to and from the
vendor's wire format. Swapping providers is a one-line configuration change
(``APA_PROVIDER=anthropic|openai|gemini|ollama|replay``), which is the point:
the verification patterns in the book should not depend on who made the model.

Conversation history is a list of plain dicts with three shapes:

    {"role": "user", "content": "..."}
    {"role": "assistant", "turn": Turn}
    {"role": "tool", "results": [ToolResult, ...]}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class ToolSpec:
    """A tool the model may call. ``parameters`` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], str]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Turn:
    """One assistant response, normalized across providers."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end"          # end | tool_use | max_tokens | refusal
    provider: str = ""
    model: str = ""
    usage: dict = field(default_factory=dict)
    # Provider-native assistant content. Adapters replay it verbatim when the
    # same provider continues the conversation (needed, for example, to keep
    # reasoning/thinking blocks and signatures intact).
    raw: Any = None


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(
        self,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec] | None = None,
        json_schema: dict | None = None,
        max_tokens: int = 16_000,
    ) -> Turn:
        """Return the next assistant turn.

        If ``json_schema`` is given, the provider is asked for output that
        conforms to it (``Turn.text`` then holds a JSON string).
        """
        ...


class RefusalError(RuntimeError):
    """The provider declined the request."""
