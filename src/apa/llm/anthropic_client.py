"""Adapter for Anthropic's Claude models (Messages API).

Install with ``pip install -e ".[anthropic]"`` and set ``ANTHROPIC_API_KEY``
(or log in with the ``ant`` CLI). Model defaults to ``claude-opus-5-5``;
override with ``APA_MODEL``.
"""

from __future__ import annotations

import os

from .base import ToolCall, ToolSpec, Turn

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicClient:
    provider = "anthropic"

    def __init__(self, model: str | None = None, effort: str | None = None,
                 fallbacks: bool | None = None):
        import anthropic  # imported lazily so other providers don't need it

        self._sdk = anthropic
        self._client = anthropic.Anthropic()
        self.model = model or os.environ.get("APA_MODEL") or DEFAULT_MODEL
        # Opus 5.5 defaults to "medium" effort; analytics work benefits from more.
        self.effort = effort or os.environ.get("APA_EFFORT", "high")
        # Server-side refusal fallback (beta). Disable with APA_ANTHROPIC_FALLBACKS=0.
        if fallbacks is None:
            fallbacks = os.environ.get("APA_ANTHROPIC_FALLBACKS", "1") != "0"
        self.fallbacks = fallbacks

    # -- translation -------------------------------------------------------
    def _to_native(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                turn: Turn = m["turn"]
                if turn.provider == self.provider and turn.raw is not None:
                    # replay the exact content blocks (keeps thinking blocks valid)
                    out.append({"role": "assistant", "content": turn.raw})
                else:
                    blocks: list[dict] = []
                    if turn.text:
                        blocks.append({"type": "text", "text": turn.text})
                    for c in turn.tool_calls:
                        blocks.append({"type": "tool_use", "id": c.id, "name": c.name,
                                       "input": c.arguments})
                    out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                # all results for one assistant turn go back in ONE user message
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": r.id, "content": r.content,
                     "is_error": r.is_error} for r in m["results"]]})
        return out

    @staticmethod
    def _tool_defs(tools: list[ToolSpec] | None) -> list[dict]:
        return [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools or []]

    # -- call ----------------------------------------------------------------
    def complete(self, system, messages, tools=None, json_schema=None, max_tokens=16_000) -> Turn:
        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=self._to_native(messages),
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if tools:
            kwargs["tools"] = self._tool_defs(tools)
        if json_schema is not None:
            kwargs["output_config"]["format"] = {"type": "json_schema", "schema": json_schema}

        if self.fallbacks:
            response = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            response = self._client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            return Turn(text="", stop_reason="refusal", provider=self.provider,
                        model=response.model, raw=response.content)

        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, arguments=b.input)
                 for b in response.content if b.type == "tool_use"]
        stop = {"tool_use": "tool_use", "max_tokens": "max_tokens"}.get(response.stop_reason, "end")
        return Turn(
            text=text, tool_calls=calls, stop_reason=stop, provider=self.provider,
            model=response.model,
            usage={"input_tokens": response.usage.input_tokens,
                   "output_tokens": response.usage.output_tokens},
            raw=response.content,
        )
