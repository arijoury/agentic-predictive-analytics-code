"""Adapter for OpenAI and any OpenAI-compatible server (Ollama, vLLM, LM Studio).

Uses the Chat Completions API because it is the most widely implemented
OpenAI-compatible surface, which is what makes local models work with the
same code.

* OpenAI:  ``pip install -e ".[openai]"``, set ``OPENAI_API_KEY``.
* Ollama:  run ``ollama serve`` and ``ollama pull <model>``, then set
  ``APA_PROVIDER=ollama`` and ``APA_MODEL=<model>`` (a model with tool
  calling support). The base URL defaults to http://localhost:11434/v1.

Model names change often. The defaults below were current at the time of
writing; set ``APA_MODEL`` to whatever your account or server offers.
"""

from __future__ import annotations

import json
import os

from .base import ToolCall, ToolSpec, Turn

DEFAULT_MODEL = "gpt-5"
DEFAULT_OLLAMA_MODEL = "qwen3"
OLLAMA_URL = "http://localhost:11434/v1"


class OpenAIClient:
    provider = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, provider: str = "openai"):
        import openai

        self.provider = provider
        self.compatible = base_url is not None
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key)
        default = DEFAULT_OLLAMA_MODEL if provider == "ollama" else DEFAULT_MODEL
        self.model = model or os.environ.get("APA_MODEL") or default

    @classmethod
    def ollama(cls, model: str | None = None) -> "OpenAIClient":
        return cls(model=model, base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_URL),
                   api_key="ollama", provider="ollama")

    def _to_native(self, system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                t = m["turn"]
                msg: dict = {"role": "assistant", "content": t.text or None}
                if t.tool_calls:
                    msg["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                        for c in t.tool_calls]
                out.append(msg)
            elif m["role"] == "tool":
                for r in m["results"]:
                    content = f"ERROR: {r.content}" if r.is_error else r.content
                    out.append({"role": "tool", "tool_call_id": r.id, "content": content})
        return out

    def complete(self, system, messages, tools=None, json_schema=None, max_tokens=16_000) -> Turn:
        kwargs: dict = dict(model=self.model, messages=self._to_native(system, messages))
        # OpenAI's newer models take max_completion_tokens; compatible servers expect max_tokens
        kwargs["max_tokens" if self.compatible else "max_completion_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools]
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "output", "schema": json_schema, "strict": True}}

        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        if getattr(msg, "refusal", None):
            return Turn(text=msg.refusal, stop_reason="refusal", provider=self.provider,
                        model=resp.model)
        calls = [ToolCall(id=c.id, name=c.function.name,
                          arguments=json.loads(c.function.arguments or "{}"))
                 for c in (msg.tool_calls or [])]
        stop = {"tool_calls": "tool_use", "length": "max_tokens"}.get(choice.finish_reason, "end")
        usage = {}
        if resp.usage:
            usage = {"input_tokens": resp.usage.prompt_tokens,
                     "output_tokens": resp.usage.completion_tokens}
        return Turn(text=msg.content or "", tool_calls=calls, stop_reason=stop,
                    provider=self.provider, model=resp.model, usage=usage)
