"""Adapter for Google's Gemini models via the ``google-genai`` SDK.

Install with ``pip install -e ".[gemini]"`` and set ``GEMINI_API_KEY``.
Model names change often; set ``APA_MODEL`` to a current one.
"""

from __future__ import annotations

import os
import uuid

from .base import ToolCall, ToolSpec, Turn

DEFAULT_MODEL = "gemini-2.5-pro"


class GeminiClient:
    provider = "gemini"

    def __init__(self, model: str | None = None):
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client()
        self.model = model or os.environ.get("APA_MODEL") or DEFAULT_MODEL

    def _to_native(self, messages: list[dict]) -> list:
        types = self._types
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                t = m["turn"]
                if t.provider == self.provider and t.raw is not None:
                    out.append(t.raw)   # keeps thought signatures intact
                    continue
                parts = [types.Part(text=t.text)] if t.text else []
                parts += [types.Part(function_call=types.FunctionCall(
                    id=c.id, name=c.name, args=c.arguments)) for c in t.tool_calls]
                out.append(types.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                out.append(types.Content(role="user", parts=[
                    types.Part(function_response=types.FunctionResponse(
                        id=r.id, name=r.name,
                        response={"error": r.content} if r.is_error else {"result": r.content}))
                    for r in m["results"]]))
        return out

    def complete(self, system, messages, tools=None, json_schema=None, max_tokens=16_000) -> Turn:
        types = self._types
        cfg: dict = dict(
            system_instruction=system,
            max_output_tokens=max_tokens,
            # we run our own loop, so the SDK must not call Python functions itself
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if tools:
            cfg["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t.name, description=t.description,
                                          parameters_json_schema=t.parameters)
                for t in tools])]
        if json_schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema

        resp = self._client.models.generate_content(
            model=self.model, contents=self._to_native(messages),
            config=types.GenerateContentConfig(**cfg))
        cand = resp.candidates[0] if resp.candidates else None
        if cand is None or cand.content is None:
            return Turn(text="", stop_reason="refusal", provider=self.provider, model=self.model)
        text = "".join(p.text for p in cand.content.parts or [] if p.text and not p.thought)
        calls = [ToolCall(id=fc.id or f"call_{uuid.uuid4().hex[:8]}", name=fc.name,
                          arguments=dict(fc.args or {}))
                 for fc in (resp.function_calls or [])]
        usage = {}
        if resp.usage_metadata:
            usage = {"input_tokens": resp.usage_metadata.prompt_token_count,
                     "output_tokens": resp.usage_metadata.candidates_token_count}
        return Turn(text=text, tool_calls=calls, stop_reason="tool_use" if calls else "end",
                    provider=self.provider, model=self.model, usage=usage, raw=cand.content)
