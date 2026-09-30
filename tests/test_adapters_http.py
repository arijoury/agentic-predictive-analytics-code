"""Adapters against the real SDKs with a mocked HTTP transport (no network, no keys)."""
import json

import httpx
import pytest

from apa.llm import ToolSpec

TOOL = ToolSpec("run_python", "Run code", {"type": "object", "properties": {"code": {"type": "string"}},
                                          "required": ["code"], "additionalProperties": False}, fn=lambda a: "")


def test_anthropic_request_and_parse(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")   # anthropic>=1.0 uses httpx2
    seen = {}

    def handler(request):
        seen["url"], seen["body"], seen["headers"] = str(request.url), json.loads(request.content), request.headers
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Running it."},
                        {"type": "tool_use", "id": "tu_1", "name": "run_python", "input": {"code": "print(1)"}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5}})

    from apa.llm.anthropic_client import AnthropicClient
    c = AnthropicClient.__new__(AnthropicClient)
    c._sdk = anthropic
    c._client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    c.model, c.effort, c.fallbacks = "claude-opus-5-5", "high", True
    turn = c.complete("sys", [{"role": "user", "content": "hi"}], tools=[TOOL])
    assert turn.stop_reason == "tool_use" and turn.tool_calls[0].arguments == {"code": "print(1)"}
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5" and body["thinking"] == {"type": "adaptive"}
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["tools"][0]["input_schema"]["required"] == ["code"]


def test_openai_request_and_parse():
    openai = pytest.importorskip("openai")
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-test",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_1", "type": "function",
                                "function": {"name": "run_python", "arguments": "{\"code\": \"print(1)\"}"}}]}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    from apa.llm.openai_client import OpenAIClient
    c = OpenAIClient.__new__(OpenAIClient)
    c.provider, c.compatible, c.model = "openai", False, "gpt-test"
    c._client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    turn = c.complete("sys", [{"role": "user", "content": "hi"}], tools=[TOOL])
    assert turn.tool_calls[0].name == "run_python" and turn.stop_reason == "tool_use"
    assert seen["body"]["tools"][0]["function"]["parameters"]["required"] == ["code"]
    assert "max_completion_tokens" in seen["body"]
