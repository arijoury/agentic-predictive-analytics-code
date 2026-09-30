"""Offline replay of stored assistant turns, and a recorder to create them.

Replay mode lets every example in the book run without an API key, and makes
the printed numbers reproducible. It is NOT a model: it returns stored turns
in order. Tool calls inside those turns are executed for real against the
data on your machine, so everything downstream of the model's text (tables,
metrics, plots) is computed live.

Each fixture carries a ``provenance`` field saying where its turns came from.
The fixtures shipped with the repository are reference transcripts written
while developing the book; some deliberately contain a typical agent mistake
because the chapter is about catching it. Your live runs will differ, which
is itself one of the book's points: record your own with

    APA_PROVIDER=anthropic APA_RECORD=1 python chapters/ch03/01_profile_with_agent.py
"""

from __future__ import annotations

import json
import uuid
from datetime import date
from pathlib import Path

from .base import ToolCall, Turn

FIXTURE_DIR = Path(__file__).resolve().parents[3] / "fixtures"


class ReplayExhausted(RuntimeError):
    pass


class ReplayClient:
    provider = "replay"

    def __init__(self, fixture: dict):
        self.fixture = fixture
        self.model = fixture.get("model", "replay")
        self._turns = list(fixture["turns"])
        self._i = 0

    @classmethod
    def from_fixture(cls, name: str) -> "ReplayClient":
        for folder in (FIXTURE_DIR / "recorded", FIXTURE_DIR / "reference"):
            path = folder / f"{name}.json"
            if path.exists():
                return cls(json.loads(path.read_text()))
        raise FileNotFoundError(f"No fixture named {name!r} in {FIXTURE_DIR}")

    def complete(self, system, messages, tools=None, json_schema=None, max_tokens=16_000) -> Turn:
        if self._i >= len(self._turns):
            raise ReplayExhausted(
                f"Fixture {self.fixture.get('id')} has only {len(self._turns)} turns. "
                "Did you change the example? Re-record it with a live provider.")
        t = self._turns[self._i]
        self._i += 1
        text = t.get("text", "")
        if json_schema is not None and not isinstance(text, str):
            text = json.dumps(text)
        calls = [ToolCall(id=c.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                          name=c["name"], arguments=c["arguments"])
                 for c in t.get("tool_calls", [])]
        return Turn(text=text, tool_calls=calls,
                    stop_reason="tool_use" if calls else "end",
                    provider=self.provider, model=self.model)


class RecordingClient:
    """Wraps a live client and saves every turn to fixtures/recorded/<name>.json."""

    def __init__(self, inner, name: str):
        self.inner, self.name = inner, name
        self.provider, self.model = inner.provider, inner.model
        self._turns: list[dict] = []

    def complete(self, system, messages, tools=None, json_schema=None, max_tokens=16_000) -> Turn:
        turn = self.inner.complete(system, messages, tools, json_schema, max_tokens)
        self._turns.append({
            "text": turn.text,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments}
                           for c in turn.tool_calls]})
        out = FIXTURE_DIR / "recorded" / f"{self.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "id": self.name,
            "provenance": f"recorded from {turn.provider}/{turn.model} on {date.today()}",
            "model": turn.model,
            "turns": self._turns}, indent=2))
        return turn
