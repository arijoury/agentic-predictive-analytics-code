"""A small, provider-neutral agent loop with an audit trail.

The loop is the whole idea of an agent: the model proposes an action (a tool
call), the harness executes it, the result goes back to the model, and this
repeats until the model answers without calling a tool. Everything the book
asks you to verify happens around this loop, so it is kept short enough to
read in one sitting.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .llm import LLMClient, RefusalError, ToolResult, ToolSpec, Turn
from .sandbox import PythonSandbox


class AuditTrail:
    """Append-only JSONL log: what was asked, what the agent did, what came back."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self.records: list[dict] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, kind: str, **payload) -> None:
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **payload}
        self.records.append(rec)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    def decide(self, artifact: str, disposition: str, reason: str, by: str) -> None:
        """Record the human's verdict on an artifact: accepted / rejected / iterated."""
        self.log("decision", artifact=artifact, disposition=disposition, reason=reason, by=by)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass
class AgentRun:
    answer: str
    messages: list[dict]
    tool_calls: int
    steps: int
    usage: dict = field(default_factory=dict)


class Agent:
    def __init__(self, llm: LLMClient, system: str, tools: list[ToolSpec],
                 audit: AuditTrail | None = None, max_steps: int = 15,
                 approve: Callable[[str, dict], bool] | None = None, verbose: bool = True):
        self.llm, self.system, self.tools = llm, system, {t.name: t for t in tools}
        self.audit = audit or AuditTrail()
        self.max_steps, self.approve, self.verbose = max_steps, approve, verbose

    def run(self, task: str) -> AgentRun:
        messages: list[dict] = [{"role": "user", "content": task}]
        self.audit.log("task", provider=self.llm.provider, model=self.llm.model,
                       system_sha=sha(self.system), task=task)
        n_calls, usage = 0, {"input_tokens": 0, "output_tokens": 0}
        for step in range(1, self.max_steps + 1):
            turn: Turn = self.llm.complete(self.system, messages, list(self.tools.values()))
            for k in usage:
                usage[k] += turn.usage.get(k, 0) or 0
            messages.append({"role": "assistant", "turn": turn})
            self.audit.log("assistant", step=step, text=turn.text,
                           tool_calls=[{"name": c.name, "arguments": c.arguments}
                                       for c in turn.tool_calls])
            if turn.stop_reason == "refusal":
                raise RefusalError(turn.text or "The model declined this request.")
            if self.verbose and turn.text:
                print(f"\n[agent step {step}] {turn.text}")
            if not turn.tool_calls:
                return AgentRun(turn.text, messages, n_calls, step, usage)

            results = []
            for call in turn.tool_calls:
                n_calls += 1
                if self.verbose:
                    print(f"\n[tool call] {call.name}({_short(call.arguments)})")
                tool = self.tools.get(call.name)
                if tool is None:
                    results.append(ToolResult(call.id, call.name, f"Unknown tool {call.name}", True))
                    continue
                if self.approve and not self.approve(call.name, call.arguments):
                    results.append(ToolResult(call.id, call.name, "A human declined this call.", True))
                    self.audit.log("tool_declined", name=call.name, arguments=call.arguments)
                    continue
                try:
                    out, err = tool.fn(call.arguments), False
                except Exception as e:  # tool errors go back to the model, not up the stack
                    out, err = f"{type(e).__name__}: {e}", True
                if self.verbose:
                    print(("[tool error]\n" if err else "[tool output]\n") + out[:3000])
                self.audit.log("tool_result", name=call.name, is_error=err, output=out[:4000])
                results.append(ToolResult(call.id, call.name, out, err))
            messages.append({"role": "tool", "results": results})
        raise RuntimeError(f"Agent did not finish within {self.max_steps} steps")


def _short(args: dict) -> str:
    s = json.dumps(args)
    return s if len(s) < 160 else s[:160] + "..."


def python_tool(sandbox: PythonSandbox, tables_note: str = "") -> ToolSpec:
    return ToolSpec(
        name="run_python",
        description=(
            "Execute Python code in a fresh process and return what it prints. "
            "pandas (pd), numpy (np), and scikit-learn are available. "
            + tables_note +
            " State does not persist between calls; save intermediate results as files in "
            "the working directory if you need them later. No network access. Always print "
            "the results you want to see."),
        parameters={"type": "object",
                    "properties": {"code": {"type": "string", "description": "Python source"}},
                    "required": ["code"], "additionalProperties": False},
        fn=lambda args: sandbox.run(args["code"]),
    )


def ask_json(llm: LLMClient, system: str, prompt: str, schema: dict,
             audit: AuditTrail | None = None) -> dict:
    """One structured call: prompt in, schema-conforming JSON out."""
    turn = llm.complete(system, [{"role": "user", "content": prompt}], json_schema=schema)
    if turn.stop_reason == "refusal":
        raise RefusalError(turn.text)
    data = json.loads(turn.text)
    if audit:
        audit.log("structured_call", provider=llm.provider, model=llm.model,
                  prompt=prompt, output=data)
    return data
