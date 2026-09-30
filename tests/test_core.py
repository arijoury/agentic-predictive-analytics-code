"""Fast tests: no network, no API keys. Run with `pytest`."""
import json

import numpy as np
import pandas as pd
import pytest

from apa.features import compute_feature, validate_feature
from apa.llm import ToolCall, ToolResult, Turn
from apa.llm.replay import ReplayClient, ReplayExhausted
from apa.sandbox import PythonSandbox, check_policy


# --- sandbox policy -----------------------------------------------------------
@pytest.mark.parametrize("code,rule", [
    ("import requests", "network"),
    ("import subprocess", "shell"),
    ("import os\nos.environ['X']", "secrets"),
    ("eval('1+1')", "dynamic-code"),
    ("import pandas as pd\npd.DataFrame().to_parquet('data/retention/x.parquet')", "write-outside-workspace"),
    ("open('/etc/passwd', 'w')", "write-outside-workspace"),
])
def test_policy_blocks(code, rule):
    report = check_policy(code)
    assert report.blocked and any(f.rule == rule for f in report.findings)


def test_policy_allows_ordinary_analysis():
    assert not check_policy("import pandas as pd\ndf = pd.DataFrame({'a': [1]})\nprint(df.describe())").blocked


def test_sandbox_runs_and_refuses(tmp_path):
    sb = PythonSandbox(tmp_path, setup_code="x = 41")
    assert sb.run("print(x + 1)").strip() == "42"
    with pytest.raises(PermissionError):
        sb.run("import socket")


# --- replay -------------------------------------------------------------------
def test_replay_returns_turns_in_order():
    fx = {"id": "t", "turns": [{"text": "a", "tool_calls": [{"name": "run_python", "arguments": {"code": "1"}}]},
                               {"text": "b"}]}
    c = ReplayClient(fx)
    t1, t2 = c.complete("", []), c.complete("", [])
    assert t1.stop_reason == "tool_use" and t1.tool_calls[0].arguments == {"code": "1"}
    assert t2.text == "b" and t2.stop_reason == "end"
    with pytest.raises(ReplayExhausted):
        c.complete("", [])


# --- point-in-time features and the gate ---------------------------------------------
@pytest.fixture
def tiny():
    events = pd.DataFrame({"account_id": [1, 1, 1, 2], "event_id": [1, 2, 3, 4],
                           "event_ts": pd.to_datetime(["2026-01-05", "2026-01-25", "2026-02-10", "2026-01-20"]),
                           "amt": [5.0, -5.0, 5.0, 3.0]})
    panel = pd.DataFrame({"account_id": [1, 2], "snapshot_date": pd.to_datetime(["2026-02-01"] * 2)})
    return {"events": events}, panel


def test_window_never_reads_after_snapshot(tiny):
    tables, panel = tiny
    spec = dict(name="n", table="events", column="event_id", agg="count", window_days=30, offset_days=0)
    assert compute_feature(spec, tables, panel).tolist() == [2.0, 1.0]   # the 2026-02-10 event is excluded


def test_gate_catches_future_window_and_wrong_self_check(tiny):
    tables, panel = tiny
    spec = dict(name="leak", table="events", column="event_id", agg="count", window_days=14, offset_days=14,
                reads_after_cutoff=False)
    v = compute_feature(spec, tables, panel)
    g = validate_feature(spec, v, pd.Series([1, 0]), banned=[])
    assert not g.passed and any("self-check was wrong" in r for r in g.reasons)


def test_gate_catches_banned_column(tiny):
    spec = dict(name="lr", table="accounts", column="lifetime_revenue", agg="static", offset_days=0)
    g = validate_feature(spec, pd.Series([1.0, 2.0]), pd.Series([1, 0]), banned=["accounts.lifetime_revenue"])
    assert not g.passed


# --- adapters translate history without calling any API ------------------------------------
def _history():
    turn = Turn(text="checking", tool_calls=[ToolCall("c1", "run_python", {"code": "print(1)"})], provider="replay")
    return [{"role": "user", "content": "hi"}, {"role": "assistant", "turn": turn},
            {"role": "tool", "results": [ToolResult("c1", "run_python", "1")]}]


def test_anthropic_translation():
    from apa.llm.anthropic_client import AnthropicClient
    c = object.__new__(AnthropicClient)
    msgs = c._to_native(_history())
    assert msgs[1]["content"][1]["type"] == "tool_use"
    assert msgs[2]["role"] == "user" and msgs[2]["content"][0]["tool_use_id"] == "c1"


def test_openai_translation():
    from apa.llm.openai_client import OpenAIClient
    c = object.__new__(OpenAIClient)
    msgs = c._to_native("sys", _history())
    assert msgs[0]["role"] == "system" and msgs[2]["tool_calls"][0]["function"]["name"] == "run_python"
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"code": "print(1)"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "1"}


def test_gemini_translation():
    pytest.importorskip("google.genai")
    from google.genai import types
    from apa.llm.gemini_client import GeminiClient
    c = object.__new__(GeminiClient)
    c._types = types
    msgs = c._to_native(_history())
    assert msgs[1].role == "model" and msgs[1].parts[1].function_call.name == "run_python"
    assert msgs[2].parts[0].function_response.response == {"result": "1"}


# --- the synthetic data is deterministic ---------------------------------------------------
def test_generator_is_deterministic():
    from apa.data.synth_retention import SimConfig, simulate
    a = simulate(SimConfig(n_accounts=300))
    b = simulate(SimConfig(n_accounts=300))
    pd.testing.assert_frame_equal(a["events"], b["events"])
    assert a["ground_truth"]["true_effects"]["support_tickets_on_churn"] == 0.0
