# Agentic Predictive Analytics: companion code

Code for *Agentic Predictive Analytics: Real-Time Intelligence, Causal AI, and
Decision Making with AI Assistants* by Ari Joury (O'Reilly).

Every example runs **offline by default**. When you are ready, switch to a live
model provider with one environment variable. Nothing in the book's code imports
a vendor SDK directly; a thin adapter layer (`src/apa/llm/`) handles that.

## Quick start

```bash
git clone https://github.com/arijoury/agentic-predictive-analytics-code.git
cd agentic-predictive-analytics-code
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m apa.data.synth_retention      # generates data/retention/ (about 10 seconds)
python chapters/ch02/01_context_starvation.py
```

`./run_all.sh` regenerates the data and runs every chapter example.
`pytest` runs the test suite (no network, no API keys).

## Choosing a model provider

| `APA_PROVIDER` | Install | Credentials | Notes |
|---|---|---|---|
| `replay` (default) | nothing extra | none | Replays stored reference turns; tool calls still execute on your data |
| `anthropic` | `pip install -e ".[anthropic]"` | `ANTHROPIC_API_KEY` or `ant auth login` | Default model `claude-opus-5-5` |
| `openai` | `pip install -e ".[openai]"` | `OPENAI_API_KEY` | Set `APA_MODEL` to a current model |
| `gemini` | `pip install -e ".[gemini]"` | `GEMINI_API_KEY` | Set `APA_MODEL` to a current model |
| `ollama` | `pip install -e ".[openai]"` + [Ollama](https://ollama.com) | none (local) | `APA_MODEL` must support tool calling |

```bash
APA_PROVIDER=anthropic python chapters/ch03/01_profile_with_agent.py
APA_PROVIDER=ollama APA_MODEL=qwen3 python chapters/ch03/01_profile_with_agent.py
```

Model names change quickly. The defaults were current when the book was
written; override them with `APA_MODEL`. Optional settings: `APA_EFFORT`
(Anthropic effort level, default `high`), `APA_ANTHROPIC_FALLBACKS=0` (turn off
server-side refusal fallback), `OLLAMA_BASE_URL`.

### About replay mode

Replay returns stored assistant turns in order; it is not a model. The stored
turns in `fixtures/reference/` are **reference transcripts written during the
book's development** by an LLM acting as the agent, not recordings of a live
API session. Some deliberately contain the kind of mistake the chapter teaches
you to catch (a shuffled cross-validation, a leaky feature proposal). Every
tool call in them executes for real, so every number you see is computed from
your local data.

Live runs will differ from the book, and from each other. That is one of the
book's points. To record your own transcripts:

```bash
APA_PROVIDER=anthropic APA_RECORD=1 python chapters/ch04/01_model_selection.py
# writes fixtures/recorded/ch04_model_selection.json, which replay then prefers
```

## The data

`python -m apa.data.synth_retention` simulates a subscription app with about
12,000 accounts from January 2025 to June 2026. Because the data is simulated,
the true causal structure is known and written to
`data/retention/ground_truth.json`. The data contains deliberate problems the
book teaches you to find: retry-bug duplicates, a cohort of corrupt timestamps,
a schema migration, sentinel values, impossible dates, columns computed after
the outcome, customer text that contains a prompt injection, and a confounded
retention offer.

## Layout

```
src/apa/
  llm/            provider-neutral LLM interface + adapters + replay
  agent.py        the agent loop, audit trail, structured calls
  sandbox.py      code-execution tool with a static policy check
  context.py      versioned task context (context/retention.yaml)
  features.py     feature specs, point-in-time computation, the verification gate
  harness.py      executable ground truth for model artifacts
  modeling.py     shared feature set and time-aware splits
  data/           synthetic data generator and snapshot builder
chapters/chNN/    one script per worked example, numbered in book order
fixtures/         reference transcripts for replay mode
context/          task context, versioned like code
AGENTS.md         instructions for coding agents working in this repo
```

## Chapter index

| Chapter | Script | What it shows |
|---|---|---|
| 1 | `ch01/01_retention_dip.py` | The dashboard view of the NE retention dip; a strong correlation with zero causal effect |
| 1 | `ch01/02_dip_decomposition.py` | What really caused the dip (simulated counterfactuals) |
| 2 | `ch02/01_context_starvation.py` | Same request, starved vs. full context |
| 2 | `ch02/02_rolling_churn_rate.py` | Assertions pass, the golden test fails |
| 2 | `ch02/03_verification_harness.py` | A harness that checks calibration and splits |
| 2 | `ch02/04_socratic_check.py` | Turning objections into tests |
| 2 | `ch02/05_repeat_runs.py` | Run-to-run variation (live providers only) |
| 3 | `ch03/01_profile_with_agent.py` | Four-layer profiling and a data-quality report |
| 3 | `ch03/02_semantic_types.py` | Semantic typing checked against an answer key |
| 3 | `ch03/03_clean.py` | Applying signed-off repairs, with a log |
| 3 | `ch03/04_feature_proposals.py` | Feature specs through the verification gate, lineage |
| 3 | `ch03/05_feature_value.py` | Does each feature earn its place? What leaks would have done |
| 3 | `ch03/06_eda_figures.py` | The exploratory views worth a human's time |
| 4 | `ch04/01_model_selection.py` | Agent-assisted selection, harness, lockbox |
| 4 | `ch04/02_value_regression.py` | Predicting 90-day customer value |
| 4 | `ch04/03_business_impact.py` | Profit curves and a break-even rule |
| 4 | `ch04/04_socratic_debugging.py` | Finding where and why the model is wrong |
| 4 | `ch04/05_explanation_faithfulness.py` | SHAP vs. an agent's narrative, claim by claim |
| 4 | `ch04/06_audit_generated_code.py` | Policy and dependency checks on generated code |
| 4 | `ch04/07_prompt_injection.py` | Layered defenses against injected instructions |
| 4 | `ch04/08_fairness_audit.py` | Uneven errors across age groups |
| 4 | `ch04/09_forecast_backtest.py` | Rolling-origin forecasting of weekly churn |

## A note on the sandbox

`apa.sandbox.PythonSandbox` runs agent code in a fresh process with a stripped
environment and a policy check. It is a teaching tool, not a security boundary.
Run untrusted code in a container or managed sandbox with networking disabled.

## License

MIT, see `LICENSE`.
