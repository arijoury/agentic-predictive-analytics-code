"""Chapter 2: the same question, asked with starved context and with full context.

The analytical request is identical in both runs:
    "Identify the strongest predictors of churn in the NE region."
Only the context differs. Run A gets the structural layer only (what the
tables and columns are). Run B gets all three layers from context/retention.yaml.

    python chapters/ch02/01_context_starvation.py            # replay (offline)
    APA_PROVIDER=anthropic python chapters/ch02/01_context_starvation.py

Every tool call is logged to outputs/runs/<run>/audit.jsonl.
"""
from apa.agent import Agent
from apa.context import load_context, render
from apa.llm import get_client
from apa.workspace import retention_workspace

REQUEST = "Identify the strongest predictors of churn in the NE region."
SYSTEM = ("You are a careful data analyst working in a Python sandbox. "
          "Investigate with code, then answer concisely with the evidence.")

ctx = load_context("retention")
for run, layers in [("ch02_context_A_structural", ("structural",)),
                    ("ch02_context_B_full", ("structural", "semantic", "constraints"))]:
    print("=" * 78, f"\nRUN {run}  (context layers: {', '.join(layers)})\n" + "=" * 78)
    sandbox, tool, audit = retention_workspace(run)
    agent = Agent(get_client(fixture=run), SYSTEM, [tool], audit=audit)
    result = agent.run(render(ctx, layers) + "\n\n" + REQUEST)
    print(f"\n[{run}] finished in {result.steps} steps, {result.tool_calls} tool calls")
    audit.decide(run, "recorded", "comparison run for Chapter 2", by="author")
