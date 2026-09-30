"""Chapter 2: the Socratic method in practice.

Instead of accepting or rejecting a finding, ask the agent to argue against it
and to turn each objection into a check it then runs.

    python chapters/ch02/04_socratic_check.py
"""
from apa.agent import Agent
from apa.context import load_context, render
from apa.llm import get_client
from apa.workspace import retention_workspace

FINDING = ("Finding under review: support-ticket volume in the last 30 days is one of the "
           "strongest predictors of 30-day churn.")
ASK = ("Give me three concrete reasons this finding might be misleading, and a check for each. "
       "Then run the checks and tell me what they do and do not settle. "
       "Tip: `from apa.cache import modeling_table` returns (tables, panel, X) with the "
       "canonical point-in-time features.")

sandbox, tool, audit = retention_workspace("ch02_socratic")
agent = Agent(get_client(fixture="ch02_socratic"),
              "You are a skeptical senior analyst. Prefer tests over opinions.", [tool], audit=audit)
agent.run(render(load_context()) + "\n\n" + FINDING + "\n" + ASK)
