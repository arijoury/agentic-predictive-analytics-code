"""Chapter 3: agent-assisted profiling that ends in a data-quality report draft.

The agent profiles the four layers (structural, distributional, quality,
relational), hits an error on the way (duplicate event ids break a lookup),
recovers, and drafts a data-quality report. The draft deliberately leaves the
"decision" column to the human owner.

    python chapters/ch03/01_profile_with_agent.py
"""
from apa.agent import Agent
from apa.context import load_context, render
from apa.llm import get_client
from apa.workspace import retention_workspace

TASK = """Profile the accounts, events, and tickets tables before any modeling.
Cover the structural, distributional, quality, and relational layers. For every
semantic-type guess, show the evidence. Break missingness down by segment, not
just overall. Finish with a draft data-quality report as a Markdown table with
columns: issue | rows affected | likely cause (your hypothesis) | proposed action |
owner decision. Leave 'owner decision' as PENDING: a human signs those off."""

sandbox, tool, audit = retention_workspace("ch03_profile")
agent = Agent(get_client(fixture="ch03_profile"),
              "You are a meticulous data analyst. Show evidence; never silently fix data.",
              [tool], audit=audit)
run = agent.run(render(load_context()) + "\n\n" + TASK)
(sandbox.workspace / "dq_report_draft.md").write_text(run.answer)
print(f"\nDraft saved to {sandbox.workspace / 'dq_report_draft.md'}")
