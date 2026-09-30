"""Chapter 4: debugging a model with the Socratic method.

Aggregate metrics on the lockbox look fine. The questions below make the agent
find where the model is wrong, propose competing explanations, and design a
test that tells them apart, instead of jumping to "retrain it".

    python chapters/ch04/04_socratic_debugging.py
"""
from apa.agent import Agent
from apa.context import load_context, render
from apa.llm import get_client
from apa.workspace import retention_workspace

QUESTIONS = """The churn model (apa.final_model.fit_final) passed every harness check on the
lockbox (AUC 0.885, ECE 0.004). Before we ship it, answer these in order, with evidence:
1. Where is the model most wrong? Break observed vs predicted churn down by snapshot and region.
2. For the largest gap, what are at least three competing explanations?
3. What test would distinguish them? Run it.
4. What does that imply for the labels, the features, and the model: which should change?"""

sandbox, tool, audit = retention_workspace("ch04_debugging")
agent = Agent(get_client(fixture="ch04_debugging"),
              "You are a model-debugging specialist. Distinguish hypotheses with tests.", [tool], audit=audit)
agent.run(render(load_context()) + "\n\n" + QUESTIONS)
