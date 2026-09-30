"""Chapter 2: run the same request several times and compare the answers.

LLM outputs vary between runs, even at low temperature, because of sampling
and because inference itself is not bit-for-bit deterministic across batches.
Before trusting an agent's answer to a judgment question, ask it more than
once. Disagreement across runs is a cheap, useful uncertainty signal.

This script needs a live provider (replay would just repeat itself):

    APA_PROVIDER=anthropic python chapters/ch02/05_repeat_runs.py --n 5
"""
import argparse
import collections
import os

from apa.agent import ask_json
from apa.context import load_context, render
from apa.llm import get_client

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["target_definition", "top_risks"],
          "properties": {"target_definition": {"type": "string"},
                         "top_risks": {"type": "array", "items": {"type": "string"}}}}
PROMPT = ("Given this context, propose the single best definition of the churn label for a "
          "retention campaign, and list the three biggest risks in modeling it. Be brief.")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5)
args = ap.parse_args()
if os.environ.get("APA_PROVIDER", "replay") == "replay":
    raise SystemExit("Set APA_PROVIDER to a live provider (anthropic, openai, gemini, ollama).")

llm = get_client()
answers = [ask_json(llm, "You are a senior analyst.", render(load_context()) + "\n\n" + PROMPT, SCHEMA)
           for _ in range(args.n)]
defs = collections.Counter(a["target_definition"].strip().lower()[:80] for a in answers)
risks = collections.Counter(r.strip().lower()[:60] for a in answers for r in a["top_risks"])
print(f"{len(defs)} distinct target definitions across {args.n} runs:")
for d, k in defs.most_common():
    print(f"  {k}x  {d}")
print("\nMost frequently named risks:")
for r, k in risks.most_common(8):
    print(f"  {k}/{args.n}  {r}")
