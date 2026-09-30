"""Chapter 3: semantic type detection with evidence, checked against an answer key.

The agent sees only what a profiler sees: column name, storage dtype, a few
sample values, and simple statistics (the structural layer). It returns a typed
guess, its evidence, and whether a human should confirm. We then compare the
guesses with the human-confirmed types in semantic_types_confirmed.yaml.

    python chapters/ch03/02_semantic_types.py
"""
from pathlib import Path

import pandas as pd
import yaml

from apa.agent import AuditTrail, ask_json
from apa.data.snapshots import load
from apa.llm import get_client

T = load()
cards = []
for table in ["accounts", "events", "tickets"]:
    df = T[table]
    for c in df.columns:
        s = df[c]
        card = {"column": f"{table}.{c}", "dtype": str(s.dtype), "null_share": round(float(s.isna().mean()), 3),
                "n_distinct": int(s.nunique()),
                "samples": [str(v)[:60] for v in s.dropna().sample(6, random_state=0)]}
        if pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
            card.update(min=float(s.min()), max=float(s.max()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            card.update(min=str(s.min()), max=str(s.max()))
        cards.append(card)

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["columns"],
          "properties": {"columns": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["column", "semantic_type", "evidence", "confidence", "needs_confirmation"],
              "properties": {"column": {"type": "string"}, "semantic_type": {"type": "string"},
                             "evidence": {"type": "string"},
                             "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                             "needs_confirmation": {"type": "boolean"}}}}}}
PROMPT = ("For each column below, infer its semantic type (what it means, not how it is stored). "
          "Use short snake_case labels such as identifier, timestamp, category, boolean, "
          "signed_currency, duration_hours, free_text, year. Cite the evidence from the card. "
          "Set needs_confirmation=true whenever the meaning cannot be settled from the card alone.\n\n"
          + yaml.safe_dump(cards, sort_keys=False, width=200))

audit = AuditTrail(Path("outputs/runs/ch03_semantic_types/audit.jsonl"))
guesses = ask_json(get_client(fixture="ch03_semantic_types"), "You are a data profiler.", PROMPT, SCHEMA, audit)

truth = yaml.safe_load(open(Path(__file__).with_name("semantic_types_confirmed.yaml")))
res = pd.DataFrame([{"column": g["column"], "agent": g["semantic_type"],
                     "confirmed": truth[g["column"]]["type"], "flagged": g["needs_confirmation"],
                     "confidence": g["confidence"]} for g in guesses["columns"]])
res["match"] = res.agent == res.confirmed
print(f"Types: {res.match.sum()} of {len(res)} match the confirmed types.\n")

print("Meaning the data alone cannot reveal (from the answer key), and whether the agent caught it:")
for col, t in truth.items():
    if "note" not in t:
        continue
    g = next(x for x in guesses["columns"] if x["column"] == col)
    caught = "flagged" if g["needs_confirmation"] else "MISSED "
    print(f"  [{caught}] {col:<26} truth: {t['note']}")
    print(f"             agent evidence: {g['evidence']}")
