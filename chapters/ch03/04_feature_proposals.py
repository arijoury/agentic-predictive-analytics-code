"""Chapter 3: the agent proposes features as specs; a gate decides which enter.

1. The agent returns feature *specifications* (JSON), each with a rationale,
   a causal tag (lever / symptom / context), and a self-check for leakage.
2. Our code computes every spec point-in-time on the TRAINING snapshots only.
3. The gate rejects banned sources, reads past the cutoff (and notes when the
   agent's self-check was wrong), mostly-missing features, and label proxies.
4. Survivors get a provenance record; we then run an impact-analysis query.

    python chapters/ch03/04_feature_proposals.py
"""
import json
from pathlib import Path

import pandas as pd

from apa.agent import AuditTrail, ask_json
from apa.cache import modeling_table
from apa.context import load_context, render
from apa.features import FEATURE_SPEC_SCHEMA, compute_feature, provenance, validate_feature
from apa.llm import get_client
from apa.modeling import BANNED

tables, panel, _ = modeling_table()
train = panel[panel.snapshot_date <= "2026-01-01"].copy()
out = Path("outputs/runs/ch03_features")
out.mkdir(parents=True, exist_ok=True)
audit = AuditTrail(out / "audit.jsonl")

PROMPT = render(load_context()) + """

Propose 12 to 18 candidate features for the churned_30d model as specifications
(not code). Use only these aggregations: count, sum, mean, median, nunique,
share_negative, days_since_last, static, tenure_days, text_contains. For each,
give a one-sentence rationale a domain expert would accept, a causal tag
(lever = something the business can change; symptom = a consequence of the
customer's state; context = background), and set reads_after_cutoff honestly.
Be creative: include anything that could carry signal."""

llm = get_client(fixture="ch03_feature_proposals")
specs = ask_json(llm, "You are a senior feature engineer.", PROMPT, FEATURE_SPEC_SCHEMA, audit)["features"]

rows, records = [], []
y = train["churned_30d"]
for spec in specs:
    values = compute_feature(spec, tables, train)
    gate = validate_feature(spec, values, y, BANNED)
    rows.append({"feature": spec["name"], "tag": spec["causal_tag"], "missing": f"{gate.missing_share:.0%}",
                 "AUC": gate.single_feature_auc, "verdict": "PASS" if gate.passed else "REJECT",
                 "reasons": "; ".join(gate.reasons)})
    if gate.passed:
        rec = provenance(spec, gate, {"agent": llm.model, "prompt": "APA-3-04"})
        records.append(json.loads(rec.to_json()))
    audit.decide(spec["name"], "accepted" if gate.passed else "rejected", "; ".join(gate.reasons) or "gate passed", by="gate")

res = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 70)
print(res.to_string(index=False))
print(f"\n{(res.verdict == 'PASS').sum()} of {len(res)} proposals pass the gate.")
(out / "lineage.jsonl").write_text("\n".join(json.dumps(r) for r in records))

# Impact analysis: an upstream team announces events.event_ts will switch time zones.
hit = [r["feature_name"] for r in records if r["source_columns"][0].startswith("events.")]
print(f"\nImpact analysis: features whose windows are defined on events.event_ts: {hit}")
