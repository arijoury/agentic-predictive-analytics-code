"""Chapter 4: XAI versus agentic explanations, and how to check the latter.

1. Compute SHAP values and permutation importance for the final model.
2. Ask the agent for a plain-language explanation for the retention team.
3. Ask the agent (a second, separate call) to extract every factual claim in
   that explanation as structured JSON.
4. Check each claim against the model: rank claims against SHAP ranks,
   direction claims against the sign of the SHAP dependence, and causal
   claims are flagged, because a predictive model cannot support them.

    python chapters/ch04/05_explanation_faithfulness.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from apa import plotting
from apa.agent import AuditTrail, ask_json
from apa.final_model import fit_final
from apa.llm import get_client
from apa.modeling import FINAL_FEATURES

tables, panel, X, model, dev, box, p = fit_final()
Xb, yb = X.loc[box, FINAL_FEATURES], panel.loc[box, "churned_30d"]
S = Xb.sample(3000, random_state=0)
sv = shap.TreeExplainer(model).shap_values(S)
imp = pd.DataFrame({"mean_abs_shap": np.abs(sv).mean(0)}, index=FINAL_FEATURES)
imp["direction"] = [np.sign(np.corrcoef(S[c], sv[:, i])[0, 1]) if S[c].std() > 0 else 0
                    for i, c in enumerate(FINAL_FEATURES)]
imp["perm_auc_drop"] = permutation_importance(model, Xb, yb, scoring="roc_auc", n_repeats=5,
                                              random_state=0, n_jobs=-1).importances_mean
imp = imp.sort_values("mean_abs_shap", ascending=False)
imp["rank"] = np.arange(1, len(imp) + 1)
print(imp.round(4).to_string())

audit = AuditTrail(Path("outputs/runs/ch04_explanations/audit.jsonl"))
llm = get_client(fixture="ch04_explanations")
summary = imp[["mean_abs_shap", "direction", "rank"]].round(3).to_string()
narrative = llm.complete(
    "You explain models to business stakeholders in plain language.",
    [{"role": "user", "content": "Here is the SHAP summary of our churn model (direction +1 means "
      "higher values raise predicted risk). Write a short explanation for the retention team.\n\n" + summary}]).text
audit.log("narrative", text=narrative)
print("\n--- agent narrative ---\n" + narrative)

CLAIMS = {"type": "object", "additionalProperties": False, "required": ["claims"],
          "properties": {"claims": {"type": "array", "items": {
              "type": "object", "additionalProperties": False,
              "required": ["quote", "feature", "kind", "rank", "direction"],
              "properties": {"quote": {"type": "string"},
                             "feature": {"type": "string", "enum": FINAL_FEATURES},
                             "kind": {"type": "string", "enum": ["rank", "direction", "causal"]},
                             "rank": {"type": ["integer", "null"]},
                             "direction": {"type": ["integer", "null"], "enum": [1, -1, None]}}}}}}
claims = ask_json(llm, "You extract factual claims precisely. One claim per item.",
                  "Extract every claim about a model feature from this text:\n\n" + narrative, CLAIMS, audit)["claims"]

rows = []
for c in claims:
    f = c["feature"]
    if c["kind"] == "causal":
        verdict = "UNSUPPORTED: causal claim; a predictive model cannot show this"
    elif c["kind"] == "rank":
        true_rank = int(imp.loc[f, "rank"])
        verdict = "ok" if true_rank == c["rank"] else f"WRONG: rank is {true_rank}, not {c['rank']}"
    else:
        true_dir = int(imp.loc[f, "direction"])
        verdict = "ok" if true_dir == c["direction"] else "WRONG: the model's direction is the opposite"
    rows.append({"claim": c["quote"][:70], "feature": f, "kind": c["kind"], "verdict": verdict})
res = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 80)
print("\n--- claim check ---\n" + res.to_string(index=False))
print(f"\n{(res.verdict == 'ok').sum()} of {len(res)} claims are faithful to the model.")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
d = imp.iloc[::-1]
bars = ax.barh(d.index, d.mean_abs_shap, color=["0.35" if s > 0 else "0.8" for s in d.direction], edgecolor="black", lw=0.5)
bad = set(res.loc[res.verdict != "ok", "feature"])
for b, f in zip(bars, d.index):
    if f in bad:
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, "claim failed check", va="center", fontsize=6.5)
ax.set_xlabel("Mean |SHAP| (log-odds); dark = raises risk, light = lowers risk")
ax.set_title("What the model uses vs. what the narrative said")
plotting.save(fig, "ch04", "ch04_shap_vs_narrative")
