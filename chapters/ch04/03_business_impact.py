"""Chapter 4: evaluate the model by what it is for, a retention campaign.

Economics (ASSUMPTIONS, to be replaced by causal estimates in Part III):
    CONTACT_COST  cost of contacting one customer, including the expected cost
                  of the discount they may redeem
    SAVE_RATE     share of would-be churners the contact actually retains
    VALUE_MULT    a retained customer is worth VALUE_MULT x their predicted
                  90-day net revenue (4 = roughly one year)

For every targeting policy we rank lockbox customers, contact the top k, and
score the realized campaign value with the churn outcomes that actually
happened: value = sum(churned * SAVE_RATE * value_90d) - k * CONTACT_COST.

    python chapters/ch04/03_business_impact.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from apa import plotting
from apa.data.snapshots import clean_events
from apa.features import compute_feature
from apa.final_model import fit_final
from apa.modeling import FINAL_FEATURES

CONTACT_COST, SAVE_RATE, VALUE_MULT = 3.0, 0.25, 4

tables, panel, X, model, dev, box, p = fit_final()
t = dict(tables, events=clean_events(tables["events"]))
X = X.copy()
X["spend_90d"] = compute_feature(dict(name="s", table="events", column="amt", agg="sum", window_days=90), t, panel)
y90 = compute_feature(dict(name="n", table="events", column="amt", agg="sum", window_days=90, offset_days=90), t, panel)
cols = FINAL_FEATURES + ["spend_30d", "spend_90d"]
vtr = (panel.snapshot_date <= "2026-01-01").to_numpy()
V = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0) \
    .fit(X.loc[vtr, cols], y90[vtr]).predict(X.loc[box, cols]).clip(min=0) * VALUE_MULT

L = panel.loc[box, ["account_id", "snapshot_date", "billing_region", "churned_30d"]].reset_index(drop=True)
L["p"], L["V"] = p, V
L["tickets_30d"] = X.loc[box, "tickets_30d"].to_numpy()
y = L["churned_30d"].to_numpy()
gain = y * SAVE_RATE * L["V"].to_numpy()        # realized benefit if contacted

rng = np.random.default_rng(0)
policies = {
    "expected value (p x value)": L.p * L.V,
    "churn risk (p)": L.p,
    "recent tickets (heuristic)": L.tickets_30d + rng.random(len(L)) * 1e-3,
    "random": pd.Series(rng.random(len(L))),
}
n = len(L)
ks = np.unique(np.linspace(0, n, 201).astype(int))
curves = {}
for name, score in policies.items():
    order = np.argsort(-score.to_numpy())
    cum = np.concatenate([[0], np.cumsum(gain[order] - CONTACT_COST)])
    curves[name] = cum[ks]

print(f"lockbox: {n:,} account-snapshots, churn rate {y.mean():.3f}, model AUC {roc_auc_score(y, p):.3f}")
print(f"assumptions: contact cost EUR {CONTACT_COST}, save rate {SAVE_RATE:.0%}, value = {VALUE_MULT} x 90-day revenue")
print(f"\n{'policy':<28}{'best k':>8}{'% contacted':>13}{'campaign value':>16}{'value @10%':>12}")
for name, c in curves.items():
    i = int(np.argmax(c))
    k10 = np.searchsorted(ks, int(0.1 * n))
    print(f"{name:<28}{ks[i]:>8,}{ks[i] / n:>12.1%}{c[i]:>15,.0f}{c[k10]:>12,.0f}")

# the decision rule a calibrated model allows: contact if p * SAVE_RATE * V > CONTACT_COST
rule = (L.p * SAVE_RATE * L.V > CONTACT_COST).to_numpy()
print(f"\nbreak-even rule contacts {rule.sum():,} ({rule.mean():.1%}); realized value "
      f"EUR {(gain[rule] - CONTACT_COST).sum():,.0f}")
top10 = np.argsort(-L.p.to_numpy())[: int(0.1 * n)]
print(f"top-10% by risk: churn rate {y[top10].mean():.3f} = lift {y[top10].mean() / y.mean():.1f}x")

fig, ax = plt.subplots(figsize=(4.8, 3.2))
for (name, c), ls in zip(curves.items(), ["-", "--", "-.", ":"]):
    ax.plot(ks / n * 100, c / 1000, ls=ls, color="black" if ls == "-" else "0.35", lw=1.3 if ls == "-" else 1,
            label=name)
ax.axhline(0, color="0.6", lw=0.6)
ax.set_xlabel("Share of customers contacted, ranked by policy (%)")
ax.set_ylabel("Realized campaign value (EUR thousands)")
ax.set_title("Profit curves on the lockbox (assumed cost and save rate)")
ax.legend(frameon=False, fontsize=7)
plotting.save(fig, "ch04", "ch04_profit_curves")
