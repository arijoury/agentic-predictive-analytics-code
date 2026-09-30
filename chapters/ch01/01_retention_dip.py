"""Chapter 1: the retention dip, as a dashboard shows it, and as the truth is.

1. Monthly 30-day retention by region, with the app release and competitor
   promo marked: the dashboard view. It shows *that* NE dipped, not why.
2. Churn rate by recent support-ticket count: a strong, real correlation.
   The simulation's ground truth says tickets have zero causal effect.
(The counterfactual decomposition of the dip is in 02_dip_decomposition.py.)

Run:  python chapters/ch01/01_retention_dip.py
"""
import json

import matplotlib.pyplot as plt
import pandas as pd

from apa import plotting
from apa.data.snapshots import build_panel, load

T = load()
from apa.data.snapshots import DATA_DIR
truth = json.load(open(DATA_DIR / "ground_truth.json"))
panel = build_panel(T, "2025-06-01", "2026-05-01")

# --- 1. the dashboard view ------------------------------------------------
ret = 1 - panel.groupby(["snapshot_date", "billing_region"])["churned_30d"].mean().unstack()
tk = T["tickets"].merge(T["accounts"][["account_id", "billing_region"]], on="account_id")
tk_m = tk.groupby([tk["created_at"].dt.to_period("M").dt.to_timestamp(), "billing_region"]).size().unstack()
n_acc = panel.groupby(["snapshot_date", "billing_region"]).size().unstack()
tk_rate = (tk_m.reindex(n_acc.index) / n_acc * 1000)

fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.8, 4.4), sharex=True)
for i, r in enumerate(["NE", "SE", "MW", "W"]):
    style = dict(color="black", lw=1.8, ls="-", marker="o", ms=3) if r == "NE" else \
        dict(color=plotting.GRAYS[i], lw=0.9, ls=plotting.LINESTYLES[i])
    a1.plot(ret.index, ret[r] * 100, label=r, **style)
    a2.plot(tk_rate.index, tk_rate[r], label=r, **style)
for a in (a1, a2):
    a.axvline(pd.Timestamp("2026-04-06"), color="gray", lw=0.8, ls=":")
    a.axvspan(pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-15"), color="0.9", zorder=0)
a1.annotate("v5.0 ships (NE)", xy=(pd.Timestamp("2026-04-06"), 96.6), xytext=(pd.Timestamp("2025-12-20"), 97.3),
            fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
a1.set_ylabel("30-day retention (%)")
a2.set_ylabel("Tickets per 1,000\naccounts")
a1.legend(ncol=4, frameon=False, loc="lower left")
a1.set_title("The dashboard view (shaded: competitor promo in NE)")
fig.autofmt_xdate()
plotting.save(fig, "ch01", "ch01_retention_dip_dashboard")

q = panel.assign(q=panel.snapshot_date.dt.to_period("Q"))
qret = (1 - q.groupby(["q", "billing_region"])["churned_30d"].mean().unstack()) * 100
print("Quarterly 30-day retention (%):\n", qret.round(1))

# --- 2. tickets vs churn -----------------------------------------------------
def tickets_30d(s):
    t = T["tickets"]
    t = t[(t.created_at < s) & (t.created_at >= s - pd.Timedelta(days=30))]
    return t.groupby("account_id").size()

parts = []
for s, g in panel.groupby("snapshot_date"):
    g = g.copy()
    g["tickets_30d"] = g.account_id.map(tickets_30d(s)).fillna(0)
    parts.append(g)
p2 = pd.concat(parts)
tab = p2.groupby(p2.tickets_30d.clip(upper=3).astype(int))["churned_30d"].agg(["mean", "size"])
tab.index = ["0", "1", "2", "3+"]
print("\nChurn rate by tickets in the prior 30 days:\n", tab)
print("TRUE causal effect of tickets on churn (ground truth):",
      truth["true_effects"]["support_tickets_on_churn"])

fig, ax = plt.subplots(figsize=(4.8, 2.6))
ax.bar(tab.index, tab["mean"] * 100, color="0.55", edgecolor="black", width=0.6)
for i, (m, n) in enumerate(zip(tab["mean"], tab["size"])):
    ax.text(i, m * 100 + 0.3, f"{m:.1%}\n(n={n:,})", ha="center", fontsize=7)
ax.set_xlabel("Support tickets in the 30 days before the snapshot")
ax.set_ylabel("Churn in next 30 days (%)")
ax.set_title("A strong correlation with a true causal effect of zero")
ax.set_ylim(0, tab["mean"].max() * 100 * 1.35)
plotting.save(fig, "ch01", "ch01_tickets_vs_churn")
