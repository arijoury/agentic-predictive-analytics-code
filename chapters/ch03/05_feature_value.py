"""Chapter 3: does each feature earn its place on held-out data?

Rolling-origin evaluation: four test periods, each trained only on snapshots
whose labels were known before the test period began. We start from a lean
baseline and add one candidate at a time, then compare the full accepted set
with the same set plus the two leaks the gate rejected.

    python chapters/ch03/05_feature_value.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from apa import plotting
from apa.cache import modeling_table
from apa.features import compute_feature

tables, panel, X = modeling_table()
y = panel["churned_30d"].to_numpy()
# the two leaks, computed so we can show what they would have done
X = X.copy()
X["LEAK_lifetime_revenue"] = compute_feature(
    dict(name="lr", table="accounts", column="lifetime_revenue", agg="static"), tables, panel)
X["LEAK_tickets_next_14d"] = compute_feature(
    dict(name="tn", table="tickets", column="ticket_id", agg="count", window_days=14, offset_days=14),
    tables, panel)

TEST_STARTS = ["2025-10-01", "2025-12-01", "2026-02-01", "2026-04-01"]
plan = [c for c in X if c.startswith("plan_")]
region = [c for c in X if c.startswith("billing_region_")]
channel = [c for c in X if c.startswith("acquisition_channel_")]
BASE = ["actions_30d", "days_since_last_action", "tenure_days"] + plan
CANDIDATES = {"actions_90d": ["actions_90d"], "spend_30d": ["spend_30d"],
              "refund_share_90d": ["refund_share_90d"], "tickets_30d": ["tickets_30d"],
              "cancel_mentions_30d": ["cancel_mentions_30d"], "offers_56d": ["offers_56d"],
              "median_resolution_h_90d": ["median_resolution_h_90d", "has_ticket_90d"],
              "acquisition_channel": channel, "billing_region": region}
ACCEPTED = BASE + sum(CANDIDATES.values(), [])


def cv_auc(cols):
    scores = []
    for t0 in TEST_STARTS:
        t0 = pd.Timestamp(t0)
        tr = (panel.snapshot_date <= t0 - pd.Timedelta(days=30)).to_numpy()
        te = ((panel.snapshot_date >= t0) & (panel.snapshot_date < t0 + pd.DateOffset(months=2))).to_numpy()
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
        m.fit(X.loc[tr, cols], y[tr])
        scores.append(roc_auc_score(y[te], m.predict_proba(X.loc[te, cols])[:, 1]))
    return np.array(scores)


base = cv_auc(BASE)
print(f"baseline ({len(BASE)} cols): AUC {base.mean():.4f} per fold {np.round(base, 3)}")
rows = []
for name, cols in CANDIDATES.items():
    s = cv_auc(BASE + cols)
    d = s - base
    rows.append((name, s.mean(), d.mean(), d.std(ddof=1), (d > 0).sum()))
    print(f"  + {name:<24} AUC {s.mean():.4f}  delta {d.mean():+.4f} (sd {d.std(ddof=1):.4f}, better in {(d > 0).sum()}/4 folds)")
full = cv_auc(ACCEPTED)
leaky = cv_auc(ACCEPTED + ["LEAK_lifetime_revenue", "LEAK_tickets_next_14d"])
lr_only = cv_auc(ACCEPTED + ["LEAK_lifetime_revenue"])
print(f"\nall accepted ({len(ACCEPTED)} cols): AUC {full.mean():.4f}  per fold {np.round(full, 3)}")
print(f"accepted + lifetime_revenue:        AUC {lr_only.mean():.4f}")
print(f"accepted + both leaks:              AUC {leaky.mean():.4f}")

res = pd.DataFrame(rows, columns=["feature", "auc", "delta", "sd", "wins"]).sort_values("delta")
fig, ax = plt.subplots(figsize=(4.8, 3.3))
ax.barh(res.feature, res.delta * 100, xerr=res.sd * 100, color="0.6", edgecolor="black",
        error_kw=dict(lw=0.8, capsize=2))
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Change in rolling-origin ROC AUC vs baseline (points)")
ax.set_title("Adding one agent-proposed feature at a time")
plotting.save(fig, "ch03", "ch03_feature_value")

fig, ax = plt.subplots(figsize=(4.8, 2.4))
labels = ["baseline", "all accepted", "+ lifetime_revenue\n(leak)", "+ both leaks"]
vals = [base.mean(), full.mean(), lr_only.mean(), leaky.mean()]
bars = ax.bar(labels, vals, color=["0.8", "0.55", "white", "white"], edgecolor="black")
for b in bars[2:]:
    b.set_hatch("///")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_ylim(0.7, max(vals) + 0.03)
ax.set_ylabel("Rolling-origin ROC AUC")
ax.set_title("What the gate prevented")
plotting.save(fig, "ch03", "ch03_leak_comparison")
