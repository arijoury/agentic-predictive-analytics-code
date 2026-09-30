"""Chapter 2: a verification harness that checks calibration, not just ranking.

Two candidate churn models, as an agent might produce them:
  * logistic regression with class_weight="balanced" (a common agent default
    for imbalanced targets), which ranks well but inflates probabilities
  * gradient boosting without reweighting
Plus one tempting shortcut: a random train/test split instead of a temporal one.

The naive check from the first draft of this chapter (Brier score < 0.25)
passes all of them. The harness in apa/harness.py does not.

    python chapters/ch02/03_verification_harness.py
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apa import plotting
from apa.cache import modeling_table
from apa.harness import print_checks, verify_model_artifact
from apa.modeling import BANNED, reliability_table, temporal_split

tables, panel, X = modeling_table()
y = panel["churned_30d"]
tr, te = temporal_split(panel, "2026-02-01")
print(f"train {tr.sum():,} rows (snapshots <= 2026-01-02), test {te.sum():,} rows (from 2026-02-01)")
print(f"churn rate train {y[tr].mean():.3f}, test {y[te].mean():.3f}")

models = {
    "logreg_balanced": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
}
curves = {}
for name, m in models.items():
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    print(f"\n=== {name} ===")
    print(f"  naive check  brier < 0.25: {brier_score_loss(y[te], p):.4f} -> "
          f"{'PASS' if brier_score_loss(y[te], p) < 0.25 else 'FAIL'}")
    checks = verify_model_artifact(m, X[tr], X[te], y[te], BANNED, panel[tr], panel[te],
                                   raise_on_fail=False)
    print_checks(checks)
    curves[name] = reliability_table(y[te], p)

# the random-split shortcut
Xa, Xb, ya, yb, pa, pb = train_test_split(X, y, panel, test_size=0.3, random_state=0)
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(Xa, ya)
print("\n=== hgb, random split ===")
print_checks(verify_model_artifact(m, Xa, Xb, yb, BANNED, pa, pb, raise_on_fail=False))

# reliability diagram
fig, ax = plt.subplots(figsize=(4.8, 3.4))
lim = max(c[["predicted", "observed"]].to_numpy().max() for c in curves.values()) * 1.05
ax.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls=":", label="perfect calibration")
for (name, c), mk, ls in zip(curves.items(), ["o", "s"], ["-", "--"]):
    label = {"logreg_balanced": "logistic, class_weight='balanced'", "hgb": "gradient boosting"}[name]
    ax.plot(c["predicted"], c["observed"], marker=mk, ms=4, ls=ls, color="black", lw=1, label=label)
ax.set_xlabel("Mean predicted churn probability (decile)")
ax.set_ylabel("Observed churn rate")
ax.set_title("Reliability diagram on the 2026 test period")
ax.legend(frameon=False, fontsize=7.5)
plotting.save(fig, "ch02", "ch02_reliability_diagram")
