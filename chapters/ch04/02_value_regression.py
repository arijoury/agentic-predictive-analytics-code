"""Chapter 4: a regression model for what a customer is worth over the next 90 days.

Business impact needs a value per customer, not just a churn probability.
Target: net revenue (refunds netted) in the 90 days after the snapshot.
We compare the obvious heuristic ("next 90 days = last 90 days") with a
gradient-boosted regressor, using a temporal split whose training labels close
before the test period starts.

    python chapters/ch04/02_value_regression.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from apa.cache import modeling_table
from apa.data.snapshots import clean_events
from apa.features import compute_feature
from apa.modeling import FINAL_FEATURES

tables, panel, X = modeling_table()
ev = clean_events(tables["events"])
t = dict(tables, events=ev)
X = X.copy()
X["spend_90d"] = compute_feature(dict(name="s90", table="events", column="amt", agg="sum", window_days=90), t, panel)
y = compute_feature(dict(name="next90", table="events", column="amt", agg="sum", window_days=90, offset_days=90), t, panel)
# ^ offset_days=90 reads the FUTURE on purpose: this is the label, never a feature.

cols = FINAL_FEATURES + ["spend_30d", "spend_90d"]
tr = (panel.snapshot_date <= "2025-11-01").to_numpy()          # labels close by 2026-01-30
te = panel.snapshot_date.isin(pd.to_datetime(["2026-02-01", "2026-03-01"])).to_numpy()

naive = X.loc[te, "spend_90d"].to_numpy()
reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
reg.fit(X.loc[tr, cols], y[tr])
pred = reg.predict(X.loc[te, cols])

print(f"test rows {te.sum():,}; mean next-90-day revenue EUR {y[te].mean():.2f}; "
      f"{(y[te] <= 0).mean():.1%} of accounts bring in nothing")
for name, p in [("last 90 days (heuristic)", naive), ("gradient boosting", pred)]:
    print(f"  {name:<26} MAE EUR {mean_absolute_error(y[te], p):6.2f}   mean prediction EUR {p.mean():6.2f}")
dec = pd.qcut(pred, 10, labels=False)
tab = pd.DataFrame({"pred": pred, "actual": y[te].to_numpy(), "decile": dec}).groupby("decile").mean().round(1)
print("\nCalibration by predicted decile (EUR):\n", tab.T.to_string())
