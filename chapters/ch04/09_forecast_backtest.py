"""Chapter 4: forecasting weekly churn per region, evaluated by rolling origin.

Series: accounts whose last billable action falls in a given week (confirmed
by 30+ days of silence afterwards), per billing region. Every forecast uses
only data available at its origin; origins step forward four weeks at a time.

Models: naive (last value), 8-week moving average, damped-trend exponential
smoothing (statsmodels), and one global gradient-boosting model on lags.

    python chapters/ch04/09_forecast_backtest.py
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from apa import plotting
from apa.data.snapshots import clean_events, load

warnings.filterwarnings("ignore")
T = load()
ev = clean_events(T["events"])
ev = ev[ev.event_type == "billable_action"]
last = ev.groupby("account_id")["event_ts"].max()
last = last[last < pd.Timestamp("2026-06-30") - pd.Timedelta(days=30)]        # confirmed churn
reg = T["accounts"].set_index("account_id")["billing_region"]
wk = pd.DataFrame({"week": last.dt.to_period("W").dt.start_time, "region": last.index.map(reg)})
Y = wk.groupby(["week", "region"]).size().unstack(fill_value=0)
Y = Y.loc["2025-02-03":"2026-05-25"].asfreq("W-MON", fill_value=0)
print(f"{len(Y)} weeks x {Y.shape[1]} regions; mean weekly churners per region: {Y.mean().round(1).to_dict()}")

H, LAGS = 4, 8
origins = pd.date_range("2025-12-01", Y.index[-H], freq="4W-MON")


def lag_frame(Y):
    rows = []
    for r in Y:
        s = Y[r]
        d = pd.DataFrame({f"lag{k}": s.shift(k) for k in range(1, LAGS + 1)})
        d["y"], d["region"], d["woy"] = s, r, s.index.isocalendar().week.astype(int)
        rows.append(d)
    return pd.concat(rows).dropna()


def forecast(name, hist, r):
    s = hist[r]
    if name == "naive":
        return np.repeat(s.iloc[-1], H)
    if name == "moving_avg_8":
        return np.repeat(s.iloc[-8:].mean(), H)
    if name == "ets_damped":
        return ExponentialSmoothing(s.astype(float), trend="add", damped_trend=True).fit().forecast(H).to_numpy()
    raise ValueError(name)


def gbm_forecasts(hist):
    D = lag_frame(hist)
    Xc = pd.get_dummies(D.drop(columns="y"), columns=["region"], dtype=int)
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0).fit(Xc, D["y"])
    out = {}
    for r in hist:                                   # recursive multi-step forecast
        s = list(hist[r].iloc[-LAGS:])
        preds = []
        for h in range(H):
            row = {f"lag{k}": s[-k] for k in range(1, LAGS + 1)}
            row["woy"] = (hist.index[-1] + pd.Timedelta(weeks=h + 1)).isocalendar().week
            for rr in hist:
                row[f"region_{rr}"] = int(rr == r)
            yhat = float(m.predict(pd.DataFrame([row])[Xc.columns])[0])
            preds.append(yhat)
            s.append(yhat)
        out[r] = np.array(preds)
    return out


MODELS = ["naive", "moving_avg_8", "ets_damped", "global_gbm"]
err = {m: {r: [] for r in Y} for m in MODELS}
paths = {m: [] for m in MODELS}
for o in origins:
    hist, fut = Y.loc[:o - pd.Timedelta(days=1)], Y.loc[o:o + pd.Timedelta(weeks=H - 1)]
    g = gbm_forecasts(hist)
    for m in MODELS:
        for r in Y:
            f = g[r] if m == "global_gbm" else forecast(m, hist, r)
            err[m][r].extend(np.abs(fut[r].to_numpy() - f[: len(fut)]))
            if r == "NE":
                paths[m].append(pd.Series(f[: len(fut)], index=fut.index))

tab = pd.DataFrame({m: {r: np.mean(v) for r, v in err[m].items()} for m in MODELS}).T
tab["all"] = tab.mean(axis=1)
print("\nMean absolute error (churners per week), rolling origin, 4-week horizon:")
print(tab.round(2).to_string())

fig, ax = plt.subplots(figsize=(4.8, 2.9))
ax.plot(Y.index, Y["NE"], color="black", lw=1.2, label="NE actual")
for m, ls in [("naive", ":"), ("ets_damped", "--")]:
    for i, pth in enumerate(paths[m]):
        ax.plot(pth.index, pth.values, color="0.45", ls=ls, lw=1, label=m if i == 0 else None)
for o in origins:
    ax.axvline(o, color="0.85", lw=0.6, zorder=0)
ax.set_ylabel("Churners per week (NE)")
ax.set_title("Rolling-origin forecasts miss the April shock, then chase it")
ax.legend(frameon=False, fontsize=7)
ax.set_xlim(pd.Timestamp("2025-09-01"), Y.index[-1] + pd.Timedelta(days=7))
fig.autofmt_xdate()
plotting.save(fig, "ch04", "ch04_forecast_backtest")
