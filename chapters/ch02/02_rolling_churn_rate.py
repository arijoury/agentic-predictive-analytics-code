"""Chapter 2: assertions check inputs; only a golden test checks intent.

The request: "Write a function that computes the 30-day rolling churn rate."
Version A is what a speed-optimized prompt typically returns. Version B adds
the assertions and printed summaries the book recommends. Both run cleanly,
and B's assertions all pass. Neither computes a *rolling* churn rate, and
only a tiny hand-computed golden dataset reveals it.

    python chapters/ch02/02_rolling_churn_rate.py
"""
import pandas as pd


# --- Version A: optimized for speed ------------------------------------------
def churn_rate_a(df):
    df = df.sort_values("date")
    df["churned"] = df["days_since_last_purchase"] > 30
    return df.groupby("date")["churned"].mean()


# --- Version B: optimized for verifiability (assertions + summaries) ----------
def churn_rate_b(df: pd.DataFrame) -> pd.Series:
    assert "date" in df.columns, "Missing 'date' column"
    assert "days_since_last_purchase" in df.columns, "Missing 'days_since_last_purchase'"
    assert df["days_since_last_purchase"].ge(0).all(), "Negative recency values"
    df = df.sort_values("date").copy()
    df["churned"] = df["days_since_last_purchase"] > 30
    rate = df.groupby("date")["churned"].mean()
    print(f"Churn rate summary:\n{rate.describe()}")
    print(f"Date range: {rate.index.min()} to {rate.index.max()}")
    return rate


# --- Version C: what "30-day rolling churn rate" should mean -------------------
def rolling_churn_rate(last_action: pd.Series, dates: pd.DatetimeIndex, window: int = 30) -> pd.Series:
    """Share of accounts active at (d - window) that churned in (d - window, d].

    ``last_action`` holds each account's last billable action. An account is
    considered churned 30 days after its last action (the book's definition).
    """
    assert last_action.notna().all(), "accounts without a last action must be removed first"
    churn_date = last_action + pd.Timedelta(days=30)
    out = {}
    for d in dates:
        start = d - pd.Timedelta(days=window)
        at_risk = churn_date > start                      # still a customer at window start
        churned = at_risk & (churn_date <= d)
        out[d] = churned.sum() / at_risk.sum() if at_risk.sum() else float("nan")
    return pd.Series(out, name=f"churn_rate_{window}d")


# --- Golden dataset: small enough to compute by hand -----------------------------
# Four accounts, observed on 2026-03-31. Account 1 last acted on Jan 15 (churned
# on Feb 14), account 2 on Feb 20 (churned Mar 22), accounts 3 and 4 are active.
# Between Mar 1 and Mar 31, the at-risk set is {2, 3, 4} (1 had already churned)
# and one of them (2) churned: the true 30-day rolling churn rate is 1/3.
golden_last_action = pd.Series(pd.to_datetime(
    ["2026-01-15", "2026-02-20", "2026-03-28", "2026-03-30"]), index=[1, 2, 3, 4])
golden_rows = pd.DataFrame({  # the snapshot-style table versions A and B expect
    "date": pd.to_datetime(["2026-03-31"] * 4),
    "days_since_last_purchase": (pd.Timestamp("2026-03-31") - golden_last_action).dt.days.to_numpy(),
})
EXPECTED = 1 / 3

print("Version A:", churn_rate_a(golden_rows.copy()).iloc[0])
got_b = churn_rate_b(golden_rows.copy()).iloc[0]
got_c = rolling_churn_rate(golden_last_action, pd.DatetimeIndex(["2026-03-31"])).iloc[0]
print(f"\nGolden answer: {EXPECTED:.3f}")
print(f"Version B (all assertions passed): {got_b:.3f}  -> {'PASS' if abs(got_b - EXPECTED) < 1e-9 else 'FAIL'}")
print(f"Version C (rolling definition):    {got_c:.3f}  -> {'PASS' if abs(got_c - EXPECTED) < 1e-9 else 'FAIL'}")
print("\nB measures the share of accounts that are *currently* lapsed (a stock);"
      "\nthe request was for the share that lapsed *during the last 30 days* (a flow).")
