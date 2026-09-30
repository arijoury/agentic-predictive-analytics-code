"""Shared modeling utilities: the verified feature set and time-aware splits.

CANONICAL_SPECS is the feature set that survives the Chapter 3 verification
gate. Chapters 2 and 4 reuse it so that every chapter models the same thing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data.snapshots import clean_events
from .features import compute_feature

BILLABLE = "event_type == 'billable_action'"


def _spec(name, table, column, agg, window, tag, rationale, filt=None, **extra):
    d = dict(name=name, table=table, column=column, agg=agg, window_days=window, offset_days=0,
             filter=filt, rationale=rationale, causal_tag=tag, reads_after_cutoff=False)
    d.update(extra)
    return d


CANONICAL_SPECS = [
    _spec("actions_30d", "events", "event_id", "count", 30, "symptom",
          "declining usage precedes churn", BILLABLE),
    _spec("actions_90d", "events", "event_id", "count", 90, "context",
          "longer-run usage baseline", BILLABLE),
    _spec("days_since_last_action", "events", "event_ts", "days_since_last", 180, "symptom",
          "recency of engagement", BILLABLE),
    _spec("spend_30d", "events", "amt", "sum", 30, "context", "net spend, refunds netted out"),
    _spec("refund_share_90d", "events", "amt", "share_negative", 90, "symptom",
          "refunds signal dissatisfaction"),
    _spec("tickets_30d", "tickets", "ticket_id", "count", 30, "symptom",
          "recent support contact; believed to be a symptom"),
    _spec("cancel_mentions_30d", "tickets", "ticket_text", "text_contains", 30, "symptom",
          "customers asking how to cancel are signalling intent", keyword="cancel"),
    _spec("median_resolution_h_90d", "tickets", "resolution_hours", "median", 90, "lever",
          "slow support may drive dissatisfaction; the business controls it"),
    _spec("offers_56d", "retention_offers", "discount_pct", "count", 56, "lever",
          "an active retention discount (a treatment, confounded by targeting)"),
    _spec("tenure_days", "accounts", "created_at", "tenure_days", 0, "context",
          "loyalty grows with tenure"),
    _spec("plan", "accounts", "plan", "static", 0, "context", "price point and feature set"),
    _spec("acquisition_channel", "accounts", "acquisition_channel", "static", 0, "context",
          "paid-search customers may be more price sensitive"),
    _spec("billing_region", "accounts", "billing_region", "static", 0, "context",
          "regional differences (promos, rollouts)"),
]

CATEGORICAL = ["plan", "acquisition_channel", "billing_region"]
BANNED = ["accounts.account_status", "accounts.lifetime_revenue", "cancellations.*",
          "accounts.birth_year"]


def feature_matrix(tables: dict, panel: pd.DataFrame, specs: list[dict] = CANONICAL_SPECS,
                   events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Numeric feature matrix aligned with ``panel`` (categoricals one-hot encoded)."""
    t = dict(tables)
    t["events"] = clean_events(tables["events"]) if events is None else events
    cols = {}
    for s in specs:
        cols[s["name"]] = compute_feature(s, t, panel)
    X = pd.DataFrame(cols, index=panel.index)
    if "median_resolution_h_90d" in X:
        X["has_ticket_90d"] = X["median_resolution_h_90d"].notna().astype(int)
        X["median_resolution_h_90d"] = X["median_resolution_h_90d"].fillna(0)
    if "days_since_last_action" in X:
        X["days_since_last_action"] = X["days_since_last_action"].fillna(180)
    if "refund_share_90d" in X:
        X["refund_share_90d"] = X["refund_share_90d"].fillna(0)
    cats = [c for c in CATEGORICAL if c in X]
    return pd.get_dummies(X, columns=cats, dtype=int)


def temporal_split(panel: pd.DataFrame, test_start: str, gap_days: int = 30):
    """Train on snapshots whose label window closes before ``test_start``."""
    t0 = pd.Timestamp(test_start)
    train = panel["snapshot_date"] <= t0 - pd.Timedelta(days=gap_days)
    test = panel["snapshot_date"] >= t0
    return train.to_numpy(), test.to_numpy()


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


# The pruned set that survives Chapter 3's gate AND earns its place on held-out
# data (chapters/ch03/05_feature_value.py). Region and channel are kept out of
# the model but remain available for slicing and fairness audits.
FINAL_FEATURES = [
    "actions_30d", "actions_90d", "days_since_last_action", "tenure_days",
    "plan_basic", "plan_family", "plan_pro",
    "refund_share_90d", "tickets_30d", "cancel_mentions_30d",
    "median_resolution_h_90d", "has_ticket_90d",
]
LOCKBOX_START = "2026-04-01"   # final holdout: touched once, at the very end (Chapter 4)
