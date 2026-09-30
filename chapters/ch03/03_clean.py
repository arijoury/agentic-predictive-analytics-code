"""Chapter 3: apply the signed-off data-quality decisions, and log each one.

Every repair is a decision with an owner; this script applies them and prints
a before/after count for each, which is the part a reviewer actually checks.

    python chapters/ch03/03_clean.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from apa.data.snapshots import load

T = load()
acc, ev = T["accounts"].copy(), T["events"].copy()
log = []


def record(step, before, after, decision):
    log.append({"step": step, "rows_before": int(before), "rows_after": int(after), "decision": decision})
    print(f"{step:<34} {before:>9,} -> {after:>9,}   {decision}")


# 1. grain: one row per event. Assert it, fix it, assert again.
n = len(ev)
ev = ev.drop_duplicates()
assert ev["event_id"].is_unique, "grain violated: event_id must be unique after de-duplication"
record("de-duplicate retry-bug rows", n, len(ev), "drop exact duplicates (owner: data eng)")

# 2. corrupt timestamps: flag, exclude from time-based work, never impute
n = len(ev)
corrupt = ev["event_ts"].isna()
flagged = ev.loc[corrupt, "account_id"].unique()
ev = ev[~corrupt]
record("exclude null event_ts", n, len(ev), f"exclude; flag {len(flagged):,} affected accounts")

# 3. sentinel: birth_year 1900 means unknown
n_sent = int((acc["birth_year"] == 1900).sum())
acc["birth_year"] = acc["birth_year"].replace(1900, np.nan)
record("birth_year 1900 -> missing", n_sent, int(acc["birth_year"].isna().sum()), "sentinel to NaN")

# 4. impossible values: signup after extraction
extraction = pd.Timestamp("2026-06-30")
bad = acc["created_at"] > extraction
acc.loc[bad, "created_at"] = pd.NaT
record("created_at after extraction", int(bad.sum()), int(acc["created_at"].isna().sum()),
       "set to unknown; tenure features skip these accounts")

# 5. banned columns never leave this step
acc = acc.drop(columns=["account_status", "lifetime_revenue"])
record("drop extraction-time columns", 2, 0, "account_status, lifetime_revenue removed")

acc["flag_corrupt_ts_cohort"] = acc["account_id"].isin(flagged)
out = Path("outputs/runs/ch03_clean")
out.mkdir(parents=True, exist_ok=True)
(out / "cleaning_log.json").write_text(json.dumps(log, indent=2))
print(f"\nNE share of flagged accounts: {acc.loc[acc.flag_corrupt_ts_cohort, 'billing_region'].eq('NE').mean():.0%}")
print(f"cleaning log written to {out / 'cleaning_log.json'}")
