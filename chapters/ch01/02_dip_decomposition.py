"""Chapter 1 (sidebar) / Part III preview: what really caused the NE dip?

Only possible because the data is simulated: we rerun the world with each
cause switched off and measure the NE retention change from Q1 to Q2 2026.
Each scenario is averaged over five random seeds, because a single simulated
world is itself a noisy sample. Takes a few minutes.

    python chapters/ch01/02_dip_decomposition.py
"""
import numpy as np

from apa.data.snapshots import build_panel
from apa.data.synth_retention import SimConfig, simulate

SEEDS = [42, 43, 44, 45, 46]
SCENARIOS = {
    "as observed": {},
    "no release bug": {"bug_dissatisfaction_shock": 0.0},
    "no competitor promo": {"beta_price_x_promo": 0.0},
    "no timestamp corruption": {"corrupt_ts_share": 0.0},
    "none of the three": {"bug_dissatisfaction_shock": 0.0, "beta_price_x_promo": 0.0,
                          "corrupt_ts_share": 0.0},
}


def ne_change(cfg: SimConfig) -> float:
    tabs = {k: v for k, v in simulate(cfg).items() if k != "ground_truth"}
    pn = build_panel(tabs, "2026-01-01", "2026-05-01")
    pn = pn[pn.billing_region == "NE"]
    r = 1 - pn.groupby(pn.snapshot_date.dt.quarter)["churned_30d"].mean()
    return (r[2] - r[1]) * 100


print("NE 30-day retention change, Q1 -> Q2 2026 (percentage points), mean over 5 seeds")
for name, kw in SCENARIOS.items():
    vals = np.array([ne_change(SimConfig(seed=s, **kw)) for s in SEEDS])
    print(f"  {name:<26} {vals.mean():+.2f}  (sd {vals.std(ddof=1):.2f})")
