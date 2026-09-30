"""Chapter 3: the exploratory views a human should actually look at.

(a) signed amounts: refunds are a mirror image, not noise
(b) null timestamps by week and region: one cohort, not random missingness
(c) region_code null share by month: a schema migration, not a defect
(d) billable actions per account per week: the scale of 'normal' usage

    python chapters/ch03/06_eda_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apa import plotting
from apa.data.snapshots import load

T = load()
ev = T["events"].drop_duplicates()

# approximate time for null-timestamp rows from neighbouring (time-ordered) ids
known = ev.dropna(subset=["event_ts"]).set_index("event_id")["event_ts"].sort_index()
pos = np.clip(np.searchsorted(known.index.to_numpy(), ev["event_id"].to_numpy()), 0, len(known) - 1)
ev["approx_ts"] = ev["event_ts"].fillna(pd.Series(known.iloc[pos].to_numpy(), index=ev.index))
ev = ev.merge(T["accounts"][["account_id", "billing_region"]], on="account_id")

fig, axes = plt.subplots(2, 2, figsize=(4.8, 4.2))
a, b, c, d = axes.ravel()

a.hist(ev["amt"], bins=60, color="0.5", edgecolor="black", lw=0.3)
a.set_title("(a) events.amt", loc="left")
a.set_xlabel("amount (EUR)")
a.text(-7.5, a.get_ylim()[1] * 0.8, "refunds\n6.1%", fontsize=7)

w = ev[(ev.approx_ts >= "2026-03-01") & (ev.approx_ts < "2026-06-01")]
share = w.groupby([w.approx_ts.dt.to_period("W").dt.start_time, "billing_region"])["event_ts"] \
    .apply(lambda s: s.isna().mean()).unstack() * 100
for i, r in enumerate(["NE", "SE", "MW", "W"]):
    b.plot(share.index, share[r], color="black" if r == "NE" else plotting.GRAYS[i],
           ls=plotting.LINESTYLES[i], lw=1.4 if r == "NE" else 0.9, label=r)
b.set_title("(b) null event_ts, % by week", loc="left")
b.legend(frameon=False, fontsize=6.5, ncol=2)
b.tick_params(axis="x", labelrotation=45, labelsize=6.5)

m = ev.dropna(subset=["event_ts"])
rc = m.groupby(m.event_ts.dt.to_period("M").dt.start_time)["region_code"].apply(lambda s: s.isna().mean()) * 100
c.step(rc.index, rc.values, where="mid", color="black")
c.axvline(pd.Timestamp("2026-03-01"), ls=":", color="0.4")
c.set_title("(c) region_code null, % by month", loc="left")
c.text(pd.Timestamp("2025-06-01"), 50, "schema migration\n2026-03-01 ->", fontsize=6.5)
c.tick_params(axis="x", labelrotation=45, labelsize=6.5)

wk = m[m.event_type == "billable_action"].groupby(["account_id", m.event_ts.dt.to_period("W")]).size()
d.hist(wk.clip(upper=12), bins=np.arange(0.5, 13.5), color="0.5", edgecolor="black", lw=0.3)
d.set_title("(d) actions per active account-week", loc="left")
d.set_xlabel("billable actions (12 = 12+)")

fig.tight_layout()
plotting.save(fig, "ch03", "ch03_eda_panel_retention")
