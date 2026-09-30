"""Chapter 4: auditing the churn model for uneven errors across age groups.

Age is deliberately NOT a model feature (context constraint), but it is
recorded, so we can check whether the model's errors and the campaign it
drives fall unevenly on age groups. Unknown birth years (sentinel 1900) form
their own group rather than being silently dropped.

    python chapters/ch04/08_fairness_audit.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from apa import plotting
from apa.final_model import fit_final

tables, panel, X, model, dev, box, p = fit_final()
L = panel.loc[box, ["account_id", "snapshot_date", "churned_30d"]].reset_index(drop=True)
L["p"] = p
by = tables["accounts"].set_index("account_id")["birth_year"].replace(1900, np.nan)
age = 2026 - L.account_id.map(by)
L["age_band"] = pd.cut(age, [0, 29, 44, 59, 120], labels=["18-29", "30-44", "45-59", "60+"]).astype(str)
L.loc[age.isna(), "age_band"] = "unknown"

k = int(0.10 * len(L))                              # the campaign contacts the top 10% by risk
L["contacted"] = L.p.rank(ascending=False, method="first") <= k
rows = []
for g, d in L.groupby("age_band"):
    y, c = d.churned_30d, d.contacted
    rows.append({"age_band": g, "n": len(d), "churn_rate": y.mean(), "mean_pred": d.p.mean(),
                 "auc": roc_auc_score(y, d.p) if y.nunique() > 1 else np.nan,
                 "contact_rate": c.mean(),
                 "recall (churners contacted)": c[y == 1].mean(),
                 "false_contact_rate": c[y == 0].mean()})
res = pd.DataFrame(rows).set_index("age_band").loc[["18-29", "30-44", "45-59", "60+", "unknown"]]
print(res.round(3).to_string())

fig, ax = plt.subplots(figsize=(4.8, 2.8))
x = np.arange(len(res))
w = 0.38
ax.bar(x - w / 2, res["recall (churners contacted)"] * 100, w, color="0.35", edgecolor="black", label="churners reached (recall)")
ax.bar(x + w / 2, res["false_contact_rate"] * 100, w, color="white", edgecolor="black", hatch="///", label="non-churners contacted")
ax.set_xticks(x, res.index)
ax.set_ylabel("% of group")
ax.set_title("Top-10% campaign: who gets reached, by age band")
ax.legend(frameon=False, fontsize=7)
plotting.save(fig, "ch04", "ch04_fairness_by_age")
