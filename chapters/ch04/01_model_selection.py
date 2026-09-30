"""Chapter 4: agent-assisted model selection, with a lockbox the agent never sees.

The agent compares candidate models and tunes one. Its first attempt uses
shuffled k-fold cross-validation (a very common default). The project's harness
rejects that, and the agent redoes the comparison with rolling-origin folds.
Then, and only then, the chosen configuration is scored once on the lockbox
(snapshots from 2026-04-01), which neither the agent nor we looked at before.

    python chapters/ch04/01_model_selection.py
"""
import json

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apa.agent import Agent
from apa.cache import modeling_table
from apa.context import load_context, render
from apa.harness import print_checks, verify_model_artifact
from apa.llm import get_client
from apa.modeling import BANNED, FINAL_FEATURES, LOCKBOX_START
from apa.workspace import retention_workspace

TASK = f"""Select and tune a churn model.
- Use `from apa.cache import modeling_table` -> (tables, panel, X) and the columns in
  `apa.modeling.FINAL_FEATURES`. Label: panel.churned_30d.
- Do NOT use snapshots on or after {LOCKBOX_START}; they are a sealed final holdout.
- Compare a linear baseline with tree ensembles, tune the most promising one modestly,
  and report the uncertainty of your estimates, not only point values.
- Before you finish, run `apa.harness.verify_model_artifact` on your evaluation setup.
- Save your choice to selection.json as {{"model", "params", "rolling_auc", "rolling_auc_sd", "n_configs_tried"}}."""

sandbox, tool, audit = retention_workspace("ch04_model_selection")
agent = Agent(get_client(fixture="ch04_model_selection"),
              "You are an ML engineer. Follow AGENTS.md rules for this repository.", [tool], audit=audit)
agent.run(render(load_context()) + "\n\n" + TASK)

# ---- the human step: open the lockbox exactly once --------------------------
choice = json.loads((sandbox.workspace / "selection.json").read_text())
print("\nAgent's choice:", choice)
_, panel, X = modeling_table()
dev = (panel.snapshot_date <= pd.Timestamp(LOCKBOX_START) - pd.Timedelta(days=30)).to_numpy()
box = (panel.snapshot_date >= LOCKBOX_START).to_numpy()
make = {"logistic": lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": lambda p: RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0)}
name = choice["model"]
model = make[name](choice["params"]) if name in make else \
    HistGradientBoostingClassifier(random_state=0, **choice["params"])
model.fit(X.loc[dev, FINAL_FEATURES], panel.loc[dev, "churned_30d"])
print(f"\nLockbox evaluation ({box.sum():,} rows, snapshots {LOCKBOX_START} and 2026-05-01):")
checks = verify_model_artifact(model, X.loc[dev, FINAL_FEATURES], X.loc[box, FINAL_FEATURES],
                               panel.loc[box, "churned_30d"], BANNED, panel[dev], panel[box],
                               raise_on_fail=False)
print_checks(checks)
auc = next(c.value for c in checks if c.name == "auc_reported")
print(f"\nRolling-origin estimate {choice['rolling_auc']:.3f} +/- {choice['rolling_auc_sd']:.3f}; lockbox {auc:.3f}")
audit.decide("churn_model_v1", "accepted" if all(c.passed for c in checks) else "needs_review",
             "lockbox evaluation", by="analyst")
