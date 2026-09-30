"""The churn model selected in Chapter 4, reusable by later scripts."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .cache import modeling_table
from .modeling import FINAL_FEATURES, LOCKBOX_START

FINAL_PARAMS = {"learning_rate": 0.05, "max_leaf_nodes": 7, "l2_regularization": 5.0, "max_iter": 300}


def masks(panel: pd.DataFrame):
    dev = (panel.snapshot_date <= pd.Timestamp(LOCKBOX_START) - pd.Timedelta(days=30)).to_numpy()
    box = (panel.snapshot_date >= LOCKBOX_START).to_numpy()
    return dev, box


def fit_final():
    """Return (tables, panel, X, model, dev_mask, lockbox_mask, lockbox_probabilities)."""
    tables, panel, X = modeling_table()
    dev, box = masks(panel)
    model = HistGradientBoostingClassifier(random_state=0, **FINAL_PARAMS)
    model.fit(X.loc[dev, FINAL_FEATURES], panel.loc[dev, "churned_30d"])
    p = model.predict_proba(X.loc[box, FINAL_FEATURES])[:, 1]
    return tables, panel, X, model, dev, box, p
