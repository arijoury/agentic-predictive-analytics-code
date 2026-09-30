"""Verification harness (Chapter 2): executable ground truth for model artifacts.

Every check returns a value and a pass/fail, so a failed run tells you what
was measured, not just that something is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass
class Check:
    name: str
    passed: bool
    value: object
    rule: str


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE with equal-frequency bins (robust when positives are rare)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] / len(df) * (g["y"] - g["p"]).abs()).sum())


def verify_model_artifact(
    model, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test,
    banned_features: list[str],
    train_meta: pd.DataFrame, test_meta: pd.DataFrame,
    time_col: str = "snapshot_date", group_col: str = "account_id",
    max_ece: float = 0.02, max_share_importance: float = 0.6,
    raise_on_fail: bool = True,
) -> list[Check]:
    checks: list[Check] = []

    banned = sorted(set(banned_features) & set(X_train.columns))
    checks.append(Check("no_banned_features", not banned, banned,
                        "no banned (leaky or non-compliant) column in the feature matrix"))

    t_train, t_test = train_meta[time_col].max(), test_meta[time_col].min()
    checks.append(Check("temporal_split", t_train < t_test, f"{t_train:%Y-%m-%d} < {t_test:%Y-%m-%d}",
                        "every training snapshot precedes every test snapshot"))

    shared = len(set(train_meta[group_col]) & set(test_meta[group_col]))
    # Accounts legitimately recur over time in a panel; what matters is that the
    # test period is strictly later. We report the overlap so it is a conscious choice.
    checks.append(Check("group_overlap_reported", True, shared,
                        "number of accounts present in both train and test (informational)"))

    p = model.predict_proba(X_test)[:, 1]
    y = np.asarray(y_test)
    base = y.mean()
    brier, brier_ref = brier_score_loss(y, p), brier_score_loss(y, np.full_like(p, base))
    bss = 1 - brier / brier_ref
    checks.append(Check("beats_base_rate", bss > 0, round(bss, 4),
                        "Brier skill score > 0 versus always predicting the base rate"))
    ece = expected_calibration_error(y, p)
    checks.append(Check("calibrated", ece <= max_ece, round(ece, 4),
                        f"expected calibration error <= {max_ece}"))
    citl = p.mean() - base
    checks.append(Check("calibration_in_the_large", abs(citl) <= 0.25 * base, round(citl, 4),
                        "mean prediction within 25% of the observed rate"))
    checks.append(Check("auc_reported", True, round(roc_auc_score(y, p), 4), "ROC AUC (informational)"))

    imp = getattr(model, "feature_importances_", None)
    if imp is not None and np.sum(imp) > 0:
        share = float(np.max(imp) / np.sum(imp))
        checks.append(Check("no_single_dominant_feature", share < max_share_importance,
                            round(share, 3), f"top feature < {max_share_importance:.0%} of importance"))

    failed = [c.name for c in checks if not c.passed]
    if failed and raise_on_fail:
        report = "\n".join(f"  {'PASS' if c.passed else 'FAIL'} {c.name}: {c.value}  ({c.rule})"
                           for c in checks)
        raise AssertionError(f"Ground-truth checks failed: {failed}\n{report}")
    return checks


def print_checks(checks: list[Check]) -> None:
    for c in checks:
        print(f"  {'PASS' if c.passed else 'FAIL'}  {c.name:<28} {c.value!s:<26} {c.rule}")
