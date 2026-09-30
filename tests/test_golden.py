import importlib.util
from pathlib import Path

import pandas as pd


def _load(name):
    path = Path(__file__).resolve().parents[1] / "chapters" / "ch02" / "02_rolling_churn_rate.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rolling_churn_rate_matches_golden_answer():
    m = _load("ch02_rolling")
    got = m.rolling_churn_rate(m.golden_last_action, pd.DatetimeIndex(["2026-03-31"])).iloc[0]
    assert abs(got - 1 / 3) < 1e-12
