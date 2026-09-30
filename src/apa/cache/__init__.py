"""Tiny on-disk cache for the modeling panel (feature computation takes ~a minute)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..data.snapshots import build_panel, load
from ..modeling import CANONICAL_SPECS, feature_matrix

CACHE = Path(__file__).resolve().parents[3] / "outputs" / "cache"


def modeling_table(start: str = "2025-04-01", end: str = "2026-05-01", refresh: bool = False):
    """Return (tables, panel, X) for monthly snapshots, cached as parquet."""
    tables = load()
    p_path, x_path = CACHE / f"panel_{start}_{end}.parquet", CACHE / f"X_{start}_{end}.parquet"
    if p_path.exists() and x_path.exists() and not refresh:
        return tables, pd.read_parquet(p_path), pd.read_parquet(x_path)
    panel = build_panel(tables, start, end)
    X = feature_matrix(tables, panel, CANONICAL_SPECS)
    CACHE.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(p_path)
    X.to_parquet(x_path)
    return tables, panel, X
