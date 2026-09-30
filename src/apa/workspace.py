"""Ready-made agent workspaces for the retention data."""

from __future__ import annotations

from pathlib import Path

from .agent import AuditTrail, python_tool
from .sandbox import PythonSandbox

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "retention"
TABLES = ["accounts", "events", "tickets", "releases", "competitor_promos",
          "retention_offers", "cancellations"]

SETUP = f"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 120); pd.set_option("display.max_columns", 20)
_DATA = r"{DATA}"
""" + "\n".join(f'{t} = pd.read_parquet(_DATA + "/{t}.parquet")' for t in TABLES)

TABLES_NOTE = ("DataFrames already loaded: " + ", ".join(TABLES) + ". "
               "Project helpers are importable: `from apa.data.snapshots import build_snapshot, "
               "build_panel, clean_events` (build_snapshot(tables_dict, date) returns eligible "
               "accounts with the churned_30d label).")


def retention_workspace(run_name: str):
    """Return (sandbox, tool, audit) for one agent run, logging to outputs/runs/."""
    work = ROOT / "outputs" / "runs" / run_name
    if work.exists():
        for f in work.glob("_cell_*.py"):
            f.unlink()
        log = work / "audit.jsonl"
        if log.exists():
            log.unlink()
    sandbox = PythonSandbox(work, setup_code=SETUP)
    audit = AuditTrail(work / "audit.jsonl")
    return sandbox, python_tool(sandbox, TABLES_NOTE), audit
