"""Feature specifications, point-in-time computation, and the verification gate.

Design choice (Chapter 3): the agent does not write free-form feature code.
It proposes features in a small, declarative spec language. Our code turns a
spec into a column, and because *our* code computes the window, the prediction
point rule is enforced by construction. The agent's creativity goes into which
features to propose and why; the risky part (time windows) is not its job.

A spec looks like this (JSON)::

    {"name": "refund_share_30d", "table": "events", "column": "amt",
     "agg": "share_negative", "window_days": 30, "offset_days": 0,
     "filter": null, "rationale": "...", "causal_tag": "symptom",
     "reads_after_cutoff": false}

``offset_days`` shifts the window end relative to the snapshot. Anything > 0
reads data from after the prediction point, which is leakage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AGGS = ["count", "sum", "mean", "share_negative", "days_since_last", "nunique",
        "median", "static", "tenure_days", "text_contains"]

FEATURE_SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "features": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "table": {"type": "string", "enum": ["accounts", "events", "tickets",
                                                          "retention_offers", "cancellations"]},
                    "column": {"type": "string"},
                    "agg": {"type": "string", "enum": AGGS},
                    "window_days": {"type": "integer"},
                    "offset_days": {"type": "integer"},
                    "filter": {"type": ["string", "null"],
                               "description": "optional pandas query on the table"},
                    "keyword": {"type": ["string", "null"],
                                "description": "only for agg=text_contains"},
                    "rationale": {"type": "string"},
                    "causal_tag": {"type": "string", "enum": ["lever", "symptom", "context", "unknown"]},
                    "reads_after_cutoff": {"type": "boolean"},
                },
                "required": ["name", "table", "column", "agg", "window_days", "offset_days",
                             "filter", "keyword", "rationale", "causal_tag", "reads_after_cutoff"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["features"],
    "additionalProperties": False,
}

TIME_COL = {"events": "event_ts", "tickets": "created_at", "retention_offers": "offered_at",
            "cancellations": "cancel_requested_at"}


def spec_hash(spec: dict) -> str:
    return "sha256:" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def compute_feature(spec: dict, tables: dict[str, pd.DataFrame], panel: pd.DataFrame) -> pd.Series:
    """Compute one feature for every (account, snapshot) row of ``panel``."""
    agg, table, col = spec["agg"], spec["table"], spec["column"]
    if agg == "static":
        m = tables["accounts"].set_index("account_id")[col]
        return panel["account_id"].map(m)
    if agg == "tenure_days":
        created = tables["accounts"].set_index("account_id")["created_at"]
        return (panel["snapshot_date"] - panel["account_id"].map(created)).dt.days

    df = tables[table]
    if spec.get("filter"):
        df = df.query(spec["filter"])
    tcol = TIME_COL[table]
    out = pd.Series(np.nan, index=panel.index, dtype=float)
    for snap, rows in panel.groupby("snapshot_date"):
        end = snap + pd.Timedelta(days=spec.get("offset_days", 0))
        start = end - pd.Timedelta(days=spec["window_days"])
        w = df[(df[tcol] >= start) & (df[tcol] < end)]
        g = w.groupby("account_id")[col]
        if agg == "count":
            vals = g.size()
        elif agg == "sum":
            vals = g.sum()
        elif agg == "mean":
            vals = g.mean()
        elif agg == "median":
            vals = g.median()
        elif agg == "nunique":
            vals = g.nunique()
        elif agg == "share_negative":
            vals = g.apply(lambda s: (s < 0).mean())
        elif agg == "days_since_last":
            vals = (end - w.groupby("account_id")[tcol].max()).dt.days
        elif agg == "text_contains":
            kw = spec.get("keyword") or "cancel"
            vals = g.apply(lambda s: s.str.contains(kw, case=False).sum())
        else:
            raise ValueError(agg)
        mapped = rows["account_id"].map(vals)
        if agg in {"count", "sum", "nunique", "text_contains"}:
            mapped = mapped.fillna(0)
        out.loc[rows.index] = mapped.astype(float)
    return out


@dataclass
class GateResult:
    feature: str
    passed: bool
    reasons: list[str]
    missing_share: float
    single_feature_auc: float | None


def validate_feature(spec: dict, values: pd.Series, y: pd.Series,
                     banned: list[str], max_missing: float = 0.5,
                     max_single_auc: float = 0.95) -> GateResult:
    reasons: list[str] = []
    qualified = f"{spec['table']}.{spec['column']}"
    if qualified in banned or f"{spec['table']}.*" in banned:
        reasons.append(f"uses banned column {qualified}")
    if spec.get("offset_days", 0) > 0:
        reasons.append("reads data after the prediction cutoff")
        if not spec.get("reads_after_cutoff"):
            reasons.append("self-check was wrong: spec claimed reads_after_cutoff=false")
    miss = float(values.isna().mean())
    if miss > max_missing:
        reasons.append(f"{miss:.0%} missing")
    auc = None
    num = pd.to_numeric(values, errors="coerce")
    if num.notna().sum() > 50 and num.nunique() > 1:
        ok = num.notna()
        a = roc_auc_score(y[ok], num[ok])
        auc = max(a, 1 - a)
        if auc > max_single_auc:
            reasons.append(f"single-feature AUC {auc:.3f}: suspiciously close to the label")
    elif values.nunique(dropna=True) <= 1:
        reasons.append("constant")
    return GateResult(spec["name"], not reasons, reasons, round(miss, 4),
                      None if auc is None else round(auc, 4))


@dataclass
class ProvenanceRecord:
    feature_name: str
    source_columns: list[str]
    transformation: dict
    code_hash: str
    temporal_validity: str
    leakage_status: str
    causal_tag: str
    generated_by: dict
    owner_signoff: dict | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


def provenance(spec: dict, gate: GateResult, generated_by: dict) -> ProvenanceRecord:
    return ProvenanceRecord(
        feature_name=spec["name"],
        source_columns=[f"{spec['table']}.{spec['column']}"],
        transformation={k: spec.get(k) for k in ("agg", "window_days", "offset_days", "filter")},
        code_hash=spec_hash(spec),
        temporal_validity=("window ends at snapshot_date (exclusive)" if spec.get("offset_days", 0) <= 0
                           else f"reads {spec['offset_days']} days past snapshot"),
        leakage_status="pass" if gate.passed else "fail: " + "; ".join(gate.reasons),
        causal_tag=spec["causal_tag"],
        generated_by=generated_by,
    )
