"""Load a versioned task context (Chapter 2) and render it for a prompt."""

from __future__ import annotations

from pathlib import Path

import yaml

CONTEXT_DIR = Path(__file__).resolve().parents[2] / "context"


def load_context(name: str = "retention") -> dict:
    return yaml.safe_load((CONTEXT_DIR / f"{name}.yaml").read_text())


def render(ctx: dict, layers: tuple[str, ...] = ("structural", "semantic", "constraints")) -> str:
    """Render the chosen layers as Markdown. Leaving layers out is how the
    book demonstrates 'context starvation'."""
    lines = [f"# Task context (v{ctx.get('version', '?')})", "", f"**Goal:** {ctx['goal'].strip()}", ""]
    if "structural" in layers:
        s = ctx["structural"]
        lines += ["## Structural context", f"- Data: {s['data_location']}"]
        lines += [f"- Table `{k}`: {v}" for k, v in s["tables"].items()]
        lines += [f"- Column `{k}`: {v}" for k, v in s["key_columns"].items()]
        lines.append("")
    if "semantic" in layers:
        lines += ["## Semantic context"] + [f"- {x}" for x in ctx["semantic"]] + [""]
    if "constraints" in layers:
        lines += ["## Constraint context"] + [f"- {x}" for x in ctx["constraints"]] + [""]
    return "\n".join(lines)
