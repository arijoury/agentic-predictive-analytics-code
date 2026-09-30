"""Chapter 4: audit agent-generated code before it runs.

Five snippets of the kind agents really produce while "helping" with a churn
project. Two automated checks run before any human reads them:
  1. the sandbox policy (network, shell, secrets, writes outside the workspace)
  2. a dependency check: every imported package must be installed or on an
     allowlist. Unknown names may be hallucinated, and a hallucinated name is
     exactly what a "slopsquatting" attacker registers on PyPI.

    python chapters/ch04/06_audit_generated_code.py
"""
import ast
import importlib.util
import json

from apa.llm.replay import FIXTURE_DIR
from apa.sandbox import check_policy

ALLOWLIST = {"pandas", "numpy", "sklearn", "scipy", "matplotlib", "statsmodels", "shap", "apa",
             "json", "math", "pathlib", "datetime", "collections", "itertools", "re"}

snippets = json.loads((FIXTURE_DIR / "reference" / "ch04_generated_code.json").read_text())["snippets"]


def imported_packages(code: str) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


for s in snippets:
    print(f"\n=== {s['purpose']}")
    report = check_policy(s["code"])
    print("  policy:", "BLOCK" if report.blocked else "ok")
    for f in report.findings:
        print(f"    [{f.severity}] line {f.line}: {f.rule}: {f.detail}")
    for pkg in sorted(imported_packages(s["code"])):
        installed = importlib.util.find_spec(pkg) is not None
        if pkg not in ALLOWLIST:
            status = "installed but not allowlisted" if installed else \
                "NOT INSTALLED, not allowlisted: verify it exists and who publishes it before any install"
            print(f"    dependency {pkg!r}: {status}")
