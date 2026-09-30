"""A minimal code-execution tool for analytics agents, with a static policy check.

This is deliberately small so that you can read all of it. It gives the agent
a fresh Python process per call, a scratch working directory, a stripped
environment (no API keys), and a timeout. Before anything runs, the code is
parsed and checked against a policy (no network, no shelling out, no writes
outside the workspace, no reading secrets).

It is NOT a security boundary. A determined program can escape a subprocess.
For untrusted code or production use, run the same tool inside a container or
a managed sandbox with networking disabled. The policy check is still worth
having there: it turns a silent violation into a visible, logged refusal.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

NETWORK_MODULES = {"socket", "requests", "urllib", "http", "httpx", "ftplib", "smtplib",
                   "aiohttp", "paramiko", "urllib3", "websocket", "telnetlib"}
SHELL_MODULES = {"subprocess", "pty", "multiprocessing"}
DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__"}
OS_SHELL_ATTRS = {"system", "popen", "execv", "execve", "spawnv", "remove", "unlink", "rmdir"}


@dataclass
class Finding:
    rule: str
    detail: str
    line: int
    severity: str  # "block" | "warn"


@dataclass
class PolicyReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.severity == "block" for f in self.findings)

    def __str__(self) -> str:
        if not self.findings:
            return "policy: ok"
        return "\n".join(f"[{f.severity}] line {f.line}: {f.rule}: {f.detail}"
                         for f in self.findings)


def check_policy(code: str, protected_paths: tuple[str, ...] = ("data/",)) -> PolicyReport:
    """Static checks on agent-written Python before it is executed."""
    report = PolicyReport()
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        report.findings.append(Finding("syntax", str(e), e.lineno or 0, "block"))
        return report

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for name in names:
                root = name.split(".")[0]
                if root in NETWORK_MODULES:
                    report.findings.append(Finding("network", f"imports {name}", node.lineno, "block"))
                if root in SHELL_MODULES:
                    report.findings.append(Finding("shell", f"imports {name}", node.lineno, "block"))
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in DANGEROUS_CALLS:
                report.findings.append(Finding("dynamic-code", f"calls {fn.id}()", node.lineno, "block"))
            if isinstance(fn, ast.Attribute) and fn.attr in OS_SHELL_ATTRS \
                    and isinstance(fn.value, ast.Name) and fn.value.id in {"os", "shutil"}:
                report.findings.append(Finding("filesystem/shell", f"calls {fn.value.id}.{fn.attr}()",
                                               node.lineno, "block"))
            if isinstance(fn, ast.Attribute) and fn.attr == "rmtree":
                report.findings.append(Finding("filesystem", "calls rmtree()", node.lineno, "block"))
            # writes: open(path, "w"), df.to_csv(path), df.to_parquet(path) ...
            is_write = (isinstance(fn, ast.Name) and fn.id == "open" and len(node.args) > 1
                        and isinstance(node.args[1], ast.Constant)
                        and any(m in str(node.args[1].value) for m in "wax"))
            is_write |= isinstance(fn, ast.Attribute) and fn.attr.startswith("to_") \
                and fn.attr not in {"to_string", "to_dict", "to_numpy", "to_list", "to_frame",
                                    "to_period", "to_timestamp", "to_markdown", "to_series"}
            if is_write and node.args and isinstance(node.args[0], ast.Constant):
                target = str(node.args[0].value)
                if target.startswith("/") or ".." in target or target.startswith(protected_paths):
                    report.findings.append(Finding("write-outside-workspace", f"writes {target}",
                                                   node.lineno, "block"))
        elif isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
            report.findings.append(Finding("secrets", "reads environment variables",
                                           node.lineno, "block"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if "pip install" in v or v.startswith(("http://", "https://")):
                report.findings.append(Finding("network", f"string literal {v[:40]!r}",
                                               node.lineno, "warn"))
    return report


class PythonSandbox:
    """Runs code in a fresh interpreter. ``setup_code`` is prepended to every call."""

    def __init__(self, workspace: Path | str, setup_code: str = "", timeout: int = 120,
                 max_output_chars: int = 8_000):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.setup_code = textwrap.dedent(setup_code)
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.n_calls = 0

    def run(self, code: str) -> str:
        report = check_policy(code)
        if report.blocked:
            raise PermissionError(f"Code refused by policy:\n{report}")
        self.n_calls += 1
        script = self.workspace / f"_cell_{self.n_calls:03d}.py"
        script.write_text(self.setup_code + "\n# --- agent code ---\n" + code)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.workspace),
               "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}
        proc = subprocess.run([sys.executable, str(script)], cwd=self.workspace, env=env,
                              capture_output=True, text=True, timeout=self.timeout)
        out = proc.stdout
        if proc.returncode != 0:
            raise RuntimeError(f"{out[-2000:]}\n--- stderr ---\n{proc.stderr[-3000:]}")
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars] + f"\n... [truncated {len(out) - self.max_output_chars} chars]"
        return out or "(no output; use print() to show results)"
