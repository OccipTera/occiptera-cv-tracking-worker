"""The worker's modules import each other by their package name.

In a runtime bundle on a user's machine the code is compiled and every module lives in the ``tracking_worker`` package, and its child
scripts are started by importing them: a bare ``from common import ...`` (which works only when a script runs from its own folder)
fails there with ModuleNotFoundError. The first real run on a GPU found it.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "tracking_worker"


def test_no_module_imports_a_sibling_by_its_bare_name():
    siblings = {p.stem for p in PACKAGE.glob("*.py")} - {"__init__"} | {p.name for p in PACKAGE.iterdir() if p.is_dir() and p.name != "__pycache__"}
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            elif isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            offenders += [f"{path.relative_to(PACKAGE)}: {n}" for n in names if n in siblings]
    assert not offenders, "import siblings through the package (tracking_worker.<module>): " + ", ".join(offenders)
