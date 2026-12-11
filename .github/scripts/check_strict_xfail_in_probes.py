# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fail when a strict xfail can run outside the probe CI job.

A strict xfail turns red the moment torch-spyre fixes the op it tracks, so outside the
probe job (`probe and not upstream`) it breaks integration runs triggered by torch-spyre
PRs. Strict xfails therefore live only in tests/probes/ modules marked `probe`, the
upstream allow-list carries none, and pytest's `xfail_strict` ini option stays unset.

Stdlib only, so it runs in prek's CI stage without the project venv.

Usage:
    python3 .github/scripts/check_strict_xfail_in_probes.py [REPO_ROOT]
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

PROBES_DIR = Path("tests/probes")
UPSTREAM_YAML = Path("tests/plugin/spyre_testing_plugin/upstream_tests.yaml")
INI_FILES = ("pytest.ini", "tox.ini", "setup.cfg")


def _python_files(root: Path) -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "*.py"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return [Path(p) for p in out.splitlines()]
    except (OSError, subprocess.CalledProcessError):
        return [p.relative_to(root) for p in root.rglob("*.py") if ".venv" not in p.parts]


def _is_mark(node: ast.expr, name: str) -> bool:
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and node.attr == name


def _strict_xfail_lines(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_mark(node.func, "xfail"):
            for kw in node.keywords:
                if kw.arg == "strict" and not (
                    isinstance(kw.value, ast.Constant) and kw.value.value is False
                ):
                    lines.append(node.lineno)
    return lines


def _module_marked_probe(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            marks = (
                node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            )
            return any(_is_mark(m, "probe") for m in marks) and not any(
                _is_mark(m, "upstream") for m in marks
            )
    return False


def check(root: Path) -> list[str]:
    errors = []
    for rel in _python_files(root):
        path = root / rel
        try:
            tree = ast.parse(path.read_text(), filename=str(rel))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        lines = _strict_xfail_lines(tree)
        if not lines:
            continue
        if not rel.is_relative_to(PROBES_DIR):
            where = f"outside {PROBES_DIR}/; move the test there"
        elif not _module_marked_probe(tree):
            where = "in a module without `pytestmark = pytest.mark.probe`"
        else:
            continue
        errors += [f"{rel}:{n}: strict xfail {where}" for n in lines]

    yaml = root / UPSTREAM_YAML
    if yaml.exists():
        for n, line in enumerate(yaml.read_text().splitlines(), 1):
            if re.search(r"\bxfail_strict\b", line.split("#", 1)[0]):
                errors.append(f"{UPSTREAM_YAML}:{n}: upstream tests never run in the probe job")

    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        ini = tomllib.loads(pyproject.read_text()).get("tool", {}).get("pytest", {})
        if "xfail_strict" in ini.get("ini_options", {}):
            errors.append("pyproject.toml: [tool.pytest.ini_options] sets xfail_strict")
    for name in INI_FILES:
        f = root / name
        if f.exists() and re.search(r"^\s*xfail_strict\s*=", f.read_text(), re.M):
            errors.append(f"{name}: sets xfail_strict")
    return errors


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    errors = check(root)
    for e in errors:
        print(e)
    if errors:
        print(
            "\nStrict xfails may only run in the probe CI job: put them in a "
            f"{PROBES_DIR}/ module with `pytestmark = pytest.mark.probe`."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
