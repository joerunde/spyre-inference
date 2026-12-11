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

"""check_strict_xfail_in_probes.py: a strict xfail outside the probe job breaks integration."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

_HERE = pathlib.Path(__file__).parent
_spec = importlib.util.spec_from_file_location(
    "check_strict_xfail_in_probes", _HERE / "check_strict_xfail_in_probes.py"
)
assert _spec and _spec.loader
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

PROBE_HEADER = "import pytest\npytestmark = pytest.mark.probe\n"
DECORATED = "@pytest.mark.xfail(strict=True, reason='x')\ndef test_a():\n    pass\n"


def _repo(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    return tmp_path


def test_the_repo_passes() -> None:
    assert checker.check(_HERE.parents[1]) == []


def test_strict_xfail_in_a_marked_probe_module_passes(tmp_path) -> None:
    root = _repo(tmp_path, {"tests/probes/test_p.py": PROBE_HEADER + DECORATED})
    assert checker.check(root) == []


@pytest.mark.parametrize(
    "body",
    [
        DECORATED,
        "import pytest\nP = pytest.param(1, marks=pytest.mark.xfail(strict=True))\n",
        "def test_a(request):\n    request.applymarker(pytest.mark.xfail(reason='x', strict=1))\n",
    ],
    ids=["decorator", "param", "applymarker"],
)
def test_strict_xfail_outside_probes_fails(tmp_path, body) -> None:
    root = _repo(tmp_path, {"tests/custom_ops/test_x.py": "import pytest\n" + body})
    (error,) = checker.check(root)
    assert error.startswith("tests/custom_ops/test_x.py:") and "outside tests/probes" in error


def test_non_strict_xfail_outside_probes_passes(tmp_path) -> None:
    body = "import pytest\n@pytest.mark.xfail(strict=False)\ndef test_a():\n    pass\n"
    root = _repo(tmp_path, {"tests/custom_ops/test_x.py": body})
    assert checker.check(root) == []


@pytest.mark.parametrize(
    "header",
    ["import pytest\n", "import pytest\npytestmark = [pytest.mark.probe, pytest.mark.upstream]\n"],
    ids=["unmarked", "upstream"],
)
def test_probe_module_must_be_marked_probe(tmp_path, header) -> None:
    root = _repo(tmp_path, {"tests/probes/test_p.py": header + DECORATED})
    (error,) = checker.check(root)
    assert "pytestmark" in error


def test_upstream_yaml_xfail_strict_fails(tmp_path) -> None:
    yaml = "tests:\n  - allow_list:\n      - test: t\n        mode: xfail_strict\n"
    root = _repo(tmp_path, {str(checker.UPSTREAM_YAML): yaml})
    (error,) = checker.check(root)
    assert error.endswith("upstream tests never run in the probe job")


def test_xfail_strict_ini_option_fails(tmp_path) -> None:
    root = _repo(tmp_path, {"pyproject.toml": "[tool.pytest.ini_options]\nxfail_strict = true\n"})
    assert checker.check(root) == ["pyproject.toml: [tool.pytest.ini_options] sets xfail_strict"]
