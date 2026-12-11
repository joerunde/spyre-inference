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

"""Reject strict xfails that would run outside the probe CI job (`probe and not upstream`).

A strict xfail fails the run once torch-spyre fixes what it tracks, so anywhere else it
breaks integration runs triggered by torch-spyre PRs. The check covers every collected
item, before `-m` deselection, so every job's collection rejects the test on the PR
that adds it. Upstream vLLM tests are exempt: their allow-list is the control there.
"""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    collected = list(items)
    result = yield
    default_strict = config.getini("xfail_strict")
    offenders = [
        item.nodeid
        for item in collected
        if not item.get_closest_marker("probe")
        and not item.get_closest_marker("upstream")
        and any(m.kwargs.get("strict", default_strict) for m in item.iter_markers("xfail"))
    ]
    if offenders:
        raise pytest.UsageError(
            "strict xfail outside the probe job; move it to a tests/probes/ module with "
            "`pytestmark = pytest.mark.probe`:\n  " + "\n  ".join(offenders)
        )
    return result
