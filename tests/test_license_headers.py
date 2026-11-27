# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Every Python source file carries the Apache-2.0 license header."""

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = sorted(
    p for d in ("src", "tests", "tools", "examples") for p in (ROOT / d).rglob("*.py")
)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_license_header(path):
    head = path.read_text(encoding="utf-8")[:1200]
    assert head.startswith(("# Copyright", "#!")), "header must come first"
    assert "Copyright 2026 Google LLC" in head
    assert "Licensed under the Apache License, Version 2.0" in head
