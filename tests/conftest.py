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
"""Shared pytest fixtures built on tests/synth.py (synthetic data only)."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import synth  # noqa: E402


@pytest.fixture
def study():
  """(predictions, profile) for one noisy synthetic study."""
  return synth.make_study(seed=0, n_users=40, twin="noisy")


@pytest.fixture
def spec_files(tmp_path):
  """Paths to rq_specs.json and stance_coding.json for the synthetic study."""
  rq = tmp_path / "rq_specs.json"
  rq.write_text(json.dumps(synth.rq_specs()), encoding="utf-8")
  cs = tmp_path / "stance_coding.json"
  cs.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")
  return rq, cs
