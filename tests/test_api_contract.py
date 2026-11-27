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
"""The public module layout from SPEC.md exists and imports cleanly."""

import importlib

import pytest

MODULES = {
    "data": ["Item", "normalize_predictions", "encode_items", "load_coded_labels"],
    "catalog": ["propose_catalog", "load_catalog", "split_by_role"],
    "specs": ["load_rq_specs", "load_coding_specs", "coded_item_description"],
    "metrics": ["compute_key_metrics", "zero_shot_lift"],
    "parity": ["grade_rqs", "grade_views", "RespondentView", "DistributionView"],
    "prereg": ["Ledger", "check_inputs", "write_lock", "lock_differences", "status_text"],
    "coding": ["run_coding", "agreement", "cohen_kappa"],
    "forecast": ["run_forecast", "build_prompt", "parse_sample"],
    "llm": ["load_backend", "FunctionBackend", "CachingBackend"],
    "report": ["write_scorecard"],
    "cli": ["main", "build_parser"],
}


@pytest.mark.parametrize("name", sorted(MODULES))
def test_module_exports(name):
  mod = importlib.import_module(f"synthetic_respondent_eval.{name}")
  for attr in MODULES[name]:
    assert hasattr(mod, attr), f"{name}.{attr} missing"


def test_cli_lists_all_commands():
  from synthetic_respondent_eval import cli
  parser = cli.build_parser()
  sub = next(a for a in parser._actions if a.dest == "command")
  assert set(sub.choices) == set(cli.COMMANDS)
