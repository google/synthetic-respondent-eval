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
"""Generates deterministic synthetic example files under examples/ from tests/synth.py."""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from synthetic_respondent_eval import catalog, data  # noqa: E402
from tests import synth  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent


def main() -> None:
  preds, profile = synth.make_study(seed=1, n_users=18, twin="noisy", noise=0.25)
  norm_preds = data.normalize_predictions(preds)
  cat = catalog.propose_catalog(norm_preds, profile)

  preds.to_csv(OUT_DIR / "predictions.csv", index=False)
  profile.to_csv(OUT_DIR / "profile.csv", index=False)
  cat.to_csv(OUT_DIR / "questions_catalog.csv", index=False)
  (OUT_DIR / "rq_specs.json").write_text(
      json.dumps(synth.rq_specs(), indent=2) + "\n", encoding="utf-8")
  (OUT_DIR / "stance_coding.json").write_text(
      json.dumps(synth.coding_spec(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
  main()
