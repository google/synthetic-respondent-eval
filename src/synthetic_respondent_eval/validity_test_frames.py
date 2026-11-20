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

"""Synthetic all_predictions-style frames for validity-extension tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd

LIKERT_DESC = (
    "{q}: How satisfied are you? (1 = Very dissatisfied, 5 = Very satisfied)"
)
CATEGORICAL_DESC = (
    '[single] The question was: "{q}?". Question type: Single-select. The'
    " answer options were: • Alpha • Beta • Gamma"
)
MULTI_DESC = (
    '[multiple] The question was: "{q}?". Question type: Multi-select. The'
    " choices were: • Red • Green • Blue • Yellow"
)

TwinFn = Callable[[float, np.random.Generator], float]


def likert_frame(
    n_users: int = 60,
    n_questions: int = 6,
    n_iterations: int = 2,
    studies: Sequence[str] = ("s1", "s2", "s3"),
    twin_fn: Optional[TwinFn] = None,
    seed: int = 0,
) -> pd.DataFrame:
  """Likert rows; twin answer = twin_fn(human answer, rng), clipped to 1-5.

  Each persona has a latent trait; questions alternate between loading
  positively and negatively on it, so items are correlated across personas.

  Args:
    n_users: Number of personas.
    n_questions: Number of Likert questions (assigned round-robin to studies).
    n_iterations: Monte Carlo iterations (every row held out in each).
    studies: Study ids.
    twin_fn: Maps (human answer, rng) -> twin answer. Default: exact copy.
    seed: RNG seed.

  Returns:
    Predictions frame with the columns baseline_skill_metrics requires.
  """
  rng = np.random.default_rng(seed)
  twin_fn = twin_fn or (lambda y, _: y)
  trait = rng.normal(size=n_users)
  rows: list[dict[str, Any]] = []
  for q in range(n_questions):
    sign = 1.0 if q % 2 == 0 else -1.0
    study = studies[q % len(studies)]
    for u in range(n_users):
      latent = 3.0 + sign * 1.2 * trait[u] + rng.normal(scale=0.5)
      gt = float(np.clip(np.round(latent), 1, 5))
      for it in range(1, n_iterations + 1):
        pred = float(np.clip(np.round(twin_fn(gt, rng)), 1, 5))
        rows.append({
            "iteration_id": it,
            "user_id": f"u{u:03d}",
            "study_id": study,
            "data_id": f"u{u:03d}_q{q}",
            "data_description": LIKERT_DESC.format(q=f"q{q}"),
            "data_type": "Survey response",
            "question_type": "likert_ordinal",
            "ground_truth_point": str(int(gt)),
            "ground_truth_numeric": gt,
            "predicted_numeric": pred,
            "predicted_response_text": str(int(pred)),
        })
  return pd.DataFrame(rows)


def choice_frame(
    n_users: int = 40,
    copy_prob: float = 1.0,
    seed: int = 0,
) -> pd.DataFrame:
  """One categorical and one multi-select question; twin copies w.p.

  copy_prob.
  """
  rng = np.random.default_rng(seed)
  cats = ["Alpha", "Beta", "Gamma"]
  colors = ["Red", "Green", "Blue", "Yellow"]
  rows: list[dict[str, Any]] = []
  for u in range(n_users):
    gt_cat = cats[int(rng.integers(0, 3))]
    pred_cat = (
        gt_cat if rng.random() < copy_prob else cats[int(rng.integers(0, 3))]
    )
    gt_ms = [c for c in colors if rng.random() < 0.5] or ["Red"]
    pred_ms = (
        gt_ms
        if rng.random() < copy_prob
        else [c for c in colors if rng.random() < 0.5] or ["Blue"]
    )
    base = {
        "iteration_id": 1,
        "user_id": f"u{u:03d}",
        "study_id": "s1",
        "data_type": "Survey response",
        "ground_truth_numeric": np.nan,
        "predicted_numeric": np.nan,
    }
    rows.append({
        **base,
        "data_id": f"u{u:03d}_cat",
        "data_description": CATEGORICAL_DESC.format(q="Pick one"),
        "question_type": "categorical_nominal",
        "ground_truth_point": gt_cat,
        "predicted_response_text": pred_cat,
    })
    rows.append({
        **base,
        "data_id": f"u{u:03d}_ms",
        "data_description": MULTI_DESC.format(q="Pick colors"),
        "question_type": "multi_select",
        "ground_truth_point": "; ".join(gt_ms),
        "predicted_response_text": ", ".join(pred_ms),
    })
  return pd.DataFrame(rows)
