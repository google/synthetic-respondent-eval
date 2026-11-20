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

"""Tests for slice_metrics."""

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import slice_metrics
from synthetic_respondent_eval import validity_test_frames

_CFG = baseline_skill_metrics.BootstrapConfig(num_resamples=50)
_PCFG = persona_level_frames.BootstrapConfig(num_resamples=50)

_AB_DESC = (
    "[single] The question was: \"When viewing UI Copy Variant {v} ('{copy}'),"
    ' how comfortable are you? (1 = Not at all, 5 = Extremely)". Question'
    " type: Single-select (Likert scale, 1 to 5 scale)."
)


def _with_accuracy(df):
  df = df.copy()
  df["individual_accuracy"] = (
      1.0 - (df["predicted_numeric"] - df["ground_truth_numeric"]).abs() / 4.0
  )
  return df


def _ab_frame(twin_effect, n=60, seed=0):
  rng = np.random.default_rng(seed)
  rows = []
  for u in range(n):
    base = float(rng.integers(1, 4))
    for v, copy, shift in (("1", "old copy", 0.0), ("2", "new copy", 1.0)):
      gt = min(5.0, base + shift)
      pred = min(5.0, base + (twin_effect if v == "2" else 0.0))
      rows.append({
          "iteration_id": 1,
          "user_id": f"u{u:03d}",
          "study_id": "STUDY_BPA",
          "data_id": f"u{u:03d}_v{v}",
          "data_description": _AB_DESC.format(v=v, copy=copy),
          "data_type": "Survey response",
          "question_type": "likert_ordinal",
          "ground_truth_point": str(int(gt)),
          "ground_truth_numeric": gt,
          "predicted_numeric": pred,
          "predicted_response_text": str(int(pred)),
      })
  return _with_accuracy(pd.DataFrame(rows))


class AttributeSliceTest(absltest.TestCase):

  def test_levels_and_small_level_pooling(self):
    df = _with_accuracy(
        validity_test_frames.likert_frame(
            n_users=60, twin_fn=lambda y, rng: y + rng.normal(scale=0.7)
        )
    )
    users = sorted(df["user_id"].unique())
    attrs = pd.DataFrame(
        {"Country of Residence": ["US"] * 30 + ["IN"] * 25 + ["BR"] * 5},
        index=users,
    )
    rep = slice_metrics.attribute_slice_report(df, attrs, cfg=_CFG)
    market = rep[rep["slice_type"] == "market"]
    self.assertEqual(set(market["slice_value"]), {"US", "IN", "other"})
    skill = market[
        (market["metric"] == "skill_vs_population")
        & (market["question_type"] == "all_closed")
    ]
    self.assertLen(skill, 3)
    us = skill[skill["slice_value"] == "US"].iloc[0]
    self.assertEqual(us["n_personas"], 30)
    self.assertLessEqual(us["ci_low"], us["estimate"] + 1e-9)


class ItemSliceTest(absltest.TestCase):

  def test_concept_items_are_sliced(self):
    self.assertTrue(
        slice_metrics.is_concept_item("When viewing UI Copy Variant 1 ('x')")
    )
    self.assertFalse(slice_metrics.is_concept_item("How satisfied are you?"))
    df = pd.concat(
        [
            _ab_frame(1.0),
            _with_accuracy(validity_test_frames.likert_frame(n_users=60)),
        ],
        ignore_index=True,
    )
    rep = slice_metrics.item_slice_report(df, cfg=_CFG)
    vals = set(rep.loc[rep["slice_type"] == "item_slice", "slice_value"])
    self.assertEqual(
        vals, {slice_metrics.ITEM_SLICE_CONCEPT, slice_metrics.ITEM_SLICE_OTHER}
    )
    dup = rep[rep["slice_type"] == "profile_duplicates"]
    self.assertIn(
        slice_metrics.PROFILE_DUP_EXCLUDED_HIGH, set(dup["slice_value"])
    )

  def test_profile_duplicate_mapping(self):
    f = slice_metrics.profile_duplicate_item
    self.assertEqual(
        f(
            '[single] The question was: "Which of the following best describes'
            ' your experience with the partner program?"'
        ),
        "partner_program_status",
    )
    self.assertEqual(
        f("Over the past 12 months, how many brand deals did you accept?"),
        "deal_count_12m",
    )
    self.assertIsNone(
        f(
            "Over the past 12 months, out of all the brand deals"
            " you've accepted, how many brand deals did you accept"
            " from brand partners you are excited about?"
        )
    )
    grid = "which deal type best describes your activity on each platform?"
    self.assertIsNone(f(grid))
    self.assertEqual(f(grid, ("high", "medium")), "platform_deal_grid")


class AbVariantTest(absltest.TestCase):

  def test_variant_key_masks_copy(self):
    k1 = slice_metrics.variant_key(_AB_DESC.format(v="1", copy="a"))
    k2 = slice_metrics.variant_key(_AB_DESC.format(v="2", copy="b b"))
    assert k1 is not None and k2 is not None
    self.assertEqual(k1[0], k2[0])
    self.assertEqual((k1[1], k2[1]), ("1", "2"))
    self.assertIsNone(slice_metrics.variant_key("no variant here"))

  def test_twin_that_misses_the_effect(self):
    good = slice_metrics.ab_variant_report(_ab_frame(1.0), _PCFG)
    flat = slice_metrics.ab_variant_report(_ab_frame(0.0), _PCFG)
    g = good[good["ab_id"] != "ALL"].set_index("metric")
    f = flat[flat["ab_id"] != "ALL"].set_index("metric")
    self.assertGreater(g.loc["human_effect", "estimate"], 0.1)
    self.assertAlmostEqual(g.loc["effect_gap", "estimate"], 0.0, places=6)
    self.assertAlmostEqual(f.loc["twin_effect", "estimate"], 0.0)
    self.assertEqual(f.loc["sign_agreement", "estimate"], 0.0)


class AmbiguityAndCostTest(absltest.TestCase):

  def test_ambiguity_report_runs(self):
    df = _with_accuracy(
        validity_test_frames.likert_frame(
            n_users=40,
            n_iterations=3,
            twin_fn=lambda y, rng: y + rng.normal(scale=1.0),
        )
    )
    per_q, summ = slice_metrics.ambiguity_flag_report(df, num_resamples=50)
    self.assertNotEmpty(per_q)
    self.assertEqual(
        set(summ["outcome"]), {"human_spread", "tvd", "twin_error"}
    )
    self.assertTrue(per_q["ambiguity_flag"].any())

  def test_cost_table_labels_estimates(self):
    df = validity_test_frames.likert_frame(n_users=10, n_iterations=2)
    df["prompt_payload"] = [
        {"system_instruction": "s" * 400, "user_prompt": "u" * 3600}
    ] * len(df)
    df["raw_response_json"] = "r" * 400
    cost = slice_metrics.cost_time_table(df).set_index("item")
    self.assertAlmostEqual(cost.loc["input_tokens", "value"], len(df) * 1000)
    self.assertTrue(cost.loc["twin_run_cost", "estimate"])
    self.assertFalse(cost.loc["prediction_calls", "estimate"])
    self.assertEqual(cost.loc["real_wave_cost", "value"], 3750.0)


if __name__ == "__main__":
  absltest.main()
