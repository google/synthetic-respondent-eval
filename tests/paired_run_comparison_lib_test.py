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

"""Tests for paired_run_comparison_lib."""

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import paired_run_comparison_lib as prc
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import validity_test_frames

_CFG = prc.PairedConfig(num_resamples=200, seed=0)


def _with_accuracy(df):
  df = df.copy()
  df["individual_accuracy"] = (
      1.0 - (df["predicted_numeric"] - df["ground_truth_numeric"]).abs() / 4.0
  )
  return df


def _runs(noise_ref=1.0, noise_run=0.3):
  ref = _with_accuracy(
      validity_test_frames.likert_frame(
          n_users=60,
          n_iterations=2,
          twin_fn=lambda y, rng: y + rng.normal(scale=noise_ref),
          seed=1,
      )
  )
  run = _with_accuracy(
      validity_test_frames.likert_frame(
          n_users=60,
          n_iterations=2,
          twin_fn=lambda y, rng: y + rng.normal(scale=noise_run),
          seed=1,
      )
  )
  return ref, run


class ItemLevelTest(absltest.TestCase):

  def test_identical_runs_have_zero_difference(self):
    ref, _ = _runs()
    res = prc.item_level_differences({"a": ref, "b": ref.copy()}, _CFG)
    self.assertNotEmpty(res)
    np.testing.assert_allclose(res["difference"].to_numpy(), 0.0, atol=1e-12)

  def test_better_run_has_positive_paired_lift(self):
    ref, run = _runs()
    res = prc.item_level_differences({"ref": ref, "better": run}, _CFG)
    res = res.set_index(["metric", "question_type"])
    acc = res.loc[("accuracy", "likert_ordinal")]
    self.assertGreater(acc["difference"], 0.0)
    self.assertGreater(acc["ci_low"], 0.0)
    self.assertLessEqual(acc["ci_low"], acc["difference"])
    self.assertGreaterEqual(acc["ci_high"], acc["difference"])
    r = res.loc[("within_question_r", "likert_ordinal")]
    self.assertGreater(r["difference"], 0.0)
    self.assertIn(("tvd", "distribution"), res.index)
    self.assertIn(("skill_vs_population", "likert_ordinal"), res.index)
    self.assertIn(("persona_lift", "likert_ordinal"), res.index)

  def test_only_pairs_held_out_in_both_runs_are_used(self):
    ref, run = _runs()
    run = run[~run["user_id"].isin(["u000", "u001"])]
    pairs = prc.matched_pairs([ref, run])
    self.assertNotIn("u000", set(pairs["user_id"]))
    res = prc.item_level_differences({"ref": ref, "run": run}, _CFG)
    self.assertEqual(set(res["n_personas"]), {58})

  def test_dropped_rows_are_excluded(self):
    ref, run = _runs()
    run = run.assign(is_dropped=run["user_id"] == "u005")
    pairs = prc.matched_pairs([ref, run])
    self.assertNotIn("u005", set(pairs["user_id"]))

  def test_prepare_predictions_honors_explicit_catalog(self):
    ref, _ = _runs()
    first_desc = str(ref["data_description"].iloc[0])
    study_id = str(ref["study_id"].iloc[0])
    cat = questions_catalog.QuestionsCatalog([
        questions_catalog.QuestionCatalogEntry(
            question_id="Q_DUP",
            study_id=study_id,
            question_text=first_desc,
            role="near_duplicate_high",
            question_role="standard_target",
        )
    ])
    headline, scope = prc.prepare_predictions(ref, catalog=cat)
    self.assertGreater(scope["n_dropped_rows"], 0)
    self.assertEqual(scope["n_dropped_questions"], 1)
    self.assertNotIn(first_desc, set(headline["data_description"]))


class RqLevelTest(absltest.TestCase):

  def _table(self, passes, rates):
    n = len(passes)
    return pd.DataFrame({
        "study_id": ["s"] * n,
        "rq_id": [f"RQ{i}" for i in range(n)],
        "separability": ["high"] * n,
        "n_checks": [2] * n,
        "status": ["scored"] * n,
        "pass": passes,
        "checks_passed": [2 if p else 1 for p in passes],
        "twin_boot_pass_rate": rates,
        "human_ceiling": [0.9] * n,
    })

  def test_parity_difference_and_mcnemar(self):
    ref = self._table(
        [True, False, False, False, True, False], [0.9, 0.2, 0.1, 0.3, 0.8, 0.1]
    )
    run = self._table(
        [True, True, True, True, True, False], [0.95, 0.7, 0.6, 0.8, 0.9, 0.2]
    )
    per, summ = prc.rq_level_differences({"ref": ref, "run": run}, _CFG)
    self.assertLen(per, 6)
    row = summ.set_index("metric").loc["decision_parity"]
    self.assertAlmostEqual(row["difference"], 3 / 6)
    self.assertEqual(row["ref_fail_run_pass"], 3)
    self.assertEqual(row["ref_pass_run_fail"], 0)
    self.assertAlmostEqual(row["mcnemar_p"], 0.25)
    self.assertAlmostEqual(row["mcnemar_p_holm"], 0.25)
    share = summ.set_index("metric").loc["parity_share_of_ceiling"]
    self.assertAlmostEqual(share["difference"], (5 - 2) / (6 * 0.9))

  def test_not_scored_rqs_are_ignored(self):
    ref = self._table([True, False], [0.9, 0.1])
    run = self._table([True, True], [0.9, 0.9])
    run.loc[1, "status"] = "not_scored"
    per, _ = prc.rq_level_differences({"ref": ref, "run": run}, _CFG)
    self.assertLen(per, 1)

  def test_mcnemar_exact(self):
    self.assertAlmostEqual(prc._mcnemar_exact(0, 0), 1.0)
    self.assertAlmostEqual(prc._mcnemar_exact(0, 5), 2 / 32)


if __name__ == "__main__":
  absltest.main()
