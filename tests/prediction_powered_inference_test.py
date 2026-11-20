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

"""Tests for prediction_powered_inference and persona_level_frames."""

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import prediction_powered_inference as ppi
from synthetic_respondent_eval import validity_test_frames


class PpiMeanTest(absltest.TestCase):

  def test_perfect_predictor_gives_twin_mean_and_narrow_ci(self):
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    est, lo, hi, lam = ppi.ppi_mean(y[:20], y[:20], y[20:])
    self.assertGreater(lam, 0.4)
    self.assertLessEqual(lam, 1.0)
    self.assertAlmostEqual(est, y.mean(), delta=0.1)
    classical_half = 1.96 * y[:20].std(ddof=1) / np.sqrt(20)
    self.assertLess((hi - lo) / 2, classical_half)

  def test_useless_predictor_falls_back_to_classical(self):
    rng = np.random.default_rng(1)
    y = rng.normal(size=300)
    f = rng.normal(size=300)
    est, _, _, lam = ppi.ppi_mean(y[:30], f[:30], f[30:])
    self.assertLess(lam, 0.5)
    self.assertAlmostEqual(est, y[:30].mean(), delta=0.3)

  def test_rejects_tiny_samples(self):
    with self.assertRaises(ValueError):
      ppi.ppi_mean(np.array([1.0]), np.array([1.0]), np.array([1.0, 2.0]))


class EstimandFrameTest(absltest.TestCase):

  def test_stacks_likert_and_option_shares(self):
    df = pd.concat([
        validity_test_frames.likert_frame(n_users=10, n_questions=2),
        validity_test_frames.choice_frame(n_users=10),
    ])
    est = persona_level_frames.estimand_frame(df)
    self.assertEqual(
        set(est["estimand_type"]),
        {"likert_mean", "categorical_share", "multi_select_share"},
    )
    cat = est[est["estimand_type"] == "categorical_share"]
    # 3 options x 10 personas; exact twin -> y == f.
    self.assertLen(cat, 30)
    np.testing.assert_allclose(cat["y"], cat["f"])
    ms = est[est["estimand_type"] == "multi_select_share"]
    self.assertLen(ms, 40)
    np.testing.assert_allclose(ms["y"], ms["f"])


class ItemCorrelationReportTest(absltest.TestCase):

  def test_mean_r_by_type_and_pooled(self):
    estimand = pd.DataFrame({
        "estimand_type": (
            ["likert_mean"] * 8
            + ["categorical_share"] * 8
            + ["categorical_share"] * 3
        ),
        "estimand_id": (
            ["q1"] * 4 + ["q2"] * 4 + ["c1"] * 4 + ["c2"] * 4 + ["c3"] * 3
        ),
        "y": (
            [0.0, 0.25, 0.5, 1.0] * 2 + [0, 1, 0, 1] + [0, 0, 1, 1] + [0, 1, 1]
        ),
        "f": (
            [0.0, 0.25, 0.5, 1.0]
            + [1.0, 0.5, 0.25, 0.0]
            + [0, 1, 0, 1]
            + [1, 1, 1, 1]
            + [0, 1, 1]
        ),
    })
    out = ppi.item_correlation_report(estimand).set_index(
        ["estimand_type", "metric"]
    )["estimate"]
    # q1 r = 1, q2 r = -0.96 (mirror); c1 r = 1; c2 (constant f) and c3
    # (3 personas) are skipped.
    q2 = float(np.corrcoef([0.0, 0.25, 0.5, 1.0], [1.0, 0.5, 0.25, 0.0])[0, 1])
    self.assertAlmostEqual(out[("likert_mean", "mean_r")], (1.0 + q2) / 2)
    self.assertEqual(out[("likert_mean", "n_estimands")], 2)
    self.assertAlmostEqual(out[("categorical_share", "mean_r")], 1.0)
    self.assertEqual(out[("categorical_share", "n_estimands_skipped")], 2)
    self.assertAlmostEqual(out[("all_closed", "mean_r")], (2.0 + q2) / 3)
    mean_r = out[("all_closed", "mean_r")]
    self.assertAlmostEqual(
        out[("all_closed", "boost_at_mean_r")], 1 / (1 - mean_r**2)
    )


class ReportTest(absltest.TestCase):

  def test_ppi_narrower_than_classical_with_good_twin(self):
    df = validity_test_frames.likert_frame(
        n_users=200,
        n_questions=4,
        n_iterations=1,
        twin_fn=lambda y, rng: y + rng.normal(scale=0.4),
    )
    rep = ppi.ppi_report(df, labeled_sizes=(20,), n_repeats=40)
    lk = rep[rep["estimand_type"] == "likert_mean"]
    width = lk[lk["metric"] == "mean_ci_width"].set_index("estimator")
    self.assertLess(
        width.loc["ppi", "estimate"], width.loc["classical", "estimate"]
    )
    ratio = lk[lk["metric"] == "median_width_ratio_ppi_over_classical"]
    self.assertLess(float(ratio["estimate"].iloc[0]), 1.0)
    cov = lk[lk["metric"] == "coverage"].set_index("estimator")
    self.assertGreater(cov.loc["ppi", "estimate"], 0.8)

  def test_twin_only_undercovers_when_biased(self):
    df = validity_test_frames.likert_frame(
        n_users=200,
        n_questions=4,
        n_iterations=1,
        twin_fn=lambda y, _: y + 1.0,
    )
    rep = ppi.ppi_report(df, labeled_sizes=(20,), n_repeats=20)
    cov = rep[
        (rep["estimand_type"] == "likert_mean") & (rep["metric"] == "coverage")
    ].set_index("estimator")
    self.assertLess(cov.loc["twin_only", "estimate"], 0.2)
    self.assertGreater(cov.loc["ppi", "estimate"], 0.8)


if __name__ == "__main__":
  absltest.main()
