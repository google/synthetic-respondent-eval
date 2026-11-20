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

"""Tests for likert_bias_calibration."""

from absl.testing import absltest
import numpy as np

from synthetic_respondent_eval import likert_bias_calibration as lbc
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import validity_test_frames

_CFG = persona_level_frames.BootstrapConfig(num_resamples=50)


def _optimistic(y, _):
  return y + 1.0  # Twin knows the answer but rates one point higher.


class BiasReportTest(absltest.TestCase):

  def test_detects_positive_bias(self):
    df = validity_test_frames.likert_frame(twin_fn=_optimistic)
    rep = lbc.bias_report(df, _CFG)
    overall = rep[(rep["slice_type"] == "all")].set_index("metric")
    self.assertGreater(overall.loc["mean_signed_error_points", "estimate"], 0.5)
    self.assertGreater(
        overall.loc["share_questions_twin_mean_higher", "estimate"], 0.9
    )
    self.assertIn("study_id", set(rep["slice_type"]))

  def test_no_bias_for_exact_twin(self):
    df = validity_test_frames.likert_frame()
    rep = lbc.bias_report(df, _CFG)
    overall = rep[(rep["slice_type"] == "all")].set_index("metric")
    self.assertAlmostEqual(
        overall.loc["mean_signed_error_points", "estimate"], 0.0
    )
    self.assertAlmostEqual(
        overall.loc["median_dispersion_ratio_twin_over_human", "estimate"], 1.0
    )


class MapsTest(absltest.TestCase):

  def test_shift_removes_offset(self):
    pred = np.array([0.5, 0.75, 1.0])
    gt = pred - 0.25
    np.testing.assert_allclose(lbc.fit_shift(pred, gt)(pred), gt)

  def test_isotonic_is_monotone_and_fits_means(self):
    pred = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
    gt = np.array([0.2, 0.4, 0.1, 0.1, 0.9, 0.7])
    fn = lbc.fit_isotonic(pred, gt)
    out = fn(np.array([0.0, 0.5, 1.0]))
    self.assertTrue(np.all(np.diff(out) >= 0))
    # Violating first two levels pooled: (0.2+0.4+0.1+0.1)/4 = 0.2.
    np.testing.assert_allclose(out, [0.2, 0.2, 0.8])

  def test_quantile_matches_distribution(self):
    pred = np.linspace(0.5, 1.0, 101)
    gt = np.linspace(0.0, 1.0, 101)
    out = lbc.fit_quantile(pred, gt)(np.array([0.5, 0.75, 1.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0], atol=0.02)


class CalibrationReportTest(absltest.TestCase):

  def test_calibration_reduces_rmse_for_biased_twin(self):
    df = validity_test_frames.likert_frame(
        n_questions=10,
        twin_fn=lambda y, rng: y + 1.0 + rng.normal(scale=0.3),
    )
    rep = lbc.calibration_report(
        df, anchor_fractions=(0.3,), n_repeats=10, seed=1
    )
    rmse = rep[rep["metric"] == "rmse_norm"].set_index("method")
    for m in lbc.METHODS:
      self.assertLess(rmse.loc[m, "estimate"], rmse.loc["raw", "estimate"])
      self.assertLess(rmse.loc[m, "delta_vs_raw"], 0.0)
    err = rep[rep["metric"] == "mean_signed_error_norm"].set_index("method")
    self.assertLess(abs(err.loc["shift", "estimate"]), 0.05)

  def test_study_anchor_unit(self):
    df = validity_test_frames.likert_frame(twin_fn=_optimistic)
    rep = lbc.calibration_report(
        df, anchor_fractions=(0.34,), anchor_unit="study", n_repeats=3
    )
    self.assertEqual(set(rep["anchor_unit"]), {"study"})

  def test_rejects_unknown_method(self):
    df = validity_test_frames.likert_frame()
    with self.assertRaises(ValueError):
      lbc.calibration_report(df, methods=("magic",))


if __name__ == "__main__":
  absltest.main()
