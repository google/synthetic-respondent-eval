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

"""Unit tests for bootstrap_intervals."""

from absl.testing import absltest
import numpy as np

from synthetic_respondent_eval import bootstrap_intervals as bi


def _boot_mean(x, b=2000, seed=0):
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, len(x), size=(b, len(x)))
  return x[idx].mean(axis=1)


class IntervalTest(absltest.TestCase):

  def test_unbiased_mean_all_methods_bracket_estimate(self):
    x = np.random.default_rng(1).normal(size=200)
    boot = _boot_mean(x)
    for method in bi.METHODS:
      lo, hi = bi.interval(boot, float(x.mean()), method=method)
      self.assertLess(lo, x.mean(), method)
      self.assertGreater(hi, x.mean(), method)

  def test_bca_corrects_shifted_bootstrap_of_max_share(self):
    # Top-1 share of a skewed 3-option distribution with a close runner-up:
    # the bootstrap max is biased upward (max is convex), so the percentile
    # interval is shifted up relative to the estimate.
    rng = np.random.default_rng(0)
    answers = np.repeat([0, 1, 2], [120, 110, 70])
    onehot = np.eye(3)[answers]
    est = float(onehot.mean(axis=0).max())
    w = rng.multinomial(300, [1 / 300] * 300, size=2000).astype(float)
    boot = ((w @ onehot) / w.sum(axis=1, keepdims=True)).max(axis=1)
    jw = bi.jackknife_weights(300, 20, 0)
    jack = ((jw @ onehot) / jw.sum(axis=1, keepdims=True)).max(axis=1)
    self.assertGreater(boot.mean(), est)
    p_lo, p_hi = bi.interval(boot, est, method=bi.METHOD_PERCENTILE)
    lo, hi, used = bi.interval_with_method(boot, est, jackknife=jack)
    self.assertEqual(used, bi.METHOD_BCA)
    self.assertLessEqual(lo, est)
    self.assertGreaterEqual(hi, est)
    # The corrected interval moves down relative to the percentile one.
    self.assertLess(lo + hi, p_lo + p_hi)

  def test_extreme_bias_falls_back_to_basic(self):
    boot = np.linspace(1.0, 2.0, 1000)  # every replicate above estimate
    lo, hi, used = bi.interval_with_method(boot, 0.5)
    self.assertEqual(used, bi.METHOD_BASIC)
    self.assertAlmostEqual(hi, 2 * 0.5 - np.quantile(boot, 0.025))
    self.assertLess(lo, hi)

  def test_constant_and_empty(self):
    self.assertEqual(bi.interval(np.ones(10), 1.0), (1.0, 1.0))
    lo, hi = bi.interval(np.array([np.nan]), 1.0)
    self.assertTrue(np.isnan(lo) and np.isnan(hi))
    with self.assertRaises(ValueError):
      bi.interval(np.ones(3), 1.0, method="nope")

  def test_acceleration_sign_and_jackknife_weights(self):
    self.assertAlmostEqual(bi.acceleration([1.0, 2.0, 3.0]), 0.0)
    # One influential deleted group -> skewed jackknife -> nonzero a.
    self.assertLess(bi.acceleration([0.0, 0.0, 0.0, 1.0]), 0.0)
    w = bi.jackknife_weights(10, 4, 0)
    self.assertEqual(w.shape, (4, 10))
    np.testing.assert_array_equal((w == 0).sum(axis=0), np.ones(10))


if __name__ == "__main__":
  absltest.main()
