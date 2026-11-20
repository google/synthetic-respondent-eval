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

"""Tests for distribution_fidelity_metrics."""

import json
import os

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import distribution_fidelity_metrics as dfm
from synthetic_respondent_eval import validity_test_frames

_CFG = dfm.BootstrapConfig(num_resamples=40, seed=1)
_NO_BOOT = dfm.BootstrapConfig(num_resamples=0)
_CATS = ("Alpha", "Beta", "Gamma")


def _row(
    uid,
    study,
    qtype,
    desc,
    it,
    gt,
    pred,
    gt_num=np.nan,
    pred_num=np.nan,
    dist=None,
):
  row = {
      "iteration_id": it,
      "user_id": uid,
      "study_id": study,
      "data_id": f"{uid}_{desc[:8]}",
      "data_description": desc,
      "data_type": "Survey response",
      "question_type": qtype,
      "ground_truth_point": gt,
      "ground_truth_numeric": gt_num,
      "predicted_numeric": pred_num,
      "predicted_response_text": pred,
  }
  if dist is not None:
    row[dfm.PREDICTED_DISTRIBUTION_COLUMN] = dist
  return row


def _likert(uid, q, it, gt, pred, study="s1", dist=None):
  desc = validity_test_frames.LIKERT_DESC.format(q=q)
  return _row(
      uid,
      study,
      "likert_ordinal",
      desc,
      it,
      str(gt),
      str(pred),
      float(gt),
      float(pred),
      dist,
  )


def _cat(uid, q, it, gt, pred, study="s1", dist=None):
  desc = validity_test_frames.CATEGORICAL_DESC.format(q=q)
  return _row(uid, study, "categorical_nominal", desc, it, gt, pred, dist=dist)


def _multi(uid, q, it, gt, pred, study="s1", dist=None):
  desc = validity_test_frames.MULTI_DESC.format(q=q)
  return _row(
      uid,
      study,
      "multi_select",
      desc,
      it,
      "; ".join(gt),
      ", ".join(pred),
      dist=dist,
  )


def _per_question(df, cfg=_NO_BOOT, **kwargs):
  rep = dfm.run_report(df, cfg=cfg, **kwargs)
  return rep, rep["per_question"].set_index("question_type")


class LikertTest(absltest.TestCase):

  def test_exact_copy_is_perfect(self):
    df = validity_test_frames.likert_frame(n_questions=2)
    _, pq = _per_question(df)
    for _, r in pq.iterrows():
      self.assertAlmostEqual(r["tvd"], 0.0)
      self.assertAlmostEqual(r["wasserstein_norm"], 0.0)
      self.assertAlmostEqual(r["entropy_ratio"], 1.0)
      self.assertAlmostEqual(r["sd_ratio"], 1.0)
      self.assertAlmostEqual(r["sd_ratio_persona_mean"], 1.0)
      self.assertEqual(r["plurality_agreement"], 1.0)
      self.assertEqual(r["collapse_flag"], 0.0)

  def test_spike_twin_is_flagged(self):
    rows = []
    for u in range(40):
      for it in (1, 2, 3):
        rows.append(_likert(f"u{u:02d}", "q", it, gt=1 + u % 5, pred=3))
    _, pq = _per_question(pd.DataFrame(rows))
    r = pq.loc["likert_ordinal"]
    self.assertAlmostEqual(r["tvd"], 0.8)
    self.assertAlmostEqual(r["entropy_ratio"], 0.0)
    self.assertAlmostEqual(r["top1_share_twin"], 1.0)
    self.assertAlmostEqual(r["top1_share_human"], 0.2)
    self.assertAlmostEqual(r["sd_ratio"], 0.0)
    self.assertAlmostEqual(r["within_identical_share"], 1.0)
    self.assertAlmostEqual(r["within_mean_pairwise_disagreement"], 0.0)
    self.assertEqual(r["collapse_flag"], 1.0)

  def test_wasserstein_is_scale_normalized(self):
    rows = [_likert(f"u{u}", "q", 1, gt=1, pred=5) for u in range(5)]
    _, pq = _per_question(pd.DataFrame(rows))
    self.assertAlmostEqual(pq.loc["likert_ordinal", "wasserstein_norm"], 1.0)
    self.assertAlmostEqual(pq.loc["likert_ordinal", "mean_shift_norm"], 1.0)

  def test_persona_vs_pooled_weighting(self):
    rows = [_likert("a", "q", 1, gt=1, pred=1)]
    rows += [_likert("b", "q", it, gt=2, pred=2) for it in (1, 2, 3)]
    rep, pq = _per_question(pd.DataFrame(rows))
    self.assertAlmostEqual(pq.loc["likert_ordinal", "tvd"], 0.0)
    self.assertAlmostEqual(pq.loc["likert_ordinal", "tvd_pooled"], 0.25)
    dist = rep["distributions"].set_index("label")
    self.assertAlmostEqual(dist.loc["2", "twin_pooled_share"], 0.75)
    self.assertAlmostEqual(dist.loc["2", "twin_share"], 0.5)

  def test_within_persona_disagreement(self):
    rows = []
    for u in range(6):
      rows.append(_likert(f"u{u}", "q", 1, gt=2, pred=2))
      rows.append(_likert(f"u{u}", "q", 2, gt=2, pred=4))
    _, pq = _per_question(pd.DataFrame(rows))
    self.assertAlmostEqual(
        pq.loc["likert_ordinal", "within_identical_share"], 0.0
    )
    self.assertAlmostEqual(
        pq.loc["likert_ordinal", "within_mean_pairwise_disagreement"], 1.0
    )


class CategoricalTest(absltest.TestCase):

  def _collapsed_frame(self):
    rows = []
    gts = ["Alpha"] * 8 + ["Beta"] * 7 + ["Gamma"] * 5
    for u, gt in enumerate(gts):
      rows.append(_cat(f"u{u:02d}", "Pick", 1, gt, "Beta"))
    return pd.DataFrame(rows)

  def test_collapse_flags_plurality_flip(self):
    rep, pq = _per_question(self._collapsed_frame())
    r = pq.loc["categorical_nominal"]
    self.assertAlmostEqual(r["top1_share_human"], 0.4)
    self.assertAlmostEqual(r["top1_share_twin"], 1.0)
    self.assertAlmostEqual(r["tvd"], 0.65)
    self.assertAlmostEqual(r["effective_options_twin"], 1.0)
    self.assertEqual(r["plurality_agreement"], 0.0)
    self.assertEqual(r["collapse_flag"], 1.0)
    s = rep["summary"]
    s = s[s["slice_type"] == "all"].set_index(["metric", "aggregation"])
    self.assertEqual(s.loc[("collapse_flag", "sum"), "estimate"], 1.0)
    self.assertEqual(
        s.loc[("flagged_plurality_agreement", "mean"), "estimate"], 0.0
    )

  def test_alarm_thresholds_are_configurable(self):
    _, pq = _per_question(
        self._collapsed_frame(),
        alarm=dfm.CollapseAlarmConfig(max_human_top1_share=0.3),
    )
    self.assertEqual(pq.loc["categorical_nominal", "collapse_flag"], 0.0)

  def test_exact_copy(self):
    df = validity_test_frames.choice_frame(copy_prob=1.0)
    _, pq = _per_question(df)
    self.assertAlmostEqual(pq.loc["categorical_nominal", "tvd"], 0.0)
    self.assertAlmostEqual(pq.loc["categorical_nominal", "entropy_ratio"], 1.0)
    self.assertAlmostEqual(
        pq.loc["categorical_nominal", "effective_options_ratio"], 1.0
    )


class MultiSelectTest(absltest.TestCase):

  def test_exact_copy(self):
    df = validity_test_frames.choice_frame(copy_prob=1.0)
    _, pq = _per_question(df)
    r = pq.loc["multi_select"]
    self.assertAlmostEqual(r["selection_rate_mae"], 0.0)
    self.assertAlmostEqual(r["mean_count_twin"], r["mean_count_human"])
    self.assertAlmostEqual(r["topk_overlap"], 1.0)
    self.assertAlmostEqual(r["selection_variance_ratio"], 1.0)
    self.assertTrue(np.isnan(r["collapse_flag"]))  # Single-choice only.

  def test_same_set_for_everyone(self):
    rows = []
    for u in range(10):
      gt = ["Red", "Green"] if u % 2 else ["Blue", "Yellow"]
      rows.append(_multi(f"u{u}", "Pick", 1, gt, ["Red"]))
      rows.append(_multi(f"u{u}", "Pick", 2, gt, ["Red"]))
    _, pq = _per_question(pd.DataFrame(rows))
    r = pq.loc["multi_select"]
    self.assertAlmostEqual(r["mean_count_human"], 2.0)
    self.assertAlmostEqual(r["mean_count_twin"], 1.0)
    # Human rates all 0.5; twin rates (1, 0, 0, 0).
    self.assertAlmostEqual(r["selection_rate_mae"], 0.5)
    self.assertAlmostEqual(r["selection_variance_ratio"], 0.0)
    self.assertAlmostEqual(r["within_identical_share"], 1.0)


class PredictedDistributionTest(absltest.TestCase):

  def test_expected_distribution_metrics(self):
    rows = []
    human_dist = {str(k): 0.2 for k in range(1, 6)}
    for u in range(20):
      rows.append(
          _likert(
              f"u{u:02d}",
              "q",
              1,
              gt=1 + u % 5,
              pred=3,
              dist=json.dumps(human_dist),
          )
      )
      gt = _CATS[u % 2]
      rows.append(
          _cat(
              f"u{u:02d}",
              "Pick",
              1,
              gt,
              "Alpha",
              dist=json.dumps({"Alpha": 0.5, "Beta": 0.5}),
          )
      )
      rows.append(
          _multi(
              f"u{u:02d}",
              "Colors",
              1,
              ["Red"],
              ["Red", "Blue"],
              dist=json.dumps({"Red": 1.0, "Blue": 0.0}),
          )
      )
    _, pq = _per_question(pd.DataFrame(rows))
    self.assertAlmostEqual(pq.loc["likert_ordinal", "tvd"], 0.8)
    self.assertAlmostEqual(pq.loc["likert_ordinal", "tvd_expected"], 0.0)
    self.assertAlmostEqual(
        pq.loc["likert_ordinal", "entropy_ratio_expected"], 1.0
    )
    self.assertAlmostEqual(pq.loc["categorical_nominal", "tvd"], 0.5)
    self.assertAlmostEqual(pq.loc["categorical_nominal", "tvd_expected"], 0.0)
    self.assertAlmostEqual(
        pq.loc["multi_select", "selection_rate_mae_expected"], 0.0
    )
    self.assertGreater(pq.loc["multi_select", "selection_rate_mae"], 0.0)

  def test_missing_or_invalid_distribution_cells_are_skipped(self):
    rows = [
        _likert("a", "q", 1, gt=1, pred=1, dist=json.dumps({"1": 1.0})),
        _likert("b", "q", 1, gt=5, pred=5, dist="not json"),
        _likert("c", "q", 1, gt=5, pred=5, dist=None),
    ]
    _, pq = _per_question(pd.DataFrame(rows))
    self.assertAlmostEqual(pq.loc["likert_ordinal", "tvd_expected"], 0.0)

  def test_absent_column_omits_expected_metrics(self):
    _, pq = _per_question(validity_test_frames.likert_frame(n_questions=1))
    self.assertNotIn("tvd_expected", pq.columns)

  def test_expected_twin_mass_scores_predicted_distribution(self):
    rows = []
    for u in range(20):
      rows.append(
          _cat(
              f"u{u:02d}",
              "Pick",
              1,
              _CATS[u % 2],
              "Alpha",
              dist=json.dumps({"Alpha": 0.5, "Beta": 0.5}),
          )
      )
    df = pd.DataFrame(rows)
    _, sample = _per_question(df)
    _, expected = _per_question(
        df, twin_mass=dfm.TWIN_MASS_EXPECTED, expected_smoothing_alpha=0.0
    )
    # Decoded answers are all "Alpha" (TVD 0.5 vs a 50/50 human split); the
    # expected 50/50 distribution matches the humans exactly.
    self.assertAlmostEqual(sample.loc["categorical_nominal", "tvd"], 0.5)
    self.assertAlmostEqual(expected.loc["categorical_nominal", "tvd"], 0.0)
    _, smoothed = _per_question(
        df, twin_mass=dfm.TWIN_MASS_EXPECTED, expected_smoothing_alpha=0.3
    )
    # 0.7 * (0.5, 0.5, 0) + 0.3 / 3 = (0.45, 0.45, 0.1) -> TVD 0.1.
    self.assertAlmostEqual(smoothed.loc["categorical_nominal", "tvd"], 0.1)
    with self.assertRaises(ValueError):
      dfm.run_report(df, cfg=_NO_BOOT, twin_mass="bogus")


def _skewed_frame(n_users=40, seed=0):
  """Skewed human answers (so the ceiling clears the uniform panel)."""
  rng = np.random.default_rng(seed)
  rows = []
  for u in range(n_users):
    uid = f"u{u:02d}"
    for q in range(2):
      gt = _CATS[int(rng.choice(3, p=[0.7, 0.2, 0.1]))]
      pred = gt if rng.random() < 0.5 else _CATS[int(rng.integers(0, 3))]
      rows.append(_cat(uid, f"c{q}", 1, gt, pred))
      g = int(rng.choice(5, p=[0.05, 0.05, 0.1, 0.3, 0.5])) + 1
      f = int(np.clip(g + rng.integers(-1, 2), 1, 5))
      rows.append(_likert(uid, f"l{q}", 1, gt=g, pred=f))
    gt_set = [
        c
        for c, r in zip(
            ("Red", "Green", "Blue", "Yellow"), (0.8, 0.5, 0.1, 0.05)
        )
        if rng.random() < r
    ]
    pred_set = [
        c for c in ("Red", "Green", "Blue", "Yellow") if rng.random() < 0.4
    ]
    rows.append(_multi(uid, "m", 1, gt_set or ["Red"], pred_set or ["Red"]))
  return pd.DataFrame(rows)


class CrowdFidelityTest(absltest.TestCase):

  def test_fidelity_score_routes_by_type(self):
    h = np.array([[0.5, 0.5, 0.0]])
    p = np.array([[0.0, 0.5, 0.5]])
    pos = np.array([0.0, 0.5, 1.0])
    self.assertAlmostEqual(dfm.fidelity_score(dfm.CATEGORICAL, p, h)[0], 0.5)
    # W = |cdf diff| . diff(pos) = 0.5 * 0.5 + 0.5 * 0.5.
    self.assertAlmostEqual(dfm.fidelity_score(dfm.LIKERT, p, h, pos)[0], 0.5)
    self.assertAlmostEqual(
        dfm.fidelity_score(dfm.MULTI_SELECT, p, h)[0], 1.0 - 1.0 / 3.0
    )

  def test_uniform_reference(self):
    h = np.array([[0.6, 0.2, 0.2, 0.0]])
    np.testing.assert_allclose(
        dfm.uniform_reference(dfm.CATEGORICAL, h), [[0.25] * 4]
    )
    # Multi-select: knows how many options are picked on average, not which.
    np.testing.assert_allclose(
        dfm.uniform_reference(dfm.MULTI_SELECT, h), [[0.25] * 4]
    )

  def test_ceiling_shrinks_with_n_and_is_deterministic(self):
    h = np.array([0.5, 0.3, 0.2])
    small = dfm.fidelity_ceiling(dfm.CATEGORICAL, h, 10, seed=1)
    large = dfm.fidelity_ceiling(dfm.CATEGORICAL, h, 1000, seed=1)
    self.assertLess(small, large)
    self.assertGreater(large, 0.95)
    self.assertEqual(
        small, dfm.fidelity_ceiling(dfm.CATEGORICAL, h, 10, seed=1)
    )
    # Degenerate human answer: two draws always agree.
    self.assertAlmostEqual(
        dfm.fidelity_ceiling(dfm.CATEGORICAL, np.array([1.0, 0.0]), 5), 1.0
    )
    # Multi-select: Bernoulli per option; n = 1 with rates 0.5 -> E|a-b| = .5.
    self.assertAlmostEqual(
        dfm.fidelity_ceiling(
            dfm.MULTI_SELECT, np.array([0.5, 0.5]), 1, num_draws=20000, seed=0
        ),
        0.5,
        delta=0.02,
    )
    self.assertTrue(np.isnan(dfm.fidelity_ceiling(dfm.CATEGORICAL, h, 0)))

  def test_per_question_columns_and_crowd_fidelity_ratio_of_means(self):
    df = _skewed_frame()
    rep = dfm.run_report(df, cfg=_CFG, fidelity_ceiling_draws=500)
    pq = rep["per_question"]
    for col in ("fidelity", "fidelity_uniform", "fidelity_ceiling"):
      self.assertTrue(pq[col].notna().all(), col)
    lk = pq[pq["question_type"] == "likert_ordinal"]
    np.testing.assert_allclose(lk["fidelity"], 1.0 - lk["wasserstein_norm"])
    cat = pq[pq["question_type"] == "categorical_nominal"]
    np.testing.assert_allclose(cat["fidelity"], 1.0 - cat["tvd"])
    ms = pq[pq["question_type"] == "multi_select"]
    np.testing.assert_allclose(ms["fidelity"], 1.0 - ms["selection_rate_mae"])
    s = rep["summary"]
    cf = s[(s["metric"] == dfm.CROWD_FIDELITY)].set_index(
        ["slice_type", "slice_value"]
    )
    expected = (pq["fidelity"].mean() - pq["fidelity_uniform"].mean()) / (
        pq["fidelity_ceiling"].mean() - pq["fidelity_uniform"].mean()
    )
    row = cf.loc[("all", "all")]
    self.assertAlmostEqual(row["estimate"], expected)
    self.assertEqual(row["aggregation"], "ratio_of_means")
    self.assertEqual(row["n_questions"], len(pq))
    self.assertTrue(np.isfinite(row["ci_low"]) and np.isfinite(row["ci_high"]))
    for qtype in ("likert_ordinal", "categorical_nominal", "multi_select"):
      self.assertIn(("question_type", qtype), cf.index)
    means = s[s["slice_type"] == "all"].set_index("metric")
    for col in ("fidelity", "fidelity_uniform", "fidelity_ceiling"):
      self.assertAlmostEqual(means.loc[col, "estimate"], pq[col].mean())

  def test_perfect_twin_beats_ceiling_and_uniform_twin_scores_zero(self):
    rng = np.random.default_rng(0)
    gts = [_CATS[int(rng.choice(3, p=[0.7, 0.2, 0.1]))] for _ in range(60)]
    exact = pd.DataFrame(
        [_cat(f"u{u}", "Pick", 1, g, g) for u, g in enumerate(gts)]
    )
    s = dfm.run_report(exact, cfg=_NO_BOOT)["summary"]
    est = s[(s["metric"] == dfm.CROWD_FIDELITY) & (s["slice_type"] == "all")][
        "estimate"
    ].iloc[0]
    # An exact copy of the human panel is closer than a fresh human panel.
    self.assertGreater(est, 1.0)
    # A twin whose answers are spread exactly uniformly scores 0.
    rows = []
    for u, g in enumerate(gts):
      for it, pred in enumerate(_CATS):
        rows.append(_cat(f"u{u}", "Pick", it, g, pred))
    s = dfm.run_report(pd.DataFrame(rows), cfg=_NO_BOOT)["summary"]
    est = s[(s["metric"] == dfm.CROWD_FIDELITY) & (s["slice_type"] == "all")][
        "estimate"
    ].iloc[0]
    self.assertAlmostEqual(est, 0.0)

  def test_crowd_fidelity_from_arrays(self):
    f = np.array([[0.8, 0.6, np.nan]])
    u = np.array([[0.5, 0.5, 0.0]])
    c = np.array([[0.9, 0.9, 1.0]])
    # Ratio of means over the 2 complete questions: (0.7 - 0.5) / (0.9 - 0.5).
    self.assertAlmostEqual(dfm.crowd_fidelity_from_arrays(f, u, c)[0], 0.5)
    # Ceiling not above the uniform panel: undefined.
    self.assertTrue(np.isnan(dfm.crowd_fidelity_from_arrays(f, c, u)[0]))

  def test_zero_draws_disables_ceiling(self):
    df = validity_test_frames.choice_frame(copy_prob=0.5)
    rep = dfm.run_report(df, cfg=_NO_BOOT, fidelity_ceiling_draws=0)
    self.assertNotIn("fidelity_ceiling", rep["per_question"].columns)
    self.assertNotIn(dfm.CROWD_FIDELITY, set(rep["summary"]["metric"]))


class SpreadFidelityTest(absltest.TestCase):

  def _cats(self, rng, probs, n):
    return [_CATS[int(i)] for i in rng.choice(3, size=n, p=probs)]

  def _summary(self, df, slice_value="all"):
    s = dfm.run_report(df, cfg=_NO_BOOT, fidelity_ceiling_draws=500)["summary"]
    return s[s["slice_value"] == slice_value].set_index("metric")

  def test_spread_entropy(self):
    single = np.array([[0.25] * 4, [1, 0, 0, 0]])
    np.testing.assert_allclose(
        dfm.spread_entropy(dfm.CATEGORICAL, single), [1.0, 0.0], atol=1e-12
    )
    multi = np.array([[0.5, 0.5], [0.0, 1.0]])
    np.testing.assert_allclose(
        dfm.spread_entropy(dfm.MULTI_SELECT, multi), [1.0, 0.0], atol=1e-12
    )
    one_option = dfm.spread_entropy(dfm.CATEGORICAL, np.array([[1.0]]))
    self.assertTrue(np.isnan(one_option[0]))

  def test_spread_ceiling(self):
    self.assertAlmostEqual(
        dfm.spread_ceiling(dfm.CATEGORICAL, np.array([1.0, 0.0, 0.0]), 10), 0.0
    )
    h = np.array([0.6, 0.3, 0.1])
    self.assertGreater(
        dfm.spread_ceiling(dfm.CATEGORICAL, h, 10, seed=1),
        dfm.spread_ceiling(dfm.CATEGORICAL, h, 500, seed=1),
    )
    self.assertTrue(np.isnan(dfm.spread_ceiling(dfm.CATEGORICAL, h, 0)))

  def test_fresh_human_panel_scores_about_one_exact_copy_above(self):
    rng = np.random.default_rng(0)
    rows, exact = [], []
    for q in range(40):
      gts = self._cats(rng, [0.6, 0.3, 0.1], 30)
      preds = self._cats(rng, [0.6, 0.3, 0.1], 30)
      for u, (g, p) in enumerate(zip(gts, preds)):
        rows.append(_cat(f"u{u}", f"q{q}", 1, g, p))
        exact.append(_cat(f"u{u}", f"q{q}", 1, g, g))
    # Twin = an independent same-n draw from the same distribution.
    s = self._summary(pd.DataFrame(rows))
    self.assertAlmostEqual(
        s.loc[dfm.SPREAD_FIDELITY, "estimate"], 1.0, delta=0.35
    )
    s = self._summary(pd.DataFrame(exact))
    self.assertGreater(s.loc[dfm.SPREAD_FIDELITY, "estimate"], 1.0)
    self.assertAlmostEqual(s.loc["share_within_band", "estimate"], 1.0)

  def test_collapse_is_zero_and_overdispersion_negative(self):
    rng = np.random.default_rng(1)
    collapsed, wide = [], []
    for q in range(5):
      gts = self._cats(rng, [0.9, 0.05, 0.05], 40)
      for u, g in enumerate(gts):
        collapsed.append(_cat(f"u{u}", f"q{q}", 1, g, "Beta"))
        for it, p in enumerate(_CATS):  # Uniform twin.
          wide.append(_cat(f"u{u}", f"q{q}", it, g, p))
    s = self._summary(pd.DataFrame(collapsed))
    self.assertAlmostEqual(s.loc[dfm.SPREAD_FIDELITY, "estimate"], 0.0)
    self.assertAlmostEqual(s.loc["share_too_narrow", "estimate"], 1.0)
    s = self._summary(pd.DataFrame(wide))
    self.assertLess(s.loc[dfm.SPREAD_FIDELITY, "estimate"], 0.0)
    self.assertAlmostEqual(s.loc["share_too_wide", "estimate"], 1.0)

  def test_per_question_columns_types_and_cis(self):
    df = _skewed_frame()
    rep = dfm.run_report(df, cfg=_CFG, fidelity_ceiling_draws=300)
    pq = rep["per_question"]
    for col in (
        "spread_error",
        "spread_error_collapse",
        "spread_error_ceiling",
        "spread_direction",
    ):
      self.assertTrue(pq[col].notna().all(), col)
    self.assertTrue(set(pq["spread_direction"]) <= {-1.0, 0.0, 1.0})
    single = pq[pq["question_type"] != "multi_select"]
    expected_dir = np.select(
        [single["entropy_ratio"] < 0.8, single["entropy_ratio"] > 1.25],
        [-1.0, 1.0],
        0.0,
    )
    np.testing.assert_array_equal(single["spread_direction"], expected_dir)
    s = rep["summary"]
    sf = s[s["metric"] == dfm.SPREAD_FIDELITY].set_index(
        ["slice_type", "slice_value"]
    )
    expected = (
        pq["spread_error_collapse"].mean() - pq["spread_error"].mean()
    ) / (pq["spread_error_collapse"].mean() - pq["spread_error_ceiling"].mean())
    self.assertAlmostEqual(sf.loc[("all", "all"), "estimate"], expected)
    self.assertTrue(np.isfinite(sf.loc[("all", "all"), "ci_low"]))
    for qtype in ("likert_ordinal", "categorical_nominal", "multi_select"):
      self.assertIn(("question_type", qtype), sf.index)
    shares = s[s["slice_type"] == "all"].set_index("metric")["estimate"]
    self.assertAlmostEqual(
        shares["share_too_narrow"]
        + shares["share_within_band"]
        + shares["share_too_wide"],
        1.0,
    )

  def test_spread_fidelity_nan_handling(self):
    e = np.array([[0.1, np.nan, 0.2]])
    c = np.array([[0.5, 0.5, 0.3]])
    ceil = np.array([[0.1, 0.1, 0.1]])
    # Questions 1 and 3 only: (0.4 - 0.15) / (0.4 - 0.1).
    self.assertAlmostEqual(
        dfm.spread_fidelity_from_arrays(e, c, ceil)[0], 0.25 / 0.3
    )
    # Ceiling not below collapse (e.g. humans all agree): undefined.
    self.assertTrue(
        np.isnan(
            dfm.spread_fidelity_from_arrays(
                np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2))
            )[0]
        )
    )


class SummaryAndOutputTest(absltest.TestCase):

  def _frame(self):
    lik = validity_test_frames.likert_frame(
        n_users=30,
        n_questions=3,
        twin_fn=lambda y, rng: y + rng.integers(-1, 2),
    )
    choice = validity_test_frames.choice_frame(n_users=30, copy_prob=0.5)
    return pd.concat([lik, choice], ignore_index=True)

  def test_summary_slices_and_cis(self):
    rep = dfm.run_report(self._frame(), cfg=_CFG)
    s = rep["summary"]
    self.assertEqual(set(s["slice_type"]), {"all", "question_type", "study_id"})
    self.assertEqual(
        set(s.loc[s["slice_type"] == "question_type", "slice_value"]),
        {"likert_ordinal", "categorical_nominal", "multi_select"},
    )
    tvd = s[(s["slice_type"] == "all") & (s["metric"] == "tvd")].iloc[0]
    self.assertLessEqual(tvd["ci_low"], tvd["estimate"] + 1e-9)
    self.assertGreaterEqual(tvd["ci_high"], tvd["estimate"] - 1e-9)
    self.assertEqual(tvd["n_questions"], 4)
    self.assertIn("within_identical_share", set(s["metric"]))
    text = dfm.format_report(s)
    self.assertIn("tvd", text)
    self.assertNotIn("satisfied", text)  # No question text in logs.

  def test_bootstrap_is_deterministic(self):
    a = dfm.run_report(self._frame(), cfg=_CFG)["summary"]
    b = dfm.run_report(self._frame(), cfg=_CFG)["summary"]
    pd.testing.assert_frame_equal(a, b)

  def test_plug_in_functional_cis_bracket_estimates(self):
    # Many near-uniform categorical questions: top-1 share (convex) and
    # Gini-Simpson / entropy (concave) have shifted bootstrap distributions;
    # with percentile CIs the human top-1 share CI excluded its estimate.
    rng = np.random.default_rng(3)
    rows = []
    for q in range(12):
      for u in range(120):
        gt = _CATS[int(rng.integers(0, 3))]
        pred = _CATS[int(rng.integers(0, 3))]
        rows.append(_cat(f"u{u}", f"q{q}", 1, gt, pred))
    s = dfm.run_report(
        pd.DataFrame(rows), cfg=dfm.BootstrapConfig(num_resamples=300)
    )["summary"]
    s = s[s["slice_type"] == "all"].set_index("metric")
    for metric in (
        "top1_share_human",
        "top1_share_twin",
        "gini_simpson_human",
        "entropy_ratio",
        "tvd",
        "top1_share_gap",
    ):
      row = s.loc[metric]
      self.assertIn(row["ci_method"], ("bca", "basic"), metric)
      # BCa brackets the estimate. If the shift is too large for BCa, the
      # basic interval is centred on the bias-corrected estimate instead.
      center = row["estimate"]
      if row["ci_method"] == "basic":
        center = row["estimate"] - row["bootstrap_bias"]
      self.assertLessEqual(row["ci_low"], center + 1e-9, metric)
      self.assertGreaterEqual(row["ci_high"], center - 1e-9, metric)
    # The plug-in human top-1 share is biased upward under resampling.
    self.assertGreater(s.loc["top1_share_human", "bootstrap_bias"], 0.0)

  def test_percentile_method_still_available(self):
    cfg = dfm.BootstrapConfig(num_resamples=40, seed=1, ci_method="percentile")
    s = dfm.run_report(self._frame(), cfg=cfg)["summary"]
    self.assertEqual(set(s["ci_method"]), {"percentile"})

  def test_dropped_rows_are_ignored(self):
    df = self._frame()
    df["is_dropped"] = df["question_type"] == "multi_select"
    pq = dfm.run_report(df, cfg=_NO_BOOT)["per_question"]
    self.assertNotIn("multi_select", set(pq["question_type"]))

  def test_write_report(self):
    rep = dfm.run_report(self._frame(), cfg=_NO_BOOT)
    out = self.create_tempdir().full_path
    paths = dfm.write_report(rep, out, figure_worst_n=4)
    names = {os.path.basename(p) for p in paths}
    self.assertEqual(
        names,
        {
            dfm.PER_QUESTION_CSV,
            dfm.SUMMARY_CSV,
            dfm.DISTRIBUTIONS_CSV,
            dfm.FIGURE_PNG,
        },
    )
    for p in paths:
      self.assertGreater(os.path.getsize(p), 0)
    pq = pd.read_csv(os.path.join(out, dfm.PER_QUESTION_CSV))
    self.assertLen(pq, 5)

  def test_empty_frame(self):
    df = validity_test_frames.likert_frame(n_questions=1).iloc[:0]
    rep = dfm.run_report(df, cfg=_CFG)
    self.assertTrue(rep["per_question"].empty)
    self.assertTrue(rep["summary"].empty)
    self.assertIn("no closed-ended", dfm.format_report(rep["summary"]))


def _consolidated(df):
  """Human answers of a predictions frame in the consolidated CSV schema."""
  return pd.DataFrame({
      "User": df["user_id"].astype(str),
      "Study id": df["study_id"].astype(str),
      "Data type": df["data_type"].astype(str),
      "Data description": df["data_description"].astype(str),
      "Data point": df["ground_truth_point"].astype(str),
  }).drop_duplicates(["User", "Study id", "Data description"])


class MillerMadowSpreadTest(absltest.TestCase):

  def test_miller_madow_correction(self):
    p = np.array([[0.5, 0.5, 0.0, 0.0]])
    np.testing.assert_allclose(
        dfm.spread_entropy(dfm.CATEGORICAL, p, 10),
        [(np.log(2) + 1 / 20) / np.log(4)],
    )
    # A collapsed panel stays at 0 (one occupied bin).
    np.testing.assert_allclose(
        dfm.spread_entropy(dfm.CATEGORICAL, np.array([[1.0, 0.0]]), 10), [0.0]
    )
    # Multi-select: + 1 / (2 n) per option with 0 < rate < 1.
    np.testing.assert_allclose(
        dfm.spread_entropy(dfm.MULTI_SELECT, np.array([[0.5, 1.0]]), 5),
        [(np.log(2) + 0.1) / (2 * np.log(2))],
    )

  def test_twin_single_draws_are_one_per_persona(self):
    rows = []
    for u in range(30):
      for it, pred in enumerate(_CATS):
        rows.append(_cat(f"u{u}", "Pick", it, "Alpha", pred))
    q = dfm.build_question_data(pd.DataFrame(rows))[0][0]
    d = dfm.twin_single_draws(q, 7, seed=3)
    assert d is not None
    self.assertEqual(d.shape, (7, 30, 3))
    np.testing.assert_array_equal(d.sum(axis=2), 1.0)
    np.testing.assert_array_equal(d, dfm.twin_single_draws(q, 7, seed=3))
    self.assertIsNone(dfm.twin_single_draws(q, 0))

  def _perfect_twin_frame(self, n_users=10, n_q=60, n_samples=20, seed=0):
    # Every persona's twin answer distribution IS the population
    # distribution; humans are one draw each from it.
    rng = np.random.default_rng(seed)
    probs = [0.6, 0.3, 0.1]
    rows = []
    for q in range(n_q):
      for u in range(n_users):
        gt = _CATS[int(rng.choice(3, p=probs))]
        for it in range(n_samples):
          rows.append(
              _cat(f"u{u}", f"q{q}", it, gt, _CATS[int(rng.choice(3, p=probs))])
          )
    return pd.DataFrame(rows)

  def test_perfect_twin_scores_about_one(self):
    df = self._perfect_twin_frame()
    s = dfm.run_report(df, cfg=_NO_BOOT, fidelity_ceiling_draws=1000)["summary"]
    s = s[s["slice_type"] == "all"].set_index("metric")["estimate"]
    self.assertAlmostEqual(s[dfm.SPREAD_FIDELITY], 1.0, delta=0.25)
    # No systematic direction: the n-matched twin panel and the human panel
    # use the same estimator at the same n.
    self.assertLess(abs(s["share_too_narrow"] - s["share_too_wide"]), 0.2)


class RatioGuardTest(absltest.TestCase):

  def test_small_denominator_is_nan(self):
    f = np.array([[0.80, 0.81]])
    u = np.array([[0.79, 0.80]])
    c = np.array([[0.80, 0.81]])  # Denominator 0.01 < 0.02.
    self.assertTrue(np.isnan(dfm.crowd_fidelity_from_arrays(f, u, c)[0]))
    num, den = dfm.crowd_fidelity_parts(f, u, c)
    self.assertAlmostEqual(num[0], 0.01)
    self.assertAlmostEqual(den[0], 0.01)

  def test_summary_has_numerator_and_denominator(self):
    rep = dfm.run_report(
        _skewed_frame(), cfg=_NO_BOOT, fidelity_ceiling_draws=300
    )
    pq, s = rep["per_question"], rep["summary"]
    row = s[
        (s["metric"] == dfm.CROWD_FIDELITY) & (s["slice_type"] == "all")
    ].iloc[0]
    self.assertAlmostEqual(
        row["numerator"], pq["fidelity"].mean() - pq["fidelity_uniform"].mean()
    )
    self.assertAlmostEqual(
        row["denominator"],
        pq["fidelity_ceiling"].mean() - pq["fidelity_uniform"].mean(),
    )
    self.assertAlmostEqual(
        row["estimate"], row["numerator"] / row["denominator"]
    )
    row = s[
        (s["metric"] == dfm.SPREAD_FIDELITY) & (s["slice_type"] == "all")
    ].iloc[0]
    self.assertAlmostEqual(
        row["denominator"],
        pq["spread_error_collapse"].mean() - pq["spread_error_ceiling"].mean(),
    )


class FixedReferenceTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.full = _skewed_frame(n_users=60, seed=2)
    self.run_df = self.full[
        self.full["user_id"].isin({f"u{u:02d}" for u in range(15)})
    ].copy()

  def test_reference_equal_to_run_humans_matches_own_mode(self):
    rep = dfm.run_report(
        self.run_df,
        cfg=_NO_BOOT,
        fidelity_ceiling_draws=300,
        reference=_consolidated(self.run_df),
    )
    pq = rep["per_question"]
    self.assertTrue((pq["n_reference"] == 15).all())
    for col in (
        "fidelity",
        "fidelity_uniform",
        "fidelity_ceiling",
        "spread_error",
        "spread_error_collapse",
        "spread_error_ceiling",
    ):
      np.testing.assert_allclose(
          pq[col + dfm.FIXED_REF_SUFFIX], pq[col], err_msg=col
      )

  def test_full_panel_reference_rows_and_two_sample_ceiling(self):
    rep = dfm.run_report(
        self.run_df,
        cfg=_CFG,
        fidelity_ceiling_draws=300,
        reference=_consolidated(self.full),
    )
    pq, s = rep["per_question"], rep["summary"]
    self.assertTrue((pq["n_reference"] == 60).all())
    # (n=15, N_ref=60) reference panels are closer than two n=15 panels.
    self.assertGreater(
        pq["fidelity_ceiling_fixed_ref"].mean(), pq["fidelity_ceiling"].mean()
    )
    for metric in (dfm.CROWD_FIDELITY, dfm.SPREAD_FIDELITY):
      row = s[
          (s["metric"] == metric + dfm.FIXED_REF_SUFFIX)
          & (s["slice_type"] == "all")
      ]
      self.assertLen(row, 1)
      self.assertTrue(np.isfinite(row["ci_low"].iloc[0]))
    # Without a reference: no fixed-reference columns or rows (unchanged).
    rep = dfm.run_report(self.run_df, cfg=_NO_BOOT, fidelity_ceiling_draws=300)
    self.assertNotIn("fidelity_fixed_ref", rep["per_question"].columns)
    self.assertNotIn("n_reference", rep["per_question"].columns)
    self.assertFalse(
        rep["summary"]["metric"].str.endswith(dfm.FIXED_REF_SUFFIX).any()
    )

  def test_reference_mass_on_unknown_labels_drops_question(self):
    ref = _consolidated(self.full)
    cat = ref["Data description"].isin({
        validity_test_frames.CATEGORICAL_DESC.format(q=f"c{i}")
        for i in range(2)
    })
    self.assertTrue(cat.any())
    ref.loc[cat, "Data point"] = "Something else entirely"
    refs = dfm.reference_from_consolidated(
        ref, dfm.build_question_data(self.run_df)[0]
    )
    qtypes = {
        q.question_key: q.question_type
        for q in dfm.build_question_data(self.run_df)[0]
    }
    self.assertNotIn(dfm.CATEGORICAL, {qtypes[k] for k in refs})
    self.assertIn(dfm.LIKERT, {qtypes[k] for k in refs})


class PersonaWeightsTest(absltest.TestCase):

  def test_constant_weights_change_nothing(self):
    df = _skewed_frame(n_users=20)
    a = dfm.run_report(df, cfg=_CFG, fidelity_ceiling_draws=100)
    b = dfm.run_report(
        df,
        cfg=_CFG,
        fidelity_ceiling_draws=100,
        persona_weights={f"u{u:02d}": 3.0 for u in range(20)},
    )
    pd.testing.assert_frame_equal(a["summary"], b["summary"])

  def test_zero_weights_drop_personas(self):
    df = _skewed_frame(n_users=20)
    keep = {f"u{u:02d}" for u in range(10)}
    w = {f"u{u:02d}": 1.0 if f"u{u:02d}" in keep else 0.0 for u in range(20)}
    weighted = dfm.run_report(
        df, cfg=_NO_BOOT, persona_weights=w, fidelity_ceiling_draws=0
    )["per_question"]
    subset = dfm.run_report(
        df[df["user_id"].isin(keep)], cfg=_NO_BOOT, fidelity_ceiling_draws=0
    )["per_question"]
    np.testing.assert_allclose(
        weighted.set_index("question_key")
        .loc[subset["question_key"], "tvd"]
        .dropna()
        .to_numpy(),
        subset.set_index("question_key")["tvd"].dropna().to_numpy(),
    )


if __name__ == "__main__":
  absltest.main()
