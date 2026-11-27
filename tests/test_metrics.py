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
"""Tests for key metrics and persona-cluster CIs (SPEC section 3)."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pytest
import synth
from scipy import stats

from synthetic_respondent_eval.data import Item, encode_items, normalize_predictions
from synthetic_respondent_eval.metrics import (
  METRIC_COLUMNS,
  compute_key_metrics,
  jaccard,
  loo_crowd_answers,
  row_accuracy,
  similarity,
  spread,
  zero_shot_lift,
)


def _toy_item(qtype: str, human_rows: list[list[bool]], twin_rows: list[list[bool]],
              *, twin_valid: list[bool] | None = None, study_id: str = "s1",
              key: str = "q1", users: list[str] | None = None) -> Item:
  h = np.array(human_rows, dtype=bool)
  t = np.array(twin_rows, dtype=bool)
  n, k = h.shape
  tv = np.ones(n, dtype=bool) if twin_valid is None else np.array(twin_valid, dtype=bool)
  u = tuple(users) if users is not None else tuple(f"u{i}" for i in range(n))
  return Item(study_id=study_id, key=key, question_id=key, qtype=qtype,
              options=tuple(f"opt{j}" for j in range(k)), users=u,
              human=h, twin=t, twin_valid=tv)


def _row(df: pd.DataFrame, metric: str, qtype: str = "all_closed") -> pd.Series:
  sub = df[(df["metric"] == metric) & (df["question_type"] == qtype)]
  assert len(sub) == 1, f"Expected 1 row for {(metric, qtype)}, got {len(sub)}"
  return sub.iloc[0]


def test_row_accuracy_and_jaccard_hand_computed():
  # Likert K=5: 1 - |t - h| / 4, plus missing row -> NaN
  lik = _toy_item(
      "likert_ordinal",
      [[True, False, False, False, False],
       [False, True, False, False, False],
       [False, False, False, False, True],
       [False, False, True, False, False]],
      [[True, False, False, False, False],   # exact -> 1.0
       [False, False, True, False, False],   # |2-1|/4 -> 0.75
       [True, False, False, False, False],   # |0-4|/4 -> 0.0
       [False, False, False, False, False]], # missing -> NaN
  )
  acc = row_accuracy(lik, lik.twin)
  np.testing.assert_allclose(acc[:3], [1.0, 0.75, 0.0])
  assert math.isnan(acc[3])

  # Categorical: exact match 1/0, missing -> NaN
  cat = _toy_item(
      "categorical_nominal",
      [[True, False, False], [False, True, False], [False, False, True]],
      [[True, False, False], [True, False, False], [False, False, False]],
  )
  c_acc = row_accuracy(cat, cat.twin)
  np.testing.assert_allclose(c_acc[:2], [1.0, 0.0])
  assert math.isnan(c_acc[2])

  # Multi-select: Hamming accuracy & Jaccard (1 when both empty)
  ms = _toy_item(
      "multi_select",
      [[True, True, False, False],
       [True, False, False, False],
       [False, False, False, False],
       [True, False, False, False]],
      [[True, False, True, False],   # Hamming 2/4=0.5, Jaccard 1/3
       [True, False, False, False],  # Hamming 1.0, Jaccard 1.0
       [False, False, False, False], # row_accuracy NaN, Jaccard 1.0
       [False, False, False, False]],
  )
  m_acc = row_accuracy(ms, ms.twin)
  np.testing.assert_allclose(m_acc[:2], [0.5, 1.0])
  assert math.isnan(m_acc[2])
  assert math.isnan(m_acc[3])
  np.testing.assert_allclose(jaccard(ms, ms.twin), [1.0 / 3.0, 1.0, 1.0, 0.0])


def test_loo_crowd_answers_including_ties():
  # Likert lower median: indices [0, 1, 3, 4] -> leave-one-out:
  # leave 0 -> [1,3,4]->3; leave 1 -> [0,3,4]->3; leave 3 -> [0,1,4]->1; leave 4 -> [0,1,3]->1
  lik = _toy_item(
      "likert_ordinal",
      [[True, False, False, False, False],
       [False, True, False, False, False],
       [False, False, False, True, False],
       [False, False, False, False, True]],
      [[True, False, False, False, False]] * 4,
  )
  assert list(np.argmax(loo_crowd_answers(lik), axis=1)) == [3, 3, 1, 1]

  # Even n-1 lower median: indices [0, 3, 4] -> leave 0 -> [3,4] -> lower median 3
  lik3 = _toy_item(
      "likert_ordinal",
      [[True, False, False, False, False],
       [False, False, False, True, False],
       [False, False, False, False, True]],
      [[True, False, False, False, False]] * 3,
  )
  assert list(np.argmax(loo_crowd_answers(lik3), axis=1)) == [3, 0, 0]

  # Categorical mode with option-order tie breaking:
  # counts = [2, 2, 1]: leave 0 -> [1, 2, 1] -> opt1; leave 1 -> [2, 1, 1] -> opt0; leave 2 -> [2, 2, 0] -> opt0
  cat = _toy_item(
      "categorical_nominal",
      [[True, False, False], [True, False, False],
       [False, True, False], [False, True, False], [False, False, True]],
      [[True, False, False]] * 5,
  )
  assert list(np.argmax(loo_crowd_answers(cat), axis=1)) == [1, 1, 0, 0, 0]

  # Multi-select > 50% strict majority (n=5 -> >2 out of 4 -> >=3):
  # col sums = [3, 2, 1]: opt0 selected unless row has opt0 (then 2/4 = 50% -> False!)
  ms = _toy_item(
      "multi_select",
      [[True, True, False],
       [True, True, False],
       [True, False, True],
       [False, False, True],
       [False, False, True]],
      [[True, False, False]] * 5,
  )
  expected_loo = np.array([
      [False, False, False],  # others opt0=2/4, opt1=1/4, opt2=3/4? Wait: opt2 col sum=3 -> others=3/4=True!
      [False, False, True],
      [False, False, False],
      [True, False, False],
      [True, False, False],
  ])
  expected_loo[0, 2] = True  # row 0 has opt2=False so 3/4 > 50%
  expected_loo[1, 2] = True
  np.testing.assert_array_equal(loo_crowd_answers(ms), expected_loo)


def test_similarity_and_spread_hand_computed():
  # Likert W1/(K-1) verified against scipy.stats.wasserstein_distance
  p = np.array([0.5, 0.2, 0.2, 0.1])
  q = np.array([0.1, 0.3, 0.4, 0.2])
  grid = np.linspace(0.0, 1.0, 4)
  expected_w1 = 1.0 - float(stats.wasserstein_distance(grid, grid, p, q))
  assert similarity(p, q, "likert_ordinal") == pytest.approx(expected_w1)
  assert similarity(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), "likert_ordinal") == pytest.approx(0.0)

  # Categorical 1 - TVD
  assert similarity(np.array([0.7, 0.2, 0.1]), np.array([0.2, 0.5, 0.3]), "categorical_nominal") == pytest.approx(0.5)

  # Multi-select 1 - mean |rate_t - rate_h|
  assert similarity(np.array([0.8, 0.4]), np.array([0.6, 0.0]), "multi_select") == pytest.approx(0.7)

  # Spread: collapsed = 0, uniform includes Miller-Madow correction (unclipped), intermediate matches formula
  assert spread(np.array([10, 0, 0]), 10, "categorical_nominal") == pytest.approx(0.0)
  assert spread(np.array([5, 5, 5]), 15, "likert_ordinal") == pytest.approx(1.0 + 2.0 / (30.0 * math.log(3)))
  counts = np.array([6, 3, 1])
  h_plug = -(0.6 * math.log(0.6) + 0.3 * math.log(0.3) + 0.1 * math.log(0.1))
  h_mm = (h_plug + (3 - 1) / (2 * 10)) / math.log(3)
  assert spread(counts, 10, "categorical_nominal") == pytest.approx(h_mm)

  # Multi-select spread: mean corrected binary entropy / ln 2
  ms_counts = np.array([10, 5])  # opt0 collapsed (0.0), opt1 half-half (1 + 1/(20*ln2))
  assert spread(ms_counts, 10, "multi_select") == pytest.approx(0.5 * (1.0 + 1.0 / (20.0 * math.log(2))))


def test_toy_fidelity_anchors_reference_and_missing_twin_valid():
  # Two skewed items (ratio of means differs from mean of ratios)
  it1 = _toy_item(
      "categorical_nominal",
      [[True, False]] * 8 + [[False, True]] * 2,
      [[True, False]] * 6 + [[False, True]] * 2 + [[False, False]] * 2,
      twin_valid=[True] * 8 + [False] * 2,
      key="q1",
  )
  it2 = _toy_item(
      "categorical_nominal",
      [[True, False, False]] * 7 + [[False, True, False]] * 2 + [[False, False, True]],
      [[True, False, False]] * 7 + [[False, True, False]] * 2 + [[False, False, True]],
      key="q2",
  )
  df = compute_key_metrics([it1, it2], n_resamples=0, ceil_resamples=200, seed=0)
  assert tuple(df.columns) == METRIC_COLUMNS
  # Human panel LOO accuracy for it1 must use all 10 human rows (8/10 match opt0: 8*1 + 2*0 = 0.8),
  # unaffected by the 2 twin_valid=False rows.
  df_full = compute_key_metrics([_toy_item("categorical_nominal", it1.human.tolist(), it1.human.tolist())],
                                n_resamples=0, seed=0)
  df_miss = compute_key_metrics([it1], n_resamples=0, seed=0)
  assert _row(df_miss, "loo_crowd_accuracy", "categorical_nominal")["estimate"] == pytest.approx(
      _row(df_full, "loo_crowd_accuracy", "categorical_nominal")["estimate"]
  )
  assert _row(df_miss, "loo_crowd_accuracy", "categorical_nominal")["n_rows"] == 10
  assert _row(df_miss, "twin_accuracy", "categorical_nominal")["n_rows"] == 8

  # Fixed reference panel overrides P_h and ceiling pool
  ref = _toy_item("categorical_nominal", [[False, True]] * 9 + [[True, False]], [[False, True]] * 10, key="q1")
  df_ref = compute_key_metrics([it1], reference=[ref], n_resamples=0, ceil_resamples=100, seed=0)
  # it1 twin has 6/8=0.75 on opt0 while ref has 0.1 on opt0 -> far from ref, worse than uniform (0.5)
  assert _row(df_ref, "crowd_fidelity", "categorical_nominal")["estimate"] < 0.0

  # Items with < 5 valid synthetic answers are skipped; included flat items increment n_items_uninformative
  it_small = _toy_item("categorical_nominal", [[True, False]] * 4, [[True, False]] * 4, key="q_small")
  df_small = compute_key_metrics([it1, it_small], n_resamples=0, seed=0)
  cf_small = _row(df_small, "crowd_fidelity", "categorical_nominal")
  assert cf_small["n_items"] == 1
  assert cf_small["n_items_uninformative"] == 0
  it_flat = _toy_item("categorical_nominal", [[True, False]] * 5 + [[False, True]] * 5,
                      [[True, False]] * 5 + [[False, True]] * 5, key="q_flat")
  df_mix = compute_key_metrics([it1, it_flat], n_resamples=0, seed=0)
  cf_mix = _row(df_mix, "crowd_fidelity", "categorical_nominal")
  assert cf_mix["n_items"] == 2
  assert cf_mix["n_items_uninformative"] == 1
  df_only_small = compute_key_metrics([it_small], n_resamples=0, seed=0)
  cf_only = _row(df_only_small, "crowd_fidelity", "categorical_nominal")
  assert math.isnan(cf_only["estimate"]) and cf_only["n_items"] == 0


def test_synth_perfect_uniform_collapsed_and_determinism():
  t0 = time.monotonic()
  # Perfect twins -> crowd_fidelity > 1.0 and spread_fidelity > 1.0 (well above 1.0 vs two-sample ceiling)
  p_perf, _ = synth.make_study(seed=1, n_users=80, twin="perfect")
  items_perf = encode_items(normalize_predictions(p_perf))
  df_perf = compute_key_metrics(items_perf, n_resamples=200, seed=0)
  assert _row(df_perf, "crowd_fidelity")["estimate"] > 1.1
  assert _row(df_perf, "spread_fidelity")["estimate"] > 1.0
  assert _row(df_perf, "twin_accuracy")["estimate"] == pytest.approx(1.0)

  # Uniform twins with 2000 users -> crowd_fidelity within [-0.1, 0.1] for single-answer types
  p_uni, _ = synth.make_study(seed=2, n_users=2000, twin="uniform")
  items_uni = encode_items(normalize_predictions(p_uni))
  df_uni = compute_key_metrics(items_uni, n_resamples=100, seed=0)
  assert -0.1 <= _row(df_uni, "crowd_fidelity", "likert_ordinal")["estimate"] <= 0.1
  assert -0.1 <= _row(df_uni, "crowd_fidelity", "categorical_nominal")["estimate"] <= 0.1

  # Multi-select volume-matched know-nothing anchor: twins selecting every option at human mean rate
  rng_ms = np.random.default_rng(99)
  h_ms = rng_ms.random((2000, 4)) < np.array([0.85, 0.65, 0.35, 0.15])
  h_ms[~h_ms.any(axis=1), 0] = True
  mean_rate = float(h_ms.mean())
  t_ms = rng_ms.random((2000, 4)) < mean_rate
  t_ms[~t_ms.any(axis=1), 0] = True
  ms_uni = _toy_item("multi_select", h_ms.tolist(), t_ms.tolist(), key="ms_vol")
  df_ms_uni = compute_key_metrics([ms_uni], n_resamples=50, seed=0)
  assert -0.1 <= _row(df_ms_uni, "crowd_fidelity", "multi_select")["estimate"] <= 0.1

  # Collapsed twins -> spread_fidelity within [-0.1, 0.1] and relationship_fidelity_incl_collapsed == 0.0
  p_col, _ = synth.make_study(seed=3, n_users=80, twin="collapsed")
  items_col = encode_items(normalize_predictions(p_col))
  df_col = compute_key_metrics(items_col, n_resamples=100, seed=0)
  assert -0.1 <= _row(df_col, "spread_fidelity")["estimate"] <= 0.1
  assert _row(df_col, "relationship_fidelity_incl_collapsed", "likert_ordinal")["estimate"] == pytest.approx(0.0)
  assert math.isnan(_row(df_col, "relationship_fidelity", "likert_ordinal")["estimate"])

  # Same seed -> identical output
  df_perf2 = compute_key_metrics(items_perf, n_resamples=200, seed=0)
  pd.testing.assert_frame_equal(df_perf, df_perf2)

  # Relabeling user_ids (reversed) and shuffling row order do not change any estimate
  p_noisy, _ = synth.make_study(seed=4, n_users=60, twin="noisy", noise=0.3)
  df_orig = compute_key_metrics(encode_items(normalize_predictions(p_noisy)), n_resamples=50, seed=0)
  relabel = {f"u{i:03d}": f"z{999 - i:03d}" for i in range(60)}
  p_shuf = p_noisy.sample(frac=1.0, random_state=42).copy()
  p_shuf["user_id"] = p_shuf["user_id"].map(relabel)
  df_shuf = compute_key_metrics(encode_items(normalize_predictions(p_shuf)), n_resamples=50, seed=0)
  np.testing.assert_allclose(df_orig["estimate"].to_numpy(), df_shuf["estimate"].to_numpy(), equal_nan=True)
  assert time.monotonic() - t0 < 30.0


def test_ci_contains_estimate_and_relationship_partial_collapse():
  # Normal bootstrap intervals always contain estimate and match estimate +/- 1.96 * bootstrap_se
  # (clipped to [0, 1] for [0, 1]-bounded accuracy metrics).
  bounded = {"twin_accuracy", "loo_crowd_accuracy", "shuffled_persona_accuracy",
             "jaccard", "twin_accuracy_zero_shot"}
  for mode, noise in (("noisy", 0.35), ("perfect", 0.0), ("collapsed", 0.0)):
    p_panel, _ = synth.make_study(seed=5, n_users=60, twin=mode, noise=noise)
    df = compute_key_metrics(encode_items(normalize_predictions(p_panel)), n_resamples=200, seed=7)
    for _, r in df.iterrows():
      if math.isfinite(r["estimate"]) and math.isfinite(r["ci_low"]):
        assert r["ci_low"] <= r["estimate"] <= r["ci_high"]
        lo = r["estimate"] - 1.96 * r["bootstrap_se"]
        hi = r["estimate"] + 1.96 * r["bootstrap_se"]
        if r["metric"] in bounded:
          lo, hi = max(0.0, lo), min(1.0, hi)
        assert r["ci_low"] == pytest.approx(lo, abs=1e-12)
        assert r["ci_high"] == pytest.approx(hi, abs=1e-12)

  # 3 Likert items: 2 correlated, 1 collapsed in twin -> 1 non-collapsed pair, 2 collapsed pairs ->
  # incl_collapsed counts the collapsed pairs as r=0 while dropped-pairs has <3 pairs -> NaN.
  rng = np.random.default_rng(10)
  n = 30
  z = rng.normal(size=n)
  def _lik_mat(vals):
    idx = np.clip(np.digitize(vals, [-0.8, 0.0, 0.8]), 0, 3)
    m = np.zeros((n, 4), dtype=bool)
    m[np.arange(n), idx] = True
    return m
  h1 = _lik_mat(z + 0.2 * rng.normal(size=n))
  h2 = _lik_mat(z + 0.3 * rng.normal(size=n))
  h3 = _lik_mat(-z + 0.3 * rng.normal(size=n))
  collapsed_t = np.zeros((n, 4), dtype=bool)
  collapsed_t[:, 1] = True
  it1 = _toy_item("likert_ordinal", h1.tolist(), h1.tolist(), key="l1")
  it2 = _toy_item("likert_ordinal", h2.tolist(), h2.tolist(), key="l2")
  it3 = _toy_item("likert_ordinal", h3.tolist(), collapsed_t.tolist(), key="l3")
  df_part = compute_key_metrics([it1, it2, it3], n_resamples=50, seed=0)
  inc_est = _row(df_part, "relationship_fidelity_incl_collapsed", "likert_ordinal")["estimate"]
  drop_est = _row(df_part, "relationship_fidelity", "likert_ordinal")["estimate"]
  assert math.isfinite(inc_est) and inc_est > 0.0
  assert math.isnan(drop_est)
  # Verify incl_collapsed treats collapsed pairs (l1-l3, l2-l3) as r_t = 0.0
  v1 = np.argmax(h1, axis=1) / 3.0
  v2 = np.argmax(h2, axis=1) / 3.0
  v3 = np.argmax(h3, axis=1) / 3.0
  rh = np.array([np.corrcoef(v1, v2)[0, 1], np.corrcoef(v1, v3)[0, 1], np.corrcoef(v2, v3)[0, 1]])
  rt = np.array([np.corrcoef(v1, v2)[0, 1], 0.0, 0.0])
  raw_corr = float(np.corrcoef(rh, rt)[0, 1])
  assert 0.8 <= inc_est / raw_corr <= 1.25  # divided by finite-sample ceiling near 1.0


def test_zero_shot_lift_and_empty_inputs():
  assert compute_key_metrics([]).empty
  p_twin, _ = synth.make_study(seed=6, n_users=80, twin="noisy", noise=0.15)
  p_zs, _ = synth.make_study(seed=6, n_users=80, twin="uniform")
  # Ensure identical human panel between twin and zero-shot
  p_zs["ground_truth_point"] = p_twin["ground_truth_point"]
  items_t = encode_items(normalize_predictions(p_twin))
  items_z = encode_items(normalize_predictions(p_zs))
  df_lift = zero_shot_lift(items_t, items_z, n_resamples=200, seed=0)
  assert tuple(df_lift.columns) == METRIC_COLUMNS
  assert _row(df_lift, "twin_accuracy_lift_over_zero_shot")["estimate"] > 0.2
  assert _row(df_lift, "crowd_fidelity_lift_over_zero_shot")["estimate"] > 0.3
  assert _row(df_lift, "crowd_fidelity_zero_shot")["estimate"] < 0.2
  bounded = {"twin_accuracy_zero_shot"}
  for _, r in df_lift.iterrows():
    if math.isfinite(r["estimate"]) and math.isfinite(r["ci_low"]):
      assert r["ci_low"] <= r["estimate"] <= r["ci_high"]
      lo = r["estimate"] - 1.96 * r["bootstrap_se"]
      hi = r["estimate"] + 1.96 * r["bootstrap_se"]
      if r["metric"] in bounded:
        lo, hi = max(0.0, lo), min(1.0, hi)
      assert r["ci_low"] == pytest.approx(lo, abs=1e-12)
      assert r["ci_high"] == pytest.approx(hi, abs=1e-12)

  # Identical arms -> exact 0 lift and [0, 0] CI across all four lift metrics (paired bootstrap)
  df_zero = zero_shot_lift(items_t, items_t, n_resamples=100, seed=0)
  for m_name in ("twin_accuracy_lift_over_zero_shot", "persona_lift_over_zero_shot",
                 "crowd_fidelity_lift_over_zero_shot", "spread_fidelity_lift_over_zero_shot"):
    r0 = _row(df_zero, m_name)
    assert r0["estimate"] == pytest.approx(0.0)
    assert r0["ci_low"] == pytest.approx(0.0)
    assert r0["ci_high"] == pytest.approx(0.0)


def test_ratio_of_means_multistudy_pooled_and_validation():
  # Multi-study with overlapping user_ids and consistent study renaming invariance
  p1, _ = synth.make_study(seed=11, n_users=30, study_id="alpha", twin="noisy", noise=0.25)
  p2, _ = synth.make_study(seed=12, n_users=25, study_id="beta", twin="noisy", noise=0.25)
  both = pd.concat([p1, p2], ignore_index=True)
  df_a = compute_key_metrics(encode_items(normalize_predictions(both)), n_resamples=40, seed=0)
  renamed = both.replace({"study_id": {"alpha": "s_a", "beta": "s_b"}})
  df_b = compute_key_metrics(encode_items(normalize_predictions(renamed)), n_resamples=40, seed=0)
  np.testing.assert_allclose(df_a["estimate"].to_numpy(), df_b["estimate"].to_numpy(), equal_nan=True)
  assert _row(df_a, "twin_accuracy")["n_personas"] == 55

  # Error validation
  toy = _toy_item("categorical_nominal", [[True, False]], [[True, False]])
  with pytest.raises(ValueError):
    row_accuracy(toy, np.array([[True, False, False]]))
  with pytest.raises(ValueError):
    similarity(np.array([0.5, 0.5]), np.array([1.0]), "categorical_nominal")
  with pytest.raises(ValueError):
    spread(np.array([[5, 5]]), 10, "categorical_nominal")
  with pytest.raises(ValueError):
    similarity(np.array([0.5, 0.5]), np.array([0.5, 0.5]), "open_ended_text")
  assert math.isnan(similarity(np.array([0.0, 0.0]), np.array([0.5, 0.5]), "categorical_nominal"))
  assert spread(np.array([5, 5]), 0, "categorical_nominal") == 0.0
  assert zero_shot_lift([toy], []).empty


def test_likert_with_unranked_option():
  opts = tuple(synth.LIKERT) + ("Don't know",)

  def _oh(indices: list[int]) -> np.ndarray:
    m = np.zeros((len(indices), 6), dtype=bool)
    m[np.arange(len(indices)), indices] = True
    return m

  # row_accuracy: 1 - |v_t - v_h| on 5-point [0..1] when both ranked; exact match if either unranked.
  it_acc = Item(
      study_id="s1", key="q_dk", question_id="q_dk", qtype="likert_ordinal", options=opts,
      users=("u0", "u1", "u2", "u3", "u4"),
      human=_oh([4, 4, 5, 5, 0]),
      twin=_oh([3, 5, 5, 4, 4]),
      twin_valid=np.ones(5, dtype=bool),
  )
  np.testing.assert_allclose(row_accuracy(it_acc, it_acc.twin), [0.75, 0.0, 1.0, 0.0, 0.0])

  # LOO when >= half of others are ranked -> ranked lower median; < half -> modal option fallback.
  # [0, 2, 4, 5, 5]: leave 0 -> [2, 4, 5, 5] (2/4 ranked) -> 2; leave 5 -> [0, 2, 4, 5] (3/4 ranked) -> 2
  it_half = Item(
      study_id="s1", key="q_half", question_id="q_half", qtype="likert_ordinal", options=opts,
      users=tuple(f"u{i}" for i in range(5)),
      human=_oh([0, 2, 4, 5, 5]), twin=_oh([0, 2, 4, 5, 5]), twin_valid=np.ones(5, dtype=bool),
  )
  assert list(np.argmax(loo_crowd_answers(it_half), axis=1)) == [2, 0, 0, 2, 2]

  # [0, 4, 5, 5, 5]: leave 0 -> [4, 5, 5, 5] (1/4 < half ranked) -> mode 5;
  # leave 5 -> [0, 4, 5, 5] (2/4 ranked) -> lower median 0.
  it_mode = Item(
      study_id="s1", key="q_mode", question_id="q_mode", qtype="likert_ordinal", options=opts,
      users=tuple(f"u{i}" for i in range(5)),
      human=_oh([0, 4, 5, 5, 5]), twin=_oh([0, 4, 5, 5, 5]), twin_valid=np.ones(5, dtype=bool),
  )
  assert list(np.argmax(loo_crowd_answers(it_mode), axis=1)) == [5, 5, 0, 0, 0]

  df = compute_key_metrics([it_acc, it_half, it_mode], n_resamples=50, seed=0)
  assert _row(df, "twin_accuracy", "likert_ordinal")["estimate"] == pytest.approx((0.75 + 1.0 + 10.0) / 15.0)

  # Reversed positive-to-negative Likert options: lower median of ranked values picks lower rank
  rev_opts = tuple(reversed(synth.LIKERT)) + ("Don't know",)
  it_rev = Item(
      study_id="s1", key="q_rev", question_id="q_rev", qtype="likert_ordinal", options=rev_opts,
      users=tuple(f"u{i}" for i in range(4)),
      human=_oh([1, 2, 4, 5]),  # ranks [4, 3, 1, nan] -> ranked values [0.75, 0.5, 0.0]
      twin=_oh([1, 2, 4, 5]), twin_valid=np.ones(4, dtype=bool),
  )
  # leave 0 ([0.5, 0.0, nan]) -> lower median 0.0 -> idx 4;
  # leave 1 ([0.75, 0.0, nan]) -> lower median 0.0 -> idx 4;
  # leave 2 ([0.75, 0.5, nan]) -> lower median 0.5 -> idx 2;
  # leave 3 ([0.75, 0.5, 0.0]) -> lower median 0.5 -> idx 2.
  assert list(np.argmax(loo_crowd_answers(it_rev), axis=1)) == [4, 4, 2, 2]


def test_bootstrap_loo_excludes_all_copies_and_ci_contains_estimate():
  from synthetic_respondent_eval.metrics import _eval_acc_metrics, _prep_item

  # (a) Brute-force check on tiny panels with multiplicities (incl. weight 0 and repeated copies):
  # Resample LOO guess for respondent i must exclude ALL w_i copies of i.
  weights = np.array([[1.0, 1.0, 1.0, 1.0, 1.0],
                      [3.0, 0.0, 1.0, 1.0, 0.0],
                      [2.0, 2.0, 0.0, 1.0, 0.0]])
  cat = _toy_item(
      "categorical_nominal",
      [[True, False, False], [False, True, False], [False, True, False],
       [False, False, True], [True, False, False]],
      [[True, False, False]] * 5,
  )
  ms = _toy_item(
      "multi_select",
      [[True, True, False], [True, False, True], [False, True, True],
       [False, False, True], [True, False, False]],
      [[True, True, False]] * 5,
  )
  lik_opts = tuple(synth.LIKERT) + ("Don't know",)
  oh = np.zeros((5, 6), dtype=bool)
  oh[np.arange(5), [0, 2, 4, 5, 5]] = True
  lik = Item(study_id="s1", key="q_lik", question_id="q_lik", qtype="likert_ordinal",
             options=lik_opts, users=tuple(f"u{i}" for i in range(5)),
             human=oh, twin=oh, twin_valid=np.ones(5, dtype=bool))

  p_map = {("s1", f"u{i}"): i for i in range(5)}
  for it in (cat, ms, lik):
    rec = _prep_item(it, p_map, None, 10, 0)
    loo_vec = _eval_acc_metrics([rec], weights, 5)["loo_crowd_accuracy"][0]
    for b_idx, w in enumerate(weights):
      num, den = 0.0, 0.0
      for i in range(5):
        if w[i] == 0:
          continue
        others_idx = [j for j in range(5) if j != i for _ in range(int(w[j]))]
        if not others_idx:
          continue
        # Guess from other distinct respondents with their multiplicities, evaluated against row i.
        other_rows = it.human[others_idx]
        if it.qtype == "categorical_nominal":
          g_row = np.zeros(it.k, dtype=bool)
          g_row[int(np.argmax(other_rows.sum(axis=0)))] = True
          acc_i = float(np.argmax(g_row) == np.argmax(it.human[i]))
        elif it.qtype == "multi_select":
          g_row = (2 * other_rows.sum(axis=0)) > len(others_idx)
          acc_i = float(np.mean(g_row == it.human[i]))
        else:
          # Build miniature panel of [row i] + others and use exact 1-row LOO on row 0
          mini = Item(study_id="s1", key="m", question_id="m", qtype="likert_ordinal",
                      options=lik_opts, users=tuple(f"m{k}" for k in range(1 + len(others_idx))),
                      human=np.vstack([it.human[i : i + 1], other_rows]),
                      twin=np.vstack([it.human[i : i + 1], other_rows]),
                      twin_valid=np.ones(1 + len(others_idx), dtype=bool))
          acc_i = float(row_accuracy(mini, loo_crowd_answers(mini))[0])
        num += w[i] * acc_i
        den += w[i]
      assert loo_vec[b_idx] == pytest.approx(num / den)

  # (b) On synth data (n=40, noisy), persona_lift and loo_crowd_accuracy lie inside their 95% CIs
  # and over 30 seeds fall outside at most 15% of the time.
  outside_lift = 0
  outside_loo = 0
  for s in range(30):
    p_s, _ = synth.make_study(seed=s, n_users=40, twin="noisy", noise=0.3)
    df_s = compute_key_metrics(encode_items(normalize_predictions(p_s)), n_resamples=200, seed=s)
    r_lift = _row(df_s, "persona_lift")
    r_loo = _row(df_s, "loo_crowd_accuracy")
    if not (r_lift["ci_low"] <= r_lift["estimate"] <= r_lift["ci_high"]):
      outside_lift += 1
    if not (r_loo["ci_low"] <= r_loo["estimate"] <= r_loo["ci_high"]):
      outside_loo += 1
  assert outside_lift / 30.0 <= 0.15
  assert outside_loo / 30.0 <= 0.15


def test_reference_relationship_ceiling():
  # Reference panel differs in size and correlation structure from main panel:
  # relationship_fidelity and its ceiling must depend only on reference (not main's human answers).
  p_main_a, _ = synth.make_study(seed=20, n_users=15, twin="noisy", noise=0.2)
  p_main_b = p_main_a.copy()
  # Replace main human Likert answers with uncorrelated noise; keep twins & reference fixed.
  rng = np.random.default_rng(21)
  lik_mask = p_main_b["data_description"].isin([synth.Q_SAT, synth.Q_EASE, synth.Q_HELP])
  p_main_b.loc[lik_mask, "ground_truth_point"] = [
      synth.LIKERT[i] for i in rng.integers(0, len(synth.LIKERT), size=int(lik_mask.sum()))
  ]
  p_ref, _ = synth.make_study(seed=22, n_users=80, twin="perfect")
  ref_items = encode_items(normalize_predictions(p_ref))

  df_a = compute_key_metrics(encode_items(normalize_predictions(p_main_a)),
                             reference=ref_items, n_resamples=0, ceil_resamples=100, seed=0)
  df_b = compute_key_metrics(encode_items(normalize_predictions(p_main_b)),
                             reference=ref_items, n_resamples=0, ceil_resamples=100, seed=0)
  est_a = _row(df_a, "relationship_fidelity_incl_collapsed", "likert_ordinal")["estimate"]
  est_b = _row(df_b, "relationship_fidelity_incl_collapsed", "likert_ordinal")["estimate"]
  assert math.isfinite(est_a)
  assert est_a == pytest.approx(est_b, abs=1e-12)


def test_n_boot_nonfinite_and_five_percent_ci_cutoff(tmp_path):
  from synthetic_respondent_eval import report
  from synthetic_respondent_eval.metrics import _metric_row

  # <= 5% non-finite keeps normal CI (est +/- 1.96 * SE); > 5% sets ci_low/ci_high to NaN
  vals_ok = np.array([0.5] + [0.4] * 95 + [math.nan] * 5)
  # vals_ok has 5 NaNs out of 100 resamples (5.0% -> kept)
  row_ok = _metric_row("crowd_fidelity", "all_closed", "headline", vals_ok, 1, 10, 10)
  assert row_ok["n_boot_nonfinite"] == 5
  assert row_ok["bootstrap_se"] == pytest.approx(0.0)
  assert row_ok["bootstrap_bias"] == pytest.approx(-0.1)
  assert row_ok["ci_low"] == pytest.approx(0.5)
  assert row_ok["ci_high"] == pytest.approx(0.5)

  vals_var = np.array([0.5] + [0.3, 0.7, 0.4, 0.6] * 5)
  row_var = _metric_row("crowd_fidelity", "all_closed", "headline", vals_var, 1, 10, 10)
  expected_se = float(np.std(vals_var[1:], ddof=1))
  assert row_var["bootstrap_se"] == pytest.approx(expected_se)
  assert row_var["bootstrap_bias"] == pytest.approx(0.0)
  assert row_var["ci_low"] == pytest.approx(0.5 - 1.96 * expected_se)
  assert row_var["ci_high"] == pytest.approx(0.5 + 1.96 * expected_se)

  # Fewer than 20 finite resamples -> SE, bias, and CI all NaN and bias flag suppressed
  vals_few = np.array([0.5] + [0.2] * 19)
  row_few = _metric_row("crowd_fidelity", "all_closed", "headline", vals_few, 1, 10, 10)
  assert all(math.isnan(row_few[k]) for k in ("bootstrap_se", "bootstrap_bias", "ci_low", "ci_high"))
  sc_few = report.write_scorecard(
      tmp_path / "few", metrics=pd.DataFrame([row_few]), parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=19,
  )
  assert "(bias)" not in sc_few.read_text(encoding="utf-8")

  vals_bad = np.array([0.5] + [0.4] * 94 + [math.nan] * 6)
  row_bad = _metric_row("crowd_fidelity", "all_closed", "headline", vals_bad, 1, 10, 10)
  assert row_bad["n_boot_nonfinite"] == 6
  assert math.isnan(row_bad["ci_low"]) and math.isnan(row_bad["ci_high"])
  assert row_bad["bootstrap_se"] == pytest.approx(0.0)
  assert row_bad["bootstrap_bias"] == pytest.approx(-0.1)

  sc = report.write_scorecard(
      tmp_path, metrics=pd.DataFrame([row_bad]), parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=100,
  )
  assert "CI unavailable: 6% of resamples undefined" in sc.read_text(encoding="utf-8")


def test_flat_human_collapsed_twins_crowd_fidelity_bias_flag(tmp_path):
  from synthetic_respondent_eval import report

  p_panel, _ = synth.make_study(seed=7, n_users=30, twin="collapsed")
  df = compute_key_metrics(encode_items(normalize_predictions(p_panel)), n_resamples=500, seed=0)
  cf = _row(df, "crowd_fidelity", "all_closed")
  assert cf["bootstrap_bias"] > 0.0
  assert abs(cf["bootstrap_bias"]) > cf["bootstrap_se"]

  sc = report.write_scorecard(
      tmp_path, metrics=df, parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=500,
  )
  text = sc.read_text(encoding="utf-8")
  assert "(bias)" in text
  assert "Finite-sample bias on " in text
  assert "crowd_fidelity" in text
  assert "Compare arms on the same panel rather than reading the level." in text


def test_zero_shot_lift_paired_fidelity_and_unit_clipping():
  # When zero-shot skips half the rows (or an item), *_lift_over_zero_shot evaluates on paired
  # rows/items only and reports paired n_items/n_rows/n_personas.
  n = 20
  h = np.zeros((n, 3), dtype=bool)
  choices = np.array([0] * 8 + [1] * 1 + [2] * 1 + [0] * 2 + [1] * 5 + [2] * 3)
  h[np.arange(n), choices] = True
  t_ans = h.copy()
  t_ans[10:] = np.roll(h[10:], 1, axis=1)  # differs on second half
  z_valid = np.array([True] * 10 + [False] * 10)  # zero-shot only answers first 10 rows
  z_ans = h.copy()
  it_t = Item(study_id="s1", key="q1", question_id="q1", qtype="categorical_nominal",
              options=("A", "B", "C"), users=tuple(f"u{i}" for i in range(n)),
              human=h, twin=t_ans, twin_valid=np.ones(n, dtype=bool))
  it_z = Item(study_id="s1", key="q1", question_id="q1", qtype="categorical_nominal",
              options=("A", "B", "C"), users=tuple(f"u{i}" for i in range(n)),
              human=h, twin=z_ans, twin_valid=z_valid)
  # Extra item in twin only must not enter paired lift
  it_extra = Item(study_id="s1", key="q2", question_id="q2", qtype="categorical_nominal",
                  options=("A", "B", "C"), users=tuple(f"u{i}" for i in range(n)),
                  human=h, twin=t_ans, twin_valid=np.ones(n, dtype=bool))

  df = zero_shot_lift([it_t, it_extra], [it_z], n_resamples=100, seed=0)
  for metric in ("twin_accuracy_lift_over_zero_shot", "persona_lift_over_zero_shot",
                 "crowd_fidelity_lift_over_zero_shot", "spread_fidelity_lift_over_zero_shot"):
    r = _row(df, metric, "categorical_nominal")
    assert r["estimate"] == pytest.approx(0.0)
    assert r["n_items"] == 1
    assert r["n_rows"] == 10
    assert r["n_personas"] == 10

  # Bounded unit-interval clipping applies to *_zero_shot accuracy, not lifts
  h_hi = np.zeros((30, 3), dtype=bool)
  h_hi[np.arange(30), np.array([0, 1, 2] * 10)] = True
  t_hi = h_hi.copy()
  t_hi[0] = [False, True, False]
  z_hi = h_hi.copy()
  z_hi[1:3] = [[False, False, True], [True, False, False]]
  it_t_hi = Item(study_id="s1", key="qh", question_id="qh", qtype="categorical_nominal",
                 options=("A", "B", "C"), users=tuple(f"u{i}" for i in range(30)),
                 human=h_hi, twin=t_hi, twin_valid=np.ones(30, dtype=bool))
  it_z_hi = Item(study_id="s1", key="qh", question_id="qh", qtype="categorical_nominal",
                 options=("A", "B", "C"), users=tuple(f"u{i}" for i in range(30)),
                 human=h_hi, twin=z_hi, twin_valid=np.ones(30, dtype=bool))
  df_hi = zero_shot_lift([it_t_hi], [it_z_hi], n_resamples=200, seed=0)
  rz = _row(df_hi, "twin_accuracy_zero_shot", "categorical_nominal")
  assert rz["ci_low"] >= 0.0 and rz["ci_high"] <= 1.0


def test_relationship_fidelity_noisy_ceiling_guard(tmp_path):
  from synthetic_respondent_eval import report

  # Below threshold (ceiling < 0.2): estimate & CI are NaN, N counts remain, scorecard prints note
  rng_lo = np.random.default_rng(6)
  n_lo = 12
  items_lo = []
  for j in range(3):
    idx = rng_lo.integers(0, 4, size=n_lo)
    h = np.zeros((n_lo, 4), dtype=bool)
    h[np.arange(n_lo), idx] = True
    items_lo.append(Item(
        study_id="s1", key=f"q{j}", question_id=f"q{j}", qtype="likert_ordinal",
        options=("1", "2", "3", "4"), users=tuple(f"u{i}" for i in range(n_lo)),
        human=h, twin=h, twin_valid=np.ones(n_lo, dtype=bool),
    ))
  df_lo = compute_key_metrics(items_lo, n_resamples=40, ceil_resamples=200, seed=0)
  for m in ("relationship_fidelity_incl_collapsed", "relationship_fidelity"):
    r = _row(df_lo, m, "likert_ordinal")
    assert math.isnan(r["estimate"]) and math.isnan(r["ci_low"]) and math.isnan(r["ci_high"])
    assert r["n_items"] == 3 and r["n_rows"] == 36 and r["n_personas"] == 12
  sc_lo = report.write_scorecard(
      tmp_path / "lo", metrics=df_lo, parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=40,
  ).read_text(encoding="utf-8")
  assert "relationship_fidelity not reported: human correlation structure too noisy (ceiling < 0.2)" in sc_lo

  # Above threshold (ceiling >= 0.2): finite estimate & CI, note absent (even when twins collapse)
  rng_hi = np.random.default_rng(0)
  n_hi = 20
  z = rng_hi.normal(size=n_hi)
  items_hi = []
  items_hi_col = []
  t_col = np.zeros((n_hi, 4), dtype=bool)
  t_col[:, 0] = True
  for j, s in enumerate((1.5, 0.5, -1.5)):
    vals = s * z + 0.4 * rng_hi.normal(size=n_hi)
    idx = np.clip(np.digitize(vals, [-0.6, 0.0, 0.6]), 0, 3)
    h = np.zeros((n_hi, 4), dtype=bool)
    h[np.arange(n_hi), idx] = True
    items_hi.append(Item(
        study_id="s1", key=f"q{j}", question_id=f"q{j}", qtype="likert_ordinal",
        options=("1", "2", "3", "4"), users=tuple(f"u{i}" for i in range(n_hi)),
        human=h, twin=h, twin_valid=np.ones(n_hi, dtype=bool),
    ))
    items_hi_col.append(Item(
        study_id="s1", key=f"q{j}", question_id=f"q{j}", qtype="likert_ordinal",
        options=("1", "2", "3", "4"), users=tuple(f"u{i}" for i in range(n_hi)),
        human=h, twin=t_col, twin_valid=np.ones(n_hi, dtype=bool),
    ))
  df_hi = compute_key_metrics(items_hi, n_resamples=40, ceil_resamples=200, seed=0)
  for m in ("relationship_fidelity_incl_collapsed", "relationship_fidelity"):
    r = _row(df_hi, m, "likert_ordinal")
    assert math.isfinite(r["estimate"]) and math.isfinite(r["ci_low"]) and math.isfinite(r["ci_high"])
  sc_hi = report.write_scorecard(
      tmp_path / "hi", metrics=df_hi, parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=40,
  ).read_text(encoding="utf-8")
  assert "human correlation structure too noisy" not in sc_hi

  df_col = compute_key_metrics(items_hi_col, n_resamples=40, ceil_resamples=200, seed=0)
  assert _row(df_col, "relationship_fidelity_incl_collapsed", "likert_ordinal")["estimate"] == pytest.approx(0.0)
  assert math.isnan(_row(df_col, "relationship_fidelity", "likert_ordinal")["estimate"])
  sc_col = report.write_scorecard(
      tmp_path / "col", metrics=df_col, parity_summary=None,
      coding_agreement=None, forecast_summary=None, preregistered=True, n_resamples=40,
  ).read_text(encoding="utf-8")
  assert "human correlation structure too noisy" not in sc_col


