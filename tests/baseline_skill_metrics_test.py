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

"""Unit tests for baseline_skill_metrics."""

import json

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics as bsm

_LIKERT_DESC = (
    "How satisfied are you? (1 = Very dissatisfied, 5 = Very satisfied)"
)


def _likert_score_fn(
    *,
    data_description,
    data_type,
    ground_truth_point,
    ground_truth_numeric,
    predicted_response_text,
    predicted_numeric,
):
  """Deterministic 1-5 Likert accuracy independent of description parsing."""
  del data_description, data_type, ground_truth_point
  if predicted_numeric is None:
    try:
      predicted_numeric = float(predicted_response_text)
    except ValueError:
      return None
  return 1.0 - abs(ground_truth_numeric - predicted_numeric) / 4.0


def _likert_frame(gt_by_user, pred_by_user, question="q1", iteration=1):
  rows = []
  for uid, gt in gt_by_user.items():
    rows.append({
        "iteration_id": iteration,
        "user_id": uid,
        "study_id": "s1",
        "data_id": f"{uid}_{question}",
        "data_description": f"{question}: {_LIKERT_DESC}",
        "data_type": "Survey response",
        "question_type": bsm.LIKERT,
        "ground_truth_point": str(gt),
        "ground_truth_numeric": float(gt),
        "predicted_numeric": float(pred_by_user[uid]),
        "predicted_response_text": str(pred_by_user[uid]),
    })
  return pd.DataFrame(rows)


def _mixed_frame():
  """Two iterations of 12 personas with one item of each closed type."""
  rng = np.random.default_rng(3)
  rows = []
  for it in (1, 2):
    for u in range(12):
      gt = int(rng.integers(1, 6))
      pred = int(np.clip(gt + rng.integers(-1, 2), 1, 5))
      rows.append({
          "iteration_id": it,
          "user_id": f"u{u}",
          "study_id": "s1",
          "data_id": f"u{u}_q1",
          "data_description": f"q1: {_LIKERT_DESC}",
          "data_type": "Survey response",
          "question_type": bsm.LIKERT,
          "ground_truth_point": str(gt),
          "ground_truth_numeric": float(gt),
          "predicted_numeric": float(pred),
          "predicted_response_text": str(pred),
      })
      cat = ["Alpha", "Beta", "Gamma"][int(rng.integers(0, 3))]
      pcat = ["Alpha", "Beta", "Gamma"][int(rng.integers(0, 3))]
      rows.append({
          "iteration_id": it,
          "user_id": f"u{u}",
          "study_id": "s1",
          "data_id": f"u{u}_q2",
          "data_description": (
              '[single] The question was: "Pick?". Question type:'
              " Single-select. The answer options were: • Alpha • Beta"
              " • Gamma"
          ),
          "data_type": "Survey response",
          "question_type": bsm.CATEGORICAL,
          "ground_truth_point": cat,
          "ground_truth_numeric": np.nan,
          "predicted_numeric": np.nan,
          "predicted_response_text": pcat if u % 5 else "",
      })
      ms = [c for c in ("Red", "Green", "Blue") if rng.random() < 0.5]
      pms = [c for c in ("Red", "Green", "Blue") if rng.random() < 0.5]
      rows.append({
          "iteration_id": it,
          "user_id": f"u{u}",
          "study_id": "s1",
          "data_id": f"u{u}_q3",
          "data_description": (
              '[multiple] The question was: "Colors?". Question type:'
              " Multi-select. The choices were: • Red • Green • Blue"
          ),
          "data_type": "Survey response",
          "question_type": bsm.MULTI_SELECT,
          "ground_truth_point": "; ".join(ms or ["Red"]),
          "ground_truth_numeric": np.nan,
          "predicted_numeric": np.nan,
          "predicted_response_text": ", ".join(pms),
      })
  return pd.DataFrame(rows)


class PopulationBaselineTest(absltest.TestCase):

  def test_likert_leave_one_out_median_excludes_self(self):
    df = bsm.add_question_key(
        _likert_frame({"a": 1, "b": 5, "c": 5}, {"a": 1, "b": 1, "c": 1})
    )
    pop = bsm.population_baseline_predictions(df).set_index("user_id")
    self.assertEqual(pop.loc["a", "pop_pred_numeric"], 5.0)
    self.assertEqual(pop.loc["b", "pop_pred_numeric"], 3.0)

  def test_categorical_leave_one_out_mode(self):
    rows = []
    for uid, ans in (("a", "Yes"), ("b", "Yes"), ("c", "No")):
      rows.append({
          "user_id": uid,
          "question_key": "k",
          "question_type": bsm.CATEGORICAL,
          "data_description": "Do you? Options: Yes, No",
          "ground_truth_point": ans,
          "ground_truth_numeric": None,
      })
    pop = bsm.population_baseline_predictions(pd.DataFrame(rows))
    pop = pop.set_index("user_id")
    self.assertEqual(pop.loc["c", "pop_pred_text"], "Yes")
    # For "a", the others are {Yes, No}: tie broken deterministically.
    self.assertIn(pop.loc["a", "pop_pred_text"], ("Yes", "No"))

  def test_multiselect_per_option_majority_excludes_self(self):
    rows = []
    for uid, ans in (("a", "x, y"), ("b", "x"), ("c", "x, z")):
      rows.append({
          "user_id": uid,
          "question_key": "k",
          "question_type": bsm.MULTI_SELECT,
          "data_description": "Pick all that apply",
          "ground_truth_point": ans,
          "ground_truth_numeric": None,
      })
    pop = bsm.population_baseline_predictions(pd.DataFrame(rows))
    pop = pop.set_index("user_id")
    self.assertEqual(json.loads(pop.loc["a", "pop_pred_text"]), ["x"])


class ShuffledBaselineTest(absltest.TestCase):

  def test_no_row_is_its_own_donor(self):
    gt = {f"u{i}": 1 + i % 5 for i in range(20)}
    pred = {u: float(i) for i, u in enumerate(gt)}
    df = bsm.add_question_key(_likert_frame(gt, pred))
    shuf = bsm.shuffled_persona_predictions(df, seed=3)
    self.assertTrue(
        (shuf["shuf_pred_numeric"].to_numpy() != df["predicted_numeric"]).all()
    )
    self.assertCountEqual(
        shuf["shuf_pred_numeric"].tolist(), df["predicted_numeric"].tolist()
    )

  def test_singleton_question_has_no_donor(self):
    df = bsm.add_question_key(_likert_frame({"a": 3}, {"a": 3}))
    shuf = bsm.shuffled_persona_predictions(df)
    self.assertTrue(np.isnan(shuf["shuf_pred_numeric"].iloc[0]))


class SkillReportTest(absltest.TestCase):

  def _report(self, df):
    return bsm.compute_skill_report(
        df,
        cfg=bsm.BootstrapConfig(num_resamples=200, seed=0),
        score_fn=_likert_score_fn,
    )

  def _metric(self, report, metric, segment=bsm.SEGMENT_ALL, qtype=None):
    # Default: the per-type row (the pooled all_closed row repeats the closed
    # metrics, so exclude it unless asked for).
    if qtype is None:
      report = report[report.question_type != bsm.ALL_CLOSED]
    else:
      report = report[report.question_type == qtype]
    row = report[(report.metric == metric) & (report.segment == segment)]
    self.assertLen(row, 1)
    return row.iloc[0]

  def test_all_closed_pools_types_and_persona_lift_is_difference(self):
    df = _mixed_frame()
    cfg = bsm.BootstrapConfig(num_resamples=100, seed=0)
    report = bsm.compute_skill_report(df, cfg=cfg)
    scored = bsm.score_with_baselines(df, seed=cfg.seed)
    pooled = scored.dropna(
        subset=["acc_twin", "acc_population", "acc_shuffled"]
    )
    twin = self._metric(report, "twin_accuracy", qtype=bsm.ALL_CLOSED)
    pop = self._metric(
        report, "population_baseline_accuracy", qtype=bsm.ALL_CLOSED
    )
    shuf = self._metric(
        report, "shuffled_persona_accuracy", qtype=bsm.ALL_CLOSED
    )
    self.assertEqual(twin.n_rows, len(pooled))
    self.assertAlmostEqual(twin.estimate, pooled["acc_twin"].mean())
    self.assertAlmostEqual(pop.estimate, pooled["acc_population"].mean())
    lift = self._metric(report, "persona_lift", qtype=bsm.ALL_CLOSED)
    self.assertAlmostEqual(lift.estimate, twin.estimate - pop.estimate)
    self.assertLessEqual(lift.ci_low, lift.estimate + 1e-9)
    self.assertGreaterEqual(lift.ci_high, lift.estimate - 1e-9)
    lift_s = self._metric(
        report, "persona_lift_vs_shuffled", qtype=bsm.ALL_CLOSED
    )
    self.assertAlmostEqual(lift_s.estimate, twin.estimate - shuf.estimate)
    # Per-type persona lift is reported for every closed type.
    for qtype in bsm.CLOSED_TYPES:
      t = self._metric(report, "twin_accuracy", qtype=qtype)
      p = self._metric(report, "population_baseline_accuracy", qtype=qtype)
      lt = self._metric(report, "persona_lift", qtype=qtype)
      self.assertAlmostEqual(lt.estimate, t.estimate - p.estimate)
    # closed_skill_rows keeps its old row set unless asked for the pool.
    rows = bsm.closed_skill_rows(scored, "all", cfg)
    self.assertNotIn(bsm.ALL_CLOSED, {r["question_type"] for r in rows})
    rows = bsm.closed_skill_rows(scored, "all", cfg, include_all_closed=True)
    self.assertIn(bsm.ALL_CLOSED, {r["question_type"] for r in rows})

  def test_perfect_twin_has_persona_lift(self):
    gt = {f"u{i}": 1 + i % 5 for i in range(30)}
    report = self._report(_likert_frame(gt, gt))
    pop = self._metric(report, "population_baseline_accuracy")
    lift = self._metric(report, "persona_lift", qtype=bsm.ALL_CLOSED)
    self.assertAlmostEqual(lift.estimate, 1.0 - pop.estimate)
    self.assertGreater(lift.estimate, 0.0)

  def test_perfect_twin_has_skill_one(self):
    gt = {f"u{i}": 1 + i % 5 for i in range(30)}
    report = self._report(_likert_frame(gt, gt))
    self.assertAlmostEqual(
        self._metric(report, "skill_vs_population").estimate, 1.0
    )
    self.assertAlmostEqual(
        self._metric(report, "within_question_r").estimate, 1.0
    )

  def test_constant_population_twin_has_no_persona_skill(self):
    rng = np.random.default_rng(0)
    frames = []
    for q in range(6):
      gt = {f"u{i}": int(rng.integers(1, 6)) for i in range(40)}
      med = float(np.median(list(gt.values())))
      frames.append(_likert_frame(gt, {u: med for u in gt}, question=f"q{q}"))
    report = self._report(pd.concat(frames, ignore_index=True))
    skill = self._metric(report, "skill_vs_population")
    self.assertLess(abs(skill.estimate), 0.1)
    self.assertLessEqual(skill.ci_low, 0.0)
    # Constant-per-question predictions carry zero within-question variance.
    self.assertTrue(
        np.isnan(self._metric(report, "within_question_r").estimate)
    )

  def test_within_question_r_recenters_under_resample_weights(self):
    # Two questions with opposite means; the twin tracks the human *within*
    # each question but with a per-question offset, so pooled r and
    # within-question r differ and the centring step matters.
    rng = np.random.default_rng(1)
    frames = []
    for q, (shift, offset) in enumerate(((1, 1), (3, -1))):
      gt = {
          f"u{i}": int(np.clip(shift + rng.integers(0, 3), 1, 5))
          for i in range(40)
      }
      pred = {u: int(np.clip(v + offset, 1, 5)) for u, v in gt.items()}
      frames.append(_likert_frame(gt, pred, question=f"q{q}"))
    df = pd.concat(frames, ignore_index=True)
    norm = bsm.likert_normalized(df)
    # Point estimate equals the full-sample residual correlation.
    expected = np.corrcoef(norm["gt_within"], norm["pred_within"])[0, 1]
    report = self._report(df)
    wq = self._metric(report, "within_question_r")
    self.assertAlmostEqual(wq.estimate, expected, places=6)
    self.assertLessEqual(wq.ci_low, wq.estimate + 1e-9)
    self.assertGreaterEqual(wq.ci_high, wq.estimate - 1e-9)
    # Under resample weights that drop one question entirely, the re-centred
    # statistic is still well defined and equals the single-question r.
    users = norm.groupby("user_id").size().index
    only_q0 = norm[norm["question_key"] == norm["question_key"].iloc[0]]
    w = np.ones((1, len(users)))
    r_all = bsm._within_question_corr_from_weights(norm, w, users)[0]  # pylint: disable=protected-access
    r_q0 = bsm._within_question_corr_from_weights(only_q0, w, users)[0]  # pylint: disable=protected-access
    self.assertFalse(np.isnan(r_all))
    self.assertFalse(np.isnan(r_q0))

  def test_ci_brackets_estimate_and_segments_split_by_study_count(self):
    gt = {f"u{i}": 1 + i % 5 for i in range(30)}
    pred = {u: min(5, v + 1) for u, v in gt.items()}
    df = _likert_frame(gt, pred)
    extra = df[df.user_id.isin(["u0", "u1"])].copy()
    extra["study_id"] = "s2"
    report = self._report(pd.concat([df, extra], ignore_index=True))
    twin = self._metric(report, "twin_accuracy")
    self.assertLessEqual(twin.ci_low, twin.estimate)
    self.assertGreaterEqual(twin.ci_high, twin.estimate)
    multi = self._metric(report, "twin_accuracy", bsm.SEGMENT_MULTI_STUDY)
    single = self._metric(report, "twin_accuracy", bsm.SEGMENT_SINGLE_STUDY)
    self.assertEqual(multi.n_personas, 2)
    self.assertEqual(single.n_personas, 28)

  def test_segments_use_full_record_study_counts_when_given(self):
    # Study split: each persona has only ONE study held out, but u0..u4
    # participated in 3 studies in the full records.
    gt = {f"u{i}": 1 + i % 5 for i in range(30)}
    df = _likert_frame(gt, gt)
    records = pd.DataFrame(
        [{"User": u, "Study id": "Profile"} for u in gt]
        + [{"User": u, "Study id": "s1"} for u in gt]
        + [
            {"User": f"u{i}", "Study id": s}
            for i in range(5)
            for s in ("s2", "s3")
        ]
    )
    counts = bsm.persona_study_counts_from_records(
        records, user_col="User", study_col="Study id"
    )
    self.assertEqual(counts["u0"], 3)  # Profile is not a study.
    self.assertEqual(counts["u9"], 1)
    report = bsm.compute_skill_report(
        df,
        cfg=bsm.BootstrapConfig(num_resamples=50, seed=0),
        score_fn=_likert_score_fn,
        persona_study_counts=counts,
    )
    multi = self._metric(report, "twin_accuracy", bsm.SEGMENT_MULTI_STUDY)
    single = self._metric(report, "twin_accuracy", bsm.SEGMENT_SINGLE_STUDY)
    self.assertEqual(multi.n_personas, 5)
    self.assertEqual(single.n_personas, 25)
    # Without the map, everyone looks single-study (the old bug).
    legacy = self._report(df)
    self.assertEmpty(legacy[legacy.segment == bsm.SEGMENT_MULTI_STUDY])

  def test_study_counts_from_record_objects_skip_context_rows(self):

    class _Rec:

      def __init__(self, user_id, study_id, is_study_item):
        self.user_id = user_id
        self.study_id = study_id
        self.is_study_item = is_study_item

    recs = [
        _Rec("a", "Profile", False),
        _Rec("a", "s1", True),
        _Rec("a", "s2", True),
        _Rec("b", "s1", True),
    ]
    self.assertEqual(
        bsm.persona_study_counts_from_records(recs), {"a": 2, "b": 1}
    )

  def test_qualitative_coverage_reported(self):
    df = pd.DataFrame([
        {
            "iteration_id": 1,
            "user_id": f"u{i}",
            "study_id": "s1",
            "data_description": "Tell us more",
            "data_type": "Survey response",
            "question_type": bsm.QUALITATIVE,
            "ground_truth_point": "x",
            "ground_truth_numeric": None,
            "predicted_numeric": None,
            "predicted_response_text": "y",
            "cosine_similarity": 0.8 if i < 2 else None,
            "llm_agreement_score": 4.0,
        }
        for i in range(4)
    ])
    report = self._report(df)
    self.assertAlmostEqual(
        self._metric(report, "cosine_similarity_coverage").estimate, 0.5
    )
    self.assertAlmostEqual(
        self._metric(report, "llm_agreement_score_coverage").estimate, 1.0
    )

  def test_missing_columns_raise(self):
    with self.assertRaisesRegex(ValueError, "missing columns"):
      bsm.compute_skill_report(pd.DataFrame({"user_id": ["a"]}))


class PositionLiftTest(absltest.TestCase):

  def _frame(self, n_users=30, n_items=20, good_until=10):
    rng = np.random.default_rng(0)
    rows = []
    gts = rng.integers(1, 6, size=(n_users, n_items))
    medians = np.median(gts, axis=0)
    for u in range(n_users):
      for i in range(n_items):
        gt = int(gts[u, i])
        pred = float(gt) if i < good_until else float(medians[i])
        rows.append({
            "iteration_id": 1,
            "user_id": f"u{u}",
            "study_id": "s1",
            "target_study_id": "s1",
            "data_id": f"item_{u * 100 + i}",
            "data_description": f"q{i:02d}: {_LIKERT_DESC}",
            "data_type": "Survey response",
            "question_type": bsm.LIKERT,
            "ground_truth_point": str(gt),
            "ground_truth_numeric": float(gt),
            "predicted_numeric": pred,
            "predicted_response_text": str(pred),
        })
    return pd.DataFrame(rows)

  def test_item_positions_data_id_fallback_and_item_order(self):
    df = _likert_frame({"a": 1}, {"a": 1})
    df = pd.concat(
        [
            df.assign(data_id=d, data_description=f"q{d}")
            for d in ("item_10", "item_2", "item_3")
        ],
        ignore_index=True,
    )
    pos = bsm.item_positions(df).set_index("data_description")
    self.assertEqual(pos.loc["qitem_2", "position"], 1)
    self.assertEqual(pos.loc["qitem_10", "position"], 3)
    self.assertAlmostEqual(pos.loc["qitem_3", "position_norm"], 0.5)
    self.assertEqual(set(pos["position_source"]), {"data_id"})
    order = pd.DataFrame({
        "study_id": "s1",
        "question_key": ["qitem_10", "qitem_3", "qitem_2"],
        "survey_position": [1, 2, 3],
        "source": "qualtrics_export",
    })
    pos = bsm.item_positions(df, order).set_index("data_description")
    self.assertEqual(pos.loc["qitem_10", "position"], 1)
    self.assertEqual(pos.loc["qitem_2", "position_norm"], 1.0)
    self.assertEqual(set(pos["position_source"]), {"qualtrics_export"})
    with self.assertRaisesRegex(ValueError, "missing columns"):
      bsm.item_positions(df, order.drop(columns=["survey_position"]))

  def test_lift_decays_with_position(self):
    df = self._frame()
    scored = bsm.score_with_baselines(df, score_fn=_likert_score_fn)
    rep = bsm.position_lift_report(
        scored,
        bsm.item_positions(df),
        bsm.BootstrapConfig(num_resamples=200, seed=0),
    )
    by = rep.set_index(["position_scheme", "position_bin", "metric"])
    early = by.loc[("bucket", "1-5", "persona_lift")]
    late = by.loc[("bucket", "16-30", "persona_lift")]
    self.assertGreater(early["estimate"], 0.2)
    # Late items: twin = full-sample median, close to the LOO baseline.
    self.assertLess(abs(late["estimate"]), 0.1)
    self.assertGreater(early["estimate"] - late["estimate"], 0.15)
    self.assertEqual(early["n_rows"], 30 * 5)
    self.assertNotIn(("bucket", "31+", "persona_lift"), by.index)
    self.assertIn(("decile", "d10", "skill_vs_population"), by.index)
    slope = by.loc[("linear", "position_norm", "persona_lift_slope")]
    self.assertLess(slope["estimate"], 0.0)
    self.assertLess(slope["ci_high"], 0.0)
    # Lift per bin equals twin - population accuracy.
    d1 = by.loc[("decile", "d01")]
    self.assertAlmostEqual(
        d1.loc["persona_lift", "estimate"],
        d1.loc["twin_accuracy", "estimate"]
        - d1.loc["population_baseline_accuracy", "estimate"],
    )
    self.assertEqual(set(rep["position_source"]), {"data_id"})


class CachedScoringEquivalenceTest(absltest.TestCase):
  """The memoized column scorer must match the per-row `apply` reference."""

  def test_cached_scores_match_rowwise_reference(self):
    df = _mixed_frame()
    fast = bsm.score_with_baselines(df, seed=5)
    # Reference: re-score the same prepared frame row by row.
    slow = bsm._score_with_baselines_rowwise(  # pylint: disable=protected-access
        fast.drop(columns=["acc_twin", "acc_population", "acc_shuffled"]),
        bsm.default_score_fn,
    )
    for col in ("acc_twin", "acc_population", "acc_shuffled"):
      a = pd.to_numeric(fast[col], errors="coerce").to_numpy(dtype=float)
      b = pd.to_numeric(slow[col], errors="coerce").to_numpy(dtype=float)
      np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=col)
      np.testing.assert_array_equal(
          a[~np.isnan(a)], b[~np.isnan(b)], err_msg=col
      )
    # Every column has at least one scored row of every closed type.
    for qtype in bsm.CLOSED_TYPES:
      sub = fast[fast["question_type"] == qtype]
      self.assertTrue(sub["acc_population"].notna().any(), qtype)

  def test_closed_rows_without_shuffled_are_identical(self):
    scored = bsm.score_with_baselines(_mixed_frame(), seed=1)
    # Same row set for both paths (the reduced path does not drop on
    # acc_shuffled, which is the point for pooled "all closed" slices).
    scored = scored.dropna(subset=["acc_shuffled"])
    cfg = bsm.BootstrapConfig(num_resamples=30, seed=2)
    full = bsm.closed_skill_rows(scored, "all", cfg)
    part = bsm.closed_skill_rows(scored, "all", cfg, include_shuffled=False)
    self.assertNotIn("shuffled_persona_accuracy", {r["metric"] for r in part})
    self.assertNotIn("skill_vs_shuffled", {r["metric"] for r in part})
    key = lambda r: (r["question_type"], r["metric"])
    full_by = {key(r): r for r in full}
    for r in part:
      self.assertEqual(r, full_by[key(r)])


if __name__ == "__main__":
  absltest.main()
