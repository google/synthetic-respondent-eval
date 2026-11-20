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

"""Tests for structure_subgroup_metrics."""

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import structure_subgroup_metrics as ssm
from synthetic_respondent_eval import validity_test_frames

_CFG = persona_level_frames.BootstrapConfig(num_resamples=20)


def _const_twin(y, _):
  del y
  return 3.0


class StructureTest(absltest.TestCase):

  def test_exact_twin_recovers_structure(self):
    df = validity_test_frames.likert_frame(n_users=80, n_iterations=1)
    est = persona_level_frames.estimand_frame(df)
    stats = ssm.structure_stats(est, min_overlap=30)
    self.assertAlmostEqual(stats["corr_of_item_correlations"], 1.0)
    self.assertAlmostEqual(stats["coherence_inflation_ratio"], 1.0)
    self.assertAlmostEqual(stats["sign_agreement_strong_pairs"], 1.0)

  def test_stereotyped_twin_inflates_coherence(self):
    # Twin derives every answer from the persona's q0 answer: perfectly
    # consistent across items, unlike people.
    df = validity_test_frames.likert_frame(n_users=80, n_iterations=1)
    q0 = df[df["data_id"].str.endswith("_q0")].set_index("user_id")[
        "ground_truth_numeric"
    ]
    is_even = df["data_id"].str[-1].astype(int) % 2 == 0
    anchor = df["user_id"].map(q0)
    df["predicted_numeric"] = np.where(is_even, anchor, 6.0 - anchor)
    stats = ssm.structure_stats(persona_level_frames.estimand_frame(df))
    self.assertGreater(stats["coherence_inflation_ratio"], 1.2)

  def test_report_rows_and_cis(self):
    df = validity_test_frames.likert_frame(
        n_users=60,
        n_iterations=1,
        twin_fn=lambda y, rng: y + rng.normal(scale=0.5),
    )
    rep = ssm.structure_report(df, cfg=_CFG)
    self.assertIn("corr_of_item_correlations", set(rep["metric"]))
    row = rep[
        (rep["metric"] == "corr_of_item_correlations")
        & (rep["item_pool"] == "all")
    ].iloc[0]
    self.assertLessEqual(row["ci_low"], row["estimate"])
    self.assertLessEqual(row["estimate"], row["ci_high"])

  def test_adaptive_min_overlap(self):
    self.assertEqual(ssm.resolve_min_overlap(None, 10), 6)
    self.assertEqual(ssm.resolve_min_overlap(None, 5), 5)
    self.assertEqual(ssm.resolve_min_overlap(None, 3), 5)
    self.assertEqual(ssm.resolve_min_overlap(None, 200), 30)
    self.assertEqual(ssm.resolve_min_overlap(8, 200), 8)
    # A 12-persona run gets pairs with the adaptive default (ceil(7.2) = 8)
    # but none with the old fixed 30.
    df = validity_test_frames.likert_frame(n_users=12, n_iterations=1)
    est = persona_level_frames.estimand_frame(df)
    self.assertNotEmpty(ssm.structure_stats(est))
    self.assertEmpty(ssm.structure_stats(est, min_overlap=30))
    rep = ssm.structure_report(df, cfg=_CFG, estimand_types=(None,))
    used = rep[rep["metric"] == "min_overlap"]["estimate"].iloc[0]
    self.assertEqual(used, 8.0)


def _consolidated(df):
  """Predictions-frame human answers in the consolidated CSV schema."""
  return pd.DataFrame({
      "User": df["user_id"].astype(str),
      "Study id": df["study_id"].astype(str),
      "Data type": df["data_type"].astype(str),
      "Data description": df["data_description"].astype(str),
      "Data point": df["ground_truth_point"].astype(str),
  }).drop_duplicates(["User", "Study id", "Data description"])


class ReferenceStructureTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.full = validity_test_frames.likert_frame(
        n_users=200, n_questions=8, n_iterations=1, seed=0
    )
    self.ref = ssm.reference_estimand_from_consolidated(
        _consolidated(self.full)
    )
    run_users = {f"u{u:03d}" for u in range(20)}
    self.run_frame = self.full[self.full["user_id"].isin(run_users)].copy()

  def test_reference_conversion_matches_pipeline_estimand(self):
    est = persona_level_frames.estimand_frame(self.full)
    merged = est.merge(
        self.ref, on=["user_id", "estimand_id"], suffixes=("_pred", "_ref")
    )
    self.assertLen(merged, len(est))
    np.testing.assert_allclose(merged["y_pred"], merged["y_ref"])
    self.assertTrue(self.ref["f"].isna().all())
    # Restricting to question keys keeps only those items.
    key = est["question_key"].iloc[0]
    sub = ssm.reference_estimand_from_consolidated(
        _consolidated(self.full), question_keys=[key]
    )
    self.assertEqual(set(sub["estimand_id"]), {key})

  def test_exact_twin_matches_same_n_human_yardstick(self):
    est = persona_level_frames.estimand_frame(self.run_frame)
    stats = ssm.reference_structure_stats(est, self.ref, n_draws=50)
    self.assertEqual(stats["n_reference_pairs"], 28)
    self.assertEqual(stats["mean_same_n"], 20)
    self.assertGreater(stats["corr_with_reference_twin"], 0.9)
    self.assertGreater(stats["corr_with_reference_same_n_human"], 0.9)
    self.assertAlmostEqual(stats["relationship_fidelity"], 1.0, delta=0.1)
    self.assertAlmostEqual(stats["sign_agreement_reference_twin"], 1.0)
    self.assertGreater(stats["sign_agreement_reference_same_n_human"], 0.9)
    self.assertAlmostEqual(stats["coherence_ratio_same_n"], 1.0, delta=0.25)
    self.assertLessEqual(
        stats["relationship_fidelity_ci_low"], stats["relationship_fidelity"]
    )
    self.assertGreaterEqual(
        stats["relationship_fidelity_ci_high"], stats["relationship_fidelity"]
    )
    self.assertBetween(stats["twin_percentile_in_same_n_human"], 0.0, 1.0)

  def test_draw_target_excludes_the_draw(self):
    rng = np.random.default_rng(0)
    values = rng.normal(size=(50, 2))
    values[:, 1] += values[:, 0]
    r_sub, r_comp = ssm._draw_corrs(values, 12, 5, np.random.default_rng(3))
    idx = np.argpartition(np.random.default_rng(3).random((5, 50)), 11, axis=1)[
        :, :12
    ]
    for d in range(5):
      inside = np.zeros(50, dtype=bool)
      inside[idx[d]] = True
      self.assertAlmostEqual(
          r_sub[d], np.corrcoef(values[inside].T)[0, 1], places=10
      )
      self.assertAlmostEqual(
          r_comp[d], np.corrcoef(values[~inside].T)[0, 1], places=10
      )

  def test_real_human_panel_at_half_the_reference_scores_about_one(self):
    # Run = half of the reference panel and the twin reproduces its humans
    # exactly: the twin IS a same-N human panel, so relationship fidelity
    # should be ~1 (the old shared-noise target biased this case).
    full = validity_test_frames.likert_frame(
        n_users=240, n_questions=8, n_iterations=1, seed=5
    )
    ref = ssm.reference_estimand_from_consolidated(_consolidated(full))
    run = full[full["user_id"].isin({f"u{u:03d}" for u in range(120)})]
    est = persona_level_frames.estimand_frame(run)
    est = est.assign(f=est["y"])
    stats = ssm.reference_structure_stats(est, ref, n_draws=100)
    self.assertEqual(stats["mean_same_n"], 120)
    self.assertAlmostEqual(stats["relationship_fidelity"], 1.0, delta=0.1)
    self.assertBetween(stats["twin_percentile_in_same_n_human"], 0.02, 0.98)

  def test_noise_twin_has_low_relationship_fidelity(self):
    rng = np.random.default_rng(4)
    run = self.run_frame.assign(
        predicted_numeric=rng.integers(1, 6, size=len(self.run_frame)).astype(
            float
        )
    )
    est = persona_level_frames.estimand_frame(run)
    stats = ssm.reference_structure_stats(est, self.ref, n_draws=50)
    self.assertLess(stats["relationship_fidelity"], 0.5)

  def test_report_adds_reference_rows(self):
    rep = ssm.structure_report(
        self.run_frame,
        cfg=_CFG,
        reference_estimand=self.ref,
        reference_n_draws=20,
    )
    ref_rows = rep[rep["metric"] == "relationship_fidelity"]
    self.assertLen(ref_rows, 3)  # One per pair scope.
    self.assertEqual(set(ref_rows["pair_scope"]), set(ssm.PAIR_SCOPES))
    self.assertEqual(set(ref_rows["item_pool"]), {"likert_mean"})
    self.assertEqual(set(ref_rows["pair_set"]), {ssm.PAIR_SET_OWN})
    for metric in (
        "corr_with_reference_twin",
        "corr_with_reference_same_n_human",
        "sign_agreement_reference_twin",
        "sign_agreement_reference_same_n_human",
        "coherence_ratio_same_n",
    ):
      self.assertIn(metric, set(rep["metric"]))
    # Without a reference the rows are absent.
    rep = ssm.structure_report(self.run_frame, cfg=_CFG)
    self.assertNotIn("relationship_fidelity", set(rep["metric"]))

  def test_pair_scopes_partition_pairs(self):
    est = persona_level_frames.estimand_frame(self.run_frame)
    pairs, draws = ssm.reference_pair_table(est, self.ref, n_draws=30)
    self.assertLen(pairs, 28)
    self.assertEqual(draws.shape, (28, 30, 2))
    # 8 questions round-robin over 3 studies: 3 + 3 + 1 within-study pairs.
    counts = pairs["pair_scope"].value_counts()
    self.assertEqual(counts[ssm.PAIR_SCOPE_WITHIN], 7)
    self.assertEqual(counts[ssm.PAIR_SCOPE_CROSS], 21)
    within = pairs[pairs["pair_scope"] == ssm.PAIR_SCOPE_WITHIN]
    self.assertTrue((within["study_a"] == within["study_b"]).all())
    n = {
        scope: ssm.reference_stats_from_pairs(pairs, draws, scope=scope)[
            "n_reference_pairs"
        ]
        for scope in ssm.PAIR_SCOPES
    }
    self.assertEqual(n[ssm.PAIR_SCOPE_ALL], 28)
    self.assertEqual(n[ssm.PAIR_SCOPE_WITHIN] + n[ssm.PAIR_SCOPE_CROSS], 28)
    # Same draws as the one-call API on the full pair set.
    full = ssm.reference_structure_stats(est, self.ref, n_draws=30)
    sub = ssm.reference_stats_from_pairs(pairs, draws)
    self.assertAlmostEqual(
        full["relationship_fidelity"], sub["relationship_fidelity"]
    )
    with self.assertRaisesRegex(ValueError, "pair scope"):
      ssm.reference_stats_from_pairs(pairs, draws, scope="nope")
    self.assertEqual(ssm.pair_key("b", "a"), ssm.pair_key("a", "b"))

  def test_common_pairs_restrict_and_details(self):
    est = persona_level_frames.estimand_frame(self.run_frame)
    pairs, _ = ssm.reference_pair_table(est, self.ref, n_draws=10)
    keep = set(pairs["pair_key"].iloc[:10]) | {"not <=> a pair"}
    details = {}
    rep = ssm.structure_report(
        self.run_frame,
        cfg=_CFG,
        reference_estimand=self.ref,
        reference_n_draws=10,
        reference_common_pairs=keep,
        details=details,
    )
    n = rep[
        (rep["metric"] == "n_reference_pairs")
        & (rep["pair_scope"] == ssm.PAIR_SCOPE_ALL)
    ].set_index("pair_set")["estimate"]
    self.assertEqual(n[ssm.PAIR_SET_OWN], 28)
    self.assertEqual(n[ssm.PAIR_SET_COMMON], 10)
    written = details["reference_pairs"]
    self.assertLen(written, 28)
    self.assertEqual(int(written["in_common_set"].sum()), 10)
    # Too few common pairs in a scope: only the count is reported.
    stats = ssm.reference_stats_from_pairs(
        pairs, np.zeros((len(pairs), 3)), pair_keys=list(keep)[:2]
    )
    self.assertLessEqual(stats["n_reference_pairs"], 2)
    self.assertNotIn("relationship_fidelity", stats)


class SubgroupTest(absltest.TestCase):

  def _frame_and_groups(self, twin_fn):
    df = validity_test_frames.likert_frame(
        n_users=120, n_iterations=1, twin_fn=twin_fn
    )
    lk = persona_level_frames.likert_persona_question(df)
    # Group by whether the persona answers q0 high: induces real differences.
    q0 = lk[lk["question_key"].str.contains("q0:")].set_index("user_id")
    groups = pd.Series(
        np.where(q0["gt_norm"] >= 0.5, "high", "low"), index=q0.index
    )
    return df, groups

  def test_exact_twin_recovers_subgroup_gaps(self):
    df, groups = self._frame_and_groups(None)
    est = persona_level_frames.estimand_frame(df)
    stats = ssm.subgroup_stats(est, groups, min_group_n=10)
    self.assertAlmostEqual(stats["corr_subgroup_deviation"], 1.0)
    self.assertAlmostEqual(stats["slope_twin_on_human_deviation"], 1.0)

  def test_constant_twin_flattens_gaps(self):
    df, groups = self._frame_and_groups(_const_twin)
    est = persona_level_frames.estimand_frame(df)
    stats = ssm.subgroup_stats(est, groups, min_group_n=10)
    self.assertAlmostEqual(stats["spread_ratio_twin_over_human"], 0.0)

  def test_report_and_profile_pivot(self):
    df, groups = self._frame_and_groups(
        lambda y, rng: y + rng.normal(scale=0.5)
    )
    consolidated = pd.DataFrame({
        "User": list(groups.index) * 2,
        "Data type": ["Profile"] * (2 * len(groups)),
        "Data description": (
            ["Segment"] * len(groups) + ["Ignored"] * len(groups)
        ),
        "Data point": list(groups.values) * 2,
    })
    attrs = ssm.profile_attributes_from_consolidated(
        consolidated, attributes=("Segment",)
    )
    self.assertEqual(list(attrs.columns), ["Segment"])
    rep = ssm.subgroup_report(df, attrs, min_group_n=10, cfg=_CFG)
    self.assertIn("corr_subgroup_deviation", set(rep["metric"]))
    levels = set(rep.loc[rep["metric"] == "twin_mae_in_level", "level"])
    self.assertEqual(levels, {"high", "low"})

  def test_subgroup_cis_bracket_estimates(self):
    # Noisy twin: the old bootstrap re-selected cells on each resample
    # (duplicated personas passed min_group_n) and its percentile CIs fell
    # below the estimate.
    df, groups = self._frame_and_groups(
        lambda y, rng: y + rng.normal(scale=1.0)
    )
    attrs = pd.DataFrame({"Segment": groups})
    rep = ssm.subgroup_report(
        df,
        attrs,
        estimand_types=(None,),
        min_group_n=10,
        cfg=persona_level_frames.BootstrapConfig(num_resamples=200),
    )
    for metric in (
        "corr_subgroup_deviation",
        "slope_twin_on_human_deviation",
        "spread_ratio_twin_over_human",
    ):
      row = rep[rep["metric"] == metric].iloc[0]
      center = row["estimate"]
      if row["ci_method"] == "basic":  # bias-corrected interval
        center -= row["bootstrap_bias"]
      self.assertLessEqual(row["ci_low"], center + 1e-9, metric)
      self.assertGreaterEqual(row["ci_high"], center - 1e-9, metric)

  def test_fixed_cells_are_reused(self):
    df, groups = self._frame_and_groups(None)
    est = persona_level_frames.estimand_frame(df)
    cells = ssm.subgroup_cells(est, groups, min_group_n=10)
    half = est[est["user_id"].isin(sorted(est["user_id"].unique())[:60])]
    stats = ssm.subgroup_stats(half, groups, min_group_n=10_000, cells=cells)
    self.assertLessEqual(stats["n_item_levels"], len(cells))
    self.assertGreater(stats["n_item_levels"], 0)


if __name__ == "__main__":
  absltest.main()
