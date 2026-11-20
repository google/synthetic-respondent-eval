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

"""Unit tests for research_question_metrics."""

import json
import warnings

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import research_question_metrics as rqm

_SINGLE = (
    '[single] The question was: "Which touchpoint matters most?". Question'
    " type: Single-select. The answer options were: • Video channel page •"
    " Media kit • Instagram profile"
)
_MULTI = (
    '[multiple] The question was: "Which do you push back on?". Question type:'
    " Multi-select. The choices were: • Price / rate • Usage rights - where,"
    " and how long • Exclusivity"
)
_LIKERT_A = (
    '[single] The question was: "How comfortable (A)?". Question type:'
    " Single-select (Likert scale, 1 to 5 scale). The answer options were: •"
    " Very uncomfortable • Uncomfortable • Neutral • Comfortable • Very"
    " comfortable"
)
_LIKERT_B = _LIKERT_A.replace("(A)", "(B)")


def _rows(desc, qtype, gt, pred, iteration=1):
  return [
      {
          "iteration_id": iteration,
          "user_id": f"u{i}",
          "study_id": "S",
          "data_description": desc,
          "question_type": qtype,
          "ground_truth_point": g,
          "predicted_response_text": p,
          "is_dropped": False,
      }
      for i, (g, p) in enumerate(zip(gt, pred))
  ]


def _frame():
  rows = []
  rows += _rows(
      _SINGLE,
      rqm.CATEGORICAL,
      ["Video channel page"] * 6 + ["Media kit"] * 3 + ["Instagram profile"],
      ["Video channel page"] * 4 + ["Media kit"] * 6,
  )
  rows += _rows(
      _MULTI,
      rqm.MULTI_SELECT,
      ["Price / rate; Usage rights - where, and how long"] * 7
      + ["Exclusivity"] * 3,
      ["Price / rate, Usage rights - where, and how long"] * 2
      + ["Exclusivity"] * 8,
  )
  rows += _rows(_LIKERT_A, rqm.LIKERT, ["Comfortable"] * 10, ["Neutral"] * 10)
  rows += _rows(_LIKERT_B, rqm.LIKERT, ["Neutral"] * 10, ["Comfortable"] * 10)
  return pd.DataFrame(rows)


class ParseSelectionTest(absltest.TestCase):

  def test_multiselect_handles_commas_inside_options_and_both_delimiters(self):
    opts = rqm.item_options(_MULTI)
    self.assertLen(opts, 3)
    a = rqm.parse_selection(
        "Price / rate; Usage rights - where, and how long",
        opts,
        rqm.MULTI_SELECT,
    )
    b = rqm.parse_selection(
        "Price / rate, Usage rights - where, and how long",
        opts,
        rqm.MULTI_SELECT,
    )
    self.assertEqual(a, frozenset({0, 1}))
    self.assertEqual(a, b)

  def test_single_select_and_unparseable(self):
    opts = rqm.item_options(_SINGLE)
    self.assertEqual(
        rqm.parse_selection("Media kit", opts, rqm.CATEGORICAL), frozenset({1})
    )
    self.assertIsNone(rqm.parse_selection("", opts, rqm.CATEGORICAL))


class EvaluateSpecsTest(absltest.TestCase):

  def _specs(self):
    return [
        {
            "study_id": "S",
            "rq_id": "RQ1",
            "separability": "high",
            "checks": [{"type": "top_k_overlap", "item": _SINGLE[:40], "k": 1}],
        },
        {
            "study_id": "S",
            "rq_id": "RQ2",
            "separability": "high",
            "checks": [{
                "type": "threshold",
                "stat": {"item": _MULTI, "options": ["Price / rate"]},
                "threshold": 0.5,
            }],
        },
        {
            "study_id": "S",
            "rq_id": "RQ3",
            "separability": "low",
            "checks": [{
                "type": "order",
                "stat_a": {"item": _LIKERT_A, "mean": True},
                "stat_b": {"item": _LIKERT_B, "mean": True},
            }],
        },
        {
            "study_id": "S",
            "rq_id": "RQ4",
            "checks": [],
            "not_scored_reason": "qualitative",
        },
    ]

  def test_twin_conclusions_differ_from_humans(self):
    rq, checks = rqm.evaluate_specs(
        _frame(), self._specs(), cfg=rqm.BootstrapConfig(num_resamples=20)
    )
    by = rq.set_index("rq_id")
    self.assertEqual(by.loc["RQ4", "status"], "not_scored")
    # Humans: PlatformA top-1 (60%); twins: Media kit top-1 (60%).
    self.assertFalse(by.loc["RQ1", "pass"])
    # Humans 70% price, twins 20%.
    self.assertFalse(by.loc["RQ2", "pass"])
    # Humans A > B, twins A < B.
    self.assertFalse(by.loc["RQ3", "pass"])
    self.assertAlmostEqual(
        checks.set_index("rq_id").loc["RQ2", "human_value"], 0.7
    )
    self.assertTrue(
        (rq.loc[rq.status == "scored", "human_ceiling"] > 0.5).all()
    )

  def test_self_check_passes_everything(self):
    rq, _ = rqm.evaluate_specs(
        _frame(),
        self._specs(),
        cfg=rqm.BootstrapConfig(num_resamples=10),
        self_check=True,
    )
    scored = rq[rq.status == "scored"]
    self.assertLen(scored, 3)
    self.assertTrue(scored["pass"].all())
    self.assertTrue(np.allclose(scored["twin_boot_pass_rate"], 1.0))

  def test_dedupes_repeated_iterations_keeping_earliest(self):
    df = _frame()
    later = df.copy()
    later["iteration_id"] = 2
    later["predicted_response_text"] = later["ground_truth_point"]
    rq, _ = rqm.evaluate_specs(
        pd.concat([df, later]),
        self._specs()[:1],
        cfg=rqm.BootstrapConfig(num_resamples=0),
    )
    self.assertFalse(rq.iloc[0]["pass"])

  def test_segment_order_and_bad_reference(self):
    seg = {
        "type": "segment_order",
        "stat": {"item": _MULTI, "options": ["Exclusivity"]},
        "segment": {
            "item": _SINGLE,
            "group_a": ["Video channel page"],
            "group_b": ["Media kit", "Instagram profile"],
        },
    }
    specs = [
        {"study_id": "S", "rq_id": "SEG", "checks": [seg]},
        {
            "study_id": "S",
            "rq_id": "BAD",
            "checks": [{"type": "top_k_overlap", "item": "nope", "k": 1}],
        },
    ]
    rq, _ = rqm.evaluate_specs(
        _frame(),
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=0),
        self_check=True,
    )
    by = rq.set_index("rq_id")
    self.assertTrue(by.loc["SEG", "pass"])
    self.assertEqual(by.loc["BAD", "status"], "error")

  def test_load_specs_and_summary(self):
    specs = rqm.load_specs(json.dumps({"specs": self._specs()}))
    rq, _ = rqm.evaluate_specs(
        _frame(),
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=0),
        self_check=True,
    )
    summary = rqm.summarize(rq).set_index("study_id")
    self.assertEqual(summary.loc["ALL", "rq_match_rate"], 1.0)
    self.assertEqual(summary.loc["ALL", "n_high_sep"], 2)
    with self.assertRaises(rqm.SpecError):
      rqm.load_specs(
          json.dumps({
              "specs": [
                  {"study_id": "S", "rq_id": "X", "checks": [{"type": "bogus"}]}
              ]
          })
      )


class DistributionChecksTest(absltest.TestCase):

  def test_distribution_conclusions_match_row_conclusions(self):
    df = rqm.prepare_predictions(_frame())
    ev = rqm.StudyEvaluator(df)
    full = {u: 1.0 for u in ev.user_ids}
    checks = [
        {"type": "top_k_overlap", "item": _SINGLE, "k": 1},
        {
            "type": "threshold",
            "stat": {
                "item": _SINGLE,
                "options": ["Video channel page", "Media kit"],
            },
            "threshold": 0.85,
        },
        {
            "type": "order",
            "stat_a": {"item": _LIKERT_A, "mean": True},
            "stat_b": {"item": _LIKERT_B, "mean": True},
        },
        {"type": "rank_corr", "item": _SINGLE},
    ]
    for side in (rqm.HUMAN, rqm.TWIN):
      dists = {
          d: ev.distribution(d, side, full)
          for d in (_SINGLE, _LIKERT_A, _LIKERT_B)
      }

      def marginal_fn(ref, group, dists=dists):
        del group
        d = dists[rqm.resolve_item(list(dists), ref)]
        return rqm.ShareDistribution(
            d.options, d.question_type, d.shares, d.polarity
        )

      for c in checks:
        row_concl, row_val = ev.conclusion(c, side, full)
        dist_concl, dist_val = rqm.check_conclusion(c, marginal_fn)
        if c["type"] == "rank_corr":
          np.testing.assert_allclose(row_concl, dist_concl)
        else:
          self.assertEqual(row_concl, dist_concl, msg=(side, c["type"]))
          self.assertAlmostEqual(row_val, dist_val)

  def test_multiselect_union_needs_joint_distribution(self):
    dist = rqm.ShareDistribution(
        ["A", "B"], rqm.MULTI_SELECT, np.array([0.5, 0.5]), np.full(2, np.nan)
    )
    self.assertEqual(
        rqm.stat_from_distribution({"item": "x", "options": ["A"]}, dist), 0.5
    )
    with self.assertRaises(rqm.SpecError):
      rqm.stat_from_distribution({"item": "x", "options": ["A", "B"]}, dist)


class ExtendedChecksTest(absltest.TestCase):
  """diff_threshold / in_band / cross_item_rank_corr / diff_of_diffs."""

  _MEAN_A = {"item": _LIKERT_A, "mean": True}
  _MEAN_B = {"item": _LIKERT_B, "mean": True}
  _YT = {"item": _SINGLE, "options": ["Video channel page"]}
  _MK = {"item": _SINGLE, "options": ["Media kit"]}
  _SEG = {
      "item": _SINGLE,
      "group_a": ["Video channel page"],
      "group_b": ["Media kit", "Instagram profile"],
  }

  def _checks(self):
    return {
        "diff": {
            "type": "diff_threshold",
            "stat_a": self._YT,
            "stat_b": self._MK,
            "threshold": 0.2,
        },
        "seg_diff": {
            "type": "diff_threshold",
            "stat": {"item": _MULTI, "options": ["Exclusivity"]},
            "segment": self._SEG,
            "threshold": -0.5,
        },
        "band_tight": {
            "type": "in_band",
            "stat": self._MEAN_A,
            "tolerance": 0.5,
        },
        "band_wide": {
            "type": "in_band",
            "stat": self._MEAN_A,
            "tolerance": 1.5,
        },
        "band_abs": {"type": "in_band", "stat": self._YT, "band": [0.5, 0.7]},
        "tau": {
            "type": "cross_item_rank_corr",
            "stats": [self._MEAN_A, self._MEAN_B, self._YT, self._MK],
            "min_tau": 0.6,
        },
        "did": {
            "type": "diff_of_diffs",
            "stat_a": self._MEAN_A,
            "stat_b": self._MEAN_B,
            "stat_c": self._YT,
            "stat_d": self._MK,
        },
        "seg_did": {
            "type": "diff_of_diffs",
            "stat_a": self._MEAN_A,
            "stat_b": self._MEAN_B,
            "segment": self._SEG,
            "threshold": 0.0,
        },
    }

  def _evaluate(self, self_check):
    specs = [
        {"study_id": "S", "rq_id": k, "checks": [c]}
        for k, c in self._checks().items()
    ]
    rq, checks = rqm.evaluate_specs(
        _frame(),
        rqm.load_specs(json.dumps({"specs": specs})),
        cfg=rqm.BootstrapConfig(num_resamples=20),
        self_check=self_check,
    )
    return rq.set_index("rq_id"), checks.set_index("rq_id")

  def test_self_check_passes_every_new_check(self):
    rq, _ = self._evaluate(self_check=True)
    self.assertTrue((rq["status"] == "scored").all(), msg=rq.get("detail"))
    self.assertTrue(rq["pass"].all())
    # Twin == human: paired pass rate is 1; vs the fixed full-panel conclusion
    # the resampled twin panel is a resampled human panel, i.e. the ceiling.
    np.testing.assert_allclose(rq["twin_boot_pass_rate"], 1.0)
    np.testing.assert_allclose(
        rq["twin_boot_pass_rate_fixed_ref"], rq["human_ceiling"]
    )

  def test_twin_conclusions(self):
    rq, checks = self._evaluate(self_check=False)
    # Humans: YT - MK = 0.6 - 0.3 = 0.3 >= 0.2; twins: 0.4 - 0.6 < 0.2.
    self.assertFalse(rq.loc["diff", "pass"])
    self.assertAlmostEqual(checks.loc["diff", "human_value"], 0.3)
    # Twin Likert A mean is exactly one rank below the human mean.
    self.assertAlmostEqual(
        checks.loc["band_tight", "human_value"]
        - checks.loc["band_tight", "twin_value"],
        1.0,
    )
    self.assertFalse(rq.loc["band_tight", "pass"])
    self.assertTrue(rq.loc["band_wide", "pass"])
    # Human YT share 0.6 in [0.5, 0.7]; twin 0.4 is not.
    self.assertFalse(rq.loc["band_abs", "pass"])
    # Twins reverse A/B and YT/MK: rank correlation collapses.
    self.assertFalse(rq.loc["tau", "pass"])
    # Humans (A-B)-(YT-MK) > 0, twins < 0.
    self.assertFalse(rq.loc["did", "pass"])
    self.assertIn("twin_boot_pass_rate_fixed_ref", rq.columns)

  def test_more_than_four_checks_and_targets(self):
    checks = list(self._checks().values())
    self.assertGreater(len(checks), 4)
    rq, _ = rqm.evaluate_specs(
        _frame(),
        [{"study_id": "S", "rq_id": "MANY", "checks": checks}],
        cfg=rqm.BootstrapConfig(num_resamples=0),
        self_check=True,
    )
    self.assertEqual(rq.iloc[0]["n_checks"], len(checks))
    self.assertTrue(rq.iloc[0]["pass"])
    targets = rqm.check_targets(self._checks()["seg_did"])
    self.assertCountEqual(
        targets,
        [
            (_LIKERT_A, rqm.SEGMENT_A),
            (_LIKERT_A, rqm.SEGMENT_B),
            (_LIKERT_B, rqm.SEGMENT_A),
            (_LIKERT_B, rqm.SEGMENT_B),
        ],
    )
    self.assertEqual(
        rqm.check_targets(self._checks()["tau"]),
        [(_LIKERT_A, None), (_LIKERT_B, None), (_SINGLE, None)],
    )

  def test_min_checks_pass(self):
    c = self._checks()
    spec = {
        "study_id": "S",
        "rq_id": "K",
        "checks": [c["diff"], c["band_wide"]],
    }
    rq, _ = rqm.evaluate_specs(
        _frame(), [spec], cfg=rqm.BootstrapConfig(num_resamples=10)
    )
    self.assertFalse(rq.iloc[0]["pass"])  # twin fails `diff`
    rq, _ = rqm.evaluate_specs(
        _frame(),
        [dict(spec, min_checks_pass=1)],
        cfg=rqm.BootstrapConfig(num_resamples=10),
    )
    self.assertTrue(rq.iloc[0]["pass"])
    self.assertEqual(rq.iloc[0]["min_checks_pass"], 1)
    with self.assertRaises(rqm.SpecError):
      rqm.load_specs(json.dumps({"specs": [dict(spec, min_checks_pass=3)]}))

  def test_validation(self):
    bad = [
        {
            "type": "in_band",
            "stat": self._YT,
            "band": [0.1, 0.2],
            "tolerance": 0.1,
        },
        {"type": "in_band", "stat": self._YT, "band": [0.5, 0.1]},
        {"type": "cross_item_rank_corr", "stats": [self._YT, self._MK]},
        {"type": "diff_threshold", "stat_a": self._YT, "stat_b": self._MK},
        {"type": "diff_of_diffs", "stat_a": self._YT, "stat_b": self._MK},
    ]
    for c in bad:
      with self.assertRaises(rqm.SpecError, msg=c):
        rqm.load_specs(
            json.dumps(
                {"specs": [{"study_id": "S", "rq_id": "X", "checks": [c]}]}
            )
        )


class CodedLabelsAndSummaryTest(absltest.TestCase):

  def test_merge_coded_labels_scores_synthetic_items(self):
    coded_desc = (
        "[single] Coded label S/RQ9/stance. The question was:"
        ' "Stance?". Question type: Single-select. The answer'
        " options were: • positive • mixed • negative"
    )
    coded = pd.DataFrame(
        _rows(
            coded_desc,
            rqm.CATEGORICAL,
            ["positive"] * 3 + ["negative"],
            ["positive"] * 4,
        )
    )
    merged = rqm.merge_coded_labels(_frame(), coded)
    spec = [{
        "study_id": "S",
        "rq_id": "RQ9",
        "checks": [{
            "type": "threshold",
            "stat": {"item": coded_desc[:30], "options": ["positive"]},
            "threshold": 0.5,
        }],
    }]
    rq, _ = rqm.evaluate_specs(
        merged, spec, cfg=rqm.BootstrapConfig(num_resamples=0)
    )
    self.assertTrue(rq.iloc[0]["pass"])
    with self.assertRaises(ValueError):
      rqm.merge_coded_labels(_frame(), coded.drop(columns=["question_type"]))
    with self.assertRaises(ValueError):
      rqm.merge_coded_labels(
          _frame(),
          pd.DataFrame(
              _rows(_SINGLE, rqm.CATEGORICAL, ["Media kit"], ["Media kit"])
          ),
      )

  def test_summary_reports_low_separability_normalized(self):
    rq = pd.DataFrame({
        "study_id": ["S"] * 4,
        "rq_id": ["A", "B", "C", "D"],
        "status": ["scored"] * 4,
        "separability": ["high", "high", "low", "low"],
        "pass": [True, False, True, True],
        "twin_boot_pass_rate": [0.8, 0.2, 0.6, 0.6],
        "human_ceiling": [1.0, 1.0, 0.5, 0.5],
    })
    s = rqm.summarize(rq).set_index("study_id").loc["ALL"]
    self.assertEqual(s["n_low_sep"], 2)
    self.assertAlmostEqual(s["normalized_parity_high_sep"], 0.5)
    self.assertAlmostEqual(s["normalized_parity_low_sep"], 2.0)
    self.assertAlmostEqual(s["rq_match_rate_low_sep"], 1.0)

  def test_classify_three_state_outcomes(self):
    # Both inconclusive -> matched inconclusive
    res_null = rqm.classify_three_state_outcome(
        point_pass=False,
        human_ceiling=0.55,
        twin_self_stability=0.60,
        conclusive_threshold=0.80,
    )
    self.assertEqual(res_null["human_state"], "INCONCLUSIVE")
    self.assertEqual(res_null["twin_state"], "INCONCLUSIVE")
    self.assertTrue(res_null["three_state_pass"])
    self.assertEqual(
        res_null["parity_outcome"], "DIAGNOSTIC_INCONCLUSIVE_HUMAN"
    )
    self.assertEqual(res_null["error_type"], "MATCHED_INCONCLUSIVE")

    # Human inconclusive, Twin conclusive -> false certainty
    res_fd = rqm.classify_three_state_outcome(
        point_pass=True,
        human_ceiling=0.55,
        twin_self_stability=0.92,
        conclusive_threshold=0.80,
    )
    self.assertFalse(res_fd["three_state_pass"])
    self.assertEqual(res_fd["error_type"], "FALSE_CERTAINTY")

    # Human conclusive, Twin inconclusive -> missed signal
    res_fn = rqm.classify_three_state_outcome(
        point_pass=True,
        human_ceiling=0.95,
        twin_self_stability=0.55,
        conclusive_threshold=0.80,
    )
    self.assertFalse(res_fn["three_state_pass"])
    self.assertEqual(res_fn["error_type"], "MISSED_SIGNAL")

    # Both conclusive, opposite direction -> directional reversal
    res_sf = rqm.classify_three_state_outcome(
        point_pass=False,
        human_ceiling=0.95,
        twin_self_stability=0.90,
        conclusive_threshold=0.80,
    )
    self.assertFalse(res_sf["three_state_pass"])
    self.assertEqual(res_sf["error_type"], "DIRECTIONAL_REVERSAL")

  def test_point_estimate_grading_and_autodub_worked_example(self):
    # Exact worked example for closed-form verification:
    # RQ1 (P0, weight 9): Voice authenticity is top-1 coded concern AND >= 35%.
    # RQ2 (P1, weight 3): Long-form > Shorts willingness AND diff >= 0.15.
    coded_desc = (
        "[single] Coded label AUTODUB_PILOT/RQ1/concern_theme. The question"
        ' was: "Primary concern expressed about Auto-Dubbing.". Question type:'
        " Single-select. The answer options were: • Voice authenticity /"
        " robotic tone • Translation accuracy / cultural nuance • Revenue split"
        " / monetization • Channel analytics clutter • Not expressed"
    )
    adopt_desc = (
        '[single] AUTODUB_ADOPT. The question was: "Would you enable'
        ' Auto-Dubbing?". Question type: Single-select (Likert scale, 1 to 5'
        " scale). The answer options were: • Definitely not • Probably not •"
        " Unsure • Probably yes • Definitely yes"
    )
    fmt_desc = (
        '[single] FORMAT_PRIMARY. The question was: "Primary format?".'
        " Question type: Single-select. The answer options were: • Long-form"
        " VOD • Shorts"
    )

    rows = []
    zs_rows = []
    # 10 Long-form creators (8 say Probably yes, 2 say Unsure)
    # 10 Shorts creators (3 say Probably yes, 7 say Definitely not)
    for i in range(20):
      uid = f"u{i}"
      fmt = "Long-form VOD" if i < 10 else "Shorts"
      gt_adopt = (
          "Probably yes"
          if (i < 8 or (10 <= i < 13))
          else ("Unsure" if i < 10 else "Definitely not")
      )
      # Twin matches human on RQ1 (Voice authenticity 50% >= 35% and top-1)
      # but misses RQ2 diff >= 0.15 (Twin gives Long-form 50%, Shorts 40% -> diff 0.10 < 0.15)
      twin_adopt = (
          "Probably yes" if (i < 5 or (10 <= i < 14)) else "Definitely not"
      )
      # Zero-shot reverses RQ1 (Revenue split top-1) and misses RQ2
      zs_adopt = "Definitely not"

      gt_concern = (
          "Voice authenticity / robotic tone"
          if i < 10
          else (
              "Translation accuracy / cultural nuance"
              if i < 16
              else "Revenue split / monetization"
          )
      )
      twin_concern = gt_concern
      zs_concern = "Revenue split / monetization"

      for target_rows, adopt_ans, concern_ans in (
          (rows, twin_adopt, twin_concern),
          (zs_rows, zs_adopt, zs_concern),
      ):
        target_rows.append({
            "iteration_id": 1,
            "user_id": uid,
            "study_id": "AUTODUB_PILOT",
            "data_description": fmt_desc,
            "question_type": rqm.CATEGORICAL,
            "ground_truth_point": fmt,
            "predicted_response_text": fmt,
            "is_dropped": False,
        })
        target_rows.append({
            "iteration_id": 1,
            "user_id": uid,
            "study_id": "AUTODUB_PILOT",
            "data_description": adopt_desc,
            "question_type": rqm.LIKERT,
            "ground_truth_point": gt_adopt,
            "predicted_response_text": adopt_ans,
            "is_dropped": False,
        })
        target_rows.append({
            "iteration_id": 1,
            "user_id": uid,
            "study_id": "AUTODUB_PILOT",
            "data_description": coded_desc,
            "question_type": rqm.CATEGORICAL,
            "ground_truth_point": gt_concern,
            "predicted_response_text": concern_ans,
            "is_dropped": False,
        })

    specs = rqm.load_specs(
        json.dumps({
            "specs": [
                {
                    "study_id": "AUTODUB_PILOT",
                    "rq_id": "RQ1",
                    "stakes": "P0",
                    "checks": [
                        {
                            "type": "top_k",
                            "item": "coded:AUTODUB_PILOT:RQ1:concern_theme",
                            "k": 1,
                            "target_option": (
                                "Voice authenticity / robotic tone"
                            ),
                            "exclude_options": ["Not expressed"],
                        },
                        {
                            "type": "threshold",
                            "stat": {
                                "item": "coded:AUTODUB_PILOT:RQ1:concern_theme",
                                "options": [
                                    "Voice authenticity / robotic tone"
                                ],
                                "exclude_options": ["Not expressed"],
                            },
                            "threshold": 0.35,
                        },
                    ],
                },
                {
                    "study_id": "AUTODUB_PILOT",
                    "rq_id": "RQ2",
                    "stakes": "P1",
                    "checks": [
                        {
                            "type": "segment_order",
                            "stat": {
                                "item": "AUTODUB_ADOPT",
                                "options": ["Definitely yes", "Probably yes"],
                            },
                            "segment": {
                                "item": "FORMAT_PRIMARY",
                                "group_a": ["Long-form VOD"],
                                "group_b": ["Shorts"],
                            },
                        },
                        {
                            "type": "diff_threshold",
                            "stat": {
                                "item": "AUTODUB_ADOPT",
                                "options": ["Definitely yes", "Probably yes"],
                            },
                            "segment": {
                                "item": "FORMAT_PRIMARY",
                                "group_a": ["Long-form VOD"],
                                "group_b": ["Shorts"],
                            },
                            "threshold": 0.15,
                        },
                    ],
                },
            ]
        })
    )

    rq_twin, checks_twin = rqm.evaluate_specs(
        pd.DataFrame(rows),
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=20, seed=0),
    )
    rq_zs, _ = rqm.evaluate_specs(
        pd.DataFrame(zs_rows),
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=20, seed=0),
    )

    by_rq = rq_twin.set_index("rq_id")
    # RQ1 (P0, weight 9): Human=TRUE, Twin=TRUE -> pass=True, three_state_pass=True
    self.assertEqual(by_rq.loc["RQ1", "human_verdict"], "TRUE")
    self.assertEqual(by_rq.loc["RQ1", "twin_verdict"], "TRUE")
    self.assertEqual(by_rq.loc["RQ1", "human_state"], "CONCLUSIVE")
    self.assertEqual(by_rq.loc["RQ1", "twin_state"], "CONCLUSIVE")
    self.assertTrue(by_rq.loc["RQ1", "pass"])
    self.assertEqual(float(by_rq.loc["RQ1", "stakes_weight"]), 9.0)

    # RQ2 (P1, weight 3): Human=TRUE (0.8 - 0.3 = 0.5 >= 0.15), Twin=FALSE (0.5 - 0.4 = 0.10 < 0.15)
    self.assertEqual(by_rq.loc["RQ2", "human_verdict"], "TRUE")
    self.assertEqual(by_rq.loc["RQ2", "twin_verdict"], "FALSE")
    self.assertFalse(by_rq.loc["RQ2", "pass"])
    self.assertEqual(float(by_rq.loc["RQ2", "stakes_weight"]), 3.0)

    # Check 1 of RQ2 (segment_order) passed, Check 2 (diff_threshold) failed
    rq2_checks = checks_twin[checks_twin["rq_id"] == "RQ2"].sort_values(
        "check_index"
    )
    self.assertEqual(rq2_checks["pass"].tolist(), [True, False])

    # Summary: Stakes-weighted parity = 9 / (9 + 3) = 0.75; unweighted = 0.50
    summary = rqm.summarize(rq_twin, zero_shot_rq_frame=rq_zs).set_index(
        "study_id"
    )
    all_row = summary.loc["ALL"]
    self.assertAlmostEqual(float(all_row["rq_match_rate"]), 0.50)
    self.assertAlmostEqual(float(all_row["stakes_weighted_parity"]), 0.75)
    self.assertAlmostEqual(float(all_row["zero_shot_rq_match_rate"]), 0.0)
    self.assertAlmostEqual(
        float(all_row["stakes_weighted_lift_over_zero_shot"]), 0.75
    )

  def test_normalized_scale_mean_and_inter_item_corr_stat(self):
    df = _frame()
    specs = rqm.load_specs(
        json.dumps({
            "specs": [
                {
                    "study_id": "S",
                    "rq_id": "NORM_MEAN",
                    "checks": [{
                        "type": "threshold",
                        "stat": {
                            "item": _LIKERT_A,
                            "mean": True,
                            "normalized": True,
                        },
                        "threshold": 0.70,
                    }],
                },
                {
                    "study_id": "S",
                    "rq_id": "INTER_CORR",
                    "checks": [{
                        "type": "in_band",
                        "stat": {
                            "corr": True,
                            "item_a": _SINGLE,
                            "item_b": _MULTI,
                        },
                        "tolerance": 0.25,
                    }],
                },
            ]
        })
    )
    rq, checks = rqm.evaluate_specs(
        df,
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=0),
        self_check=True,
    )
    by_rq = rq.set_index("rq_id")
    self.assertTrue(by_rq.loc["NORM_MEAN", "pass"])
    # Comfortable is rank 4 on 1..5 -> normalized (4-1)/(5-1) = 0.75
    self.assertAlmostEqual(
        float(checks.set_index("rq_id").loc["NORM_MEAN", "human_value"]), 0.75
    )
    self.assertTrue(by_rq.loc["INTER_CORR", "pass"])


class ExcludeOptionsAndCaveatTest(absltest.TestCase):
  """Regression tests for review findings on stat exclusion and caveats."""

  _STANCE = (
      '[single] Coded label S/RQ1/stance. The question was: "Stance?".'
      " Question type: Single-select. The answer options were: • Positive"
      " • Negative • Not expressed"
  )
  _RATING = (
      '[single] Coded label S/RQ1/rating. The question was: "Rating?".'
      " Question type: Single-select. The answer options were: • Very poor"
      " • Poor • Fair • Good • Excellent • Not expressed"
  )

  def _frame(self):
    # 10 humans: 4 Positive, 2 Negative, 4 Not expressed.
    # Among expressed humans Positive share = 4/6 = 0.667 (>= 0.6); among all
    # humans it is 0.4 (< 0.6). Twins: 6 Positive, 4 NE -> 0.6 raw, 1.0 excl.
    rows = _rows(
        self._STANCE,
        rqm.CATEGORICAL,
        ["Positive"] * 4 + ["Negative"] * 2 + ["Not expressed"] * 4,
        ["Positive"] * 6 + ["Not expressed"] * 4,
    )
    # Ratings: 3 humans pick only "Not expressed" (unranked) -> must not warn.
    rows += _rows(
        self._RATING,
        rqm.LIKERT,
        ["Good"] * 4 + ["Excellent"] * 3 + ["Not expressed"] * 3,
        ["Good"] * 7 + ["Not expressed"] * 3,
    )
    return pd.DataFrame(rows)

  def test_threshold_stat_honours_exclude_options(self):
    with_excl = {
        "type": "threshold",
        "threshold": 0.6,
        "stat": {
            "item": self._STANCE,
            "options": ["Positive"],
            "exclude_options": ["Not expressed"],
        },
    }
    without = {
        "type": "threshold",
        "threshold": 0.6,
        "stat": {"item": self._STANCE, "options": ["Positive"]},
    }
    rq, checks = rqm.evaluate_specs(
        self._frame(),
        [
            {"study_id": "S", "rq_id": "EXCL", "checks": [with_excl]},
            {"study_id": "S", "rq_id": "RAW", "checks": [without]},
        ],
        cfg=rqm.BootstrapConfig(num_resamples=0),
    )
    by = checks.set_index("rq_id")
    self.assertAlmostEqual(by.loc["EXCL", "human_value"], 4 / 6)
    self.assertAlmostEqual(by.loc["EXCL", "twin_value"], 1.0)
    self.assertAlmostEqual(by.loc["RAW", "human_value"], 0.4)
    self.assertAlmostEqual(by.loc["RAW", "twin_value"], 0.6)
    # Excluding "Not expressed": both >= 0.6 -> match. Raw: human < 0.6 but
    # twin >= 0.6 -> mismatch.
    self.assertTrue(rq.set_index("rq_id").loc["EXCL", "pass"])
    self.assertFalse(rq.set_index("rq_id").loc["RAW", "pass"])
    with self.assertRaises(rqm.SpecError):
      rqm.stat_from_distribution(
          {
              "item": "x",
              "options": ["Positive"],
              "exclude_options": ["Positive"],
          },
          rqm.ShareDistribution(
              ["Positive", "Negative"],
              rqm.CATEGORICAL,
              np.array([0.5, 0.5]),
              np.full(2, np.nan),
          ),
      )

  def test_mean_on_rows_selecting_only_unranked_option_is_warning_free(self):
    spec = [{
        "study_id": "S",
        "rq_id": "MEAN",
        "checks": [{
            "type": "threshold",
            "threshold": 3.5,
            "stat": {
                "item": self._RATING,
                "mean": True,
                "exclude_options": ["Not expressed"],
            },
        }],
    }]
    with warnings.catch_warnings():
      warnings.simplefilter("error", RuntimeWarning)
      rq, checks = rqm.evaluate_specs(
          self._frame(), spec, cfg=rqm.BootstrapConfig(num_resamples=30)
      )
    # Humans: (4*4 + 3*5) / 7 = 4.43; twins: 4.0; both >= 3.5.
    self.assertAlmostEqual(checks.iloc[0]["human_value"], 31 / 7)
    self.assertAlmostEqual(checks.iloc[0]["twin_value"], 4.0)
    self.assertTrue(rq.iloc[0]["pass"])

  def test_respondent_polarity_vectorized(self):
    pol = np.array([1.0, 2.0, np.nan])
    m = np.array([
        [True, False, False],
        [False, False, True],
        [True, True, True],
        [False, False, False],
    ])
    np.testing.assert_allclose(
        rqm.respondent_polarity(m, pol), [1.0, np.nan, 1.5, np.nan]
    )
    np.testing.assert_allclose(
        rqm.respondent_polarity(m, pol, excluded=[0]),
        [np.nan, np.nan, 2.0, np.nan],
    )

  def test_sampling_risk_caveat_count_ignores_none(self):
    rq = pd.DataFrame({
        "study_id": ["S"] * 3,
        "rq_id": ["A", "B", "C"],
        "status": ["scored"] * 3,
        "separability": ["high"] * 3,
        "pass": [True, False, True],
        "twin_boot_pass_rate": [0.9, 0.2, 0.7],
        "human_ceiling": [1.0, 0.5, 0.9],
        "sampling_risk_caveat": [
            rqm.SAMPLING_RISK_NONE,
            rqm.SAMPLING_RISK_LOW_STABILITY,
            rqm.SAMPLING_RISK_NONE,
        ],
    })
    s = rqm.summarize(rq).set_index("study_id").loc["ALL"]
    self.assertEqual(int(s["n_sampling_risk_caveat"]), 1)

  def test_min_personas_marks_rq_not_scored(self):
    spec = [{
        "study_id": "S",
        "rq_id": "SMALL",
        "checks": [{"type": "top_k", "item": self._STANCE, "k": 1}],
    }]
    rq, _ = rqm.evaluate_specs(
        self._frame(),
        spec,
        cfg=rqm.BootstrapConfig(num_resamples=0, min_personas=20),
    )
    self.assertEqual(rq.iloc[0]["status"], "not_scored")
    self.assertIn("insufficient_personas", rq.iloc[0]["detail"])
    rq, _ = rqm.evaluate_specs(
        self._frame(),
        spec,
        cfg=rqm.BootstrapConfig(num_resamples=0, min_personas=5),
    )
    self.assertEqual(rq.iloc[0]["status"], "scored")


class BootstrapWeightMatrixTest(absltest.TestCase):
  """Regression: the (B, n_users) weight-matrix bootstrap reproduces the

  per-draw dict bootstrap (values frozen before the refactor, seed=7).
  """

  _MEAN_A = {"item": _LIKERT_A, "mean": True}
  _YT = {"item": _SINGLE, "options": ["Video channel page"]}
  _MK = {"item": _SINGLE, "options": ["Media kit"]}
  _SEG = {
      "item": _SINGLE,
      "group_a": ["Video channel page"],
      "group_b": ["Media kit", "Instagram profile"],
  }

  def _frame(self):
    # Noisy twin so that pass rates are strictly between 0 and 1.
    rows = []
    rows += _rows(
        _SINGLE,
        rqm.CATEGORICAL,
        ["Video channel page"] * 6
        + ["Media kit"] * 3
        + ["Instagram profile"],
        ["Video channel page"] * 5
        + ["Media kit"] * 4
        + ["Instagram profile"],
    )
    rows += _rows(
        _MULTI,
        rqm.MULTI_SELECT,
        ["Price / rate; Usage rights - where, and how long"] * 7
        + ["Exclusivity"] * 3,
        ["Price / rate"] * 5 + ["Exclusivity"] * 5,
    )
    rows += _rows(
        _LIKERT_A,
        rqm.LIKERT,
        ["Comfortable"] * 6 + ["Neutral"] * 4,
        ["Comfortable"] * 4 + ["Neutral"] * 5 + ["Very comfortable"],
    )
    rows += _rows(
        _LIKERT_B,
        rqm.LIKERT,
        ["Neutral"] * 7 + ["Comfortable"] * 3,
        ["Neutral"] * 5 + ["Comfortable"] * 5,
    )
    return pd.DataFrame(rows)

  def _specs(self):
    return [
        {
            "study_id": "S",
            "rq_id": "DIFF",
            "checks": [{
                "type": "diff_threshold",
                "stat_a": self._YT,
                "stat_b": self._MK,
                "threshold": 0.1,
            }],
        },
        {
            "study_id": "S",
            "rq_id": "SEG",
            "checks": [{
                "type": "diff_threshold",
                "stat": {"item": _MULTI, "options": ["Exclusivity"]},
                "segment": self._SEG,
                "threshold": -0.3,
            }],
        },
        {
            "study_id": "S",
            "rq_id": "BAND",
            "checks": [
                {"type": "in_band", "stat": self._MEAN_A, "tolerance": 0.3}
            ],
        },
        {
            "study_id": "S",
            "rq_id": "CORR",
            "checks": [{
                "type": "in_band",
                "stat": {"corr": {"item_x": _LIKERT_A, "item_y": _LIKERT_B}},
                "tolerance": 0.4,
            }],
        },
    ]

  def test_same_seed_reproduces_frozen_pass_rates(self):
    rq, _ = rqm.evaluate_specs(
        self._frame(),
        self._specs(),
        cfg=rqm.BootstrapConfig(num_resamples=60, seed=7),
    )
    rq = rq.set_index("rq_id")
    self.assertTrue((rq["status"] == "scored").all(), msg=rq.get("detail"))
    got = {
        k: (
            round(float(rq.loc[k, "twin_boot_pass_rate"]), 6),
            round(float(rq.loc[k, "human_ceiling"]), 6),
            round(float(rq.loc[k, "twin_boot_pass_rate_fixed_ref"]), 6),
            round(float(rq.loc[k, "twin_self_stability"]), 6),
        )
        for k in ("DIFF", "SEG", "BAND", "CORR")
    }
    self.assertEqual(got, _FROZEN_PASS_RATES)

  def test_mapping_weights_match_vector_weights(self):
    ev = rqm.StudyEvaluator(rqm.prepare_predictions(self._frame()))
    full = {u: 1.0 for u in ev.user_ids}
    vec = np.ones(len(ev.user_ids))
    for c in [s["checks"][0] for s in self._specs()]:
      for side in (rqm.HUMAN, rqm.TWIN):
        a = ev.conclusion(c, side, full)
        b = ev.conclusion(c, side, vec)
        self.assertEqual(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1])


# (twin_boot_pass_rate, human_ceiling, twin_boot_pass_rate_fixed_ref,
# twin_self_stability) per RQ, computed with the pre-refactor per-draw dict
# bootstrap at seed=7, B=60.
_FROZEN_PASS_RATES = {
    "DIFF": (0.716667, 0.683333, 0.4, 0.6),
    "SEG": (0.916667, 0.95, 0.966667, 0.966667),
    "BAND": (0.833333, 0.883333, 0.75, 0.75),
    "CORR": (0.433333, 0.983333, 0.466667, 0.55),
}


class MarkSpecsReadingItemsTest(absltest.TestCase):

  def test_marks_only_specs_that_read_the_items(self):
    specs = [
        {
            "study_id": "S",
            "rq_id": "RQ1",
            # Prefix reference resolves to the dropped _SINGLE item.
            "checks": [{"type": "top_k_overlap", "item": _SINGLE[:40], "k": 1}],
        },
        {
            "study_id": "S",
            "rq_id": "RQ2",
            "checks": [{
                "type": "order",
                "stat_a": {"item": _LIKERT_A, "mean": True},
                "stat_b": {"item": _LIKERT_B, "mean": True},
            }],
        },
        {
            "study_id": "S",
            "rq_id": "RQ3",
            "not_scored_reason": "qualitative",
            "checks": [],
        },
    ]
    out = rqm.mark_specs_reading_items(
        specs, _frame(), frozenset({("S", _SINGLE)}), "profile_duplicate_item"
    )
    self.assertEqual(out[0]["not_scored_reason"], "profile_duplicate_item")
    self.assertNotIn("not_scored_reason", out[1])
    self.assertEqual(out[2]["not_scored_reason"], "qualitative")
    # Inputs are not mutated.
    self.assertNotIn("not_scored_reason", specs[0])
    rq_frame, _ = rqm.evaluate_specs(
        _frame(), out, cfg=rqm.BootstrapConfig(num_resamples=0)
    )
    status = rq_frame.set_index("rq_id")["status"]
    self.assertEqual(status["RQ1"], "not_scored")
    self.assertEqual(status["RQ2"], "scored")


class DecidableParityAndFailureTypesTest(absltest.TestCase):

  def test_subtype_conclusive_fail(self):
    sub = rqm.subtype_conclusive_fail
    self.assertEqual(
        sub("FALSE", "FALSE", [("top_k_overlap", False)]),
        rqm.ERROR_CHECK_MISS_SAME_VERDICT,
    )
    self.assertEqual(
        sub("TRUE", "FALSE", [("top_k_overlap", False), ("order", True)]),
        rqm.ERROR_DIRECTIONAL_REVERSAL,
    )
    self.assertEqual(
        sub("TRUE", "FALSE", [("top_k_overlap", False), ("order", False)]),
        rqm.ERROR_MODE_MISMATCH,
    )
    self.assertEqual(
        sub("TRUE", "FALSE", [("threshold", True)]), rqm.ERROR_THRESHOLD_MISS
    )
    # Without failing-check info the legacy label is kept.
    out = rqm.classify_three_state_outcome(
        False, 0.9, 0.9, human_grade="TRUE", twin_grade="FALSE"
    )
    self.assertEqual(out["error_type"], rqm.ERROR_DIRECTIONAL_REVERSAL)

  def test_human_tie_is_excluded_from_parity_and_ceiling(self):
    rows = []
    # Human tie on A vs B (both Comfortable), twin breaks the tie.
    rows += _rows(_LIKERT_A, rqm.LIKERT, ["Comfortable"] * 10, ["Neutral"] * 10)
    rows += _rows(
        _LIKERT_B, rqm.LIKERT, ["Comfortable"] * 10, ["Comfortable"] * 10
    )
    rows += _rows(
        _SINGLE,
        rqm.CATEGORICAL,
        ["Video channel page"] * 7 + ["Media kit"] * 3,
        ["Media kit"] * 10,
    )
    specs = [
        {
            "study_id": "S",
            "rq_id": "TIE",
            "checks": [{
                "type": "order",
                "stat_a": {"item": _LIKERT_A, "mean": True},
                "stat_b": {"item": _LIKERT_B, "mean": True},
            }],
        },
        {
            "study_id": "S",
            "rq_id": "MODE",
            "checks": [{"type": "top_k_overlap", "item": _SINGLE, "k": 1}],
        },
    ]
    rq_frame, _ = rqm.evaluate_specs(
        pd.DataFrame(rows), specs, cfg=rqm.BootstrapConfig(num_resamples=20)
    )
    by_rq = rq_frame.set_index("rq_id")
    self.assertEqual(by_rq.loc["TIE", "human_state"], "INCONCLUSIVE")
    self.assertTrue(np.isnan(by_rq.loc["TIE", "human_ceiling"]))
    self.assertEqual(by_rq.loc["MODE", "error_type"], rqm.ERROR_MODE_MISMATCH)
    self.assertEqual(by_rq.loc["MODE", "failing_check_types"], "top_k_overlap")
    self.assertTrue(by_rq.loc["MODE", "near_miss"])
    summ = rqm.summarize(rq_frame).set_index("study_id").loc["ALL"]
    self.assertEqual(summ["n_rqs_scored"], 2)
    self.assertEqual(summ["n_rqs_decidable"], 1)
    self.assertEqual(summ["n_human_inconclusive"], 1)
    self.assertAlmostEqual(summ["rq_match_rate"], 0.0)
    self.assertEqual(summ["n_mode_mismatch"], 1)
    self.assertEqual(summ["n_directional_reversal"], 0)


class HumanCeilingIndependenceTest(absltest.TestCase):
  """The human panel / ceiling never depends on the twin arm (F8)."""

  def _specs(self):
    return EvaluateSpecsTest("test_self_check_passes_everything")._specs()[:3]

  def _degrade_twin(self, df):
    """Arm with twin drops and unparseable twin answers on some personas."""
    out = df.copy()
    out.loc[out["user_id"].isin(["u0", "u3"]), "is_dropped"] = True
    out.loc[out["user_id"] == "u5", "predicted_response_text"] = "???"
    return out

  def test_prepare_predictions_keeps_human_side_of_dropped_rows(self):
    df = _frame()
    df.loc[df["user_id"] == "u0", "is_dropped"] = True
    prepared = rqm.prepare_predictions(df)
    self.assertLen(prepared, len(df))
    u0 = prepared[prepared["user_id"] == "u0"]
    self.assertTrue(u0["predicted_response_text"].isna().all())
    self.assertFalse(u0["ground_truth_point"].isna().any())
    # A non-dropped later iteration is preferred over a dropped earlier one.
    later = _frame()
    later["iteration_id"] = 2
    later["predicted_response_text"] = "Media kit"
    both = rqm.prepare_predictions(pd.concat([df, later]))
    u0_single = both[
        (both["user_id"] == "u0") & (both["data_description"] == _SINGLE)
    ]
    self.assertEqual(u0_single["iteration_id"].tolist(), [2])
    self.assertEqual(
        u0_single["predicted_response_text"].tolist(), ["Media kit"]
    )

  def test_human_side_and_ceiling_identical_across_arms(self):
    cfg = rqm.BootstrapConfig(num_resamples=50)
    full, full_checks = rqm.evaluate_specs(_frame(), self._specs(), cfg=cfg)
    degraded, deg_checks = rqm.evaluate_specs(
        self._degrade_twin(_frame()), self._specs(), cfg=cfg
    )
    cols = ["rq_id", "human_ceiling", "human_state"]
    pd.testing.assert_frame_equal(full[cols], degraded[cols])
    pd.testing.assert_series_equal(
        full_checks["human_value"], deg_checks["human_value"]
    )
    # The twin side does see fewer personas.
    self.assertTrue((degraded["min_personas"] == 7).all())
    self.assertTrue((full["min_personas"] == 10).all())

  def test_twin_shares_ignore_missing_twin_answers(self):
    df = _frame()
    # u0..u3 answered "Video channel page"; drop two of them on the twin.
    df.loc[df["user_id"].isin(["u0", "u1"]), "is_dropped"] = True
    ev = rqm.StudyEvaluator(rqm.prepare_predictions(df))
    full = np.ones(len(ev.user_ids))
    twin = ev.distribution(_SINGLE, rqm.TWIN, full)
    human = ev.distribution(_SINGLE, rqm.HUMAN, full)
    np.testing.assert_allclose(twin.shares, [2 / 8, 6 / 8, 0.0])
    np.testing.assert_allclose(human.shares, [0.6, 0.3, 0.1])

  def test_human_ceiling_reference_replaces_arm_ceiling(self):
    cfg = rqm.BootstrapConfig(num_resamples=20)
    ref = {("S", "RQ1"): 0.5, ("S", "RQ2"): 0.25}
    rq, _ = rqm.evaluate_specs(
        _frame(), self._specs(), cfg=cfg, human_ceiling_ref=ref
    )
    by = rq.set_index("rq_id")
    self.assertEqual(by.loc["RQ1", "human_ceiling"], 0.5)
    self.assertEqual(by.loc["RQ2", "human_ceiling"], 0.25)
    self.assertEqual(by.loc["RQ1", "human_ceiling_source"], "reference")
    self.assertEqual(by.loc["RQ3", "human_ceiling_source"], "arm_no_reference")
    self.assertGreater(by.loc["RQ1", "human_ceiling_arm"], 0.5)
    summ = rqm.summarize(rq).set_index("study_id").loc["ALL"]
    self.assertEqual(summ["n_ceiling_from_reference"], 2)
    # Round trip through a reference rq frame.
    loaded = rqm.load_human_ceiling_ref(rq)
    self.assertEqual(loaded[("S", "RQ1")], 0.5)
    self.assertNotIn(("S", "RQ4"), loaded)  # not scored

  def test_freeze_human_codes(self):
    desc = "[single] Coded label S/RQ1/v. The answer options were: • A • B"
    base = {
        "iteration_id": 1,
        "study_id": "S",
        "data_description": desc,
        "question_type": rqm.CATEGORICAL,
        "is_dropped": False,
    }
    arm = pd.DataFrame([
        {
            **base,
            "user_id": "u0",
            "ground_truth_point": "A",
            "predicted_response_text": "B",
        },
        {
            **base,
            "user_id": "u1",
            "ground_truth_point": "A",
            "predicted_response_text": "A",
        },
        {
            **base,
            "user_id": "u2",
            "ground_truth_point": "B",
            "predicted_response_text": "A",
        },
    ])
    ref = pd.DataFrame([
        {
            **base,
            "user_id": "u0",
            "ground_truth_point": "B",
            "predicted_response_text": "x",
        },
        {
            **base,
            "user_id": "u1",
            "ground_truth_point": "A",
            "predicted_response_text": "x",
        },
    ])
    out, n_missing = rqm.freeze_human_codes(arm, ref)
    self.assertEqual(out["ground_truth_point"].tolist(), ["B", "A", "B"])
    self.assertEqual(out["predicted_response_text"].tolist(), ["B", "A", "A"])
    self.assertEqual(n_missing, 1)

  def test_shorthand_dsl_and_separate_options_column(self):
    rows = []
    for i in range(10):
      rows.append({
          "iteration_id": 1,
          "user_id": f"u{i}",
          "study_id": "S_SHORT",
          "data_description": "Q_PLAN",
          "question_type": rqm.CATEGORICAL,
          "ground_truth_point": "Basic" if i < 7 else "Pro",
          "predicted_response_text": "Basic" if i < 6 else "Pro",
          "options": "Basic|Pro|Enterprise",
          "is_dropped": False,
      })
    shorthand_doc = {
        "research_questions": [{
            "study_id": "S_SHORT",
            "rq_id": "RQ_SHORTHAND",
            "stakes": "P0",
            "checks": [
                {
                    "type": "top_k",
                    "question_id": "Q_PLAN",
                    "k": 1,
                    "expected_option": "Basic",
                },
                {
                    "type": "threshold",
                    "question_id": "Q_PLAN",
                    "option": "Basic",
                    "op": ">=",
                    "value": 0.5,
                },
                {
                    "type": "order",
                    "question_id": "Q_PLAN",
                    "higher_option": "Basic",
                    "lower_option": "Pro",
                },
            ],
        }]
    }
    specs = rqm.load_specs(json.dumps(shorthand_doc))
    rq, checks = rqm.evaluate_specs(
        pd.DataFrame(rows),
        specs,
        cfg=rqm.BootstrapConfig(num_resamples=10, seed=0),
    )
    self.assertEqual(rq.iloc[0]["status"], "scored")
    self.assertTrue(rq.iloc[0]["pass"])
    self.assertTrue(checks["pass"].all())

  def test_min_checks_pass_rejects_opposite_rq_verdicts(self):
    # Check 1: human TRUE (YT 60% >= 50%), twin FALSE (YT 40% < 50%) -> False.
    # Check 2: human FALSE (MK 30% < 80%), twin FALSE (MK 60% < 80%) -> True.
    # With min_checks_pass=1, 1 check passed, but human_verdict=TRUE and
    # twin_verdict=FALSE, so the RQ must NOT pass.
    spec = [{
        "study_id": "S",
        "rq_id": "RQ_VERDICT_MISMATCH",
        "min_checks_pass": 1,
        "checks": [
            {
                "type": "threshold",
                "stat": {"item": _SINGLE, "options": ["Video channel page"]},
                "threshold": 0.50,
            },
            {
                "type": "threshold",
                "stat": {"item": _SINGLE, "options": ["Media kit"]},
                "threshold": 0.80,
            },
        ],
    }]
    rq, _ = rqm.evaluate_specs(
        _frame(), spec, cfg=rqm.BootstrapConfig(num_resamples=0)
    )
    row = rq.iloc[0]
    self.assertEqual(row["human_verdict"], "TRUE")
    self.assertEqual(row["twin_verdict"], "FALSE")
    self.assertEqual(row["checks_passed"], 1)
    self.assertFalse(bool(row["pass"]))

  def test_rank_corr_rejects_single_option_mode_collapsed_candidate(self):
    check = {"type": "rank_corr", "item": _SINGLE, "min_tau": 0.6}
    ref = np.array([0.50, 0.30, 0.20, 0.0, 0.0])
    collapsed = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    non_collapsed = np.array([0.55, 0.25, 0.20, 0.0, 0.0])
    self.assertFalse(rqm.check_passes(check, ref, collapsed))
    self.assertTrue(rqm.check_passes(check, ref, non_collapsed))


if __name__ == "__main__":
  absltest.main()
