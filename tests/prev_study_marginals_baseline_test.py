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

"""Tests for prev_study_marginals_baseline."""

from absl.testing import absltest
import numpy as np
import pandas as pd
from synthetic_respondent_eval import baseline_skill_metrics as bsm
from synthetic_respondent_eval import prev_study_marginals_baseline as psm

_LIK_OPTS = (
    " The answer options were: • Very dissatisfied • Dissatisfied • Neutral"
    " • Satisfied • Very satisfied"
)


def _lik(stem):
  return (
      f'[single] The question was: "{stem}". Question type: Single-select'
      f" (Likert scale, 1 to 5 scale).{_LIK_OPTS}"
  )


def _cat(stem, opts):
  return (
      f'[single] The question was: "{stem}". Question type: Single-select.'
      " The answer options were: "
      + " ".join(f"• {o}" for o in opts)
  )


LIK_S1 = _lik("How satisfied are you with your brand deals overall?")
LIK_S2 = _lik("Overall, how satisfied are you with your brand deals?")
CAT_S1 = _cat(
    "Which platform earns you the most money?",
    ["PlatformA", "Instagram", "TikTok"],
)
CAT_S2 = _cat(
    "Which platform earns you the most money today?",
    ["PlatformA", "Instagram", "TikTok"],
)
AFF_S2 = _cat("Where did your best partnership start?", ["PlatformA", "Podcasts"])
ABS_S2 = _cat("What do you drink while editing?", ["Coffee", "Tea"])


def _records():
  rows = []
  for u, lik, cat in [
      ("u1", "Satisfied", "Instagram"),
      ("u2", "Very dissatisfied", "TikTok"),
      ("u4", "Very dissatisfied", "TikTok"),
  ]:
    rows.append((u, "S1", "Survey response", LIK_S1, lik))
    rows.append((u, "S1", "Survey response", CAT_S1, cat))
  for u in ("u1", "u2", "u3", "u4"):
    rows.append((u, "S2", "Survey response", LIK_S2, "Neutral"))
    rows.append((u, "S2", "Survey response", CAT_S2, "PlatformA"))
    rows.append((u, "S2", "Survey response", AFF_S2, "PlatformA"))
    rows.append((u, "S2", "Survey response", ABS_S2, "Tea"))
  return pd.DataFrame(
      rows,
      columns=[
          "user_id",
          "study_id",
          "data_type",
          "data_description",
          "data_point",
      ],
  )


class PrevStudyMarginalsBaselineTest(absltest.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.index = psm.PrevStudyIndex(_records())

  def _predict(self, user, desc, qtype, precedes=psm.all_other_precedes):
    target = self.index.target_info("S2", desc, qtype)
    return self.index.predict(user, target, precedes)

  def test_record_types_classified(self):
    self.assertEqual(
        self.index.questions["S1||" + LIK_S1].question_type, psm.LIKERT
    )
    self.assertEqual(
        self.index.questions["S1||" + CAT_S1].question_type, psm.CATEGORICAL
    )

  def test_match_score_threshold(self):
    t = self.index.questions["S2||" + LIK_S2]
    c = self.index.questions["S1||" + LIK_S1]
    self.assertGreaterEqual(psm.match_score(t, c), psm.MATCH_THRESHOLD)
    a = self.index.questions["S2||" + ABS_S2]
    self.assertLess(
        psm.match_score(a, self.index.questions["S1||" + CAT_S1]),
        psm.MATCH_THRESHOLD,
    )

  def test_likert_match_persona_maps_scale(self):
    p = self._predict("u1", LIK_S2, psm.LIKERT)
    self.assertEqual(p.source, psm.SOURCE_MATCH_PERSONA)
    self.assertEqual(p.numeric, 4.0)

  def test_likert_match_population_median(self):
    p = self._predict("u3", LIK_S2, psm.LIKERT)
    self.assertEqual(p.source, psm.SOURCE_MATCH_POPULATION)
    self.assertEqual(p.numeric, 1.0)  # median of u1=4, u2=1, u4=1.

  def test_chronology_blocks_later_study(self):
    never = lambda u, ctx, tgt: False
    p = self._predict("u1", LIK_S2, psm.LIKERT, precedes=never)
    self.assertEqual(p.source, psm.SOURCE_POPULATION_LIKERT)

  def test_categorical_match_persona(self):
    p = self._predict("u2", CAT_S2, psm.CATEGORICAL)
    self.assertEqual((p.source, p.text), (psm.SOURCE_MATCH_PERSONA, "TikTok"))

  def test_option_affinity(self):
    # u1 chose Instagram earlier: no overlap -> population exact-label counts
    # from other studies (TikTok/Instagram) don't hit PlatformA/Podcasts.
    p = self._predict("u1", AFF_S2, psm.CATEGORICAL)
    self.assertEqual(p.source, psm.SOURCE_ABSTAIN)
    records = _records()
    records.loc[len(records)] = (
        "u5",
        "S1",
        "Survey response",
        CAT_S1,
        "PlatformA",
    )
    index = psm.PrevStudyIndex(records)
    target = index.target_info("S2", AFF_S2, psm.CATEGORICAL)
    p = index.predict("u5", target, psm.all_other_precedes)
    self.assertEqual(
        (p.source, p.text), (psm.SOURCE_PERSONA_AFFINITY, "PlatformA")
    )
    p = index.predict("u1", target, psm.all_other_precedes)
    self.assertEqual(
        (p.source, p.text), (psm.SOURCE_POPULATION_AFFINITY, "PlatformA")
    )

  def test_abstain(self):
    p = self._predict("u1", ABS_S2, psm.CATEGORICAL)
    self.assertEqual(p.source, psm.SOURCE_ABSTAIN)
    self.assertIsNone(p.text)

  def test_end_to_end_report(self):
    rows = []
    for it in (1, 2):
      for u in ("u1", "u2", "u3", "u4"):
        rows.append(
            dict(
                iteration_id=it,
                user_id=u,
                study_id="S2",
                data_description=LIK_S2,
                data_type="Survey response",
                question_type=psm.LIKERT,
                ground_truth_point="Neutral",
                ground_truth_numeric=3.0,
                predicted_numeric=3.0,
                predicted_response_text="Neutral",
                is_dropped=False,
                individual_accuracy=1.0,
            )
        )
        rows.append(
            dict(
                iteration_id=it,
                user_id=u,
                study_id="S2",
                data_description=ABS_S2,
                data_type="Survey response",
                question_type=psm.CATEGORICAL,
                ground_truth_point="Tea",
                ground_truth_numeric=None,
                predicted_numeric=None,
                predicted_response_text="Coffee",
                is_dropped=False,
                individual_accuracy=0.0,
            )
        )
    preds = pd.DataFrame(rows)
    prev = psm.prev_predictions(preds, self.index, psm.all_other_precedes)
    self.assertLen(prev, 8)
    scored = psm.score_prev_baseline(preds, prev)
    self.assertLen(scored, 16)
    abst = scored[scored["prev_source"] == psm.SOURCE_ABSTAIN]
    self.assertLen(abst, 8)
    np.testing.assert_allclose(abst["acc_prev_filled"], abst["acc_population"])
    u1 = scored[(scored.user_id == "u1") & (scored.question_type == psm.LIKERT)]
    np.testing.assert_allclose(u1["acc_prev"], 0.75)  # 4 vs 3 on 1-5.
    tables = psm.report_tables(scored, bsm.BootstrapConfig(num_resamples=50))
    overall = tables["overall"].iloc[0]
    self.assertAlmostEqual(overall["coverage"], 0.5)
    self.assertIn("twin_minus_prev_filled_lo", tables["overall"].columns)
    self.assertSetEqual(
        set(tables["by_question_type"]["question_type"]),
        {psm.LIKERT, psm.CATEGORICAL},
    )
    md = psm.format_markdown(tables, "# t")
    self.assertIn("## by_source", md)
    self.assertIn("prev_source", md)
    self.assertIn("overall", psm.to_json(tables))


if __name__ == "__main__":
  absltest.main()
