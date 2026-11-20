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

"""Golden end-to-end scoring test: prompt -> model JSON -> parse -> score -> persist.

Real creator-panel question formats (1-3 / 1-4 / 1-5 Likert, single- and
multi-select, open text). Every expected value below was reviewed by hand; a
change to any of them is a change in what the pipeline reports and must be
deliberate (update this table in the same CL and say why).
"""

import json
import os
import tempfile

from absl.testing import absltest
from absl.testing import parameterized

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import live_item_inference_executor
from synthetic_respondent_eval import prediction_persistence
from synthetic_respondent_eval import viability_taxonomy

L5 = (
    '[single] The question was: "How often do you create custom profiles,'
    ' pitches, or media kits for potential brand partners?". Question type:'
    " Single-select (Likert scale, 1 to 5 scale). The answer options were: •"
    " Never • Rarely • For some brands I want to partner with • For most brands"
    " I want to partner with • For every brand I want to partner with"
)
L4 = (
    '[single] The question was: "Do you look at branded content from other'
    ' creators who worked with the same brand partner for inspiration?".'
    " Question type: Single-select (Likert scale, 1 to 4 scale). The answer"
    " options were: • Never • Rarely • Sometimes • Usually"
)
L3 = (
    '[single] The question was: "Have you ever allowed a brand to boost your'
    ' video?". Question type: Single-select (Likert scale, 1 to 3 scale). The'
    " answer options were: • No - never • Yes - once • Yes - more than once"
)
CAT = (
    '[single] The question was: "Which platform do you earn the most from?".'
    " Question type: Single-select. The answer options were: • PlatformA •"
    " Instagram • TikTok • Other"
)
MS = (
    '[multiple] The question was: "Which rewards have you received? (Select all'
    ' that apply)". Question type: Multi-select. The choices were: • Gifted'
    " Product • Affiliate Commission • Flat Fee • Revenue Share"
)
OPEN = (
    'The question was: "Please describe the primary reason for your most recent'
    ' shift in strategy?". Question type: Open-text.'
)

# (data_id, description, human answer, model response_text, model numeric_rating,
#  question_type, gt_numeric, predicted_numeric, drop_reason, accuracy)
GOLDEN = (
    (
        "L5_off_by_one",
        L5,
        "For most brands I want to partner with",
        "For every brand I want to partner with",
        None,
        "likert_ordinal",
        4.0,
        5,
        None,
        0.75,
    ),
    (
        "L5_exact",
        L5,
        "Rarely",
        "Rarely",
        None,
        "likert_ordinal",
        2.0,
        2,
        None,
        1.0,
    ),
    (
        "L5_bare_number",
        L5,
        "Rarely",
        "2",
        None,
        "likert_ordinal",
        2.0,
        2,
        None,
        1.0,
    ),
    (
        "L5_numeric_only",
        L5,
        "Never",
        "",
        3,
        "likert_ordinal",
        1.0,
        3,
        None,
        0.5,
    ),
    (
        "L5_not_an_option",
        L5,
        "Never",
        "Always",
        None,
        "likert_ordinal",
        1.0,
        5,
        None,
        0.0,
    ),
    (
        "L5_prose",
        L5,
        "Never",
        "I think I would say we do this for most of them",
        None,
        "likert_ordinal",
        1.0,
        None,
        "UNPARSEABLE_TEXT",
        None,
    ),
    (
        "L4_far",
        L4,
        "Usually",
        "Rarely",
        None,
        "likert_ordinal",
        4.0,
        2,
        None,
        1.0 / 3.0,
    ),
    (
        "L3_inverse",
        L3,
        "Yes - more than once",
        "No - never",
        None,
        "likert_ordinal",
        3.0,
        1,
        None,
        0.0,
    ),
    (
        "CAT_hit",
        CAT,
        "PlatformA",
        "PlatformA",
        None,
        "categorical_nominal",
        None,
        None,
        None,
        1.0,
    ),
    (
        "CAT_miss",
        CAT,
        "PlatformA",
        "TikTok",
        None,
        "categorical_nominal",
        None,
        None,
        None,
        0.0,
    ),
    (
        "MS_partial",
        MS,
        "Gifted Product; Flat Fee",
        "Gifted Product; Revenue Share",
        None,
        "multi_select",
        None,
        None,
        None,
        0.5,
    ),
    (
        "MS_exact",
        MS,
        "Affiliate Commission",
        "Affiliate Commission",
        None,
        "multi_select",
        None,
        None,
        None,
        1.0,
    ),
    (
        "OPEN",
        OPEN,
        "Brand fit with my audience mattered most.",
        "Audience fit.",
        None,
        "qualitative_open",
        None,
        None,
        None,
        None,
    ),
)


class ScoringGoldenTest(parameterized.TestCase):

  @parameterized.named_parameters((g[0], *g[1:]) for g in GOLDEN)
  def test_item_scores_and_persistence_round_trip(
      self, desc, human, text, numeric, qtype, gt_num, pred_num, reason, acc
  ):
    data_id = self._testMethodName.rsplit("_", 1)[-1]
    rec = data_record.DataRecord(
        "U1", "S1", self.id().split(".")[-1], "Survey response", desc, human
    )
    self.assertEqual(rec.question_type.value, qtype)
    self.assertEqual(rec.numeric_value, gt_num)
    del data_id

    def generate_fn(sys_inst: str, user_prompt: str) -> str:
      del sys_inst
      self.assertIn(desc.split('"')[1], user_prompt)
      return json.dumps({
          "rationale": "r",
          "numeric_rating": numeric,
          "response_text": text,
      })

    with tempfile.TemporaryDirectory() as tmp:
      (pred,) = live_item_inference_executor.execute_live_inference(
          [rec],
          iteration_id=1,
          studies={"S1": viability_taxonomy.Study("S1", "S1", "Study")},
          context_by_user={"U1": "<context/>"},
          resolved_context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES,
          generate_fn=generate_fn,
          cns_output_dir=tmp,
          experiment_id="golden",
          write_per_item_json=False,
          report_failure_fn=self.fail,
      )
      self.assertEqual(pred.predicted_numeric, pred_num)
      self.assertEqual(pred.drop_reason, reason)
      if acc is None:
        self.assertIsNone(pred.individual_accuracy)
      else:
        self.assertAlmostEqual(pred.individual_accuracy, acc, places=6)

      # Write + reload with the records must not change any score.
      prediction_persistence.write_iteration_predictions_jsonl(
          tmp, "golden_rt", 1, [pred]
      )
      (loaded,) = prediction_persistence.load_iteration_predictions_jsonl(
          os.path.join(tmp, "golden_rt", "iter_001"),
          records_by_id={f"{rec.user_id}_{rec.data_id}": rec},
      )
      self.assertEqual(loaded.predicted_numeric, pred.predicted_numeric)
      self.assertEqual(loaded.drop_reason, pred.drop_reason)
      self.assertEqual(loaded.individual_accuracy, pred.individual_accuracy)
      self.assertEqual(loaded.ground_truth_numeric, pred.ground_truth_numeric)


if __name__ == "__main__":
  absltest.main()
