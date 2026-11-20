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

"""Determinism and coverage tests for the Digital Twins evaluation pipeline."""

import json
import random
from typing import Any

from absl.testing import parameterized

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import item_accuracy_metrics
from synthetic_respondent_eval import monte_carlo_iteration_runner
from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import persona_cross_validation_splitter
from synthetic_respondent_eval import qualitative_item_scorer
from synthetic_respondent_eval import single_item_prediction
from synthetic_respondent_eval import viability_taxonomy
from absl.testing import absltest as googletest

ContextLevel = viability_taxonomy.ContextLevel
DataRecord = data_record.DataRecord
DropReason = viability_taxonomy.DropReason
QuestionType = viability_taxonomy.QuestionType
SingleItemPrediction = single_item_prediction.SingleItemPrediction
SplitUnit = viability_taxonomy.SplitUnit
Study = viability_taxonomy.Study


def _deterministic_embed(text: str) -> list[float]:
  """Returns a deterministic 8-dimensional unit-like vector for text."""
  rng = random.Random(f"embed:{text}")
  return [rng.uniform(-1.0, 1.0) for _ in range(8)]


def _deterministic_judge(
    question: str, human_response: str, twin_response: str
) -> dict[str, Any]:
  """Returns a deterministic LLM-judge score dictionary."""
  rng = random.Random(f"judge:{question}:{human_response}:{twin_response}")
  score = rng.choice([3, 4, 5])
  return {
      "semantic_agreement_score": score,
      "shared_themes": ["Theme A"],
      "key_discrepancies": [],
      "brief_explanation": "Deterministic judge check.",
  }


class EvaluationQuestionAndStudyTypeMatrixTest(parameterized.TestCase):
  """Tier 1: Tests every QuestionType across study and data_type formats."""

  @parameterized.named_parameters(
      dict(
          testcase_name="likert_survey_1_to_5",
          data_type="SURVEY",
          description="Rate satisfaction on a 1-5 scale",
          ground_truth="5",
          predicted_text="4",
          predicted_numeric=4,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=5.0,
          expected_pred_num=4,
          expected_accuracy=0.75,
      ),
      dict(
          testcase_name="likert_survey_response_1_to_7",
          data_type="Survey response",
          description="Rate overall satisfaction on a 1 to 7 scale",
          ground_truth="7",
          predicted_text="4",
          predicted_numeric=4,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=7.0,
          expected_pred_num=4,
          expected_accuracy=0.5,
      ),
      dict(
          testcase_name="likert_nps_0_to_10",
          data_type="SURVEY",
          description="How likely are you to recommend us on a 0-10 scale?",
          ground_truth="10",
          predicted_text="8",
          predicted_numeric=8,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=10.0,
          expected_pred_num=8,
          expected_accuracy=0.8,
      ),
      dict(
          testcase_name="likert_reversed_polarity_options",
          data_type="SURVEY",
          description=(
              "Task difficulty: [1. Very easy, 2. Easy, 3. Neutral, 4."
              " Difficult, 5. Very difficult]"
          ),
          ground_truth="1. Very easy",
          predicted_text="5. Very difficult",
          predicted_numeric=None,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=5.0,
          expected_pred_num=1,
          expected_accuracy=0.0,
      ),
      dict(
          testcase_name="likert_concept_eval",
          data_type="CONCEPT_EVAL",
          description="Rate overall appeal of Concept B on a 1-5 scale",
          ground_truth="4",
          predicted_text="4",
          predicted_numeric=4,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=4.0,
          expected_pred_num=4,
          expected_accuracy=1.0,
      ),
      dict(
          testcase_name="likert_explicit_tag",
          data_type="LIKERT",
          description="Trust score (1-5)",
          ground_truth="3",
          predicted_text="5",
          predicted_numeric=5,
          expected_qtype=QuestionType.LIKERT_ORDINAL,
          expected_study_item=True,
          expected_gt_num=3.0,
          expected_pred_num=5,
          expected_accuracy=0.5,
      ),
      dict(
          testcase_name="multiselect_survey_tag",
          data_type="SURVEY",
          description=(
              "[multiple] Select all ad formats used: [1. Shorts, 2. In-Stream,"
              " 3. Shopping, 4. Masthead]"
          ),
          ground_truth="1. Shorts, 3. Shopping",
          predicted_text="Shorts, In-Stream",
          predicted_numeric=None,
          expected_qtype=QuestionType.MULTI_SELECT,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=0.5,
      ),
      dict(
          testcase_name="multiselect_explicit_data_type",
          data_type="MULTI_SELECT",
          description="Which tools do you use? Options: [A, B, C, D]",
          ground_truth="A, B",
          predicted_text="A, B",
          predicted_numeric=None,
          expected_qtype=QuestionType.MULTI_SELECT,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=1.0,
      ),
      dict(
          testcase_name="categorical_survey_single_choice",
          data_type="SURVEY",
          description=(
              "[single] Primary analytics platform: Options: [1. GA4, 2."
              " Looker, 3. Tableau]"
          ),
          ground_truth="2. Looker",
          predicted_text="Looker",
          predicted_numeric=None,
          expected_qtype=QuestionType.CATEGORICAL_NOMINAL,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=1.0,
      ),
      dict(
          testcase_name="categorical_gmv_bracket_options",
          data_type="CATEGORICAL",
          description="Annual GMV bracket: Options: [<$10M, $10M-$50M, >$50M]",
          ground_truth="$10M-$50M",
          predicted_text="<$10M",
          predicted_numeric=None,
          expected_qtype=QuestionType.CATEGORICAL_NOMINAL,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=0.0,
      ),
      dict(
          testcase_name="qualitative_interview",
          data_type="INTERVIEW",
          description="Tell us about your peak season inventory planning.",
          ground_truth="We lock inventory three months before Black Friday.",
          predicted_text="We order stock 90 days ahead of Q4 holidays.",
          predicted_numeric=None,
          expected_qtype=QuestionType.QUALITATIVE_OPEN,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=None,
      ),
      dict(
          testcase_name="qualitative_interview_transcript",
          data_type="TRANSCRIPT",
          description="Why did you pause affiliate campaigns last quarter?",
          ground_truth="Attribution windows changed and broke our ROAS model.",
          predicted_text="Tracking changes made ROAS look lower.",
          predicted_numeric=None,
          expected_qtype=QuestionType.QUALITATIVE_OPEN,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=None,
      ),
      dict(
          testcase_name="qualitative_open_ended_survey",
          data_type="SURVEY",
          description=(
              "[single] Question type: Open-text. What one feature would you"
              " add?"
          ),
          ground_truth="Automated creator outreach filters by niche.",
          predicted_text="Better creator discovery filters.",
          predicted_numeric=None,
          expected_qtype=QuestionType.QUALITATIVE_OPEN,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=None,
      ),
      dict(
          testcase_name="qualitative_concept_eval",
          data_type="CONCEPT_EVAL",
          description="Explain what concerns you most about Concept A.",
          ground_truth="Setup complexity looks high for a small team.",
          predicted_text="Onboarding seems too heavy for lean teams.",
          predicted_numeric=None,
          expected_qtype=QuestionType.QUALITATIVE_OPEN,
          expected_study_item=True,
          expected_gt_num=None,
          expected_pred_num=None,
          expected_accuracy=None,
      ),
      dict(
          testcase_name="continuous_metric_currency",
          data_type="METRIC",
          description="Average order value ($)",
          ground_truth="50.0",
          predicted_text="45.0",
          predicted_numeric=45.0,
          expected_qtype=QuestionType.NUMERIC_CONTINUOUS,
          expected_study_item=True,
          expected_gt_num=50.0,
          expected_pred_num=45,
          expected_accuracy=0.0,
      ),
      dict(
          testcase_name="continuous_survey_percentage",
          data_type="SURVEY",
          description=(
              "What percentage of revenue comes from repeat buyers? (0 to 100"
              " scale)"
          ),
          ground_truth="40.0",
          predicted_text="35.0",
          predicted_numeric=35.0,
          expected_qtype=QuestionType.NUMERIC_CONTINUOUS,
          expected_study_item=True,
          expected_gt_num=40.0,
          expected_pred_num=35,
          expected_accuracy=0.95,
      ),
  )
  def test_question_type_and_study_type_classification_and_scoring(
      self,
      data_type: str,
      description: str,
      ground_truth: str,
      predicted_text: str,
      predicted_numeric: float | int | None,
      expected_qtype: QuestionType,
      expected_study_item: bool,
      expected_gt_num: float | None,
      expected_pred_num: float | int | None,
      expected_accuracy: float | None,
  ):
    rec = DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D1",
        data_type=data_type,
        data_description=description,
        data_point=ground_truth,
    )
    self.assertEqual(rec.question_type, expected_qtype)
    self.assertEqual(rec.is_study_item, expected_study_item)
    self.assertEqual(rec.is_context_only, not expected_study_item)

    if expected_gt_num is None:
      self.assertIsNone(rec.numeric_value)
    else:
      self.assertIsNotNone(rec.numeric_value)
      self.assertAlmostEqual(rec.numeric_value, expected_gt_num, places=4)

    resolved_num, drop_reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=predicted_numeric,
            predicted_response_text=predicted_text,
            data_description=description,
            ground_truth_numeric=rec.numeric_value,
            question_type=rec.question_type,
            ground_truth_point=ground_truth,
        )
    )
    self.assertIsNone(drop_reason)
    if expected_pred_num is None:
      self.assertIsNone(resolved_num)
    else:
      self.assertIsNotNone(resolved_num)
      self.assertAlmostEqual(float(resolved_num), float(expected_pred_num))

    acc = item_accuracy_metrics.compute_item_individual_accuracy(
        data_description=description,
        data_type=data_type,
        ground_truth_point=ground_truth,
        predicted_response_text=predicted_text,
        ground_truth_numeric=rec.numeric_value,
        predicted_numeric=resolved_num,
    )
    if expected_accuracy is None:
      self.assertIsNone(acc)
    else:
      self.assertIsNotNone(acc)
      self.assertAlmostEqual(acc, expected_accuracy, places=4)

  @parameterized.named_parameters(
      ("firmographic_question_split", "FIRMOGRAPHIC", SplitUnit.QUESTION),
      ("analytics_question_split", "ANALYTICS", SplitUnit.QUESTION),
      ("profile_question_split", "PROFILE", SplitUnit.QUESTION),
      ("firmographic_study_split", "FIRMOGRAPHIC", SplitUnit.STUDY),
      ("analytics_study_split", "ANALYTICS", SplitUnit.STUDY),
      ("profile_study_split", "PROFILE", SplitUnit.STUDY),
  )
  def test_context_only_records_excluded_from_holdouts(
      self, context_data_type: str, split_unit: SplitUnit
  ):
    records = [
        DataRecord("U1", "S0", "C1", context_data_type, "Annual GMV", "$25M"),
        DataRecord("U1", "S1", "Q1", "SURVEY", "Rate tool on a 1-5 scale", "4"),
        DataRecord(
            "U1", "S2", "Q2", "INTERVIEW", "Describe workflow", "Manual CSVs."
        ),
    ]
    self.assertTrue(records[0].is_context_only)
    self.assertFalse(records[0].is_study_item)

    ctx_recs, test_recs = (
        persona_cross_validation_splitter.split_persona_records(
            records,
            split_ratio=0.5,
            rng=random.Random(123),
            split_unit=split_unit,
        )
    )
    self.assertIn(records[0], ctx_recs)
    self.assertNotIn(records[0], test_recs)
    self.assertTrue(all(r.is_study_item for r in test_recs))

  def test_multiselect_symmetric_vs_directed_and_canonical_labels(self):
    options = ["1. Speed", "2. Cost", "3. Quality", "4. Support"]
    # Human picked {Speed, Cost}; Twin picked {Speed, Quality} -> 2 mismatches / 4
    sym_acc = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options="1. Speed, Cost",
        twin_options="Option 1, 3. Quality",
        all_options=options,
        use_symmetric_difference=True,
    )
    dir_acc = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options="1. Speed, Cost",
        twin_options="Option 1, 3. Quality",
        all_options=options,
        use_symmetric_difference=False,
    )
    self.assertIsNotNone(sym_acc)
    self.assertIsNotNone(dir_acc)
    assert sym_acc is not None
    assert dir_acc is not None
    self.assertAlmostEqual(sym_acc, 0.5)
    self.assertAlmostEqual(dir_acc, 0.75)


class EvaluationDeterminismAndInvarianceTest(googletest.TestCase):
  """Tier 2: Tests determinism across repeats, permutations, I/O, and workers."""

  def test_worker_count_and_judge_cap_permutation_invariance(self):
    studies = {"S1": Study("S1", "Study 1", "Description")}
    records = [
        DataRecord("U1", "S1", "Q1", "INTERVIEW", "Explain A", "Response A"),
        DataRecord("U2", "S1", "Q2", "INTERVIEW", "Explain B", "Response B"),
        DataRecord("U3", "S1", "Q3", "INTERVIEW", "Explain C", "Response C"),
        DataRecord("U4", "S1", "Q4", "INTERVIEW", "Explain D", "Response D"),
        DataRecord("U5", "S1", "Q5", "INTERVIEW", "Explain E", "Response E"),
    ]

    def generate_fn(sys_inst: str, user_prompt: str) -> str:
      del sys_inst
      return json.dumps({
          "rationale": "ok",
          "numeric_rating": None,
          "response_text": f"Twin answer for {len(user_prompt)}",
      })

    res_w1 = monte_carlo_iteration_runner.run_monte_carlo_iteration(
        studies=studies,
        records=records,
        iteration_id=1,
        generate_fn=generate_fn,
        embed_fn=_deterministic_embed,
        judge_fn=_deterministic_judge,
        split_ratio=0.0,
        rng_seed=99,
        concurrency_workers=1,
        max_judged_qualitative_items=2,
    )
    res_w8 = monte_carlo_iteration_runner.run_monte_carlo_iteration(
        studies=studies,
        records=records,
        iteration_id=1,
        generate_fn=generate_fn,
        embed_fn=_deterministic_embed,
        judge_fn=_deterministic_judge,
        split_ratio=0.0,
        rng_seed=99,
        concurrency_workers=8,
        max_judged_qualitative_items=2,
    )
    self.assertEqual(res_w1.metrics_row, res_w8.metrics_row)
    self.assertEqual(
        [p.data_id for p in res_w1.predictions if p.llm_agreement_score],
        [p.data_id for p in res_w8.predictions if p.llm_agreement_score],
    )

    # Also check _plan_qualitative_scoring directly under input permutation.
    planned_orig = qualitative_item_scorer._plan_qualitative_scoring(
        res_w1.predictions, max_judged_items=2, rng_seed=99, iteration_id=1
    )
    judged_orig = {
        (t.prediction.user_id, t.prediction.data_id)
        for t in planned_orig
        if t.judge_this_item
    }
    reversed_preds = list(reversed(res_w1.predictions))
    planned_rev = qualitative_item_scorer._plan_qualitative_scoring(
        reversed_preds, max_judged_items=2, rng_seed=99, iteration_id=1
    )
    judged_rev = {
        (t.prediction.user_id, t.prediction.data_id)
        for t in planned_rev
        if t.judge_this_item
    }
    self.assertEqual(len(judged_orig), 2)
    self.assertEqual(judged_orig, judged_rev)
    self.assertEqual(
        [t.prediction.data_id for t in planned_rev],
        [p.data_id for p in reversed_preds],
    )


if __name__ == "__main__":
  googletest.main()
