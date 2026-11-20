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

"""Unit tests for single_item_prediction."""

import json
import unittest
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import single_item_prediction
from synthetic_respondent_eval import viability_taxonomy


class SingleItemPredictionTest(unittest.TestCase):
  """Tests for single_item_prediction."""

  def test_single_item_prediction_context_level_coercion_and_serialization(
      self,
  ):
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="",
        predicted_numeric=4,
        predicted_response_text="4",
        raw_response_json="{}",
        context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertEqual(pred.context_level, "demographics_only")
    d = pred.to_dict()
    self.assertEqual(d["context_level"], "demographics_only")
    json_str = pred.to_json()
    self.assertIn('"context_level": "demographics_only"', json_str)

  def test_single_item_prediction_integer_strictly_enforced(self):
    # Pass integer float 4.0 -> strictly int
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="Reasoning",
        predicted_numeric=4.0,
        predicted_response_text="Somewhat agree",
        raw_response_json="{}",
    )
    self.assertEqual(pred.predicted_numeric, 4)
    self.assertIsInstance(pred.predicted_numeric, int)
    self.assertNotIsInstance(pred.predicted_numeric, float)

    # Likert continuous float resolved via resolve_prediction_numeric with explicit [1-5 scale]
    resolved_int = numeric_prediction_resolver.resolve_prediction_numeric(
        predicted_numeric=3.8,
        predicted_response_text="",
        data_description="Satisfaction rating [1-5 scale]",
        ground_truth_numeric=4.0,
    )
    self.assertEqual(resolved_int, 4)
    self.assertIsInstance(resolved_int, int)

    # Qualitative item with ground_truth_numeric=None returns None
    resolved_qual = numeric_prediction_resolver.resolve_prediction_numeric(
        predicted_numeric=4.0,
        predicted_response_text="Our main bottleneck is approval latency.",
        data_description="Bottlenecks in approval",
        ground_truth_numeric=None,
    )
    self.assertIsNone(resolved_qual)

    pred2 = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="2",
        ground_truth_numeric=2.0,
        predicted_rationale="Reasoning",
        predicted_numeric=resolved_int,
        predicted_response_text="Somewhat disagree",
        raw_response_json="{}",
    )
    self.assertEqual(pred2.predicted_numeric, 4)
    self.assertIsInstance(pred2.predicted_numeric, int)

    # Serialization preserves int
    d = pred.to_dict()
    self.assertEqual(d["predicted_numeric"], 4)
    self.assertIsInstance(d["predicted_numeric"], int)

    j_str = pred.to_json()
    loaded_dict = json.loads(j_str)
    self.assertEqual(loaded_dict["predicted_numeric"], 4)
    self.assertIsInstance(loaded_dict["predicted_numeric"], int)

    # Deserialization from JSON string
    loaded_pred = single_item_prediction.SingleItemPrediction.from_json(j_str)
    self.assertEqual(loaded_pred.predicted_numeric, 4)
    self.assertIsInstance(loaded_pred.predicted_numeric, int)

  def test_single_item_prediction_normalizes_enum_and_data_record_guards(self):
    """Verifies that DataRecord.numeric_value returns None on non-numeric types and SingleItemPrediction normalizes enum."""
    rec = data_record.DataRecord(
        "U1",
        "S1",
        "Q_Cat",
        "CATEGORICAL",
        "Device: [1. Laptop, 2. Desktop]",
        "1. Laptop",
    )
    self.assertEqual(
        rec.question_type, viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL
    )
    # Nominal categories have no numeric encoding (no positional codes).
    self.assertIsNone(rec.numeric_value)

    interview_rec = data_record.DataRecord(
        "U1",
        "S1",
        "I_Open",
        "INTERVIEW",
        "Explain reason",
        "Detailed explanation",
    )
    self.assertIsNone(interview_rec.numeric_value)

    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="Q_Cat",
        data_type="CATEGORICAL",
        ground_truth_point="1. Laptop",
        ground_truth_numeric=rec.numeric_value,
        predicted_rationale="Desktop choice",
        predicted_numeric=None,
        predicted_response_text="1. Laptop",
        raw_response_json="{}",
        data_description="Device: [1. Laptop, 2. Desktop]",
        question_type=viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
    )
    self.assertEqual(
        pred.question_type,
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL.value,
    )
    self.assertIsNone(pred.ground_truth_numeric)
    self.assertEqual(pred.top1_exact_match, 1.0)

  def test_single_item_prediction_drop_fields_and_serialization(self):
    """Verifies drop_status, drop_reason, and is_dropped on SingleItemPrediction."""
    pred_dropped = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="BK Beauty",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="Hallucinated outside scale",
        predicted_numeric=None,
        predicted_response_text="Option 99",
        raw_response_json="{}",
        data_description="Rate 1 to 5",
        drop_status="DROPPED",
        drop_reason=viability_taxonomy.DropReason.OUT_OF_RANGE.value,
    )
    self.assertTrue(pred_dropped.is_dropped)
    self.assertEqual(pred_dropped.drop_status, "DROPPED")
    self.assertEqual(
        pred_dropped.drop_reason,
        viability_taxonomy.DropReason.OUT_OF_RANGE.value,
    )

    d = pred_dropped.to_dict()
    self.assertEqual(d["drop_status"], "DROPPED")
    self.assertEqual(
        d["drop_reason"], viability_taxonomy.DropReason.OUT_OF_RANGE.value
    )
    self.assertTrue(d["is_dropped"])

    pred_valid = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="BK Beauty",
        study_id="S1",
        data_id="Q2",
        data_type="SURVEY",
        ground_truth_point="5",
        ground_truth_numeric=5.0,
        predicted_rationale="Solid experience",
        predicted_numeric=5,
        predicted_response_text="5",
        raw_response_json="{}",
        data_description="Rate 1 to 5",
    )
    self.assertFalse(pred_valid.is_dropped)
    self.assertIsNone(pred_valid.drop_status)
    self.assertIsNone(pred_valid.drop_reason)

  def test_single_item_prediction_infers_drop_reason_when_numeric_missing(self):
    """Verifies SingleItemPrediction automatically infers drop_status and drop_reason when missing."""
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="BK Beauty",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="",
        predicted_numeric=None,
        predicted_response_text="8",
        raw_response_json="{}",
        data_description="Rate 1 to 5",
    )
    self.assertTrue(pred.is_dropped)
    self.assertEqual(pred.drop_status, "DROPPED")
    self.assertEqual(
        pred.drop_reason, viability_taxonomy.DropReason.OUT_OF_RANGE.value
    )


if __name__ == "__main__":
  unittest.main()
