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

"""Unit tests for question_type_classifier."""

import unittest
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import viability_taxonomy


class QuestionTypeClassifierTest(unittest.TestCase):
  """Tests for question_type_classifier."""

  def test_is_multi_select_item_variations(self):
    self.assertTrue(
        question_type_classifier.is_multi_select_item("Select all that apply")
    )
    self.assertTrue(
        question_type_classifier.is_multi_select_item("Choose all that apply")
    )
    self.assertTrue(
        question_type_classifier.is_multi_select_item("Check all that apply")
    )
    self.assertTrue(
        question_type_classifier.is_multi_select_item("Multi select options")
    )
    self.assertTrue(
        question_type_classifier.is_multi_select_item("Select up to 3 options")
    )
    self.assertFalse(
        question_type_classifier.is_multi_select_item(
            "Rate usability on a 1-5 scale"
        )
    )

  def test_is_open_text_item_variations(self):
    self.assertTrue(
        question_type_classifier.is_open_text_item(
            "[single] The question was: What are barriers? Question type: Open"
            " text. The answer options were: Open text response"
        )
    )
    self.assertTrue(
        question_type_classifier.is_open_text_item("Question type: Open text")
    )
    self.assertTrue(
        question_type_classifier.is_open_text_item(
            "The answer options were: Open text response"
        )
    )
    self.assertTrue(
        question_type_classifier.is_open_text_item(
            "[open text] Additional feedback"
        )
    )
    self.assertTrue(
        question_type_classifier.is_open_text_item(
            "[open] What would make you trust AI dubbing for your channel?"
        )
    )
    self.assertTrue(
        question_type_classifier.is_open_text_item(
            "Question type: open-text response"
        )
    )
    self.assertFalse(
        question_type_classifier.is_open_text_item(
            "Rate usability on a 1-5 scale"
        )
    )
    self.assertFalse(
        question_type_classifier.is_open_text_item("Select all that apply")
    )

  def test_survey_open_text_classified_as_qualitative_open(self):
    """Verifies that open-text survey items are classified as QUALITATIVE_OPEN and avoid UNPARSEABLE_TEXT drops."""
    desc = (
        "[single] The question was: What are the main barriers that prevent you"
        " from growing the amount of commission/ rev-share social media content"
        " produced about your brand? Question type: Open text. The answer"
        " options were: Open text response"
    )
    rec = data_record.DataRecord(
        "BK Beauty",
        "S1",
        "0825",
        "SURVEY",
        desc,
        "Finding qualified creators and managing affiliate workflows.",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(rec),
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN,
    )
    self.assertEqual(
        rec.question_type, viability_taxonomy.QuestionType.QUALITATIVE_OPEN
    )
    self.assertIsNone(rec.numeric_value)

    # Downstream numeric prediction resolution must not drop as UNPARSEABLE_TEXT
    pred_num, drop_reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text=(
                "We have limited bandwidth to source creators and negotiate"
                " commission terms."
            ),
            data_description=rec.data_description,
            ground_truth_numeric=rec.numeric_value,
            question_type=rec.question_type,
            ground_truth_point=rec.data_point,
        )
    )
    self.assertIsNone(pred_num)
    self.assertIsNone(drop_reason)

  def test_infer_question_type_across_survey_formats(self):
    """Verifies inference across all survey/interview/analytics formats."""
    # 1. Likert & Ordinal
    r_likert = data_record.DataRecord(
        "U1",
        "S1",
        "Q1",
        "SURVEY",
        "Rate overall satisfaction on a 1-5 scale",
        "4",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_likert),
        viability_taxonomy.QuestionType.LIKERT_ORDINAL,
    )
    self.assertEqual(
        r_likert.question_type, viability_taxonomy.QuestionType.LIKERT_ORDINAL
    )

    r_agree = data_record.DataRecord(
        "U1",
        "S1",
        "Q2",
        "SURVEY",
        "I feel confident using the product",
        "Strongly Agree",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_agree),
        viability_taxonomy.QuestionType.LIKERT_ORDINAL,
    )

    r_nps = data_record.DataRecord(
        "U1",
        "S1",
        "Q3",
        "SURVEY",
        "On a scale of 0 to 10, how likely are you to recommend?",
        "9",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_nps),
        viability_taxonomy.QuestionType.LIKERT_ORDINAL,
    )

    # 2. Multi-Select
    r_ms = data_record.DataRecord(
        "U1",
        "S1",
        "Q4",
        "SURVEY",
        "Which features do you use? (Select all that apply) Options: [Search,"
        " Filters, Bookmarks]",
        "Search, Filters",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_ms),
        viability_taxonomy.QuestionType.MULTI_SELECT,
    )

    r_ms_bracket = data_record.DataRecord(
        "U1", "S1", "Q5", "SURVEY", "Choose features", "['Search', 'Filters']"
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_ms_bracket),
        viability_taxonomy.QuestionType.MULTI_SELECT,
    )

    # 3. Categorical Nominal
    r_cat = data_record.DataRecord(
        "U1",
        "S1",
        "Q6",
        "SURVEY",
        "Primary development device: [1. Laptop, 2. Desktop, 3. Mobile]",
        "Laptop",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_cat),
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
    )
    # Discrete options with non-ordered categories
    r_cat_roles = data_record.DataRecord(
        "U1",
        "S1",
        "Q7",
        "SURVEY",
        "Current team role: Options: [Software Engineer, UX Designer, Product"
        " Manager]",
        "UX Designer",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_cat_roles),
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
    )

    # 4. Qualitative Open
    r_qual = data_record.DataRecord(
        "U1",
        "S1",
        "Q8",
        "INTERVIEW",
        "Explain why you chose this workflow",
        "I found the shortcut navigation much faster.",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_qual),
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN,
    )

    r_feedback = data_record.DataRecord(
        "U1",
        "S1",
        "Q9",
        "INTERVIEW",
        "Please share any additional feedback or comments",
        "The export button is hard to locate.",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_feedback),
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN,
    )

    # SURVEY records never fall through to QUALITATIVE_OPEN under Option A
    r_feedback_survey = data_record.DataRecord(
        "U1",
        "S1",
        "Q9_survey",
        "SURVEY",
        "Please share any additional feedback or comments",
        "The export button is hard to locate.",
    )
    self.assertNotEqual(
        question_type_classifier.infer_question_type(r_feedback_survey),
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN,
    )

    # 5. Numeric Continuous
    r_analytics = data_record.DataRecord(
        "U1", "S1", "Q10", "ANALYTICS", "Annual GMV in USD", "125000.50"
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_analytics),
        viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS,
    )

    r_percent = data_record.DataRecord(
        "U1", "S1", "Q11", "METRIC", "Session retention percentage", "84.5%"
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_percent),
        viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS,
    )

    # Discrete options with GMV keyword must still infer CATEGORICAL_NOMINAL
    r_bracketed_gmv = data_record.DataRecord(
        "U1",
        "S1",
        "Q12",
        "SURVEY",
        "What is your business's annual GMV bracket? Options: [1. Under"
        " $50,000, 2. $50,000 - $250,000, 3. Over $250,000]",
        "Under $50,000",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_bracketed_gmv),
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
    )

    # Likert response with option prefix (e.g. '5 - Very Satisfied')
    r_likert_prefix = data_record.DataRecord(
        "U1",
        "S1",
        "Q13",
        "SURVEY",
        "How satisfied are you with our customer support?",
        "5 - Very Satisfied",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_likert_prefix),
        viability_taxonomy.QuestionType.LIKERT_ORDINAL,
    )

    # Float numeric response in SURVEY data_type must infer NUMERIC_CONTINUOUS
    r_float_survey = data_record.DataRecord(
        "U1",
        "S1",
        "Q14",
        "SURVEY",
        "Average hours spent per day on administrative workflows",
        "4.5",
    )
    self.assertEqual(
        question_type_classifier.infer_question_type(r_float_survey),
        viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS,
    )


if __name__ == "__main__":
  unittest.main()
