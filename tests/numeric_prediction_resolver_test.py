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

"""Unit tests for numeric_prediction_resolver."""

import unittest

from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import viability_taxonomy


class NumericPredictionResolverTest(unittest.TestCase):
  """Tests for resolve_prediction_numeric and resolve_prediction_numeric_with_reason."""

  def test_strip_scale_descriptors(self):
    strip = numeric_prediction_resolver.strip_scale_descriptors
    self.assertEqual(
        strip("On a 1 to 5 scale, I rate this 4"), ", I rate this 4"
    )
    self.assertEqual(strip("1-5 scale: 3"), ": 3")
    self.assertEqual(strip("on a scale of 1 to 5, 2"), ", 2")
    self.assertEqual(strip("I'd give it 4 out of 5"), "I'd give it 4")
    self.assertEqual(strip("On a 5-point scale I pick 3"), "On a   I pick 3")
    self.assertEqual(strip("4"), "4")
    self.assertEqual(strip("3.5"), "3.5")

  def test_free_prose_numbers_are_unparseable(self):
    """A number inside prose is not a rating (no first-number scraping)."""
    for text in (
        "On a 1 to 5 scale, I rate this 4",
        "On a scale of 1 to 5, I'd say 2",
        "I'd give it 4 out of 5",
        "On a 5-point scale I pick 3",
        "I post 3 videos a week",
    ):
      with self.subTest(text=text):
        val, reason = (
            numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
                predicted_numeric=None,
                predicted_response_text=text,
                data_description="Satisfaction with the tool (1-5 scale)",
                ground_truth_numeric=3.0,
                question_type=viability_taxonomy.QuestionType.LIKERT_ORDINAL.value,
            )
        )
        self.assertIsNone(val)
        self.assertEqual(
            reason, viability_taxonomy.DropReason.UNPARSEABLE_TEXT.value
        )

  def test_structured_numeric_answers_still_resolve(self):
    cases = [
        ("1-5 scale: 3", 3.0),
        ("Rating: 5", 5.0),
        ("4", 4.0),
        ("4.", 4.0),
    ]
    for text, expected in cases:
      with self.subTest(text=text):
        val, reason = (
            numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
                predicted_numeric=None,
                predicted_response_text=text,
                data_description="Satisfaction with the tool (1-5 scale)",
                ground_truth_numeric=3.0,
                question_type=viability_taxonomy.QuestionType.LIKERT_ORDINAL.value,
            )
        )
        self.assertIsNone(reason)
        self.assertEqual(val, expected)

  def test_resolve_prediction_numeric(self):
    # Qualitative item: always resolves to None
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=4.0,
            predicted_response_text="4.0",
            data_description="Bottlenecks in approval",
            ground_truth_numeric=None,
        )
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="In 2024 our revenue grew 20%",
            data_description="Bottlenecks in approval",
            ground_truth_numeric=None,
        )
    )

    # Quantitative Likert: maps choice text when predicted_numeric is not set
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Very important",
            data_description="Importance of feature",
            ground_truth_numeric=4.0,
        ),
        4.0,
    )

    # Quantitative Likert: a choice phrase buried in prose is not scraped.
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text=(
                "Based on our operational realities, this is very important."
            ),
            data_description="Importance of feature",
            ground_truth_numeric=4.0,
        )
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="We are very satisfied with this tool.",
            data_description="Satisfaction rating",
            ground_truth_numeric=5.0,
        )
    )

    # Quantitative options: maps choice text from description options
    desc_opts = (
        "Tenure as merchant. The choices were: 0-3 months, 3-6 months, 6-12"
        " months, 1+ years"
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="3-6 months",
            data_description=desc_opts,
            ground_truth_numeric=2.0,
        ),
        2.0,
    )

    # Quantitative options: choice text in response overrides mismatched numeric
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=6.0,
            predicted_response_text="We have been selling for 3-6 months",
            data_description=desc_opts,
            ground_truth_numeric=2.0,
        ),
        2.0,
    )

    # Quantitative standard numeric float
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=3.5,
            predicted_response_text="3.5 rating",
            data_description="Rating",
            ground_truth_numeric=4.0,
        ),
        3.5,
    )

    # Quantitative options: alphabetical options in description correctly resolve polarity
    desc_alpha_opts = (
        "How important is this feature? Options: Extremely important, Not at"
        " all important, Slightly important, Somewhat important, Very important"
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Extremely important",
            data_description=desc_alpha_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Not at all important",
            data_description=desc_alpha_opts,
            ground_truth_numeric=1.0,
        ),
        1.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 1",
            data_description=desc_alpha_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 2",
            data_description=desc_alpha_opts,
            ground_truth_numeric=1.0,
        ),
        1.0,
    )

    # Mixed Likert options with non-substantive choice
    desc_mixed_opts = (
        "How satisfied were you? The choices were: Dissatisfied, Don't know,"
        " Neutral, Satisfied, Very dissatisfied, Very satisfied"
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Very satisfied",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Don't know",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        )
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 2",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        )
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 6",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 1",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        ),
        2.0,
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=4.0,
            predicted_response_text="Don't know",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        )
    )
    self.assertIsNone(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=4.0,
            predicted_response_text="Option 2",
            data_description=desc_mixed_opts,
            ground_truth_numeric=5.0,
        )
    )

    # Usefulness in description
    desc_useful_opts = (
        "How useful was this tool? Options: Extremely useful, Not at all"
        " useful, Slightly useful, Somewhat useful, Very useful"
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Extremely useful",
            data_description=desc_useful_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 1",
            data_description=desc_useful_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )

    # Prefixes with hyphens and semicolons
    desc_hyphen_opts = (
        "Choices were: 1 - Agree; 2 - Disagree; 3 - Neutral; 4 - Strongly"
        " agree; 5 - Strongly disagree"
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Strongly agree",
            data_description=desc_hyphen_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 1",
            data_description=desc_hyphen_opts,
            ground_truth_numeric=4.0,
        ),
        4.0,
    )
    self.assertEqual(
        numeric_prediction_resolver.resolve_prediction_numeric(
            predicted_numeric=None,
            predicted_response_text="Option 4",
            data_description=desc_hyphen_opts,
            ground_truth_numeric=5.0,
        ),
        5.0,
    )

  def test_categorical_single_choice_predictions_resolve_to_option_indices(
      self,
  ):
    """Verifies categorical predictions get no numeric encoding but still drop as UNPARSEABLE_TEXT."""
    desc = (
        "The choices were: [Through an agency, Through affiliate networks,"
        " Direct to creator]"
    )
    val, drop = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="Through affiliate networks",
            data_description=desc,
            ground_truth_numeric=None,
            question_type=viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
        )
    )
    self.assertIsNone(val)
    self.assertIsNone(drop)

    val, drop = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=3.0,
            predicted_response_text="",
            data_description=desc,
            ground_truth_numeric=None,
            question_type=viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
        )
    )
    self.assertIsNone(val)
    self.assertIsNone(drop)

    val, drop = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="Completely irrelevant answer",
            data_description=desc,
            ground_truth_numeric=None,
            question_type=viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(drop, viability_taxonomy.DropReason.UNPARSEABLE_TEXT.value)

  def test_multi_select_predictions_have_no_numeric_encoding(self):
    """Verifies multi-select predictions never get a synthetic numeric value."""
    desc = "The choices were: [Search, Filters, Bookmarks, Tags]"
    for pred_text in ("Search, Filters", "Search", "Bookmarks"):
      val, drop = (
          numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
              predicted_numeric=None,
              predicted_response_text=pred_text,
              data_description=desc,
              ground_truth_numeric=None,
              question_type=viability_taxonomy.QuestionType.MULTI_SELECT,
              ground_truth_point="Search, Filters",
          )
      )
      self.assertIsNone(val)
      self.assertIsNone(drop)

    val, drop = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="",
            data_description=desc,
            ground_truth_numeric=None,
            question_type=viability_taxonomy.QuestionType.MULTI_SELECT,
            ground_truth_point="Search, Filters",
        )
    )
    self.assertIsNone(val)
    self.assertEqual(drop, viability_taxonomy.DropReason.UNPARSEABLE_TEXT.value)

  def test_compute_multiselect_jaccard(self):
    """Verifies the multi-select Jaccard helper on option sets."""
    desc = "The choices were: [Search, Filters, Bookmarks, Tags]"
    jac = numeric_prediction_resolver.compute_multiselect_jaccard
    self.assertEqual(jac("Search, Filters", "Search, Filters", desc), 1.0)
    self.assertEqual(jac("Search", "Search, Filters", desc), 0.5)
    self.assertEqual(jac("Bookmarks", "Search, Filters", desc), 0.0)
    self.assertEqual(jac("a, b", "b, c", ""), 1.0 / 3.0)
    self.assertIsNone(jac("", "", desc))

  def test_resolution_is_independent_of_ground_truth_numeric(self):
    """Verifies resolved value and drop decision never depend on the answer."""
    cases = [
        # (predicted_numeric, predicted_text, description, question_type)
        (None, "8", "Rate 1 to 5", None),
        (
            7.0,
            "",
            "Rate 1 to 5",
            viability_taxonomy.QuestionType.LIKERT_ORDINAL,
        ),
        (None, "9", "Rate on a 1 to 7 scale", None),
        (None, "10", "How likely are you to recommend us (0-10 scale)?", None),
        (None, "4", "Satisfaction scale 1 to 5", None),
        (
            150000.0,
            "150000",
            "Annual GMV",
            viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS,
        ),
        (
            None,
            "Agree",
            "Options: Strongly disagree, Disagree, Agree, Strongly agree",
            viability_taxonomy.QuestionType.LIKERT_ORDINAL,
        ),
        (None, "Option 9", "Options: Low, Medium, High", None),
        (None, "-1", "Rate 1 to 5", None),
    ]
    gt_values = [1.0, 4.0, 5.0, 7.0, 9.0, 10.0, 11.0, 250.0, 150000.0]
    for pred_num, pred_text, desc, qt in cases:
      results = {
          numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
              predicted_numeric=pred_num,
              predicted_response_text=pred_text,
              data_description=desc,
              ground_truth_numeric=gt,
              question_type=qt,
              ground_truth_point=str(gt),
          )
          for gt in gt_values
      }
      self.assertEqual(
          len(results),
          1,
          f"Resolution depends on ground truth for {pred_text!r}: {results}",
      )

    # An out-of-range rating stays dropped even when the answer is also high.
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="8",
            data_description="Rate 1 to 5",
            ground_truth_numeric=8.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(reason, viability_taxonomy.DropReason.OUT_OF_RANGE.value)

  def test_resolve_prediction_numeric_with_reason(self):
    """Verifies drop reason detection when resolving numeric predictions."""
    # 1. Valid prediction
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=4.0,
            predicted_response_text="4",
            data_description="Satisfaction scale 1 to 5",
            ground_truth_numeric=4.0,
        )
    )
    self.assertEqual(val, 4)
    self.assertIsNone(reason)

    # 2. Out of range prediction (rating 6 on 1 to 5 scale)
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=6.0,
            predicted_response_text="6",
            data_description="Rate 1 to 5",
            ground_truth_numeric=4.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(reason, viability_taxonomy.DropReason.OUT_OF_RANGE.value)

    # 2b. Out of range prediction (rating 8 on 1 to 5 scale without text)
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=8.0,
            predicted_response_text="",
            data_description="Satisfaction scale 1 to 5",
            ground_truth_numeric=4.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(reason, viability_taxonomy.DropReason.OUT_OF_RANGE.value)

    # 2c. A rating embedded in conversational text is not scraped.
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="I would rate this an 8 on the scale.",
            data_description="Rate from 1 to 5",
            ground_truth_numeric=4.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(
        reason, viability_taxonomy.DropReason.UNPARSEABLE_TEXT.value
    )

    # 2d. 1-7 scale handles ratings up to 7 as valid, and 8+ as out of range
    val_7, reason_7 = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=6.0,
            predicted_response_text="6",
            data_description="Rate on a 1 to 7 scale",
            ground_truth_numeric=4.0,
        )
    )
    self.assertEqual(val_7, 6)
    self.assertIsNone(reason_7)

    val_8_on_7, reason_8_on_7 = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=8.0,
            predicted_response_text="8",
            data_description="Rate on a 1 to 7 scale",
            ground_truth_numeric=4.0,
        )
    )
    self.assertIsNone(val_8_on_7)
    self.assertEqual(
        reason_8_on_7, viability_taxonomy.DropReason.OUT_OF_RANGE.value
    )

    # 2e. Negative rating is out of range
    val_neg, reason_neg = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=-1.0,
            predicted_response_text="-1",
            data_description="Rate 1 to 5",
            ground_truth_numeric=3.0,
        )
    )
    self.assertIsNone(val_neg)
    self.assertEqual(
        reason_neg, viability_taxonomy.DropReason.OUT_OF_RANGE.value
    )

    # 3. Non-substantive choice
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="Don't know / Not applicable",
            data_description="1. Poor, 2. Fair, 3. Good, 4. Excellent, 5. N/A",
            ground_truth_numeric=3.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(
        reason, viability_taxonomy.DropReason.NON_SUBSTANTIVE_CHOICE.value
    )

    # 4. Ungrounded option
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text="Option Z",
            data_description="Options: 1. Poor, 2. Fair, 3. Good",
            ground_truth_numeric=2.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(
        reason, viability_taxonomy.DropReason.UNGROUNDED_OPTION.value
    )

    # 5. Unparseable text
    val, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=None,
            predicted_response_text=(
                "Completely unstructured narrative with no numbers or options"
            ),
            data_description="Rate from 1 to 5",
            ground_truth_numeric=3.0,
        )
    )
    self.assertIsNone(val)
    self.assertEqual(
        reason, viability_taxonomy.DropReason.UNPARSEABLE_TEXT.value
    )

  def test_zero_on_one_based_scale_is_out_of_range(self):
    """Regression: min_allowed was min(0, lo), so "0" scored on 1-5 items."""
    value, reason = (
        numeric_prediction_resolver.resolve_prediction_numeric_with_reason(
            predicted_numeric=0,
            predicted_response_text="0",
            data_description="Rate your satisfaction (1-5 scale)",
            ground_truth_numeric=3.0,  # Only its presence is consulted.
        )
    )
    self.assertIsNone(value)
    self.assertEqual(reason, viability_taxonomy.DropReason.OUT_OF_RANGE.value)


if __name__ == "__main__":
  unittest.main()
