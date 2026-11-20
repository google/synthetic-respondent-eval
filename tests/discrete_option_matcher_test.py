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

"""Unit tests for discrete_option_matcher."""

import unittest

from synthetic_respondent_eval import discrete_option_matcher


class DiscreteOptionMatcherTest(unittest.TestCase):
  """Tests for extract_discrete_options and match_option_index."""

  def test_extract_discrete_options(self):
    # Standard format with answer options were:
    desc1 = (
        "How important is feature X? The answer options were: Not at all"
        " important, Slightly important, Moderately important, Very important,"
        " Extremely important"
    )
    opts1 = discrete_option_matcher.extract_discrete_options(desc1)
    self.assertEqual(len(opts1), 5)
    self.assertEqual(opts1[0], "Not at all important")
    self.assertEqual(opts1[-1], "Extremely important")

    # Semicolon delimited
    desc2 = (
        "How long have you been a merchant? The choices were: < 3 months; 3-6"
        " months; 6-12 months; 1-2 years; 2+ years"
    )
    opts2 = discrete_option_matcher.extract_discrete_options(desc2)
    self.assertEqual(len(opts2), 5)
    self.assertEqual(opts2[1], "3-6 months")

    # Numbered format
    desc3 = "Rate satisfaction. Options: 1. Disagree, 2. Neutral, 3. Agree"
    opts3 = discrete_option_matcher.extract_discrete_options(desc3)
    self.assertEqual(len(opts3), 3)
    self.assertEqual(opts3[0], "Disagree")
    self.assertEqual(opts3[2], "Agree")

    # Lettered format (A. B. C. and A) B) C))
    desc_let1 = (
        "The choices were: A. Low importance, B. Moderate importance, C. High"
        " importance"
    )
    opts_let1 = discrete_option_matcher.extract_discrete_options(desc_let1)
    self.assertEqual(
        opts_let1, ["Low importance", "Moderate importance", "High importance"]
    )

    desc_let2 = "Options: A) Beginner B) Intermediate C) Advanced"
    opts_let2 = discrete_option_matcher.extract_discrete_options(desc_let2)
    self.assertEqual(opts_let2, ["Beginner", "Intermediate", "Advanced"])

    # Alternative lead-in phrases (response options, available choices)
    desc_lead1 = "Response options: Never, Sometimes, Often, Always"
    self.assertEqual(
        discrete_option_matcher.extract_discrete_options(desc_lead1),
        ["Never", "Sometimes", "Often", "Always"],
    )

    desc_lead2 = "Available choices were: Option X, Option Y, Option Z"
    self.assertEqual(
        discrete_option_matcher.extract_discrete_options(desc_lead2),
        ["Option X", "Option Y", "Option Z"],
    )

    # Pipe delimited
    desc4 = "Objective. Choices: Awareness | Consideration | Conversion"
    opts4 = discrete_option_matcher.extract_discrete_options(desc4)
    self.assertEqual(opts4, ["Awareness", "Consideration", "Conversion"])

    # Brackets format
    desc5 = "Rating [The choices were: Poor, Fair, Good, Excellent]"
    opts5 = discrete_option_matcher.extract_discrete_options(desc5)
    self.assertEqual(len(opts5), 4)

    # Open-ended without options
    desc6 = "What is your biggest operational constraint when adopting ads?"
    opts6 = discrete_option_matcher.extract_discrete_options(desc6)
    self.assertEqual(opts6, [])

  def test_match_option_index(self):
    options = [
        "Very dissatisfied",
        "Dissatisfied",
        "Neutral",
        "Satisfied",
        "Very satisfied",
    ]
    # Exact match
    self.assertEqual(
        discrete_option_matcher.match_option_index("Satisfied", options), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Very satisfied", options), 5
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very dissatisfied", options
        ),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Dissatisfied", options), 2
    )
    # Case insensitivity and whitespace
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "  very satisfied  ", options
        ),
        5,
    )
    # Numeric 1-based index
    self.assertEqual(
        discrete_option_matcher.match_option_index("3", options), 3
    )
    # Option / Choice prefix
    self.assertEqual(
        discrete_option_matcher.match_option_index("Option 4", options), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Choice B", options), 2
    )
    # Single letter matches (A, B, C, (A), B.)
    self.assertEqual(
        discrete_option_matcher.match_option_index("A", options), 1
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("b", options), 2
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("(D)", options), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("E.", options), 5
    )
    # Substring in sentence
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "My team is Very satisfied with it", options
        ),
        5,
    )
    # Non-matching
    self.assertIsNone(
        discrete_option_matcher.match_option_index(
            "Completely different answer", options
        )
    )

    # Alphabetical importance options (Bug b/558826976)
    opts_alpha_imp = [
        "Extremely important",
        "Not at all important",
        "Slightly important",
        "Somewhat important",
        "Very important",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Extremely important", opts_alpha_imp
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Not at all important", opts_alpha_imp
        ),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Slightly important", opts_alpha_imp
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Somewhat important", opts_alpha_imp
        ),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very important", opts_alpha_imp
        ),
        4,
    )
    # Positional choices mapped through polarity rank
    self.assertEqual(
        discrete_option_matcher.match_option_index("A", opts_alpha_imp), 5
    )  # Option A was Extremely important
    self.assertEqual(
        discrete_option_matcher.match_option_index("B", opts_alpha_imp), 1
    )  # Option B was Not at all important
    self.assertEqual(
        discrete_option_matcher.match_option_index("Option 1", opts_alpha_imp),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Choice 2", opts_alpha_imp),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "This workflow is extremely important for Q4", opts_alpha_imp
        ),
        5,
    )

    # Alphabetical agreement options
    opts_alpha_agree = [
        "Agree",
        "Disagree",
        "Neither agree nor disagree",
        "Strongly agree",
        "Strongly disagree",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Strongly agree", opts_alpha_agree
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Agree", opts_alpha_agree), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Neither agree nor disagree", opts_alpha_agree
        ),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Disagree", opts_alpha_agree
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Strongly disagree", opts_alpha_agree
        ),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Option 1", opts_alpha_agree
        ),
        4,
    )  # Agree
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Option 4", opts_alpha_agree
        ),
        5,
    )  # Strongly agree
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Option 5", opts_alpha_agree
        ),
        1,
    )  # Strongly disagree

    # Alphabetical satisfaction options
    opts_alpha_sat = [
        "Dissatisfied",
        "Neutral",
        "Satisfied",
        "Very dissatisfied",
        "Very satisfied",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very satisfied", opts_alpha_sat
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Satisfied", opts_alpha_sat),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Neutral", opts_alpha_sat), 3
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Dissatisfied", opts_alpha_sat
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very dissatisfied", opts_alpha_sat
        ),
        1,
    )

    # Alphabetical quality options
    opts_alpha_qual = ["Excellent", "Fair", "Good", "Poor", "Very good"]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Excellent", opts_alpha_qual
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very good", opts_alpha_qual
        ),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Good", opts_alpha_qual), 3
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Fair", opts_alpha_qual), 2
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Poor", opts_alpha_qual), 1
    )

    # Non-polarity options: retain input order
    opts_non_polarity = ["Carousel", "Video", "Sponsored", "Banner"]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Carousel", opts_non_polarity
        ),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Video", opts_non_polarity),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Sponsored", opts_non_polarity
        ),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Banner", opts_non_polarity),
        4,
    )

    # Non-substantive options mixed into Likert scale: unranked & mapped to None
    opts_sat_with_na = [
        "Dissatisfied",
        "Don't know",
        "Neutral",
        "Satisfied",
        "Very dissatisfied",
        "Very satisfied",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very satisfied", opts_sat_with_na
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Satisfied", opts_sat_with_na
        ),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Neutral", opts_sat_with_na),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Dissatisfied", opts_sat_with_na
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very dissatisfied", opts_sat_with_na
        ),
        1,
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index(
            "Don't know", opts_sat_with_na
        )
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index("Option 2", opts_sat_with_na)
    )  # Option 2 was Don't know
    self.assertIsNone(
        discrete_option_matcher.match_option_index("B", opts_sat_with_na)
    )  # Letter B was Don't know
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Option 6", opts_sat_with_na
        ),
        5,
    )  # Option 6 was Very satisfied
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Option 5", opts_sat_with_na
        ),
        1,
    )  # Option 5 was Very dissatisfied

    # 4-point substantive scale + Not applicable
    opts_qual_with_na = [
        "Poor",
        "Fair",
        "Good",
        "Excellent",
        "Not applicable",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Excellent", opts_qual_with_na
        ),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Good", opts_qual_with_na), 3
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Fair", opts_qual_with_na), 2
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Poor", opts_qual_with_na), 1
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index(
            "Not applicable", opts_qual_with_na
        )
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index(
            "Option 5", opts_qual_with_na
        )
    )

    # Prefix styles: hyphens, colons, brackets
    opts_prefixes = [
        "1 - Strongly disagree",
        "2 - Disagree",
        "3 - Neutral",
        "4 - Agree",
        "5 - Strongly agree",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Strongly agree", opts_prefixes
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Strongly disagree", opts_prefixes
        ),
        1,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Agree", opts_prefixes), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Option 1", opts_prefixes), 1
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Option 5", opts_prefixes), 5
    )

    # Alphabetical Usefulness
    opts_useful = [
        "Extremely useful",
        "Not at all useful",
        "Slightly useful",
        "Somewhat useful",
        "Very useful",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Extremely useful", opts_useful
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Very useful", opts_useful),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Somewhat useful", opts_useful
        ),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Slightly useful", opts_useful
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Not at all useful", opts_useful
        ),
        1,
    )

    # Alphabetical Recommendation / Intent
    opts_intent = [
        "Definitely would",
        "Definitely would not",
        "Might or might not",
        "Probably would",
        "Probably would not",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Definitely would", opts_intent
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Probably would", opts_intent
        ),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Might or might not", opts_intent
        ),
        3,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Probably would not", opts_intent
        ),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Definitely would not", opts_intent
        ),
        1,
    )

    # Alphabetical Magnitude / Level
    opts_level = ["High", "Low", "Medium", "Very high", "Very low"]
    self.assertEqual(
        discrete_option_matcher.match_option_index("Very high", opts_level), 5
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("High", opts_level), 4
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Medium", opts_level), 3
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Low", opts_level), 2
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Very low", opts_level), 1
    )

    # Alphabetical Sentiment
    opts_sentiment = [
        "Negative",
        "Neutral",
        "Positive",
        "Very negative",
        "Very positive",
    ]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very positive", opts_sentiment
        ),
        5,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Positive", opts_sentiment),
        4,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Neutral", opts_sentiment), 3
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index("Negative", opts_sentiment),
        2,
    )
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Very negative", opts_sentiment
        ),
        1,
    )

  def test_rank_range_matches_ordinal_rank_count(self):
    """Ranks returned by match_option_index span exactly [1, rank count]."""
    cases = [
        [
            "Strongly disagree",
            "Disagree",
            "Agree",
            "Strongly agree",
            "Don't know",
        ],
        ["Very satisfied", "Satisfied", "Dissatisfied", "Meh"],
        ["0-5%", "5-10%", "10-20%", "Not applicable"],
    ]
    for options in cases:
      count = discrete_option_matcher.ordinal_rank_count(options)
      ranks = {
          discrete_option_matcher.match_option_index(o, options)
          for o in options
      } - {None}
      self.assertEqual(ranks, set(range(1, count + 1)), options)
    self.assertEqual(discrete_option_matcher.ordinal_rank_count(cases[0]), 4)
    self.assertIsNone(
        discrete_option_matcher.match_option_index("Don't know", cases[0])
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index("Not applicable", cases[2])
    )

  def test_nominal_options_without_polarity_can_refuse_positional_index(self):
    """allow_positional=False yields None for options with no polarity."""
    options = ["Laptop", "Desktop", "Tablet"]
    self.assertEqual(
        discrete_option_matcher.match_option_index("Desktop", options), 2
    )
    self.assertIsNone(
        discrete_option_matcher.match_option_index(
            "Desktop", options, allow_positional=False
        )
    )
    likert = ["Strongly disagree", "Disagree", "Agree", "Strongly agree"]
    self.assertEqual(
        discrete_option_matcher.match_option_index(
            "Agree", likert, allow_positional=False
        ),
        3,
    )

  def test_numeric_option_label_matches_label_before_position(self):
    """Regression: "50" in 0/25/50/75/100 is the label 50, not option #3."""
    options = ["0", "25", "50", "75", "100"]
    self.assertEqual(
        discrete_option_matcher.match_option_raw_index("50", options), 2
    )
    self.assertEqual(
        discrete_option_matcher.match_option_raw_index("0", options), 0
    )
    zero_to_ten = [str(i) for i in range(11)]
    self.assertEqual(
        discrete_option_matcher.match_option_raw_index("1", zero_to_ten), 1
    )
    # Positional reads still work when the value is not a label.
    self.assertEqual(
        discrete_option_matcher.match_option_raw_index(
            "2", ["Never", "Sometimes", "Always"]
        ),
        1,
    )


if __name__ == "__main__":
  unittest.main()
