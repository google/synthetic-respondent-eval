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

"""Unit tests for scale_value_parser."""

import unittest

from synthetic_respondent_eval import scale_value_parser


class ScaleValueParserTest(unittest.TestCase):
  """Tests for get_scale_range_for_item, parse_scale_value, and map_likert_text_to_integer."""

  def test_get_scale_range_for_item(self):
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("Rate on a 1-7 scale"),
        (1.0, 7.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item(
            "On a 1 to 7 point scale, how satisfied are you?"
        ),
        (1.0, 7.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("On a 1-7 Likert scale"),
        (1.0, 7.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("Rate on a 1 to 10 scale"),
        (1.0, 10.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item(
            "On a scale of 0 to 10 (NPS)"
        ),
        (0.0, 10.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("Rate on a 1-4 scale"),
        (1.0, 4.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item(
            "Which tier? Options: Poor, Fair, Good, Great, Excellent"
        ),
        (1.0, 5.0),
    )
    # 0-indexed numeric option list
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item(
            "How likely are you to recommend us?",
            options=[str(i) for i in range(11)],
        ),
        (0.0, 10.0),
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("Unspecified question"),
        (1.0, 5.0),
    )

  def test_parse_scale_value_likert(self):
    # Importance
    self.assertEqual(
        scale_value_parser.parse_scale_value("Not at all important"), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Slightly important"), 2.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Somewhat important"), 3.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Moderately important"), 3.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very important"), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Extremely important"), 5.0
    )

    # Agreement
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly disagree"), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Totally disagree"), 1.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("Disagree"), 2.0)
    self.assertEqual(
        scale_value_parser.parse_scale_value("Neither agree nor disagree"), 3.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("Neutral"), 3.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Agree"), 4.0)
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly agree"), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Completely agree"), 5.0
    )

    # Frequency
    self.assertEqual(scale_value_parser.parse_scale_value("Never"), 1.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Rarely"), 2.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Sometimes"), 3.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Often"), 4.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Always"), 5.0)

    # Satisfaction
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very dissatisfied"), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Completely dissatisfied"), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very satisfied"), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Completely satisfied"), 5.0
    )

    # Quality / Ease
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very difficult"), 1.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("Very easy"), 5.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Terrible"), 1.0)
    self.assertEqual(scale_value_parser.parse_scale_value("Exceptional"), 5.0)

    # Labeled numbers
    self.assertEqual(
        scale_value_parser.parse_scale_value("5 - Very satisfied"), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("1. Strongly disagree"), 1.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("4/5"), 4.0)
    self.assertEqual(scale_value_parser.parse_scale_value("4 out of 5"), 4.0)

  def test_parse_scale_value_alphabetical_likert_options(self):
    # Alphabetical option order in question description (b/558826976)
    desc_imp = (
        "How important is this feature to your operations? The answer"
        " options were: Extremely important, Not at all important, Slightly"
        " important, Somewhat important, Very important"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Extremely important", desc_imp),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Not at all important", desc_imp),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Slightly important", desc_imp),
        2.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Somewhat important", desc_imp),
        3.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very important", desc_imp), 4.0
    )
    # Choices / letters / numbers referring to alphabetical options
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_imp), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 2", desc_imp), 1.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("A", desc_imp), 5.0)
    self.assertEqual(scale_value_parser.parse_scale_value("B", desc_imp), 1.0)
    self.assertEqual(
        scale_value_parser.parse_scale_value(
            "1. Extremely important", desc_imp
        ),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value(
            "2. Not at all important", desc_imp
        ),
        1.0,
    )

    # Alphabetical agreement options in question description
    desc_agree = (
        "Do you agree with the following statement? Available options:"
        " Agree, Disagree, Neither agree nor disagree, Strongly agree,"
        " Strongly disagree"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly agree", desc_agree), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly disagree", desc_agree),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Agree", desc_agree), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Disagree", desc_agree), 2.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_agree), 4.0
    )  # Agree
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 4", desc_agree), 5.0
    )  # Strongly agree
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 5", desc_agree), 1.0
    )  # Strongly disagree

    # Mixed options with non-substantive choice (Don't know / Not applicable)
    desc_mixed = (
        "How satisfied were you? The choices were: Dissatisfied, Don't know,"
        " Neutral, Satisfied, Very dissatisfied, Very satisfied"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very satisfied", desc_mixed), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Satisfied", desc_mixed), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Neutral", desc_mixed), 3.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Dissatisfied", desc_mixed), 2.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very dissatisfied", desc_mixed),
        1.0,
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Don't know", desc_mixed)
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Option 2", desc_mixed)
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 6", desc_mixed), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 5", desc_mixed), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_mixed), 2.0
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Prefer not to say", desc_mixed)
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Decline to answer", desc_mixed)
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("[1] Strongly disagree"), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("(5) Strongly agree"), 5.0
    )

    # Prefixes with hyphens and semicolons
    desc_hyphens = (
        "Choices were: 1 - Agree; 2 - Disagree; 3 - Neutral; 4 - Strongly"
        " agree; 5 - Strongly disagree"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly agree", desc_hyphens),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly disagree", desc_hyphens),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Agree", desc_hyphens), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_hyphens), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 4", desc_hyphens), 5.0
    )

    # Bracketed letter prefixes
    desc_brackets = (
        "Options: [A] Extremely important, [B] Not at all important, [C]"
        " Slightly important, [D] Somewhat important, [E] Very important"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value(
            "Extremely important", desc_brackets
        ),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value(
            "Not at all important", desc_brackets
        ),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option A", desc_brackets), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option B", desc_brackets), 1.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("A", desc_brackets), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("B", desc_brackets), 1.0
    )

    # Usefulness scale in question description
    desc_useful = (
        "How useful was this tool? Options: Extremely useful, Not at all"
        " useful, Slightly useful, Somewhat useful, Very useful"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Extremely useful", desc_useful),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very useful", desc_useful), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Somewhat useful", desc_useful),
        3.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Slightly useful", desc_useful),
        2.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Not at all useful", desc_useful),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_useful), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 2", desc_useful), 1.0
    )

    # Recommendation / Intent in question description
    desc_intent = (
        "Would you recommend this? Options: Definitely would, Definitely would"
        " not, Might or might not, Probably would, Probably would not"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Definitely would", desc_intent),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Probably would", desc_intent), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Might or might not", desc_intent),
        3.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Probably would not", desc_intent),
        2.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value(
            "Definitely would not", desc_intent
        ),
        1.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 1", desc_intent), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Option 2", desc_intent), 1.0
    )

    # Level / Magnitude in question description
    desc_level = "Risk level: High, Low, Medium, Very high, Very low"
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very high", desc_level), 5.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("High", desc_level), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Medium", desc_level), 3.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Low", desc_level), 2.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very low", desc_level), 1.0
    )

    # Sentiment in question description
    desc_sentiment = (
        "Feedback sentiment: Negative, Neutral, Positive, Very negative, Very"
        " positive"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very positive", desc_sentiment),
        5.0,
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Positive", desc_sentiment), 4.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Neutral", desc_sentiment), 3.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Negative", desc_sentiment), 2.0
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Very negative", desc_sentiment),
        1.0,
    )

  def test_parse_scale_value_ordinal_ranges(self):
    # Tenure ranges
    self.assertEqual(scale_value_parser.parse_scale_value("0-3 months"), 1.0)
    self.assertEqual(scale_value_parser.parse_scale_value("3-6 months"), 2.0)
    self.assertEqual(scale_value_parser.parse_scale_value("6-12 months"), 3.0)
    self.assertEqual(scale_value_parser.parse_scale_value("1-2 years"), 4.0)
    self.assertEqual(scale_value_parser.parse_scale_value("2+ years"), 5.0)

    # Percentage ranges
    self.assertEqual(scale_value_parser.parse_scale_value("0-5%"), 1.0)
    self.assertEqual(scale_value_parser.parse_scale_value("5-10%"), 2.0)
    self.assertEqual(scale_value_parser.parse_scale_value("10-20%"), 3.0)
    self.assertEqual(scale_value_parser.parse_scale_value("20-40%"), 2.0)
    self.assertEqual(scale_value_parser.parse_scale_value("40-60%"), 3.0)

  def test_parse_scale_value_dynamic_options(self):
    desc = (
        "Which ad format drove the most revenue? The answer options were:"
        " Carousel, Video, Sponsored, Banner"
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Carousel", desc), 1.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("Video", desc), 2.0)
    self.assertEqual(
        scale_value_parser.parse_scale_value("Sponsored", desc), 3.0
    )
    self.assertEqual(scale_value_parser.parse_scale_value("Banner", desc), 4.0)

  def test_parse_scale_value_open_ended(self):
    # Open-ended responses without options must return None even when
    # containing common scale words.
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "Cross-team approval workflows take over two weeks, delaying"
            " creative iterations."
        )
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "Better cross-platform attribution for influencer campaigns."
        )
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "Unclear creator commission structures create budget"
            " unpredictability for quarterly planning."
        )
    )
    # Critical edge cases: short sentences containing common English words from
    # scale dictionaries.
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Cross-team approval is hard")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("This is good but slow")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "Need faster reporting and clear docs"
        )
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Attribution is always late")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("We never received the payout")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "Budget predictability is critical"
        )
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Cross-team collaboration is easy")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value(
            "The process is fair and acceptable"
        )
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Conversion rates are average")
    )
    self.assertIsNone(
        scale_value_parser.parse_scale_value("Our team has poor visibility")
    )

  def test_map_likert_text_to_integer_standard_scales(self):
    test_cases = [
        ("Extremely satisfied", 5),
        ("Very satisfied", 5),
        ("Satisfied", 4),
        ("Somewhat satisfied", 4),
        ("Neutral", 3),
        ("Neither satisfied nor dissatisfied", 3),
        ("Somewhat dissatisfied", 2),
        ("Very dissatisfied", 1),
        ("Extremely dissatisfied", 1),
        ("Completely dissatisfied", 1),
        ("Strongly agree", 5),
        ("Agree", 4),
        ("Somewhat agree", 4),
        ("Neither agree nor disagree", 3),
        ("Disagree", 2),
        ("Strongly disagree", 1),
        ("Extremely important", 5),
        ("Very important", 4),
        ("Important", 4),
        ("Moderately important", 3),
        ("Low importance", 2),
        ("Not at all important", 1),
        ("Critical", 5),
        ("Essential", 5),
        ("Never", 1),
        ("Always", 5),
    ]
    for text, expected in test_cases:
      with self.subTest(text=text):
        val = scale_value_parser.map_likert_text_to_integer(text)
        self.assertEqual(val, expected)
        self.assertIsInstance(val, int)
        self.assertNotIsInstance(val, bool)

  def test_map_likert_text_to_integer_with_options_polarity(self):
    # Standard ordered options
    opts = [
        "Strongly disagree",
        "Disagree",
        "Neutral",
        "Agree",
        "Strongly agree",
    ]
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Strongly agree", opts), 5
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "Strongly disagree", opts
        ),
        1,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Neutral", opts), 3
    )

    # Alphabetical options - re-ordered by polarity
    alpha_opts = [
        "Agree",
        "Disagree",
        "Neutral",
        "Strongly agree",
        "Strongly disagree",
    ]
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "Strongly agree", alpha_opts
        ),
        5,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Agree", alpha_opts), 4
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Neutral", alpha_opts), 3
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Disagree", alpha_opts), 2
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "Strongly disagree", alpha_opts
        ),
        1,
    )

    # Ordinal options (e.g. tenure)
    tenure_opts = ["0-3 months", "3-6 months", "6-12 months", "1+ years"]
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "3-6 months", tenure_opts
        ),
        2,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("1+ years", tenure_opts),
        4,
    )

  def test_map_likert_text_to_integer_from_description(self):
    desc = (
        "Satisfaction with billing. Options: Very dissatisfied, Dissatisfied,"
        " Neutral, Satisfied, Very satisfied"
    )
    val = scale_value_parser.map_likert_text_to_integer(
        "Satisfied", data_description=desc
    )
    self.assertEqual(val, 4)
    self.assertIsInstance(val, int)

  def test_map_likert_text_to_integer_non_substantive(self):
    non_sub = [
        "Don't know",
        "Not applicable",
        "N/A",
        "Prefer not to say",
        "Decline to answer",
        "None of the above",
    ]
    for text in non_sub:
      with self.subTest(text=text):
        self.assertIsNone(scale_value_parser.map_likert_text_to_integer(text))

    opts_with_na = ["Dissatisfied", "Neutral", "Satisfied", "Don't know"]
    self.assertIsNone(
        scale_value_parser.map_likert_text_to_integer(
            "Don't know", opts_with_na
        )
    )

  def test_map_likert_text_to_integer_prefixes_and_labels(self):
    cases = [
        ("Option 4: Agree", 4),
        ("Option 1", 1),
        ("Choice 3", 3),
        ("5 - Very satisfied", 5),
        ("1. Strongly disagree", 1),
        ("[4] Satisfied", 4),
        ("(2) Somewhat dissatisfied", 2),
    ]
    for text, expected in cases:
      with self.subTest(text=text):
        val = scale_value_parser.map_likert_text_to_integer(text)
        self.assertEqual(val, expected)
        self.assertIsInstance(val, int)

  def test_map_likert_text_to_integer_conversational_and_fractions(self):
    # Free prose is not scanned for Likert phrases.
    self.assertIsNone(
        scale_value_parser.map_likert_text_to_integer(
            "Based on our workflow constraints, we are somewhat satisfied with"
            " this."
        )
    )
    self.assertEqual(scale_value_parser.map_likert_text_to_integer("4/5"), 4)
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("5 out of 5"), 5
    )

  def test_map_likert_text_to_integer_negation_and_anchors(self):
    # Negated positive anchors must map to negative rating (2), NOT positive (5 or 4)
    self.assertIsNone(
        scale_value_parser.map_likert_text_to_integer(
            "I am not very satisfied with this tool."
        )
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "not completely satisfied"
        ),
        2,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("not very good"),
        2,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("not very likely"),
        2,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("not recommended"),
        1,
    )

    # Highly satisfied / dissatisfied anchors
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Highly satisfied"),
        5,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Highly dissatisfied"),
        1,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Highly recommended"),
        5,
    )

    # Option prefixes with labels
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("Option A: Agree"),
        4,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer(
            "Choice 1: Strongly disagree"
        ),
        1,
    )
    self.assertEqual(
        scale_value_parser.map_likert_text_to_integer("[2] Dissatisfied"),
        2,
    )

  def test_scale_range_uses_ranked_option_count(self):
    """Text-option scale range shares the matcher's denominator."""
    desc = (
        "The answer options were: Strongly disagree, Disagree, Agree,"
        " Strongly agree, Don't know"
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item(desc), (1.0, 4.0)
    )
    self.assertEqual(
        scale_value_parser.parse_scale_value("Strongly agree", desc), 4.0
    )
    self.assertIsNone(
        scale_value_parser.get_explicit_scale_range_for_item("How was it?")
    )
    self.assertEqual(
        scale_value_parser.get_scale_range_for_item("How was it?"), (1.0, 5.0)
    )


if __name__ == "__main__":
  unittest.main()
