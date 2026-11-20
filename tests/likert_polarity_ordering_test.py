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

"""Unit tests for likert_polarity_ordering."""

import unittest

from synthetic_respondent_eval import likert_polarity_ordering


class LikertPolarityOrderingTest(unittest.TestCase):
  """Tests for LIKERT_POLARITY_ORDER invariants and monotonic polarity."""

  def test_all_keys_are_lowercase_stripped_and_values_bounded(self):
    order = likert_polarity_ordering.LIKERT_POLARITY_ORDER
    self.assertGreater(len(order), 100)
    for phrase, rank in order.items():
      with self.subTest(phrase=phrase):
        self.assertIsInstance(phrase, str)
        self.assertEqual(phrase, phrase.strip().lower())
        self.assertIsInstance(rank, (int, float))
        self.assertGreaterEqual(rank, 1.0)
        self.assertLessEqual(rank, 5.0)

  def test_monotonic_polarity_progression_across_categories(self):
    order = likert_polarity_ordering.LIKERT_POLARITY_ORDER
    agreement_chain = [
        "strongly disagree",
        "disagree",
        "slightly disagree",
        "neither agree nor disagree",
        "slightly agree",
        "agree",
        "strongly agree",
    ]
    for low_phrase, high_phrase in zip(agreement_chain, agreement_chain[1:]):
      self.assertLess(order[low_phrase], order[high_phrase])

    satisfaction_chain = [
        "extremely dissatisfied",
        "dissatisfied",
        "slightly dissatisfied",
        "neither satisfied nor dissatisfied",
        "slightly satisfied",
        "satisfied",
        "extremely satisfied",
    ]
    for low_phrase, high_phrase in zip(
        satisfaction_chain, satisfaction_chain[1:]
    ):
      self.assertLess(order[low_phrase], order[high_phrase])


if __name__ == "__main__":
  unittest.main()
