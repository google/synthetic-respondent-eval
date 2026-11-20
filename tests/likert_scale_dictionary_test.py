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

"""Unit tests for likert_scale_dictionary."""

import unittest

from synthetic_respondent_eval import likert_scale_dictionary


class LikertScaleDictionaryTest(unittest.TestCase):
  """Tests for STANDARD_LIKERT_SCALES mapping invariants and anchors."""

  def test_all_keys_are_lowercase_stripped_and_values_in_five_point_range(self):
    scales = likert_scale_dictionary.STANDARD_LIKERT_SCALES
    self.assertGreater(len(scales), 100)
    for phrase, score in scales.items():
      with self.subTest(phrase=phrase):
        self.assertIsInstance(phrase, str)
        self.assertEqual(phrase, phrase.strip().lower())
        self.assertIsInstance(score, float)
        self.assertIn(score, {1.0, 2.0, 3.0, 4.0, 5.0})

  def test_standard_category_anchors(self):
    scales = likert_scale_dictionary.STANDARD_LIKERT_SCALES
    self.assertEqual(scales["not at all important"], 1.0)
    self.assertEqual(scales["moderately important"], 3.0)
    self.assertEqual(scales["extremely important"], 5.0)
    self.assertEqual(scales["strongly disagree"], 1.0)
    self.assertEqual(scales["neither agree nor disagree"], 3.0)
    self.assertEqual(scales["strongly agree"], 5.0)
    self.assertEqual(scales["very dissatisfied"], 1.0)
    self.assertEqual(scales["satisfied"], 4.0)
    self.assertEqual(scales["very satisfied"], 5.0)
    self.assertEqual(scales["never"], 1.0)
    self.assertEqual(scales["sometimes"], 3.0)
    self.assertEqual(scales["always"], 5.0)


if __name__ == "__main__":
  unittest.main()
