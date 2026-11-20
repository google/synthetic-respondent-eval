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

"""Tests for QuestionSpec and unified to_value answer resolution."""

from absl.testing import absltest
from absl.testing import parameterized

from synthetic_respondent_eval import question_spec
from synthetic_respondent_eval import viability_taxonomy

QuestionSpec = question_spec.QuestionSpec
to_value = question_spec.to_value
QuestionType = viability_taxonomy.QuestionType
DropReason = viability_taxonomy.DropReason


class QuestionSpecTest(parameterized.TestCase):

  def test_spec_from_likert_description(self):
    desc = (
        '[single] The question was: "How often do you create custom profiles?".'
        " Question type: Single-select (Likert scale, 1 to 5 scale). The answer"
        " options were: • Never • Rarely • Sometimes • Often • Always"
    )
    spec = QuestionSpec.from_description(desc, data_type="SURVEY")
    self.assertEqual(spec.question_type, QuestionType.LIKERT_ORDINAL)
    self.assertEqual(spec.scale, (1.0, 5.0))
    self.assertEqual(len(spec.options), 5)
    self.assertEqual(spec.rank_of.get("never"), 1)
    self.assertEqual(spec.rank_of.get("always"), 5)

  def test_to_value_likert_exact_and_number(self):
    desc = (
        '[single] The question was: "How often do you create custom profiles?".'
        " Question type: Single-select (Likert scale, 1 to 5 scale). The answer"
        " options were: • Never • Rarely • Sometimes • Often • Always"
    )
    spec = QuestionSpec.from_description(desc, data_type="SURVEY")
    val, reason = to_value("Rarely", spec)
    self.assertEqual(val, 2)
    self.assertIsNone(reason)

    val_num, reason_num = to_value("4", spec)
    self.assertEqual(val_num, 4)
    self.assertIsNone(reason_num)

  def test_to_value_non_substantive(self):
    desc = (
        '[single] The question was: "Rate your satisfaction". Options: • Poor •'
        " Fair • Good • Excellent • Don't know"
    )
    spec = QuestionSpec.from_description(desc, data_type="SURVEY")
    val, reason = to_value("Don't know", spec)
    self.assertIsNone(val)
    self.assertEqual(reason, DropReason.NON_SUBSTANTIVE_CHOICE.value)

  def test_to_value_qualitative_open(self):
    desc = (
        'The question was: "Describe your strategy". Question type: Open-text.'
    )
    spec = QuestionSpec.from_description(desc, data_type="SURVEY")
    val, reason = to_value("My strategy is audience-first.", spec)
    self.assertIsNone(val)
    self.assertIsNone(reason)


if __name__ == "__main__":
  absltest.main()
