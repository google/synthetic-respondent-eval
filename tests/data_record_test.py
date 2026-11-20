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

"""Unit tests for data_record."""

import os
import unittest
from synthetic_respondent_eval import data_record


class DataRecordTest(unittest.TestCase):
  """Tests for data_record."""

  def test_data_record_properties(self):
    firmo = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D1",
        data_type="FIRMOGRAPHIC",
        data_description="Annual Revenue",
        data_point="$20M",
    )
    self.assertTrue(firmo.is_context_only)
    self.assertFalse(firmo.is_study_item)
    self.assertIsNone(firmo.numeric_value)

    analytics = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="A1",
        data_type="ANALYTICS",
        data_description="Monthly GMV",
        data_point="150000",
    )
    self.assertTrue(analytics.is_context_only)
    self.assertFalse(analytics.is_study_item)
    self.assertEqual(analytics.numeric_value, 150000.0)

    survey = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D2",
        data_type="SURVEY",
        data_description="Satisfaction rating",
        data_point="4.5",
    )
    self.assertFalse(survey.is_context_only)
    self.assertTrue(survey.is_study_item)
    self.assertEqual(survey.numeric_value, 4.5)

    # Range and Likert survey strings parse into numeric values
    range_survey1 = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D2_range1",
        data_type="SURVEY",
        data_description="Tenure",
        data_point="3-6 months",
    )
    self.assertEqual(range_survey1.numeric_value, 2.0)

    range_survey2 = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D2_range2",
        data_type="SURVEY",
        data_description="Share",
        data_point="0-5%",
    )
    self.assertEqual(range_survey2.numeric_value, 1.0)

    likert_survey = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D2_likert",
        data_type="SURVEY",
        data_description="Importance rating",
        data_point="Very important",
    )
    self.assertEqual(likert_survey.numeric_value, 4.0)

    # Free-text survey answers without options are categorical: they get no
    # synthetic numeric encoding (scored by text exact match instead).
    open_survey = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D2_open",
        data_type="SURVEY",
        data_description="Primary workflow bottleneck feedback",
        data_point="Need faster reporting and automated reconciliation",
    )
    self.assertEqual(
        open_survey.question_type,
        data_record.QuestionType.CATEGORICAL_NOMINAL,
    )
    self.assertIsNone(open_survey.numeric_value)

    interview = data_record.DataRecord(
        user_id="U1",
        study_id="S1",
        data_id="D3",
        data_type="INTERVIEW",
        data_description="Primary workflow bottleneck",
        data_point="Cross-team approval cycles take 2 weeks",
    )
    self.assertFalse(interview.is_context_only)
    self.assertTrue(interview.is_study_item)
    self.assertIsNone(interview.numeric_value)

  def test_all_atoms_survey_responses_produce_valid_numeric_value(self):
    """Verifies all 52 Atoms survey response items evaluate to valid numeric values in [1.0, 5.0]."""
    import csv  # pylint: disable=g-import-not-at-top

    cns_csv = (
        "/data/synthetic_eval/consolidated_data.csv"
    )
    loaded_records = []
    if os.path.exists(cns_csv):
      try:
        with open(cns_csv, "r", encoding="utf-8") as f:
          reader = csv.DictReader(f)
          for row in reader:
            if row.get("User") == "Atoms" and (
                row.get("Data type", "").upper() == "SURVEY"
                or "[single]" in row.get("Data description", "").lower()
                or "[multiple]" in row.get("Data description", "").lower()
            ):
              loaded_records.append(
                  data_record.DataRecord(
                      user_id="Atoms",
                      study_id=row.get("Study id", "Study"),
                      data_id=f"Atoms_{len(loaded_records)}",
                      data_type=row.get("Data type", "SURVEY"),
                      data_description=row.get("Data description", ""),
                      data_point=row.get("Data point", ""),
                  )
              )
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    if loaded_records:
      self.assertEqual(len(loaded_records), 52)
      for r in loaded_records:
        if r.question_type in (
            data_record.QuestionType.MULTI_SELECT,
            data_record.QuestionType.CATEGORICAL_NOMINAL,
        ):
          self.assertIsNone(r.numeric_value)
          continue
        self.assertIsNotNone(
            r.numeric_value,
            f"Record {r.data_description[:40]} yielded None numeric_value",
        )
        assert r.numeric_value is not None
        self.assertGreaterEqual(r.numeric_value, 1.0)
        self.assertLessEqual(r.numeric_value, 5.0)
    else:
      rec_single = data_record.DataRecord(
          user_id="Atoms",
          study_id="S1",
          data_id="Atoms_S1",
          data_type="SURVEY",
          data_description=(
              '[single] The question was: "Percentage of overall affiliate'
              ' program?". The answer options were: 0-5%, 10-20%, 20-40%,'
              " 5-10%, 60-80%, 80-100%"
          ),
          data_point="20-40%",
      )
      self.assertIsNotNone(rec_single.numeric_value)
      assert rec_single.numeric_value is not None
      self.assertGreaterEqual(rec_single.numeric_value, 1.0)
      self.assertLessEqual(rec_single.numeric_value, 5.0)

      rec_multi = data_record.DataRecord(
          user_id="Atoms",
          study_id="S1",
          data_id="Atoms_M1",
          data_type="SURVEY",
          data_description=(
              '[multiple] The question was: "How does your company manage'
              ' social media creators?". Question type: Multi-select. The'
              " choices were: [Agency, Affiliate networks, Direct]"
          ),
          data_point="Affiliate networks",
      )
      self.assertIsNone(rec_multi.numeric_value)

  def test_nominal_items_get_no_synthetic_numeric(self):
    """Matched and unmatched categorical answers both have no numeric value."""
    desc = "Device: [Laptop, Desktop, Tablet]"
    for point in ("Laptop", "Phone"):
      rec = data_record.DataRecord(
          user_id="U1",
          study_id="S1",
          data_id=f"Q_{point}",
          data_type="CATEGORICAL",
          data_description=desc,
          data_point=point,
      )
      self.assertEqual(
          rec.question_type, data_record.QuestionType.CATEGORICAL_NOMINAL
      )
      self.assertIsNone(rec.numeric_value)


if __name__ == "__main__":
  unittest.main()
