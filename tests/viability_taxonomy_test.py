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

"""Unit tests for viability_taxonomy."""

import unittest

from synthetic_respondent_eval import viability_taxonomy


class ViabilityTaxonomyTest(unittest.TestCase):
  """Tests for Study, ContextLevel, QuestionType, and DropReason."""

  def test_study_dataclass_fields(self):
    study = viability_taxonomy.Study(
        study_id="S1",
        study_name="Creator Onboarding",
        study_description="Survey on creator studio tools.",
    )
    self.assertEqual(study.study_id, "S1")
    self.assertEqual(study.study_name, "Creator Onboarding")
    self.assertEqual(study.study_description, "Survey on creator studio tools.")

  def test_context_level_enum_and_parser(self):
    self.assertEqual(viability_taxonomy.ContextLevel.NO_INFO.value, "no_info")
    self.assertEqual(
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY.value,
        "demographics_only",
    )
    self.assertEqual(
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES.value,
        "demographics_and_studies",
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level(None),
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level(
            viability_taxonomy.ContextLevel.NO_INFO
        ),
        viability_taxonomy.ContextLevel.NO_INFO,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level("no_info"),
        viability_taxonomy.ContextLevel.NO_INFO,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level("  NO_INFO  "),
        viability_taxonomy.ContextLevel.NO_INFO,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level("demographics_only"),
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level("Demographics_Only"),
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertEqual(
        viability_taxonomy.parse_context_level("demographics_and_studies"),
        viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES,
    )
    with self.assertRaises(ValueError):
      viability_taxonomy.parse_context_level("invalid_level")
    with self.assertRaises(ValueError):
      viability_taxonomy.parse_context_level("unknown_context_value")

  def test_question_type_enum(self):
    """Verifies all required QuestionType enum values and types exist."""
    self.assertEqual(
        viability_taxonomy.QuestionType.LIKERT_ORDINAL.value, "likert_ordinal"
    )
    self.assertEqual(
        viability_taxonomy.QuestionType.MULTI_SELECT.value, "multi_select"
    )
    self.assertEqual(
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL.value,
        "categorical_nominal",
    )
    self.assertEqual(
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN.value,
        "qualitative_open",
    )
    self.assertEqual(
        viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS.value,
        "numeric_continuous",
    )

  def test_get_metrics_for_question_type(self):
    """Verifies that each question type maps to its exact metrics."""
    likert_metrics = viability_taxonomy.get_metrics_for_question_type(
        viability_taxonomy.QuestionType.LIKERT_ORDINAL
    )
    self.assertIn("individual_accuracy", likert_metrics)
    self.assertIn("icc_a1", likert_metrics)
    self.assertIn("pearson_r", likert_metrics)
    self.assertIn("rmse", likert_metrics)

    ms_metrics = viability_taxonomy.get_metrics_for_question_type(
        viability_taxonomy.QuestionType.MULTI_SELECT
    )
    self.assertEqual(ms_metrics, ("individual_accuracy",))

    cat_metrics = viability_taxonomy.get_metrics_for_question_type(
        viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL
    )
    self.assertEqual(cat_metrics, ("top1_exact_match",))

    qual_metrics = viability_taxonomy.get_metrics_for_question_type(
        viability_taxonomy.QuestionType.QUALITATIVE_OPEN
    )
    self.assertEqual(qual_metrics, ("cosine_similarity", "llm_agreement_score"))

    cont_metrics = viability_taxonomy.get_metrics_for_question_type(
        viability_taxonomy.QuestionType.NUMERIC_CONTINUOUS
    )
    self.assertEqual(cont_metrics, ("normalized_mae", "pearson_r"))

  def test_drop_reasons_enum_and_set(self):
    """Verifies DropReason enum and DROP_REASONS set contain all expected reasons."""
    expected_reasons = {
        "OUT_OF_RANGE",
        "UNPARSEABLE_TEXT",
        "RPC_ERROR",
        "NON_SUBSTANTIVE_CHOICE",
        "UNGROUNDED_OPTION",
        "V3_CHAIN_ABORTED",
    }
    actual_enum_values = {r.value for r in viability_taxonomy.DropReason}
    self.assertEqual(actual_enum_values, expected_reasons)
    self.assertEqual(
        viability_taxonomy.DROP_REASONS, frozenset(expected_reasons)
    )


if __name__ == "__main__":
  unittest.main()
