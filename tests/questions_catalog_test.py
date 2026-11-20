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

"""Unit tests for questions_catalog."""

import os

from absl.testing import absltest
import pandas as pd

from synthetic_respondent_eval import questions_catalog


class QuestionsCatalogTest(absltest.TestCase):

  def test_propose_questions_catalog_tags_screener_concept_and_duplicate(self):
    records = pd.DataFrame([
        {
            "study_id": "Profile",
            "data_description": "Channel Size Tier",
            "data_type": "Profile",
            "ground_truth_point": "10k-100k",
        },
        {
            "study_id": "Profile",
            "data_description": "Partner Program Status",
            "data_type": "Profile",
            "ground_truth_point": "Enrolled",
        },
        {
            "study_id": "study_a",
            "data_description": (
                "Rate Variant A ('New UI') on a scale of 1 to 5."
            ),
            "data_type": "Survey response",
            "ground_truth_point": "4",
        },
        {
            "study_id": "study_a",
            "data_description": (
                "How many brand deals did you accept? (Past 12 months)"
            ),
            "data_type": "Survey response",
            "ground_truth_point": "3",
        },
        {
            "study_id": "study_a",
            "data_description": "How satisfied are you with the Studio App?",
            "data_type": "Survey response",
            "ground_truth_point": "5",
        },
    ])
    cat = questions_catalog.propose_questions_catalog(records)
    prof_entry = cat.lookup("Channel Size Tier", study_id="Profile")
    self.assertIsNotNone(prof_entry)
    assert prof_entry is not None
    self.assertEqual(
        prof_entry.role,
        questions_catalog.QuestionRole.CONTEXT_ONLY_PROFILE.value,
    )
    self.assertTrue(
        cat.is_screener_profile_field("Partner Program Status")
    )
    self.assertTrue(
        cat.is_concept_item(
            "Rate Variant A ('New UI') on a scale of 1 to 5.",
            study_id="study_a",
        )
    )
    self.assertEqual(
        cat.variant_key(
            "Rate Variant A ('New UI') on a scale of 1 to 5.",
            study_id="study_a",
        ),
        ("Rate Variant X on a scale of 1 to 5.", "A"),
    )
    self.assertEqual(
        cat.profile_duplicate_item(
            "How many brand deals did you accept? (Past 12 months)"
        ),
        "deal_count_12m",
    )
    eval_entry = cat.lookup(
        "How satisfied are you with the Studio App?", study_id="study_a"
    )
    self.assertIsNotNone(eval_entry)
    assert eval_entry is not None
    self.assertEqual(
        eval_entry.role,
        questions_catalog.QuestionRole.EVAL_TARGET.value,
    )

  def test_csv_roundtrip_preserves_custom_tags(self):
    df = pd.DataFrame([
        {
            "question_id": "Q001",
            "study_id": "s1",
            "question_text": "Custom concept question",
            "question_type": "likert_ordinal",
            "role": questions_catalog.QuestionRole.CONCEPT_OR_AB_TEST.value,
            "is_concept_or_ab": True,
            "ab_variant_group": "Group 1",
            "ab_variant_label": "B",
            "duplicate_key": "custom_dup",
            "duplicate_profile_field": "Custom Profile Field",
            "duplicate_risk": "high",
            "notes": "hand-curated",
        },
    ])
    cat = questions_catalog.QuestionsCatalog.from_dataframe(df)
    csv_path = os.path.join(self.create_tempdir().full_path, "catalog.csv")
    cat.save_csv(csv_path)
    loaded = questions_catalog.QuestionsCatalog.from_csv(csv_path)

    self.assertTrue(loaded.is_concept_item("Custom concept question", "s1"))
    self.assertEqual(
        loaded.variant_key("Custom concept question", "s1"), ("Group 1", "B")
    )
    self.assertEqual(
        loaded.profile_duplicate_item("Custom concept question"), "custom_dup"
    )
    entry = loaded.lookup("Custom concept question", "s1")
    self.assertIsNotNone(entry)
    assert entry is not None
    self.assertEqual(
        entry.effective_question_role,
        questions_catalog.CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value,
    )

  def test_reject_survey_weights_raises_on_weight_columns(self):
    df = pd.DataFrame([{
        "study_id": "s1",
        "data_description": "Q1",
        "data_type": "Survey response",
        "ground_truth_point": "Yes",
        "survey_weight": 1.25,
    }])
    with self.assertRaisesRegex(ValueError, "Survey weights"):
      questions_catalog.propose_questions_catalog(df)

  def test_split_headline_moves_profile_duplicates_to_bucket(self):
    preds = pd.DataFrame([
        {"study_id": "s1", "data_description": "Q dup", "user_id": "u1"},
        {"study_id": "s1", "data_description": "Q dup ", "user_id": "u2"},
        {"study_id": "s1", "data_description": "Q std", "user_id": "u1"},
        {"study_id": "s1", "data_description": "Q gone", "user_id": "u1"},
        # Same text in another study is a different question.
        {"study_id": "s2", "data_description": "Q dup", "user_id": "u1"},
    ])
    entry = questions_catalog.QuestionCatalogEntry
    catalog = questions_catalog.QuestionsCatalog([
        entry(
            question_id="Q1",
            study_id="s1",
            question_text="Q dup",
            question_role="profile_duplicate_target",
        ),
        entry(question_id="Q2", study_id="s1", question_text="Q std"),
        entry(
            question_id="Q3",
            study_id="s1",
            question_text="Q gone",
            question_role="exclude",
        ),
        entry(question_id="Q4", study_id="s2", question_text="Q dup"),
    ])
    headline, bucket = catalog.split_headline(preds)
    self.assertEqual(
        sorted(zip(headline["study_id"], headline["data_description"])),
        [("s1", "Q std"), ("s2", "Q dup")],
    )
    self.assertLen(bucket, 2)
    self.assertTrue((bucket["study_id"] == "s1").all())
    pooled, empty = catalog.split_headline(preds, drop_roles=())
    self.assertLen(pooled, 4)
    self.assertEmpty(empty)
    self.assertEqual(
        catalog.role_descriptions(("near_duplicate_high",)),
        frozenset({("s1", "Q dup")}),
    )

  def test_propose_catalog_matches_dynamic_profile_attributes(self):
    preds = pd.DataFrame([
        {
            "study_id": "S_SURVEY",
            "data_description": (
                'The question was: "What is your Primary Device OS?".'
            ),
            "data_type": "Survey response",
            "ground_truth_point": "Android",
        },
        {
            "study_id": "S_SURVEY",
            "data_description": (
                'The question was: "How satisfied are you with battery life?".'
            ),
            "data_type": "Survey response",
            "ground_truth_point": "Very satisfied",
        },
    ])
    profile_df = pd.DataFrame([{
        "Study id": "Profile",
        "Data description": "Primary Device OS",
        "Data point": "Android",
    }])
    cat = questions_catalog.propose_questions_catalog(
        preds, profile_df=profile_df
    )
    dup_entry = cat.lookup(
        'The question was: "What is your Primary Device OS?".', "S_SURVEY"
    )
    self.assertIsNotNone(dup_entry)
    assert dup_entry is not None
    self.assertEqual(
        dup_entry.effective_question_role,
        questions_catalog.CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value,
    )
    self.assertEqual(dup_entry.duplicate_key, "primary_device_os")
    self.assertEqual(dup_entry.duplicate_profile_field, "Primary Device OS")

  def test_reconcile_roles_honors_manual_edit_and_warns_on_conflict(self):
    df = pd.DataFrame([
        {
            "question_id": "Q1",
            "study_id": "s1",
            "question_text": "Q manual dup in role",
            "role": "near_duplicate_high",
            "question_role": "standard_target",
        },
        {
            "question_id": "Q2",
            "study_id": "s1",
            "question_text": "Q manual exclude in question_role",
            "role": "eval_target",
            "question_role": "exclude",
        },
        {
            "question_id": "Q3",
            "study_id": "s1",
            "question_text": "Q unknown role string",
            "role": "typo_role_name",
            "question_role": "",
        },
    ])
    with self.assertWarns(UserWarning):
      cat = questions_catalog.QuestionsCatalog.from_dataframe(df)
    e1 = cat.lookup("Q1", "s1")
    e2 = cat.lookup("Q2", "s1")
    e3 = cat.lookup("Q3", "s1")
    self.assertIsNotNone(e1)
    self.assertIsNotNone(e2)
    self.assertIsNotNone(e3)
    assert e1 is not None and e2 is not None and e3 is not None
    self.assertEqual(
        e1.effective_question_role,
        questions_catalog.CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value,
    )
    self.assertEqual(
        e2.effective_question_role,
        questions_catalog.CanonicalQuestionRole.EXCLUDE.value,
    )
    self.assertEqual(
        e3.effective_question_role,
        questions_catalog.CanonicalQuestionRole.STANDARD_TARGET.value,
    )

  def test_question_id_matching_and_filter_excluded_grounding(self):
    preds = pd.DataFrame([
        {"study_id": "s1", "question_id": "Q_DUP", "user_id": "u1"},
        {"study_id": "s1", "question_id": "Q_GND", "user_id": "u1"},
        {"study_id": "s1", "question_id": "Q_STD", "user_id": "u1"},
    ])
    entry = questions_catalog.QuestionCatalogEntry
    catalog = questions_catalog.QuestionsCatalog([
        entry(
            question_id="Q_DUP",
            study_id="s1",
            question_text="Human readable duplicate prompt",
            question_role="profile_duplicate_target",
        ),
        entry(
            question_id="Q_GND",
            study_id="s1",
            question_text="Human readable grounding prompt",
            question_role="grounding_or_slicing_attribute",
        ),
        entry(
            question_id="Q_STD",
            study_id="s1",
            question_text="Human readable standard prompt",
            question_role="standard_target",
        ),
    ])
    filtered = catalog.filter_excluded(preds)
    self.assertEqual(list(filtered["question_id"]), ["Q_DUP", "Q_STD"])
    headline, bucket = catalog.split_headline(filtered)
    self.assertEqual(list(headline["question_id"]), ["Q_STD"])
    self.assertEqual(list(bucket["question_id"]), ["Q_DUP"])


if __name__ == "__main__":
  absltest.main()
