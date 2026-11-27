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
"""Tests for synthetic_respondent_eval.catalog (SPEC 1.4)."""

from __future__ import annotations

import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import catalog, data


def test_propose_catalog_roles_and_blind_to_synthetic(study):
  preds, profile = study
  extra = pd.DataFrame([
      {"user_id": "u000", "study_id": "s1", "data_description": "[single] Region",
       "options": "North; South", "question_type": "categorical_nominal",
       "ground_truth_point": "North", "predicted_response_text": "South", "iteration_id": 1},
      {"user_id": "u000", "study_id": "s1", "data_description": "[single] Rate this concept",
       "options": "1; 2; 3", "question_type": "likert_ordinal",
       "ground_truth_point": "2", "predicted_response_text": "1", "iteration_id": 1},
  ])
  combined = data.normalize_predictions(pd.concat([preds, extra], ignore_index=True))
  cat_a = catalog.propose_catalog(combined, profile)

  # Scramble synthetic answers completely; proposed catalog must be identical.
  scrambled = combined.copy()
  scrambled["predicted_response_text"] = "SCRAMBLED"
  cat_b = catalog.propose_catalog(scrambled, profile)
  pd.testing.assert_frame_equal(cat_a, cat_b)

  roles = dict(zip(cat_a["question_text"], cat_a["question_role"], strict=True))
  assert roles["[single] Region"] == "profile_duplicate_target"
  assert roles["[single] Rate this concept"] == "concept_or_ab_stimulus"
  assert roles[synth.Q_WHY] == "standard_target"
  assert roles[synth.Q_SAT] == "standard_target"


def test_load_catalog_strict_vs_lenient(tmp_path):
  path = tmp_path / "catalog.csv"
  pd.DataFrame([
      {"study_id": "s1", "question_text": "Q1", "question_role": "standard_target"},
      {"study_id": "s1", "question_text": "Q2", "question_role": "mystery_role"},
  ]).to_csv(path, index=False)

  with pytest.raises(ValueError, match="mystery_role"):
    catalog.load_catalog(path, strict=True)

  with pytest.warns(UserWarning, match="mystery_role"):
    loaded = catalog.load_catalog(path, strict=False)
  assert list(loaded["question_role"]) == ["standard_target", "standard_target"]


def test_split_by_role_id_vs_text_and_absent():
  preds = data.normalize_predictions(pd.DataFrame([
      {"user_id": "u1", "study_id": "s1", "question_id": "Q1",
       "data_description": "[single] Item 1", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
      {"user_id": "u1", "study_id": "s1", "question_id": "",
       "data_description": "[single] Item 2  ", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
      {"user_id": "u1", "study_id": "s1", "question_id": "",
       "data_description": "[single] Item 3", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
      {"user_id": "u1", "study_id": "s1", "question_id": "",
       "data_description": "[single] Unlisted", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
  ]))
  cat = pd.DataFrame([
      {"study_id": "s1", "question_text": "Different text", "question_id": "Q1",
       "question_type": "categorical_nominal", "question_role": "profile_duplicate_target", "notes": ""},
      {"study_id": "s1", "question_text": "[single] Item 2", "question_id": "",
       "question_type": "categorical_nominal", "question_role": "concept_or_ab_stimulus", "notes": ""},
      {"study_id": "s1", "question_text": "[single] Item 3", "question_id": "",
       "question_type": "categorical_nominal", "question_role": "exclude", "notes": ""},
  ])
  headline, dups, counts = catalog.split_by_role(preds, cat)
  assert len(headline) == 2
  assert set(headline["data_description"]) == {"[single] Item 2", "[single] Unlisted"}
  assert len(dups) == 1
  assert dups.iloc[0]["question_id"] == "Q1"
  assert counts == {
      "standard_target": 1,
      "concept_or_ab_stimulus": 1,
      "profile_duplicate_target": 1,
      "grounding_or_slicing_attribute": 0,
      "exclude": 1,
  }


def test_duplicate_catalog_rows_raise(tmp_path):
  path = tmp_path / "dup_cat.csv"
  pd.DataFrame([
      {"study_id": "s1", "question_text": "Q1", "question_role": "standard_target"},
      {"study_id": "s1", "question_text": "Q1", "question_role": "exclude"},
  ]).to_csv(path, index=False)
  with pytest.raises(ValueError, match="Duplicate catalog row"):
    catalog.load_catalog(path)


def test_catalog_missing_study_id_and_id_plus_text_duplicate():
  preds_one = data.normalize_predictions(pd.DataFrame([
      {"user_id": "u1", "study_id": "s1", "question_id": "Q1",
       "data_description": "[single] Pick", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
  ]))
  cat_no_sid = pd.DataFrame([
      {"question_text": "[single] Pick", "question_id": "Q1", "question_role": "exclude"},
  ])
  headline, _, counts = catalog.split_by_role(preds_one, cat_no_sid)
  assert headline.empty
  assert counts["exclude"] == 1

  preds_two = data.normalize_predictions(pd.DataFrame([
      {"user_id": "u1", "study_id": "s1", "data_description": "[single] Pick", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
      {"user_id": "u1", "study_id": "s2", "data_description": "[single] Pick", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A"},
  ]))
  with pytest.raises(ValueError, match="2 studies"):
    catalog.split_by_role(preds_two, cat_no_sid)

  cat_id_and_text = pd.DataFrame([
      {"study_id": "s1", "question_text": "", "question_id": "Q1", "question_role": "exclude"},
      {"study_id": "s1", "question_text": "[single] Pick", "question_id": "", "question_role": "standard_target"},
  ])
  with pytest.raises(ValueError, match="rows 0 and 1"):
    catalog.split_by_role(preds_one, cat_id_and_text)


def test_catalog_spreadsheet_edits_blank_rows_and_case(tmp_path):
  path = tmp_path / "cat_edited.csv"
  path.write_text(
      "Study_ID,Question_Text,Question_ID,Question_Role\n"
      "s1,Q1,q1,STANDARD_TARGET\n"
      "s1,Q2,q2,\n"
      ",,,\n",
      encoding="utf-8",
  )
  loaded = catalog.load_catalog(path, strict=True)
  assert len(loaded) == 2
  assert list(loaded["question_role"]) == ["standard_target", "standard_target"]
