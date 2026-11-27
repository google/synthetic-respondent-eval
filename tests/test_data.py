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
"""Tests for synthetic_respondent_eval.data (SPEC 1.1-1.3, 1.6)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import data


def test_aliases_and_question_id_precedence():
  df = pd.DataFrame([{
      "respondent_id": "u1",
      "survey": "s_alias",
      "question_id": "Q1",
      "question_text": "[single] Pick one",
      "choices": "A; B",
      "human_answer": "A",
      "twin_answer": "B",
  }])
  out = data.normalize_predictions(df)
  assert list(out.columns) == list(data.CANONICAL_COLUMNS)
  assert out.loc[0, "user_id"] == "u1"
  assert out.loc[0, "study_id"] == "s_alias"
  assert out.loc[0, "question_id"] == "Q1"
  assert out.loc[0, "data_description"] == "[single] Pick one"
  assert out.loc[0, "ground_truth_point"] == "A"
  assert out.loc[0, "predicted_response_text"] == "B"


@pytest.mark.parametrize("col", (
    "weight", "weights", "survey_weight", "survey_weights", "sample_weight",
    "sample_weights", "respondent_weight", "respondent_weights",
))
def test_weight_columns_rejected(col):
  df = pd.DataFrame([{
      "user_id": "u1",
      "data_description": "[single] Q",
      "ground_truth_point": "A",
      "predicted_response_text": "A",
      col: 1.5,
  }])
  with pytest.raises(ValueError, match="weight"):
    data.normalize_predictions(df)


def test_iteration_policy_first_vs_pooled_and_twin_missing():
  df = pd.DataFrame([
      {"user_id": "u1", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "", "iteration_id": 1},
      {"user_id": "u1", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "B", "iteration_id": 2},
      {"user_id": "u1", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A", "iteration_id": 3},
      {"user_id": "u2", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "A",
       "iteration_id": 1, "is_dropped": True},
      {"user_id": "u2", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": "", "iteration_id": 2},
  ])
  first = data.normalize_predictions(df, iteration_policy="first")
  assert len(first) == 2
  u1 = first[first["user_id"] == "u1"].iloc[0]
  assert u1["iteration_id"] == 2
  assert u1["predicted_response_text"] == "B"
  assert not bool(u1["twin_missing"])
  u2 = first[first["user_id"] == "u2"].iloc[0]
  assert u2["iteration_id"] == 1
  assert bool(u2["twin_missing"])
  assert u2["predicted_response_text"] == ""

  with pytest.warns(DeprecationWarning, match="removed in v1"):
    pooled = data.normalize_predictions(df, iteration_policy="pooled")
  assert len(pooled) == 2


def test_type_inference_and_option_parsing():
  assert data.parse_options('["A", "B", "C"]') == ["A", "B", "C"]
  assert data.parse_options("A; B; C") == ["A", "B", "C"]
  assert data.parse_options("A | B | C") == ["A", "B", "C"]
  assert data.extract_inline_options("Q? [Options: Yes; No]") == ["Yes", "No"]
  assert data.extract_inline_options("Q? - Options: Red, Blue") == ["Red", "Blue"]
  assert data.extract_inline_options("Q answer options were: \u2022 One \u2022 Two") == ["One", "Two"]

  assert data.infer_question_type("[open] Why?", ["A", "B"]) == "open_ended_text"
  assert data.infer_question_type("Why?", []) == "open_ended_text"
  assert data.infer_question_type("[multiple] Pick", ["A", "B"]) == "multi_select"
  assert data.infer_question_type("Rate 1-5", ["1", "2", "3", "4", "5"]) == "likert_ordinal"
  assert data.infer_question_type("Agree?", ["Strongly disagree", "Neutral", "Strongly agree"]) == "likert_ordinal"
  assert data.infer_question_type("Color?", ["Red", "Blue", "Green"]) == "categorical_nominal"


def test_answer_index_and_answer_set():
  opts = ["Very dissatisfied", "Neutral", "Very satisfied"]
  assert data.answer_index("Neutral", opts) == 1
  assert data.answer_index("very satisfied", opts) == 2
  assert data.answer_index("1", opts) == 0
  assert data.answer_index("4", opts) is None
  assert data.answer_index("Satisf", opts) is None  # no fuzzy/prefix matching

  assert data.answer_set("Neutral; Very satisfied; unknown", opts) == frozenset({1, 2})
  assert data.answer_set("unknown", opts) is None
  assert data.answer_set("", opts) is None


def test_encode_items_shapes_and_determinism(study):
  preds, _ = study
  norm = data.normalize_predictions(preds)
  items_a = data.encode_items(norm)
  items_b = data.encode_items(norm.sample(frac=1.0, random_state=42))
  assert [it.key for it in items_a] == [it.key for it in items_b]
  assert len(items_a) == 5  # Q_WHY is open_ended_text
  for it_a, it_b in zip(items_a, items_b, strict=True):
    assert it_a.users == it_b.users
    assert np.array_equal(it_a.human, it_b.human)
    assert np.array_equal(it_a.twin, it_b.twin)
    assert it_a.human.shape == (len(it_a.users), it_a.k)


def test_load_profile_and_coded_labels_both_layouts(tmp_path):
  prof_path = tmp_path / "profile.csv"
  pd.DataFrame({
      "user_id": ["u1", "u2"],
      "data_description": ["Region", "Region"],
      "data_point": ["North", "South"],
  }).to_csv(prof_path, index=False)
  prof = data.load_profile(prof_path)
  assert list(prof.columns) == ["User", "Study id", "Data description", "Data point"]
  assert list(prof["Study id"]) == ["Profile", "Profile"]

  lbl_path = tmp_path / "coded_labels.csv"
  pd.DataFrame([{
      "study_id": "s1", "rq_id": "rq1", "user_id": "u1", "coded_variable": "stance",
      "human_label": "Positive", "twin_label": "Not expressed",
      "options_json": '["Positive", "Negative", "Not expressed"]',
  }]).to_csv(lbl_path, index=False)
  c1 = data.load_coded_labels(lbl_path)
  assert list(c1.columns) == list(data.CODED_LABEL_COLUMNS)
  assert bool(c1.loc[0, "human_valid"]) is True

  pred_path = tmp_path / "coded_pred_layout.csv"
  pd.DataFrame([{
      "user_id": "u1",
      "data_description": "[single] Coded label s1/rq1/stance. [Options: Positive; Negative; Not expressed]",
      "ground_truth_point": "Positive",
      "predicted_response_text": "",
  }]).to_csv(pred_path, index=False)
  c2 = data.load_coded_labels(pred_path)
  assert list(c2.columns) == list(data.CODED_LABEL_COLUMNS)
  assert c2.loc[0, "study_id"] == "s1"
  assert c2.loc[0, "rq_id"] == "rq1"
  assert c2.loc[0, "coded_variable"] == "stance"
  assert c2.loc[0, "human_label"] == "Positive"
  assert bool(c2.loc[0, "twin_valid"]) is False
  assert json.loads(c2.loc[0, "options_json"]) == ["Positive", "Negative", "Not expressed"]


def test_melt_wide_round_trip():
  preds, _ = synth.make_study(seed=1, n_users=12, twin="perfect")
  h_wide = preds.pivot(index="user_id", columns="data_description", values="ground_truth_point").reset_index()
  t_wide = preds.pivot(index="user_id", columns="data_description", values="predicted_response_text").reset_index()
  melted = data.melt_wide(h_wide, t_wide, id_col="user_id", study_id="s1")
  assert list(melted.columns) == list(data.CANONICAL_COLUMNS)
  items = data.encode_items(melted)
  assert len(items) == 5


def test_hardening_bom_blank_rows_na_and_likert(tmp_path):
  bom_csv = tmp_path / "bom.csv"
  bom_csv.write_bytes(
      b"\xef\xbb\xbfuser_id,data_description,options,ground_truth_point,predicted_response_text,is_dropped\n"
      b"u1,[single] Q,A; B,A,B,0.0\n"
      b",,,,,\n"
  )
  loaded = data.load_predictions(bom_csv)
  assert len(loaded) == 1
  assert not bool(loaded.loc[0, "twin_missing"])

  df_na = pd.DataFrame([
      {"user_id": "u1", "data_description": "[single] Q", "options": "A; B",
       "ground_truth_point": "A", "predicted_response_text": pd.NA},
  ])
  norm_na = data.normalize_predictions(df_na)
  assert bool(norm_na.loc[0, "twin_missing"])

  for col in ("wt", "pweight", "design_weight", "survey-weight"):
    with pytest.raises(ValueError, match="weight"):
      data.normalize_predictions(pd.DataFrame([{
          "user_id": "u1", "data_description": "[single] Q",
          "ground_truth_point": "A", "predicted_response_text": "A", col: 1.0,
      }]))

  assert list(data.likert_ranks(["Satisfied", "Neutral", "Dissatisfied"])) == [3.0, 2.0, 1.0]
  assert list(data.likert_ranks(["None of the time", "All of the time"])) == [1.0, 2.0]


def test_r1_robust_answer_parsing(tmp_path):
  # 1. Integral floats in JSONL/Parquet and "3.0" string in answer_index
  jl = tmp_path / "num.jsonl"
  jl.write_text(json.dumps({
      "user_id": "u1", "data_description": "[single] Rate", "options": ["1", "2", "3"],
      "ground_truth_point": 3.0, "predicted_response_text": 2.0,
  }) + "\n", encoding="utf-8")
  norm = data.load_predictions(jl)
  assert norm.loc[0, "ground_truth_point"] == "3"
  assert norm.loc[0, "predicted_response_text"] == "2"
  assert data.answer_index("3.0", ["1", "2", "3"]) == 2
  assert data.answer_index("2.0", ["A", "B", "C"]) == 1

  # 2. Superscript digit does not crash answer_index
  assert data.answer_index("\u00b2", ["A", "B", "C"]) is None

  # 3. Multi-select splits on ';' or JSON list, never on '|'
  opts = ["Yes|sometimes", "No"]
  assert data.answer_set("Yes|sometimes", opts) == frozenset({0})

  # 4. Inline [a; b; c] form
  assert data.extract_inline_options("Pick one [Red; Green; Blue]") == ["Red", "Green", "Blue"]

  # 5. _as_bool truthy/falsy and ValueError on invalid values
  for tv in (True, 1, 1.0, "1", "1.0", "TRUE", "yes", "Y", "t", "X", "selected", "checked"):
    assert data._as_bool(tv, col="is_dropped") is True
  for fv in (False, 0, 0.0, "0", "0.0", "FALSE", "no", "n", "f", "", "nan", "none",
             "N/A", "NA", "-", "null", None, pd.NA):
    assert data._as_bool(fv, col="is_dropped") is False
  for bad in (2, 2.0, "2", "maybe"):
    with pytest.raises(ValueError, match="is_dropped"):
      data._as_bool(bad, col="is_dropped")

  # 6. Nits: Interested in X not Likert, frequency Likert, Average/OK/Fair not Likert
  assert data.infer_question_type("Topic?", ["Interested in X", "Not interested in X"]) == "categorical_nominal"
  assert data.infer_question_type("Topic?", ["Interested in X", "Price", "Quality"]) == "categorical_nominal"
  assert data.infer_question_type("Freq?", ["Never", "Once a month", "Once a week", "Daily"]) == "likert_ordinal"
  assert data.infer_question_type(
      "Sat?", ["Very satisfied", "Somewhat satisfied", "Neutral", "Dissatisfied", "Don't know"]
  ) == "likert_ordinal"
  assert data.infer_question_type("News?", ["Daily news", "Weekly digest", "Sports", "Music"]) == "categorical_nominal"
  assert data.infer_question_type("Plan?", ["Average plan", "OK plan", "Fair plan"]) == "categorical_nominal"
  assert list(data.likert_ranks(["Much better", "Same", "Much worse"])) == [3.0, 2.0, 1.0]
  assert list(data.likert_ranks(["Very satisfied", "Neutral", "Not very satisfied"])) == [3.0, 2.0, 1.0]
  asc = [str(i) for i in range(0, 11)] + ["Don't know"]
  desc = [str(i) for i in range(10, -1, -1)] + ["Don't know"]
  asc_map = dict(zip(asc, data.likert_ranks(asc), strict=True))
  desc_map = dict(zip(desc, data.likert_ranks(desc), strict=True))
  for k in [str(i) for i in range(0, 11)]:
    assert asc_map[k] == desc_map[k]
  assert np.isnan(desc_map["Don't know"])
  with pytest.raises(ValueError, match="iteration_id"):
    data.normalize_predictions(pd.DataFrame([{
        "user_id": "u1", "data_description": "[single] Q", "options": "A; B",
        "ground_truth_point": "A", "predicted_response_text": "A", "iteration_id": "abc",
    }]))


def test_unknown_question_type_falls_back_to_inference_with_warning():
  import pandas as pd
  import pytest

  from synthetic_respondent_eval import data
  df = pd.DataFrame({
      "user_id": ["a", "b"], "data_description": ["[open] Why?", "[single] Pick one"],
      "options": ["", '["X", "Y"]'], "question_type": ["qualitative_open", "mystery_type"],
      "ground_truth_point": ["because", "X"], "predicted_response_text": ["since", "Y"],
  })
  with pytest.warns(UserWarning, match="mystery_type"):
    out = data.normalize_predictions(df)
  assert list(out.sort_values("user_id")["question_type"]) == ["open_ended_text",
                                                              "categorical_nominal"]


def test_inline_bullet_options_accept_choices_wording():
  from synthetic_respondent_eval import data
  desc = "[multiple] Which apply? The choices were: \u2022 Alpha \u2022 Beta - with dash \u2022 Not sure"
  assert data.extract_inline_options(desc) == ["Alpha", "Beta - with dash", "Not sure"]
  desc2 = "[single] Pick one. The answer options were: \u2022 Yes \u2022 No"
  assert data.extract_inline_options(desc2) == ["Yes", "No"]


def test_coded_labels_keep_multi_flag_from_description(tmp_path):
  import pandas as pd

  from synthetic_respondent_eval import data
  path = tmp_path / "coded.csv"
  pd.DataFrame({
      "user_id": ["a", "b"], "study_id": ["s1", "s1"], "rq_id": ["r1", "r1"],
      "data_description": ["[multiple] Coded label s1/r1/themes. Options: x", "[multiple] Coded label s1/r1/themes."],
      "ground_truth_point": ["Price; Speed", "Speed"], "predicted_response_text": ["Speed", ""],
      "options": ['["Price", "Speed", "Not expressed"]'] * 2,
  }).to_csv(path, index=False)
  out = data.load_coded_labels(path)
  assert out["multi"].tolist() == [True, True]
  assert out["coded_variable"].unique().tolist() == ["themes"]
