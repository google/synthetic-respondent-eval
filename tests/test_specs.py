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
"""Tests for synthetic_respondent_eval.specs (SPEC 1.5-1.6)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import data, specs


def test_load_rq_specs_all_check_types_and_coded_ref():
  parsed = specs.load_rq_specs(synth.rq_specs())
  assert len(parsed) == 12
  check_types = {c.check_type for rq in parsed for c in rq.checks}
  assert check_types == specs.CHECK_TYPES
  coded_rq = next(rq for rq in parsed if rq.rq_id == "rq12")
  assert coded_rq.checks[0].stat is not None
  assert specs.parse_coded_ref(coded_rq.checks[0].stat.item) == ("s1", "rq12", "stance")


def test_load_rq_specs_extra_variants():
  raw = {
      "specs": [{
          "study_id": "s1",
          "rq_id": "rq_extra",
          "research_question": "Variants",
          "stakes": "P0_High",
          "min_checks_pass": 2,
          "checks": [
              {"type": "in_band", "stat": {"item": "Q1", "mean": True}, "tolerance": 0.1},
              {"type": "diff_threshold", "stat": {"item": "Q1", "mean": True},
               "segment": {"item": "Region", "group_a": ["N"], "group_b": ["S"]}, "threshold": 0.1},
              {"type": "diff_of_diffs",
               "stat_a": {"item": "Q1", "mean": True}, "stat_b": {"item": "Q2", "mean": True},
               "stat_c": {"item": "Q3", "mean": True}, "stat_d": {"item": "Q4", "mean": True}},
              {"type": "threshold",
               "stat": {"corr": {"item_x": "Q1", "item_y": "Q2", "method": "spearman"}},
               "op": ">", "threshold": 0.2},
          ],
      }]
  }
  rqs = specs.load_rq_specs(raw)
  assert rqs[0].stakes_weight == 9.0
  assert rqs[0].min_checks_pass == 2
  assert rqs[0].checks[0].tolerance == 0.1
  assert rqs[0].checks[3].stat.corr_method == "spearman"


@pytest.mark.parametrize("bad_spec", [
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [{"type": "bogus"}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [
        {"type": "threshold", "stat": {"item": "Q1", "mean": True}, "op": "==", "threshold": 0.5}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "stakes": "p9", "checks": [
        {"type": "rank_corr", "item": "Q1"}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": []}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [
        {"type": "cross_item_rank_corr", "stats": [{"item": "Q1", "mean": True}]}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [
        {"type": "in_band", "stat": {"item": "Q1", "mean": True}, "band": [0.8, 0.2]}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [
        {"type": "segment_order", "stat": {"item": "Q1", "mean": True},
         "segment": {"item": "Reg", "group_a": [], "group_b": ["S"]}}]}]},
    {"specs": [{"rq_id": "r1", "checks": [{"type": "rank_corr", "item": "Q1"}]}]},
    {"specs": [{"study_id": "s1", "rq_id": "r1", "checks": [{}]}]},
])
def test_load_rq_specs_errors(bad_spec):
  with pytest.raises(ValueError):
    specs.load_rq_specs(bad_spec)


def test_load_coding_specs_and_validation():
  parsed = specs.load_coding_specs(synth.coding_spec())
  assert len(parsed) == 1
  assert parsed[0].variables[0].name == "stance"
  assert specs.coded_item_description("s1", "rq12", "stance") == "[single] Coded label s1/rq12/stance."
  assert specs.coded_item_description("s1", "rq12", "stance", multi=True) == "[multiple] Coded label s1/rq12/stance."

  with pytest.raises(ValueError, match="Not expressed"):
    specs.load_coding_specs({"rqs": [{"study_id": "s1", "rq_id": "r1", "variables": [
        {"name": "ok_name", "coding_question": "Q?", "categories": ["Yes", "No"]}]}]})

  with pytest.raises(ValueError, match="Invalid CodingVariable name"):
    specs.load_coding_specs({"rqs": [{"study_id": "s1", "rq_id": "r1", "variables": [
        {"name": "BadName", "coding_question": "Q?", "categories": ["Yes", "Not expressed"]}]}]})

  with pytest.raises(ValueError, match="ordered and multi"):
    specs.load_coding_specs({"rqs": [{"study_id": "s1", "rq_id": "r1", "variables": [
        {"name": "bad_both", "coding_question": "Q?", "categories": ["A", "Not expressed"],
         "ordered": True, "multi": True}]}]})


def test_bool_string_parsing_for_mean_ordered_and_multi():
  rqs = specs.load_rq_specs({
      "research_questions": [{
          "study_id": "s1",
          "rq_id": "rq_str_bool",
          "checks": [
              {"type": "threshold", "stat": {"item": "Q1", "option": "Yes", "mean": "false"},
               "op": ">=", "threshold": 0.5},
              {"type": "threshold", "stat": {"item": "Q1", "mean": "true"},
               "op": ">", "threshold": 2.0},
          ],
      }]
  })
  assert rqs[0].checks[0].stat.mean is False
  assert rqs[0].checks[0].stat.options == ("Yes",)
  assert rqs[0].checks[1].stat.mean is True

  coding = specs.load_coding_specs({
      "coding_spec": {
          "variables": [{
              "study_id": "s1",
              "rq_id": "rq_c",
              "name": "stance",
              "coding_question": "What stance?",
              "categories": ["For", "Against", "Not expressed"],
              "ordered": "false",
              "multi": "false",
              "items": ["1", "2"],
              "max_selected": "2",
          }, {
              "study_id": "s1",
              "rq_id": "rq_c2",
              "name": "reasons",
              "coding_question": "Which reasons?",
              "categories": ["Cost", "Speed", "Not expressed"],
              "ordered": "0",
              "multi": "true",
          }]
      }
  })
  assert coding[0].variables[0].ordered is False
  assert coding[0].variables[0].multi is False
  assert coding[0].variables[0].items == (1, 2)
  assert coding[0].variables[0].max_selected == 2
  assert coding[1].variables[0].ordered is False
  assert coding[1].variables[0].multi is True


def test_rq_specs_strict_validation_errors():
  # Unknown top-level key
  with pytest.raises(ValueError, match=r"unknown key 'rqs'.*expected:"):
    specs.load_rq_specs({"rqs": []})
  with pytest.raises(ValueError):
    specs.load_rq_specs({})
  with pytest.raises(ValueError):
    specs.load_rq_specs("123")
  with pytest.raises(ValueError):
    specs.load_rq_specs('"text"')
  with pytest.raises(ValueError):
    specs.load_rq_specs({"specs": ["not_an_object"]})

  # Missing lower_option names RQ and check
  with pytest.raises(ValueError) as exc_lo:
    specs.load_rq_specs({
        "specs": [{
            "study_id": "s1", "rq_id": "rq_ord",
            "checks": [{"check_id": "chk_ord", "type": "order", "item": "Q1", "higher_option": "Yes"}],
        }]
    })
  assert "rq_ord" in str(exc_lo.value)
  assert "chk_ord" in str(exc_lo.value)

  # Invalid int(k) / min_checks_pass / numeric errors name the RQ
  with pytest.raises(ValueError, match="rq_bad_k"):
    specs.load_rq_specs({
        "specs": [{
            "study_id": "s1", "rq_id": "rq_bad_k",
            "checks": [{"type": "top_k", "item": "Q1", "k": "not_an_int"}],
        }]
    })
  with pytest.raises(ValueError, match="rq_bad_min"):
    specs.load_rq_specs({
        "specs": [{
            "study_id": "s1", "rq_id": "rq_bad_min", "min_checks_pass": "two",
            "checks": [{"type": "rank_corr", "item": "Q1"}],
        }]
    })
  with pytest.raises(ValueError, match="rq_range"):
    specs.load_rq_specs({
        "specs": [{
            "study_id": "s1", "rq_id": "rq_range", "min_checks_pass": 3,
            "checks": [{"type": "rank_corr", "item": "Q1"}],
        }]
    })

  # Duplicate rq_id (same study) and duplicate check_id raise; cross-study same rq_id is allowed
  with pytest.raises(ValueError, match="Duplicate rq_id"):
    specs.load_rq_specs([
        {"study_id": "s1", "rq_id": "rq1", "checks": [{"type": "rank_corr", "item": "Q1"}]},
        {"study_id": "s1", "rq_id": "rq1", "checks": [{"type": "rank_corr", "item": "Q2"}]},
    ])
  multi_study = specs.load_rq_specs([
      {"study_id": "s1", "rq_id": "rq1", "checks": [{"type": "rank_corr", "item": "Q1"}]},
      {"study_id": "s2", "rq_id": "rq1", "checks": [{"type": "rank_corr", "item": "Q2"}]},
  ])
  assert len(multi_study) == 2

  with pytest.raises(ValueError, match="duplicate check_id"):
    specs.load_rq_specs([{
        "study_id": "s1", "rq_id": "rq_dup_chk",
        "checks": [
            {"check_id": "c1", "type": "rank_corr", "item": "Q1"},
            {"check_id": "c1", "type": "rank_corr", "item": "Q2"},
        ],
    }])


def test_stakes_weight_cannot_override_fixed_tiers():
  rqs = specs.load_rq_specs({
      "specs": [
          {"study_id": "s1", "rq_id": "r_hi", "stakes": "p0_high", "stakes_weight": 0.1,
           "checks": [{"type": "rank_corr", "item": "Q1"}]},
          {"study_id": "s1", "rq_id": "r_lo", "stakes": "p2_low", "stakes_weight": 999.0,
           "checks": [{"type": "rank_corr", "item": "Q2"}]},
      ]
  })
  assert rqs[0].stakes_weight == 9.0
  assert rqs[1].stakes_weight == 1.0


def test_coding_specs_duplicate_and_malformed_errors():
  with pytest.raises(ValueError, match="duplicate coding variable"):
    specs.load_coding_specs({
        "rqs": [{
            "study_id": "s1", "rq_id": "r1",
            "variables": [
                {"name": "stance", "coding_question": "Q?", "categories": ["A", "Not expressed"]},
                {"name": "stance", "coding_question": "Q2?", "categories": ["B", "Not expressed"]},
            ],
        }]
    })
  with pytest.raises(ValueError, match="duplicate categories"):
    specs.load_coding_specs({
        "rqs": [{
            "study_id": "s1", "rq_id": "r1",
            "variables": [
                {"name": "stance", "coding_question": "Q?", "categories": ["Yes", "Yes", "Not expressed"]},
            ],
        }]
    })
  with pytest.raises(ValueError, match="Duplicate coding rq_id"):
    specs.load_coding_specs({
        "rqs": [
            {"study_id": "s1", "rq_id": "r1", "variables": []},
            {"study_id": "s1", "rq_id": "r1", "variables": []},
        ]
    })
  for bad_coding in [
      "[]",
      {},
      {"rqs": ["bad"]},
      {"rqs": [{"study_id": "", "rq_id": "r1", "variables": []}]},
      {"variables": [{"study_id": "", "rq_id": "r1", "name": "v1"}]},
  ]:
    with pytest.raises(ValueError):
      specs.load_coding_specs(bad_coding)


def test_shorthand_variants_and_stat_validation():
  rqs = specs.load_rq_specs([{
      "study_id": "s1",
      "rq_id": "rq_short",
      "not_scored_reason": "pilot",
      "checks": [
          {"type": "threshold", "item": "Q1", "metric": "scale_mean", "value": 3.0},
          {"type": "order", "item": "Q2", "higher_option": "Yes", "lower_option": "No"},
          {"type": "top_k", "item": "Q2", "expected_options": ["Yes"], "k": 1},
          {"type": "segment_order", "item": "Q1", "option": "High",
           "segment_a": {"source": "profile", "field": "Region", "values": ["N"]},
           "segment_b": {"source": "profile", "field": "Region", "values": ["S"]}},
          {"type": "threshold", "stat": {"item_x": "Q1", "item_y": "Q2", "method": "pearson"},
           "op": ">", "threshold": 0.1},
      ],
  }])
  assert rqs[0].not_scored_reason == "pilot"
  assert rqs[0].checks[0].stat.mean is True
  assert rqs[0].checks[0].threshold == 3.0
  assert rqs[0].checks[1].stat_a.options == ("Yes",)
  assert rqs[0].checks[1].stat_b.options == ("No",)
  assert rqs[0].checks[2].target_option == "Yes"
  assert rqs[0].checks[3].segment.study_id == "Profile"
  assert rqs[0].checks[4].stat.corr_item_y == "Q2"

  bad_checks = [
      {"type": "threshold", "stat": {"corr": {"item_x": "Q1"}}, "threshold": 0.1},
      {"type": "threshold", "stat": {"corr": {"item_x": "Q1", "item_y": "Q2", "method": "tau"}}, "threshold": 0.1},
      {"type": "threshold", "stat": {"item_x": "Q1", "item_y": "Q2", "method": "bad"}, "threshold": 0.1},
      {"type": "threshold", "stat": {"item": ""}, "threshold": 0.1},
      {"type": "threshold", "stat": {"item": "Q1"}},
      {"type": "order", "stat_a": {"item": "Q1", "options": ["A"]}},
      {"type": "top_k", "item": ""},
      {"type": "rank_corr"},
      {"type": "segment_order", "item": "Q1"},
      {"type": "segment_order", "item": "Q1", "segment_a": {"field": "R", "values": []},
       "segment_b": {"field": "R", "values": ["S"]}},
      {"type": "diff_threshold", "threshold": 0.1},
      {"type": "in_band", "item": "Q1"},
      {"type": "in_band", "item": "Q1", "band": [0.5]},
      {"type": "diff_of_diffs", "stat_a": {"item": "Q1", "mean": True}, "stat_b": {"item": "Q2", "mean": True}},
  ]
  for bad in bad_checks:
    with pytest.raises(ValueError):
      specs.load_rq_specs([{"study_id": "s1", "rq_id": "rq_b", "checks": [bad]}])


def test_case_insensitive_column_aliases(tmp_path):
  mapping = specs.map_column_aliases([
      "RESPONDENT_ID", "Survey", "QUESTION_TEXT", "OPTIONS", "Human_Answer", "TWIN_ANSWER"
  ])
  assert mapping == {
      "user_id": "RESPONDENT_ID",
      "study_id": "Survey",
      "data_description": "QUESTION_TEXT",
      "ground_truth_point": "Human_Answer",
      "predicted_response_text": "TWIN_ANSWER",
      "options": "OPTIONS",
  }
  df = pd.DataFrame([{
      "RESPONDENT_ID": "u1",
      "Survey": "s_case",
      "QUESTION_TEXT": "[single] Pick one",
      "OPTIONS": "A; B",
      "Human_Answer": "A",
      "TWIN_ANSWER": "B",
  }])
  out = data.normalize_predictions(df)
  assert out.loc[0, "user_id"] == "u1"
  assert out.loc[0, "study_id"] == "s_case"
  assert out.loc[0, "ground_truth_point"] == "A"
  assert out.loc[0, "predicted_response_text"] == "B"

  prof_path = tmp_path / "profile.csv"
  pd.DataFrame([{
      "USER_ID": "u1", "STUDY_ID": "Profile", "QUESTION_TEXT": "Region", "Answer": "North"
  }]).to_csv(prof_path, index=False)
  prof = data.load_profile(prof_path)
  assert prof.loc[0, "User"] == "u1"
  assert prof.loc[0, "Data point"] == "North"


def test_null_and_wrong_type_spec_fields_raise_value_error(tmp_path):
  for bad_checks in (None, "threshold", 42, {}):
    with pytest.raises(ValueError) as exc_info:
      specs.load_rq_specs({"specs": [{"study_id": "s1", "rq_id": "rq_null", "checks": bad_checks}]})
    msg = str(exc_info.value)
    assert "rq_specs" in msg and "rq_null" in msg and "checks" in msg

  bad_field_cases = [
      ({"type": "cross_item_rank_corr", "stats": None}, "rq_s", "stats"),
      ({"type": "cross_item_rank_corr", "stats": "Q1"}, "rq_s2", "stats"),
      ({"type": "top_k", "item": "Q1", "k": 1, "exclude_options": "A"}, "rq_ex", "exclude_options"),
      ({"type": "threshold", "stat": {"item": "Q1", "options": "Yes"}, "threshold": 0.5}, "rq_op", "options"),
      ({"type": "threshold", "stat": "Q1", "threshold": 0.5}, "rq_st", "stat"),
      ({"type": "segment_order", "stat": {"item": "Q1", "mean": True},
        "segment": {"item": "Reg", "group_a": "N", "group_b": ["S"]}}, "rq_sg", "group_a"),
      ({"type": "in_band", "stat": {"item": "Q1", "mean": True}, "band": "0.1..0.5"}, "rq_bd", "band"),
  ]
  for chk, rq_id, field in bad_field_cases:
    with pytest.raises(ValueError) as exc_info:
      specs.load_rq_specs({"specs": [{"study_id": "s1", "rq_id": rq_id, "checks": [chk]}]})
    msg = str(exc_info.value)
    assert "rq_specs" in msg and rq_id in msg and field in msg

  for bad_vars in (None, "stance", 1):
    with pytest.raises(ValueError) as exc_info:
      specs.load_coding_specs({
          "rqs": [{"study_id": "s1", "rq_id": "rq_cv", "linked_items": ["Q1"], "variables": bad_vars}]
      })
    msg = str(exc_info.value)
    assert "stance_coding.json" in msg and "rq_cv" in msg and "variables" in msg

  with pytest.raises(ValueError, match=r"stance_coding\.json.*'rqs'"):
    specs.load_coding_specs({"rqs": None})
  with pytest.raises(ValueError, match=r"stance_coding\.json.*'variables'"):
    specs.load_coding_specs({"variables": None})
  with pytest.raises(ValueError) as exc_cat:
    specs.load_coding_specs({
        "rqs": [{"study_id": "s1", "rq_id": "rq_cat", "variables": [
            {"name": "stance", "coding_question": "Q?", "categories": "Yes"}
        ]}]
    })
  assert "stance_coding.json" in str(exc_cat.value) and "rq_cat" in str(exc_cat.value) and "categories" in str(exc_cat.value)

  # Ensure prereg.check_inputs reports errors instead of crashing with TypeError on null fields.
  from synthetic_respondent_eval import cli
  preds_p = tmp_path / "preds.csv"
  synth.make_study(seed=0, n_users=10)[0].to_csv(preds_p, index=False)
  rq_p = tmp_path / "null_checks.json"
  rq_p.write_text('{"specs": [{"study_id": "s1", "rq_id": "rq1", "checks": null}]}', encoding="utf-8")
  cs_p = tmp_path / "null_vars.json"
  cs_p.write_text('{"rqs": [{"study_id": "s1", "rq_id": "rq1", "variables": null}]}', encoding="utf-8")
  assert cli.main(["check", "--predictions", str(preds_p), "--rq_specs", str(rq_p),
                   "--coding_spec", str(cs_p), "--out", str(tmp_path / "chk_out")]) == 1


def test_rq_specs_root_metadata_and_unknown_key_warning(tmp_path, capsys, recwarn):
  base_rq = synth.rq_specs()["specs"][:1]
  # Known metadata keys are accepted silently.
  recwarn.clear()
  rqs = specs.load_rq_specs({
      "version": "1.0",
      "description": "Demo specs",
      "title": "Study 1",
      "notes": "Draft notes",
      "specs": base_rq,
  })
  assert len(rqs) == 1
  assert len(recwarn) == 0

  # Other unknown root keys alongside specs emit UserWarning rather than raising.
  with pytest.warns(UserWarning, match="custom_header"):
    rqs_warn = specs.load_rq_specs({"specs": base_rq, "custom_header": "abc"})
  assert len(rqs_warn) == 1

  # Both 'specs' and 'research_questions' emit UserWarning naming both keys.
  with pytest.warns(UserWarning, match=r"specs.*research_questions"):
    rqs_both = specs.load_rq_specs({"specs": base_rq, "research_questions": base_rq})
  assert len(rqs_both) == 1

  # Typo / missing specs and research_questions still raises even with metadata.
  with pytest.raises(ValueError, match=r"unknown key 'speccs'"):
    specs.load_rq_specs({"speccs": base_rq})
  with pytest.raises(ValueError, match="specs.*research_questions"):
    specs.load_rq_specs({"version": "1.0"})

  # `check` passes silently on metadata keys and reports unknown root keys and ambiguous roots as warnings.
  from synthetic_respondent_eval import cli
  preds_p = tmp_path / "preds.csv"
  preds_df, prof_df = synth.make_study(seed=0, n_users=10)
  preds_df.to_csv(preds_p, index=False)
  prof_p = tmp_path / "profile.csv"
  prof_df.to_csv(prof_p, index=False)

  meta_p = tmp_path / "meta_rq.json"
  meta_p.write_text(json.dumps({"version": "1.0", "notes": "ok", "specs": base_rq}), encoding="utf-8")
  capsys.readouterr()
  assert cli.main(["check", "--predictions", str(preds_p), "--profile", str(prof_p),
                   "--rq_specs", str(meta_p), "--out", str(tmp_path / "out1")]) == 0
  assert "WARNING:" not in capsys.readouterr().out

  extra_p = tmp_path / "extra_rq.json"
  extra_p.write_text(json.dumps({"specs": base_rq, "extra_top_key": True}), encoding="utf-8")
  capsys.readouterr()
  assert cli.main(["check", "--predictions", str(preds_p), "--profile", str(prof_p),
                   "--rq_specs", str(extra_p), "--out", str(tmp_path / "out2")]) == 0
  assert "extra_top_key" in capsys.readouterr().out

  both_p = tmp_path / "both_rq.json"
  both_p.write_text(json.dumps({"specs": base_rq, "research_questions": base_rq}), encoding="utf-8")
  capsys.readouterr()
  assert cli.main(["check", "--predictions", str(preds_p), "--profile", str(prof_p),
                   "--rq_specs", str(both_p), "--out", str(tmp_path / "out3")]) == 0
  both_out = capsys.readouterr().out
  assert "specs" in both_out and "research_questions" in both_out and "WARNING:" in both_out



