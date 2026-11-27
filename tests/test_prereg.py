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
"""Tests for pre-registration: hashing, ledger, spec lock, checks, status (SPEC 2)."""

from __future__ import annotations

import json
import pathlib

import pandas as pd
import synth

from synthetic_respondent_eval import __version__
from synthetic_respondent_eval.prereg import (
    Ledger,
    canonical_json_sha256,
    check_inputs,
    lock_differences,
    spec_hashes,
    status_text,
    table_sha256,
    verify_lock,
    write_lock,
)


def _catalog_from_preds(preds: pd.DataFrame) -> pd.DataFrame:
  rows = []
  for (sid, desc), grp in preds.groupby(["study_id", "data_description"], sort=True):
    rows.append({
        "study_id": sid,
        "question_text": desc,
        "question_id": grp["question_id"].iloc[0] if "question_id" in grp.columns else "",
        "question_type": grp["question_type"].iloc[0] if "question_type" in grp.columns else "",
        "question_role": "standard_target",
        "notes": "",
    })
  return pd.DataFrame(rows)


def test_canonical_json_sha256_formatting_invariant_and_sensitive(tmp_path):
  spec_a = {"b": 2, "a": {"y": [1, 2], "x": 0.5}}
  spec_b = {"a": {"x": 0.5, "y": [1, 2]}, "b": 2}
  p1 = tmp_path / "a.json"
  p2 = tmp_path / "b.json"
  p1.write_text(json.dumps(spec_a), encoding="utf-8")
  p2.write_text(json.dumps(spec_b, indent=4, sort_keys=False), encoding="utf-8")

  h1 = canonical_json_sha256(p1)
  h2 = canonical_json_sha256(p2)
  assert h1 == h2
  assert h1 == canonical_json_sha256(spec_a)

  spec_c = {"b": 2, "a": {"y": [1, 2], "x": 0.6}}
  assert canonical_json_sha256(spec_c) != h1


def test_table_sha256_order_independent_and_empty():
  assert table_sha256(None) == ""
  assert table_sha256(pd.DataFrame()) == ""

  df1 = pd.DataFrame({"b": [2, 1], "a": ["x", "y"]})
  df2 = pd.DataFrame({"a": ["y", "x"], "b": [1, 2]})
  assert table_sha256(df1) == table_sha256(df2)

  df3 = pd.DataFrame({"a": ["y", "z"], "b": [1, 2]})
  assert table_sha256(df3) != table_sha256(df1)


def test_ledger_append_last_and_tamper_detection(tmp_path):
  ledger_path = tmp_path / "ledger.jsonl"
  ledger = Ledger(ledger_path)
  assert ledger.verify() == []
  assert ledger.last("spec_lock") is None

  e1 = ledger.append("catalog_draft", count=3)
  e2 = ledger.append("spec_lock", hashes={"rq_specs": "abc"})
  ledger.append("eval_run", run=1)
  ledger.append("eval_run", run=2)

  assert e1["prev_line_sha256"] == ""
  assert e1["tool_version"] == __version__
  assert e2["prev_line_sha256"] != ""
  assert ledger.verify() == []
  assert ledger.last("eval_run")["run"] == 2
  assert ledger.last("spec_lock") == e2
  assert len(ledger.entries()) == 4

  original_lines = ledger_path.read_text(encoding="utf-8").splitlines()

  # 1. Edit a line (non-final line breaks next line's chain)
  edited = list(original_lines)
  obj0 = json.loads(edited[0])
  obj0["count"] = 999
  edited[0] = json.dumps(obj0)
  ledger_path.write_text("\n".join(edited) + "\n", encoding="utf-8")
  assert ledger.verify()

  # 2. Delete a line (first line deleted)
  ledger_path.write_text("\n".join(original_lines[1:]) + "\n", encoding="utf-8")
  assert ledger.verify()

  # Delete a middle line
  ledger_path.write_text(
      "\n".join([original_lines[0], original_lines[2], original_lines[3]]) + "\n",
      encoding="utf-8",
  )
  assert ledger.verify()

  # 3. Reorder lines
  reordered = [original_lines[0], original_lines[2], original_lines[1], original_lines[3]]
  ledger_path.write_text("\n".join(reordered) + "\n", encoding="utf-8")
  assert ledger.verify()

  # 4. Append garbage
  ledger_path.write_text("\n".join(original_lines) + "\nnot valid json\n", encoding="utf-8")
  assert ledger.verify()


def test_write_lock_and_lock_differences(tmp_path, study, spec_files):
  preds, _ = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)
  ledger = Ledger(tmp_path / "ledger.jsonl")

  hashes = spec_hashes(
      catalog=cat,
      rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path),
      human_codes=None,
  )

  # Before any lock, all names are returned.
  assert set(lock_differences(ledger, hashes)) == set(hashes.keys())

  manifest = write_lock(
      tmp_path / "00_locked_specs",
      hashes=hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path)],
      ceilings={("s1", "rq1"): 0.95},
      ledger=ledger,
  )
  lock_dir = pathlib.Path(manifest["lock_dir"])
  assert (lock_dir / "hashes.json").is_file()
  assert (lock_dir / "frozen_ceilings.json").is_file()
  assert (lock_dir / "questions_catalog.csv").is_file()
  assert (lock_dir / "rq_specs.json").is_file()
  assert lock_differences(ledger, hashes) == []

  # Edit rq_specs threshold -> lock_differences names rq_specs
  rq_obj = json.loads(rq_path.read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.9
  rq_path.write_text(json.dumps(rq_obj), encoding="utf-8")
  new_hashes = spec_hashes(
      catalog=cat,
      rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path),
      human_codes=None,
  )
  assert lock_differences(ledger, new_hashes) == ["rq_specs"]


def test_check_inputs_passes_on_synth_and_flags_errors(tmp_path, study, spec_files):
  preds, profile = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)

  ok_report = check_inputs(
      preds,
      catalog=cat,
      rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path),
      profile=profile,
  )
  assert ok_report.ok
  assert ok_report.errors == []
  assert "lock" in ok_report.next_step

  # 1. Unknown item ref
  bad_rq = tmp_path / "bad_unknown.json"
  bad_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1",
              "rq_id": "rq_x",
              "checks": [{"type": "threshold", "stat": {"item": "NO_SUCH_ITEM", "mean": True},
                          "op": ">=", "threshold": 0.5}],
          }]
      }),
      encoding="utf-8",
  )
  r = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_rq), profile=profile)
  assert not r.ok and any("unknown item ref" in e for e in r.errors)

  # 2. Ambiguous item ref (prefix matches Q_SAT, Q_EASE, Q_HELP)
  ambig_rq = tmp_path / "bad_ambig.json"
  ambig_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1",
              "rq_id": "rq_a",
              "checks": [{"type": "threshold", "stat": {"item": "[single] How satisfied", "mean": True},
                          "op": ">=", "threshold": 0.5}],
          }]
      }),
      encoding="utf-8",
  )
  r = check_inputs(preds, catalog=cat, rq_specs_path=str(ambig_rq), profile=profile)
  assert not r.ok and any("ambiguous item ref" in e for e in r.errors)

  # 3. Item without options
  no_opts_preds = preds.copy()
  no_opts_preds.loc[no_opts_preds["data_description"] == synth.Q_PLAN, "options"] = ""
  no_opts_preds.loc[no_opts_preds["data_description"] == synth.Q_PLAN, "question_type"] = "categorical_nominal"
  r = check_inputs(no_opts_preds, catalog=cat, rq_specs_path=str(rq_path),
                   coding_spec_path=str(cs_path), profile=profile)
  assert not r.ok and any("no options" in e for e in r.errors)

  # 4. Unknown role in catalog
  bad_cat = cat.copy()
  bad_cat.loc[0, "question_role"] = "bogus_role"
  r = check_inputs(preds, catalog=bad_cat, rq_specs_path=str(rq_path),
                   coding_spec_path=str(cs_path), profile=profile)
  assert not r.ok and any("Unknown catalog role" in e for e in r.errors)

  # 5. Unknown check type
  bad_type_rq = tmp_path / "bad_type.json"
  bad_type_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1",
              "rq_id": "rq_t",
              "checks": [{"type": "magic_check", "item": synth.Q_PLAN}],
          }]
      }),
      encoding="utf-8",
  )
  r = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_type_rq), profile=profile)
  assert not r.ok and any("unknown check type" in e for e in r.errors)

  # 6. Coding categories without "Not expressed" + non-neutral coding question warning
  bad_cs = tmp_path / "bad_coding.json"
  bad_cs.write_text(
      json.dumps({
          "rqs": [{
              "study_id": "s1",
              "rq_id": "rq12",
              "research_question": "Q",
              "linked_items": [synth.Q_WHY],
              "variables": [{
                  "name": "stance",
                  "coding_question": "Do most twins feel more satisfied?",
                  "categories": ["Positive", "Negative"],
                  "multi": False,
              }],
          }]
      }),
      encoding="utf-8",
  )
  r = check_inputs(preds, catalog=cat, rq_specs_path=str(rq_path),
                   coding_spec_path=str(bad_cs), profile=profile)
  assert not r.ok
  assert any("Not expressed" in e for e in r.errors)
  assert any("non-neutral" in w for w in r.warnings)

  # 7. Segment checks without a profile
  r = check_inputs(preds, catalog=cat, rq_specs_path=str(rq_path),
                   coding_spec_path=str(cs_path), profile=None)
  assert not r.ok and any("profile" in e for e in r.errors)

  # 8. Small study (< min_personas) and item with < 5 human answers -> warnings
  small_preds, small_prof = synth.make_study(seed=1, n_users=4, twin="noisy")
  r = check_inputs(small_preds, catalog=_catalog_from_preds(small_preds),
                   rq_specs_path=str(rq_path), coding_spec_path=str(cs_path),
                   profile=small_prof, min_personas=8)
  assert any("min_personas" in w for w in r.warnings)
  assert any("< 5" in w for w in r.warnings)


def test_status_text_reports_steps_and_next_command(tmp_path, study, spec_files):
  preds, _ = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)
  out_root = tmp_path / "out"
  out_root.mkdir()
  ledger = Ledger(tmp_path / "ledger.jsonl")

  s0 = status_text(out_root, ledger)
  assert "catalog" in s0

  ledger.append("catalog_draft", count=len(cat))
  s1 = status_text(out_root, ledger)
  assert "lock" in s1

  hashes = spec_hashes(
      catalog=cat, rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path), human_codes=None,
  )
  write_lock(
      out_root / "00_locked_specs",
      hashes=hashes,
      files=[
          ("questions_catalog.csv", cat),
          ("rq_specs.json", rq_path),
          ("stance_coding.json", cs_path),
      ],
      ceilings={},
      ledger=ledger,
  )
  s2 = status_text(out_root, ledger)
  assert "score" in s2
  assert "Specs changed since lock: no" in s2

  ledger.append("eval_run", run=1)
  s3 = status_text(out_root, ledger)
  assert "score" in s3


def test_verify_lock_and_human_only_codes(tmp_path, study, spec_files):
  preds, _ = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)
  out_root = tmp_path / "out"
  out_root.mkdir()
  ledger = Ledger(tmp_path / "ledger.jsonl")

  hc1 = pd.DataFrame({
      "study_id": ["s1/a"], "rq_id": ["rq1"], "user_id": ["u1"],
      "coded_variable": ["stance"], "human_label": ["Positive"], "human_valid": ["True"],
      "twin_label": ["Positive"], "twin_valid": ["True"],
  })
  hc2 = hc1.copy()
  hc2["twin_label"] = "Negative"
  hashes = spec_hashes(catalog=cat, rq_specs_path=str(rq_path),
                       coding_spec_path=str(cs_path), human_codes=hc1)
  hashes2 = spec_hashes(catalog=cat, rq_specs_path=str(rq_path),
                        coding_spec_path=str(cs_path), human_codes=hc2)
  assert hashes == hashes2

  manifest = write_lock(
      out_root / "00_locked_specs",
      hashes=hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path),
             ("stance_coding.json", cs_path), ("frozen_human_codes.csv", hc1)],
      ceilings={("s1/a", "rq1"): 0.9},
      ledger=ledger,
  )
  assert "lock_id" in manifest
  assert isinstance(manifest["ceilings"], list)
  assert manifest["ceilings"][0] == {"study_id": "s1/a", "rq_id": "rq1", "ceiling": 0.9}
  assert verify_lock(out_root, ledger, hashes) == []

  # Re-lock after eval_run is flagged unless allow_relock=True
  ledger.append("eval_run", command="score")
  write_lock(
      out_root / "00_locked_specs",
      hashes=hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path),
             ("stance_coding.json", cs_path), ("frozen_human_codes.csv", hc1)],
      ceilings={("s1/a", "rq1"): 0.9},
      ledger=ledger,
  )
  assert any("eval_run" in p for p in verify_lock(out_root, ledger, hashes))
  assert verify_lock(out_root, ledger, hashes, allow_relock=True) == []


def test_check_inputs_coded_labels_and_quieter_warnings(tmp_path, study, spec_files):
  from synthetic_respondent_eval import prereg, specs

  preds, profile = study
  rq_path, _ = spec_files
  cat = _catalog_from_preds(preds)

  # Coded labels resolve both coded:s1:rq12:stance and coded_item_description even without coding_spec_path
  coded_df = pd.DataFrame({
      "study_id": ["s1"], "rq_id": ["rq12"], "user_id": ["u000"],
      "coded_variable": ["stance"], "human_label": ["Positive"], "twin_label": ["Positive"],
      "human_valid": ["True"], "twin_valid": ["True"],
      "options_json": [json.dumps(synth.STANCES)], "iteration_id": [1],
  })
  desc_rq = tmp_path / "desc_rq.json"
  desc_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1", "rq_id": "rq12",
              "checks": [
                  {"type": "threshold", "stat": {"item": "coded:s1:rq12:stance", "options": ["Positive"]},
                   "op": ">=", "threshold": 0.2},
                  {"type": "threshold",
                   "stat": {"item": specs.coded_item_description("s1", "rq12", "stance"), "options": ["Positive"]},
                   "op": ">=", "threshold": 0.2},
              ],
          }]
      }),
      encoding="utf-8",
  )
  rep = check_inputs(preds, catalog=cat, rq_specs_path=str(desc_rq), coded_labels=coded_df, profile=profile)
  assert rep.ok

  # Open-ended item with <5 human answers does not trigger '< 5' warning
  open_only = preds[preds["data_description"] == synth.Q_WHY].iloc[:2].copy()
  rep_open = check_inputs(open_only)
  assert not any("< 5" in w for w in rep_open.warnings)

  # Duplicate warnings collapse with a count
  collapsed = prereg._collapse_duplicates(["warn a", "warn b", "warn a"])
  assert collapsed == ["warn a (2x)", "warn b"]


def test_table_sha256_header_only_not_empty():
  header_only = pd.DataFrame(columns=["study_id", "question_text", "question_role"])
  assert table_sha256(header_only) != ""
  assert table_sha256(header_only) != table_sha256(None)


def test_status_checks_current_inputs_and_relock_state(tmp_path, study, spec_files, capsys):
  from synthetic_respondent_eval import cli

  preds, _ = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)
  cat_path = tmp_path / "catalog.csv"
  cat.to_csv(cat_path, index=False)

  out_root = tmp_path / "out"
  out_root.mkdir()
  ledger = Ledger(tmp_path / "ledger.jsonl")

  hashes = spec_hashes(
      catalog=cat, rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path), human_codes=None,
  )
  write_lock(
      out_root / "00_locked_specs",
      hashes=hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path), ("stance_coding.json", cs_path)],
      ceilings={},
      ledger=ledger,
  )

  # Edit rq_specs and run `status` with input flags -> reports diff and fix/relock next step
  rq_obj = json.loads(rq_path.read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.88
  rq_path.write_text(json.dumps(rq_obj), encoding="utf-8")

  capsys.readouterr()
  rc = cli.main([
      "status", "--out", str(out_root), "--ledger", str(tmp_path / "ledger.jsonl"),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path), "--coding_spec", str(cs_path),
  ])
  assert rc == 0
  out = capsys.readouterr().out
  assert "rq_specs" in out
  assert "fix specs, then lock --allow_relock" in out

  # Relock after eval_run -> shows "not pre-registered (re-locked after an evaluation)"
  ledger.append("eval_run", command="score")
  new_hashes = spec_hashes(
      catalog=cat, rq_specs_path=str(rq_path),
      coding_spec_path=str(cs_path), human_codes=None,
  )
  write_lock(
      out_root / "00_locked_specs",
      hashes=new_hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path), ("stance_coding.json", cs_path)],
      ceilings={},
      ledger=ledger,
  )
  st = status_text(out_root, ledger, current_hashes=new_hashes)
  assert "not pre-registered (re-locked after an evaluation)" in st


def test_check_inputs_draft_variables_layout_and_invalid_json(tmp_path, study):
  preds, _ = study
  cat = _catalog_from_preds(preds)

  # Draft "variables" layout without "Not expressed" must fail check_inputs, and warn on non-neutral category
  draft_cs = tmp_path / "draft_coding.json"
  draft_cs.write_text(
      json.dumps({
          "variables": [{
              "study_id": "s1", "rq_id": "rq12", "name": "stance",
              "coding_question": "What stance does the answer take?",
              "categories": ["Twin positive", "Negative"],
              "multi": False,
          }]
      }),
      encoding="utf-8",
  )
  rep = check_inputs(preds, catalog=cat, coding_spec_path=str(draft_cs))
  assert not rep.ok
  assert any("Not expressed" in e for e in rep.errors)
  assert any("non-neutral" in w for w in rep.warnings)

  # Invalid JSON reports filename and line number instead of raw JSONDecodeError
  bad_json = tmp_path / "broken_rq.json"
  bad_json.write_text('{\n  "specs": [\n', encoding="utf-8")
  rep_bad = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_json))
  assert not rep_bad.ok
  assert any("broken_rq.json" in e and "line" in e for e in rep_bad.errors)


def test_check_inputs_validates_coded_segment_and_option_refs(tmp_path, study, spec_files):
  preds, profile = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)

  # 1. coded: ref when no coding_spec or coded_labels is given -> error
  rep_no_code = check_inputs(preds, catalog=cat, rq_specs_path=str(rq_path), profile=profile)
  assert not rep_no_code.ok
  assert any("coded:s1:rq12:stance" in e and "--coding_spec" in e for e in rep_no_code.errors)

  # 2. segment ref not in profile -> error; without profile -> warning "segment refs not checked"
  bad_seg_rq = tmp_path / "bad_seg.json"
  bad_seg_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1", "rq_id": "rq_seg",
              "checks": [{"type": "segment_order", "stat": {"item": synth.Q_SAT, "mean": True},
                          "segment": {"item": "NonexistentAttr", "study_id": "Profile",
                                      "group_a": ["A"], "group_b": ["B"]}}],
          }]
      }),
      encoding="utf-8",
  )
  rep_seg = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_seg_rq), profile=profile)
  assert not rep_seg.ok
  assert any("NonexistentAttr" in e for e in rep_seg.errors)

  rep_noprof = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_seg_rq), profile=None)
  assert not rep_noprof.ok
  assert any("segment refs not checked: pass --profile" in w for w in rep_noprof.warnings)

  # 3. invalid option names in stat / target_option / exclude_options -> error listing valid options
  bad_opt_rq = tmp_path / "bad_opt.json"
  bad_opt_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1", "rq_id": "rq_opt",
              "checks": [
                  {"type": "threshold", "stat": {"item": synth.Q_PLAN, "options": ["Enterprise"]},
                   "op": ">=", "threshold": 0.1},
                  {"type": "top_k", "item": synth.Q_PLAN, "k": 1,
                   "target_option": "Gold", "exclude_options": ["Silver"]},
              ],
          }]
      }),
      encoding="utf-8",
  )
  rep_opt = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_opt_rq), profile=profile)
  assert not rep_opt.ok
  for bad_opt in ("Enterprise", "Gold", "Silver"):
    assert any(bad_opt in e and "Free" in e for e in rep_opt.errors)

  # Case-insensitive exact match is accepted
  ok_opt_rq = tmp_path / "ok_opt.json"
  ok_opt_rq.write_text(
      json.dumps({
          "specs": [{
              "study_id": "s1", "rq_id": "rq_ok",
              "checks": [{"type": "threshold", "stat": {"item": synth.Q_PLAN, "options": ["free"]},
                          "op": ">=", "threshold": 0.1}],
          }]
      }),
      encoding="utf-8",
  )
  rep_ok = check_inputs(preds, catalog=cat, rq_specs_path=str(ok_opt_rq),
                        coding_spec_path=str(cs_path), profile=profile)
  assert rep_ok.ok


def test_prereg_r2_hardening(tmp_path, study, spec_files):
  preds, _ = study
  rq_path, cs_path = spec_files
  cat = _catalog_from_preds(preds)

  # 1. _human_codes_sha256 excludes twin columns (including twin*_coder2) and includes options_json
  hc_a = pd.DataFrame({
      "study_id": ["s1"], "rq_id": ["rq1"], "user_id": ["u1"], "coded_variable": ["stance"],
      "human_label": ["Positive"], "human_valid": ["True"], "options_json": ['["Positive","Negative"]'],
      "twin_label": ["Positive"], "twin_valid": ["True"], "twin_evidence": ["x"],
      "coding_error": [""], "twin_label_coder2": ["Positive"],
  })
  hc_b = hc_a.copy()
  hc_b["twin_label"] = "Negative"
  hc_b["coding_error"] = "err"
  hc_b["twin_label_coder2"] = "Negative"
  assert spec_hashes(catalog=cat, rq_specs_path=str(rq_path), coding_spec_path=str(cs_path), human_codes=hc_a) == (
      spec_hashes(catalog=cat, rq_specs_path=str(rq_path), coding_spec_path=str(cs_path), human_codes=hc_b)
  )
  hc_c = hc_a.copy()
  hc_c["options_json"] = '["Positive"]'
  assert spec_hashes(catalog=cat, rq_specs_path=str(rq_path), coding_spec_path=str(cs_path), human_codes=hc_c) != (
      spec_hashes(catalog=cat, rq_specs_path=str(rq_path), coding_spec_path=str(cs_path), human_codes=hc_a)
  )

  # 2. Unknown top-level key in rq_specs.json is rejected by check_inputs
  bad_top = tmp_path / "bad_top.json"
  bad_top.write_text('{"bogus_top": []}', encoding="utf-8")
  rep_top = check_inputs(preds, catalog=cat, rq_specs_path=str(bad_top))
  assert not rep_top.ok and any("bogus_top" in e for e in rep_top.errors)

  # 3. Ledger reads utf-8-sig BOM cleanly
  led_path = tmp_path / "ledger.jsonl"
  led = Ledger(led_path)
  led.append("catalog_draft", n=1)
  led_path.write_bytes(b"\xef\xbb\xbf" + led_path.read_bytes())
  assert led.verify() == []

  # 4. Corrupt lock artifacts report "lock artifact <name> is corrupt" instead of crashing
  out = tmp_path / "out"
  out.mkdir()
  hashes = spec_hashes(catalog=cat, rq_specs_path=str(rq_path), coding_spec_path=str(cs_path), human_codes=None)
  write_lock(
      out / "00_locked_specs",
      hashes=hashes,
      files=[("questions_catalog.csv", cat), ("rq_specs.json", rq_path), ("stance_coding.json", cs_path)],
      ceilings={},
      ledger=led,
  )
  (out / "00_locked_specs" / "rq_specs.json").write_text("{corrupt", encoding="utf-8")
  (out / "00_locked_specs" / "hashes.json").write_text("[]", encoding="utf-8")
  (out / "00_locked_specs" / "lock_entry.json").write_text("[]", encoding="utf-8")
  probs = verify_lock(out, led, hashes)
  assert any("lock artifact hashes.json is corrupt" in p for p in probs)
  assert any("lock artifact lock_entry.json is corrupt" in p for p in probs)
  assert "Ledger:" in status_text(out, led)

  # 5. Sibling forecast_manifest.json truncation detection
  fc_dir = tmp_path / "fc_arm"
  fc_dir.mkdir()
  (fc_dir / "forecast_manifest.json").write_text(
      json.dumps({"ledger_head_sha256": "deadbeef" * 8}), encoding="utf-8"
  )
  probs2 = verify_lock(out, led, hashes)
  assert any("ledger truncated or edited after run fc_arm" in p for p in probs2)
