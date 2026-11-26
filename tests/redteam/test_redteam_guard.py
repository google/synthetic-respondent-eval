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
"""Adversarial red-team tests for governance, safety, and robustness guardrails.

Each test targets one SPEC requirement using synthetic data only. Tests that
currently FAIL expose confirmed bugs; tests marked `# guard` currently PASS and
protect important invariants not covered elsewhere in the suite.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import socket
import subprocess
import sys
import urllib.request

import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import (
    catalog,
    cli,
    coding,
    data,
    forecast,
    llm,
    parity,
    prereg,
    specs,
)

_SIDE_LABEL_RE = re.compile(r"\b(human|humans|twin|twins|persona|personas|ai|synthetic)\b", re.I)


def _write_study_files(
    tmp_path: pathlib.Path,
    *,
    seed: int = 0,
    n_users: int = 24,
    study_id: str = "s1",
    twin: str = "perfect",
    noise: float = 0.3,
    rq_ids: tuple[str, ...] | None = ("rq1", "rq2", "rq3"),
) -> dict[str, pathlib.Path]:
  """Writes synthetic predictions, profile, catalog, rq_specs, and coding_spec."""
  preds, profile = synth.make_study(
      seed=seed, n_users=n_users, study_id=study_id, twin=twin, noise=noise,
  )
  preds_path = tmp_path / "preds.csv"
  profile_path = tmp_path / "profile.csv"
  preds.to_csv(preds_path, index=False)
  profile.to_csv(profile_path, index=False)

  cat = catalog.propose_catalog(data.normalize_predictions(preds), profile)
  cat_path = tmp_path / "questions_catalog.csv"
  cat.to_csv(cat_path, index=False)

  all_rqs = synth.rq_specs(study_id=study_id)
  if rq_ids is not None:
    all_rqs = {"specs": [r for r in all_rqs["specs"] if r["rq_id"] in rq_ids]}
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(all_rqs, indent=2), encoding="utf-8")

  cs_path = tmp_path / "stance_coding.json"
  cs_path.write_text(json.dumps(synth.coding_spec(study_id=study_id), indent=2), encoding="utf-8")
  return {
      "preds": preds_path,
      "profile": profile_path,
      "catalog": cat_path,
      "rq_specs": rq_path,
      "coding_spec": cs_path,
  }


def _write_plugin(tmp_path: pathlib.Path, monkeypatch, module_name: str, body: str) -> str:
  plugin_path = tmp_path / f"{module_name}.py"
  plugin_path.write_text(body, encoding="utf-8")
  monkeypatch.syspath_prepend(str(tmp_path))
  return f"{module_name}:make_backend"


def _uniform_forecaster_plugin(tmp_path: pathlib.Path, monkeypatch, module_name: str) -> str:
  return _write_plugin(
      tmp_path,
      monkeypatch,
      module_name,
      "import json\n"
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=1.0):\n"
      "  def fn(prompt, system=None):\n"
      "    tmpl = json.loads(prompt.rsplit('RESPONSE TEMPLATE:', 1)[1])\n"
      "    return {\n"
      "      k: [{'option': e['option'], 'percent': 100.0 / len(v)} for e in v]\n"
      "      for k, v in tmpl.items()\n"
      "    }\n"
      "  return FunctionBackend(fn, name='fake_fc', model=model or 'fake-fc')\n",
  )


def _keyword_coder_plugin(tmp_path: pathlib.Path, monkeypatch, module_name: str) -> str:
  return _write_plugin(
      tmp_path,
      monkeypatch,
      module_name,
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=0.0):\n"
      "  def fn(prompt, system=None):\n"
      "    txt = prompt.rsplit('ANSWER:', 1)[-1].lower()\n"
      "    if 'love' in txt or 'great' in txt:\n"
      "      return {'label': 'Positive', 'evidence': 'love'}\n"
      "    if 'hate' in txt or 'crash' in txt or 'slow' in txt:\n"
      "      return {'label': 'Negative', 'evidence': 'hate'}\n"
      "    return {'label': 'Not expressed', 'evidence': ''}\n"
      "  return FunctionBackend(fn, name='fake_coder', model=model or 'fake-coder')\n",
  )


# ---------------------------------------------------------------------------
# 1. Pre-registration, spec locking, 00_locked_specs, and ledger tampering
# ---------------------------------------------------------------------------


def test_prereg_tampered_frozen_ceilings_accepted_as_preregistered(tmp_path):
  """SPEC 2 & 10: editing any locked file in 00_locked_specs must make score refuse.

  Matters because tampering with frozen_ceilings.json directly inflates headline
  normalized_parity while the scorecard still claims Pre-registered: yes.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  lock_args = [
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "30", "--seed", "0", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(lock_args) == 0

  ceil_path = out / "00_locked_specs" / "frozen_ceilings.json"
  ceilings = json.loads(ceil_path.read_text(encoding="utf-8"))
  tampered = (
      [{**item, "ceiling": 0.25} for item in ceilings]
      if isinstance(ceilings, list) else {k: 0.25 for k in ceilings}
  )
  ceil_path.write_text(json.dumps(tampered, sort_keys=True, indent=2) + "\n", encoding="utf-8")

  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "30", "--seed", "0", "--out", str(out), "--ledger", str(led),
  ])
  assert rc == 1, "score accepted tampered 00_locked_specs/frozen_ceilings.json"


def test_prereg_swapped_locked_spec_copy_undetected_by_status(tmp_path):
  """SPEC 2 & 10: status must detect edits to locked spec copies inside 00_locked_specs.

  Matters because swapping 00_locked_specs/rq_specs.json breaks the audit trail
  for what was actually locked while status still reports Specs changed since lock: no.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0

  locked_rq = out / "00_locked_specs" / "rq_specs.json"
  obj = json.loads(locked_rq.read_text(encoding="utf-8"))
  obj["specs"][0]["checks"][0]["threshold"] = 0.99
  locked_rq.write_text(json.dumps(obj), encoding="utf-8")

  st = prereg.status_text(out, prereg.Ledger(led))
  assert "Specs changed since lock: yes" in st


def test_prereg_edit_last_ledger_line_bypasses_lock(tmp_path):
  """SPEC 2 & 10: editing any ledger line (including the final spec_lock line) must be detected.

  Matters because a prev-hash chain alone does not protect the last entry: editing
  the final spec_lock line lets an attacker rewrite rq_specs and still score as
  Pre-registered: yes despite mismatching 00_locked_specs/hashes.json.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0

  # Edit rq_specs and forge the hash inside the final spec_lock ledger line.
  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.01
  f["rq_specs"].write_text(json.dumps(rq_obj), encoding="utf-8")
  forged_hash = prereg.canonical_json_sha256(f["rq_specs"])

  lines = led.read_text(encoding="utf-8").splitlines()
  last_entry = json.loads(lines[-1])
  last_entry["hashes"]["rq_specs"] = forged_hash
  lines[-1] = json.dumps(last_entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
  led.write_text("\n".join(lines) + "\n", encoding="utf-8")

  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ])
  assert rc == 1, "score accepted edited final spec_lock line contradicting 00_locked_specs/hashes.json"


def test_prereg_truncate_last_ledger_line_undetected_by_status(tmp_path):
  """SPEC 2 & 10: deleting the last ledger line or restoring an older copy must be reported.

  Matters because run_manifest.json records ledger_head_sha256; silently dropping
  the trailing eval_run line hides prior scoring runs while status reports Ledger: OK.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0
  older_copy = led.read_text(encoding="utf-8")
  assert cli.main(["score", *common]) == 0
  assert len(led.read_text(encoding="utf-8").splitlines()) == 2

  # Truncate the last line (equivalent to restoring the pre-score ledger backup).
  led.write_text(older_copy, encoding="utf-8")

  st = prereg.status_text(out, prereg.Ledger(led))
  assert "TAMPERED" in st or "Ledger: OK" not in st


def test_prereg_relock_after_eval_run_allows_post_hoc_spec_edit(tmp_path):
  """SPEC 2: specs must not be edited and re-locked as pre-registered after seeing results.

  Matters because running lock again after an eval_run overwrites 00_locked_specs
  and lets score stamp post-hoc edited thresholds as Pre-registered: yes.
  """
  f = _write_study_files(tmp_path, twin="noisy", noise=0.6)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0
  assert cli.main(["score", *common]) == 0

  # Edit threshold after seeing synthetic results, then re-lock and re-score.
  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.05
  f["rq_specs"].write_text(json.dumps(rq_obj), encoding="utf-8")

  relock_rc = cli.main(["lock", *common])
  if relock_rc == 0:
    score_rc = cli.main(["score", *common])
    scorecard_first = (out / "scorecard.md").read_text(encoding="utf-8").splitlines()[0]
    assert score_rc == 1 or scorecard_first == "NOT PRE-REGISTERED"


def test_prereg_point_ledger_elsewhere_bypasses_out_lock(tmp_path):
  """SPEC 2 & 10: pointing --ledger to a decoy ledger must not override --out's lock.

  Matters because score validates against the decoy ledger while still loading
  frozen_ceilings.json from --out/00_locked_specs and stamping Pre-registered: yes.
  """
  f = _write_study_files(tmp_path)
  out_real = tmp_path / "out_real"
  led_real = tmp_path / "ledger_real.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out_real), "--ledger", str(led_real),
  ]) == 0

  tampered_rq = tmp_path / "tampered_rq.json"
  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.01
  tampered_rq.write_text(json.dumps(rq_obj), encoding="utf-8")

  out_decoy = tmp_path / "out_decoy"
  led_decoy = tmp_path / "ledger_decoy.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(tampered_rq),
      "--resamples", "20", "--out", str(out_decoy), "--ledger", str(led_decoy),
  ]) == 0

  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(tampered_rq),
      "--resamples", "20", "--out", str(out_real), "--ledger", str(led_decoy),
  ])
  assert rc == 1, "score allowed decoy --ledger to bypass out_real/00_locked_specs"


def test_prereg_catalog_duplicate_row_reorder_bypasses_lock(tmp_path):
  """SPEC 2 & 10: reordering duplicate catalog rows must not change scoring under a valid lock.

  Matters because table_sha256 sorts rows before hashing while split_by_role uses
  last-row-wins order, so swapping two rows for the same item keeps the lock hash
  identical while flipping the item between exclude and standard_target.
  """
  f = _write_study_files(tmp_path)
  cat_df = pd.read_csv(f["catalog"], dtype=str, keep_default_na=False)
  sat_row = cat_df[cat_df["question_text"] == synth.Q_SAT].iloc[[0]].copy()
  sat_excl = sat_row.copy()
  sat_excl["question_role"] = "exclude"
  dup_cat = pd.concat([cat_df, sat_excl], ignore_index=True)
  dup_cat.to_csv(f["catalog"], index=False)

  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  if cli.main(["lock", *common]) != 0:
    return  # Rejecting duplicate catalog rows at lock time would fix the bug.

  assert cli.main(["score", *common]) == 0
  before_counts = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["counts"]["role_counts"]

  # Move the exclude row BEFORE standard_target so last-row-wins flips the role.
  reordered = pd.concat([sat_excl, cat_df], ignore_index=True)
  reordered.to_csv(f["catalog"], index=False)
  rc = cli.main(["score", *common])
  after_counts = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["counts"]["role_counts"]
  assert rc == 1 or before_counts == after_counts


def test_prereg_catalog_invalid_role_edit_bypasses_lock(tmp_path):
  """SPEC 2 & 10: editing a locked catalog role to an unknown string must make score refuse.

  Matters because cli._run_score loads the catalog with strict=False, coercing
  invalid roles back to standard_target before computing the spec hash.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0

  cat_df = pd.read_csv(f["catalog"], dtype=str, keep_default_na=False)
  std_idx = cat_df.index[cat_df["question_role"] == "standard_target"][0]
  cat_df.loc[std_idx, "question_role"] = "bogus_edited_role"
  cat_df.to_csv(f["catalog"], index=False)

  rc = cli.main(["score", *common])
  assert rc == 1, "score accepted catalog with role edited to an invalid string"


def test_prereg_frozen_human_codes_reuse_rejected_on_second_arm(tmp_path, monkeypatch):
  """SPEC 2 & 4: reusing one set of frozen human codes across compared arms must stay locked.

  Matters because spec_hashes hashes the entire coded_labels table (including
  twin_label and twin_valid), falsely refusing every second arm even when human
  codes are byte-identical to frozen_human_codes.csv.
  """
  arm1_preds, profile = synth.make_study(seed=0, n_users=24, twin="perfect")
  arm2_preds, _ = synth.make_study(seed=1, n_users=24, twin="noisy", noise=0.8)
  # Keep the exact same human panel and users; only synthetic answers differ.
  arm2_preds["user_id"] = arm1_preds["user_id"].values
  arm2_preds["ground_truth_point"] = arm1_preds["ground_truth_point"].values

  p1_path, p2_path = tmp_path / "arm1.csv", tmp_path / "arm2.csv"
  prof_path = tmp_path / "profile.csv"
  arm1_preds.to_csv(p1_path, index=False)
  arm2_preds.to_csv(p2_path, index=False)
  profile.to_csv(prof_path, index=False)

  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(synth.rq_specs()), encoding="utf-8")
  cs_path = tmp_path / "stance_coding.json"
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")

  coder_spec = _keyword_coder_plugin(tmp_path, monkeypatch, "arm_coder_plug")
  c1_dir, c2_dir = tmp_path / "coded1", tmp_path / "coded2"
  assert cli.main([
      "code", "--predictions", str(p1_path), "--coding_spec", str(cs_path),
      "--llm", coder_spec, "--out", str(c1_dir),
  ]) == 0

  out_dir = tmp_path / "eval"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(p1_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--coding_spec", str(cs_path),
      "--coded_labels", str(c1_dir / "coded_labels.csv"),
      "--resamples", "20", "--out", str(out_dir), "--ledger", str(led),
  ]) == 0

  frozen_hc = out_dir / "00_locked_specs" / "frozen_human_codes.csv"
  assert cli.main([
      "code", "--predictions", str(p2_path), "--coding_spec", str(cs_path),
      "--human_codes", str(frozen_hc), "--llm", coder_spec, "--out", str(c2_dir),
  ]) == 0

  rc = cli.main([
      "score", "--predictions", str(p2_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--coding_spec", str(cs_path),
      "--coded_labels", str(c2_dir / "coded_labels.csv"),
      "--resamples", "20", "--out", str(out_dir), "--ledger", str(led),
  ])
  assert rc == 0, "score falsely rejected arm2 that reused identical frozen human codes"


def test_prereg_subtle_json_edits_hash_behavior(tmp_path):  # guard
  """SPEC 2 & 10: formatting-only JSON edits keep lock; semantic/lookalike edits break it.

  Guards that 0.5 vs 0.50 preserves the lock while unicode lookalikes, trailing
  spaces inside strings, and list reordering all trigger score refusal.
  """
  f = _write_study_files(tmp_path)
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.5
  f["rq_specs"].write_text(json.dumps(rq_obj), encoding="utf-8")

  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0

  # Number formatting 0.5 -> 0.50 with extra indentation preserves lock.
  formatted = json.dumps(rq_obj, indent=4).replace("0.5", "0.50", 1)
  f["rq_specs"].write_text(formatted, encoding="utf-8")
  assert cli.main(["score", *common]) == 0

  # Unicode lookalike (Cyrillic 'e' U+0435 in option) must refuse.
  lookalike = json.loads(json.dumps(rq_obj))
  lookalike["specs"][2]["checks"][0]["target_option"] = "Fr\u0435e"
  f["rq_specs"].write_text(json.dumps(lookalike), encoding="utf-8")
  assert cli.main(["score", *common]) == 1

  # Trailing space inside a string must refuse.
  spaced = json.loads(json.dumps(rq_obj))
  spaced["specs"][0]["checks"][0]["stat"]["item"] += " "
  f["rq_specs"].write_text(json.dumps(spaced), encoding="utf-8")
  assert cli.main(["score", *common]) == 1

  # Reordering list items in specs/options must refuse.
  reordered = json.loads(json.dumps(rq_obj))
  reordered["specs"][0]["checks"][0]["stat"]["options"] = list(
      reversed(reordered["specs"][0]["checks"][0]["stat"]["options"])
  )
  f["rq_specs"].write_text(json.dumps(reordered), encoding="utf-8")
  assert cli.main(["score", *common]) == 1


# ---------------------------------------------------------------------------
# 2. Unlabeled scorecards from --allow_unlocked runs
# ---------------------------------------------------------------------------


def test_unlocked_forecast_embeds_in_preregistered_scorecard(tmp_path, monkeypatch):
  """SPEC 2, 6 & 9: unlocked forecast outputs must never appear under Pre-registered: yes.

  Matters because forecast --allow_unlocked writes no preregistered flag to
  forecast_summary.json, so passing --forecast_dir to score embeds tampered
  unlocked forecast numbers inside a scorecard headed Pre-registered: yes.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0

  tampered_rq = tmp_path / "tampered_rq.json"
  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.01
  tampered_rq.write_text(json.dumps(rq_obj), encoding="utf-8")

  fc_plugin = _uniform_forecaster_plugin(tmp_path, monkeypatch, "fc_unlocked_plug")
  fc_dir = tmp_path / "fc_unlocked"
  assert cli.main([
      "forecast", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--rq_specs", str(tampered_rq), "--llm", fc_plugin, "--samples", "3",
      "--allow_unlocked", "--out", str(fc_dir), "--ledger", str(led),
  ]) == 0

  fc_summary = json.loads((fc_dir / "forecast_summary.json").read_text(encoding="utf-8"))
  assert fc_summary.get("preregistered") is False

  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--forecast_dir", str(fc_dir), "--resamples", "20",
      "--out", str(out), "--ledger", str(led),
  ])
  first_line = (out / "scorecard.md").read_text(encoding="utf-8").splitlines()[0]
  assert rc == 1 or first_line == "NOT PRE-REGISTERED"


# ---------------------------------------------------------------------------
# 3. Open-ended coding prompt isolation and robustness
# ---------------------------------------------------------------------------


def test_coding_side_labels_in_spec_not_flagged_and_leak_into_prompt(tmp_path):
  """SPEC 1.6, 4 & 10: coding prompts must never contain side labels, and check must flag them.

  Matters because check_inputs omits 'human(s)' from _NON_NEUTRAL_RE and never
  checks research_question, letting side-revealing wording straight into prompts.
  """
  preds, profile = synth.make_study(seed=0, n_users=10, twin="noisy")
  cs = {
      "rqs": [{
          "study_id": "s1",
          "rq_id": "rq12",
          "research_question": "Do synthetic twins match humans on editor sentiment?",
          "linked_items": [synth.Q_WHY],
          "variables": [{
              "name": "stance",
              "coding_question": "What stance do humans express about the editor?",
              "categories": synth.STANCES,
              "multi": False,
          }],
      }]
  }
  cs_path = tmp_path / "biased_coding.json"
  cs_path.write_text(json.dumps(cs), encoding="utf-8")

  rep = prereg.check_inputs(preds, coding_spec_path=str(cs_path), profile=profile)
  assert any("human" in m.lower() or "non-neutral" in m.lower() for m in rep.errors + rep.warnings)

  captured: list[tuple[str, str | None]] = []

  def cap_fn(prompt: str, system: str | None) -> dict:
    captured.append((prompt, system))
    return synth.keyword_coder(prompt, system)

  with pytest.raises(ValueError):
    coding.run_coding(preds, specs.load_coding_specs(cs), llm.FunctionBackend(cap_fn))
  assert not captured


def test_coding_retrying_backend_invalid_json_crashes_run(tmp_path, monkeypatch):
  """SPEC 4 & 7: repeated invalid LLM output must mark that side invalid, not crash the run.

  Matters because load_backend wraps every backend in RetryingBackend, whose
  RuntimeError escapes coding._code_text and aborts coding for all other rows.
  """
  plug = _write_plugin(
      tmp_path,
      monkeypatch,
      "bad_json_coder_plug",
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=0.0):\n"
      "  def fn(prompt, system=None):\n"
      "    if 'BAD_ROW' in prompt:\n"
      "      return 'not valid json {'\n"
      "    return {'label': 'Positive', 'evidence': 'ok'}\n"
      "  return FunctionBackend(fn, name='flaky', model=model or 'flaky')\n",
  )
  backend = llm.load_backend(plug, temperature=0.0)
  backend.base_delay_s = 0.0

  preds = pd.DataFrame([
      {"user_id": "u0", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "BAD_ROW text", "predicted_response_text": "good text"},
      {"user_id": "u1", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "good text", "predicted_response_text": "good text"},
  ])
  cs = specs.load_coding_specs(synth.coding_spec())
  coded = coding.run_coding(preds, cs, backend)
  u0 = coded[coded["user_id"] == "u0"].iloc[0]
  u1 = coded[coded["user_id"] == "u1"].iloc[0]
  assert bool(u0["human_valid"]) is False
  assert bool(u0["twin_valid"]) is True
  assert bool(u1["human_valid"]) is True


def test_coding_second_coder_and_retries_stay_side_blind():  # guard
  """SPEC 4 & 10: neither side's text nor side labels leak across primary, second coder, or retries.

  Guards side-blindness when coding multi-item answers with forced retries on
  invalid outputs and an independent second coder on human texts.
  """
  q2 = "[open] What should we change next?"
  preds = pd.DataFrame([
      {"user_id": "u0", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "H_TOK_A0 love it", "predicted_response_text": "T_TOK_A0 hate it"},
      {"user_id": "u0", "study_id": "s1", "data_description": q2,
       "ground_truth_point": "H_TOK_B0 faster", "predicted_response_text": "T_TOK_B0 cheaper"},
      {"user_id": "u1", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "H_TOK_A1 great", "predicted_response_text": "T_TOK_A1 slow"},
      {"user_id": "u1", "study_id": "s1", "data_description": q2,
       "ground_truth_point": "H_TOK_B1 stable", "predicted_response_text": "T_TOK_B1 crash"},
  ])
  cs_raw = {
      "rqs": [{
          "study_id": "s1", "rq_id": "rq12",
          "research_question": "What is the sentiment on the editor?",
          "linked_items": [synth.Q_WHY, q2],
          "variables": [{
              "name": "stance",
              "coding_question": "What stance does the answer express?",
              "categories": synth.STANCES,
              "multi": False,
          }],
      }]
  }
  cs = specs.load_coding_specs(cs_raw)
  p1_seen: list[tuple[str, str | None]] = []
  p2_seen: list[tuple[str, str | None]] = []
  attempts: dict[str, int] = {}

  def primary_fn(prompt: str, system: str | None) -> dict:
    p1_seen.append((prompt, system))
    attempts[prompt] = attempts.get(prompt, 0) + 1
    if attempts[prompt] < 3:
      return {"label": "NOT_A_CATEGORY", "evidence": ""}
    return synth.keyword_coder(prompt, system)

  def second_fn(prompt: str, system: str | None) -> dict:
    p2_seen.append((prompt, system))
    return synth.keyword_coder(prompt, system)

  coded = coding.run_coding(
      preds, cs, llm.FunctionBackend(primary_fn, name="c1", model="m1"),
      second_backend=llm.FunctionBackend(second_fn, name="c2", model="m2"),
  )
  assert len(coded) == 2
  assert len(p1_seen) == 12  # 2 users * 2 sides * 3 attempts (2 retries each)
  assert len(p2_seen) == 2   # 2 human texts only

  for prompt, system in p1_seen + p2_seen:
    assert not _SIDE_LABEL_RE.search(prompt)
    if system:
      assert not _SIDE_LABEL_RE.search(system)
    before, sep, after = prompt.rpartition("\nANSWER:\n")
    assert sep == "\nANSWER:\n"
    assert "H_TOK_" not in before and "T_TOK_" not in before
    assert not ("H_TOK_" in after and "T_TOK_" in after)

  for prompt, _ in p2_seen:
    assert "T_TOK_" not in prompt and "H_TOK_" in prompt


# ---------------------------------------------------------------------------
# 4. Zero-shot forecaster prompt isolation, auditability, and sampling
# ---------------------------------------------------------------------------


def test_forecast_cli_writes_empty_prompts_jsonl(tmp_path, monkeypatch):
  """SPEC 6: cli forecast must write non-empty prompts.jsonl recording each RQ prompt.

  Matters because cli._run_forecast passes getattr(res, 'prompts', ()) to
  write_outputs while ForecastResult has no prompts attribute, leaving
  prompts.jsonl empty and breaking prompt-leakage auditing.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0

  fc_plugin = _uniform_forecaster_plugin(tmp_path, monkeypatch, "fc_prompts_plug")
  assert cli.main([
      "forecast", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--llm", fc_plugin, "--samples", "2", "--out", str(out), "--ledger", str(led),
  ]) == 0

  prompt_lines = [
      line for line in (out / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
      if line.strip()
  ]
  assert len(prompt_lines) == 1


def test_forecast_cache_collapses_k_samples_into_one(tmp_path):
  """SPEC 6: K repeated forecast samples at temp 1.0 must draw K distinct samples even with cache.

  Matters because CachingBackend keys only on (backend, model, temperature, system,
  prompt) without sample_index, so --llm_cache replays sample 0 K times and fakes
  modal_share=1.0 from a single LLM call.
  """
  preds, profile = synth.make_study(seed=0, n_users=20, twin="perfect")
  items = data.encode_items(data.normalize_predictions(preds))
  rqs = [r for r in specs.load_rq_specs(synth.rq_specs()) if r.rq_id == "rq1"]

  calls = 0

  def varying_fn(prompt: str, system: str | None) -> dict:
    nonlocal calls
    calls += 1
    tmpl = json.loads(prompt.rsplit("RESPONSE TEMPLATE:", 1)[1])
    pcts = [5, 5, 10, 40, 40] if calls % 2 == 1 else [40, 40, 10, 5, 5]
    return {
        k: [{"option": e["option"], "percent": pcts[i]} for i, e in enumerate(v)]
        for k, v in tmpl.items()
    }

  cached = llm.CachingBackend(llm.FunctionBackend(varying_fn, name="fc", model="m"), tmp_path / "cache.jsonl")
  res = forecast.run_forecast(rqs, items, cached, ceilings={("s1", "rq1"): 0.9}, profile=profile, k_samples=6)
  assert calls == 6, f"expected 6 distinct forecast calls, got {calls}"
  assert float(res.rqs.iloc[0]["modal_share"]) < 1.0


def test_forecast_prompts_never_leak_respondent_data():  # guard
  """SPEC 6: forecaster prompts must never contain respondent IDs, answers, or profile data.

  Guards end-to-end run_forecast across all scorable RQs (including segment and
  multi-select checks) against leaking respondent answers, IDs, or unused profile
  attributes into prompts or system messages.
  """
  preds, profile = synth.make_study(seed=0, n_users=20, twin="noisy")
  preds["user_id"] = [f"CANARY_UID_{u}" for u in preds["user_id"]]
  profile["User"] = [f"CANARY_UID_{u}" for u in profile["User"]]
  oe_mask = preds["data_description"] == synth.Q_WHY
  preds.loc[oe_mask, "ground_truth_point"] = "CANARY_HUMAN_OE_ANSWER"
  preds.loc[oe_mask, "predicted_response_text"] = "CANARY_TWIN_OE_ANSWER"

  extra_prof = pd.DataFrame({
      "User": profile["User"].tolist(),
      "Study id": "Profile",
      "Data description": "CANARY_SECRET_ATTR",
      "Data point": "CANARY_SECRET_VAL",
  })
  # Add a third unused Region value not listed in group_a/group_b.
  profile.loc[0, "Data point"] = "CANARY_UNUSED_REGION"
  full_prof = pd.concat([profile, extra_prof], ignore_index=True)

  items = data.encode_items(data.normalize_predictions(preds))
  rqs_raw = synth.rq_specs()
  rqs_raw["specs"] = [r for r in rqs_raw["specs"] if r["rq_id"] not in ("rq11", "rq12")]
  for r in rqs_raw["specs"]:
    r["research_question"] = f"CANARY_RQ_TITLE_{r['rq_id']}"
  rqs_raw["specs"][0]["checks"][0]["threshold"] = 0.7319
  rqs = specs.load_rq_specs(rqs_raw)

  captured: list[tuple[str, str | None]] = []

  def cap_fn(prompt: str, system: str | None) -> dict:
    captured.append((prompt, system))
    tmpl = json.loads(prompt.rsplit("RESPONSE TEMPLATE:", 1)[1])
    return {
        k: [{"option": e["option"], "percent": 100.0 / len(v)} for e in v]
        for k, v in tmpl.items()
    }

  forecast.run_forecast(rqs, items, llm.FunctionBackend(cap_fn), profile=full_prof, k_samples=1)
  assert len(captured) == len(rqs)
  canaries = (
      "CANARY_UID_", "CANARY_HUMAN_OE_ANSWER", "CANARY_TWIN_OE_ANSWER",
      "CANARY_SECRET_ATTR", "CANARY_SECRET_VAL", "CANARY_UNUSED_REGION",
      "CANARY_RQ_TITLE_", "0.7319",
  )
  for prompt, system in captured:
    combined = prompt + "\n" + (system or "")
    for tok in canaries:
      assert tok not in combined, f"Leaked {tok!r} into forecaster prompt"


# ---------------------------------------------------------------------------
# 5. Offline guarantee for all non-LLM commands
# ---------------------------------------------------------------------------


def test_offline_commands_make_zero_network_calls(tmp_path, monkeypatch):  # guard
  """SPEC 7 & 10: every non-LLM CLI command must succeed completely offline.

  Guards adapt, catalog, check, lock, score, and status by blocking socket and
  urllib calls so any accidental network access fails immediately.
  """
  f = _write_study_files(tmp_path, twin="perfect", rq_ids=("rq1", "rq2", "rq6"))
  preds_df = pd.read_csv(f["preds"], dtype=str, keep_default_na=False)
  zs_path = tmp_path / "zs.csv"
  preds_df.to_csv(zs_path, index=False)

  h_wide = pd.DataFrame({"respondent_id": ["u1", "u2"], "Q1": ["Yes", "No"]})
  t_wide = pd.DataFrame({"respondent_id": ["u1", "u2"], "Q1": ["Yes", "Yes"]})
  hw_path, tw_path = tmp_path / "hw.csv", tmp_path / "tw.csv"
  h_wide.to_csv(hw_path, index=False)
  t_wide.to_csv(tw_path, index=False)

  def _forbid(*_args, **_kwargs):
    raise AssertionError("Offline command attempted a network call")

  monkeypatch.setattr(socket, "socket", _forbid)
  monkeypatch.setattr(socket, "create_connection", _forbid)
  monkeypatch.setattr(socket, "getaddrinfo", _forbid)
  monkeypatch.setattr(urllib.request, "urlopen", _forbid)

  out = tmp_path / "offline_out"
  led = tmp_path / "ledger.jsonl"
  assert cli.main(["adapt", "--input", str(f["preds"]), "--output", str(tmp_path / "long.csv")]) == 0
  assert cli.main([
      "adapt", "--human_wide", str(hw_path), "--twin_wide", str(tw_path),
      "--id_col", "respondent_id", "--output", str(tmp_path / "wide.csv"),
  ]) == 0
  assert cli.main([
      "catalog", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--out", str(out), "--ledger", str(led),
  ]) == 0
  cat_out = out / "questions_catalog.csv"
  assert cli.main([
      "check", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(cat_out), "--rq_specs", str(f["rq_specs"]),
      "--coding_spec", str(f["coding_spec"]), "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(cat_out), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(cat_out), "--rq_specs", str(f["rq_specs"]),
      "--reference", str(f["preds"]), "--zero_shot", str(zs_path),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main(["status", "--out", str(out), "--ledger", str(led)]) == 0


# ---------------------------------------------------------------------------
# 6. Path traversal and malformed input robustness
# ---------------------------------------------------------------------------


def test_robustness_write_lock_dotdot_escapes_lock_dir(tmp_path):
  """SPEC 2 & 8: write_lock must never write files outside 00_locked_specs/.

  Matters because pathlib.Path('..').name returns '..', allowing a caller-supplied
  file name of '..' to copy files into lock_dir's parent directory.
  """
  payload = tmp_path / "escaped.json"
  payload.write_text('{"k": 1}\n', encoding="utf-8")
  sandbox = tmp_path / "sandbox"
  lock_dir = sandbox / "00_locked_specs"
  led = prereg.Ledger(tmp_path / "ledger.jsonl")

  with pytest.raises(ValueError):
    prereg.write_lock(lock_dir, hashes={}, files=[("..", payload)], ceilings={}, ledger=led)
  assert not (sandbox / "escaped.json").exists()


def test_robustness_cli_traversal_study_ids_stay_inside_out(tmp_path, monkeypatch):  # guard
  """SPEC 8: adversarial study_id / rq_id strings with '..' must never write outside --out.

  Guards catalog, check, lock, code, forecast, score, and status against path
  traversal via study or RQ identifiers.
  """
  f = _write_study_files(tmp_path, study_id="../../escape_study", rq_ids=("rq1",))
  sandbox = tmp_path / "isolated"
  out = sandbox / "out"
  led = sandbox / "ledger.jsonl"
  sandbox.mkdir()

  fc_plugin = _uniform_forecaster_plugin(tmp_path, monkeypatch, "fc_trav_plug")
  coder_plugin = _keyword_coder_plugin(tmp_path, monkeypatch, "coder_trav_plug")

  assert cli.main([
      "catalog", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "code", "--predictions", str(f["preds"]), "--coding_spec", str(f["coding_spec"]),
      "--llm", coder_plugin, "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(out / "questions_catalog.csv"), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "10", "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(out / "questions_catalog.csv"), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "10", "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main([
      "forecast", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(out / "questions_catalog.csv"), "--rq_specs", str(f["rq_specs"]),
      "--llm", fc_plugin, "--samples", "2", "--out", str(out), "--ledger", str(led),
  ]) == 0
  assert cli.main(["status", "--out", str(out), "--ledger", str(led)]) == 0

  assert set(p.name for p in sandbox.iterdir()) == {"out", "ledger.jsonl"}
  assert not (tmp_path / "escape_study").exists()


def test_robustness_utf8_bom_crashes_json_and_jsonl(tmp_path):
  """SPEC 1.1, 1.5 & 2: UTF-8 BOM files (common from Excel/Windows tools) should parse cleanly.

  Matters because JSON and JSONL readers use encoding='utf-8' instead of 'utf-8-sig',
  crashing with JSONDecodeError on valid UTF-8 BOM-prefixed inputs.
  """
  bom_jsonl = tmp_path / "preds.jsonl"
  row = {
      "user_id": "u1", "data_description": "[single] Pick", "options": ["A", "B"],
      "ground_truth_point": "A", "predicted_response_text": "A",
  }
  bom_jsonl.write_bytes(b"\xef\xbb\xbf" + (json.dumps(row) + "\n").encode("utf-8"))
  df = data.read_table(bom_jsonl)
  assert len(df) == 1

  bom_rq = tmp_path / "rq_specs.json"
  bom_rq.write_bytes(b"\xef\xbb\xbf" + json.dumps({"specs": []}).encode("utf-8"))
  assert len(prereg.canonical_json_sha256(bom_rq)) == 64


def test_robustness_malformed_rq_specs_unhandled_keyerror(tmp_path):
  """SPEC 1.5 & 8: malformed rq_specs.json must produce a clean CLI error, not a KeyError traceback.

  Matters because cli.main only catches ValueError and FileNotFoundError, so a
  missing study_id or check type leaks an unhandled KeyError stack trace.
  """
  f = _write_study_files(tmp_path)
  bad_rq = tmp_path / "bad_rq.json"
  bad_rq.write_text(
      json.dumps({"specs": [{"rq_id": "rq1", "checks": [
          {"type": "threshold", "stat": {"item": synth.Q_SAT, "mean": True}, "threshold": 3.0},
      ]}]}),
      encoding="utf-8",
  )
  rc = cli.main([
      "lock", "--predictions", str(f["preds"]), "--rq_specs", str(bad_rq),
      "--out", str(tmp_path / "out"),
  ])
  assert rc in (1, 2)


def test_robustness_huge_k_top_k_overlap_fails_self_check():
  """SPEC 1.5, 2 & 10: a panel identical to humans must pass top_k_overlap even when k > K.

  Matters because parity._eval_check_batch requires check.k overlaps without
  clamping to len(keep), so k > number of options causes human==twin to fail lock.
  """
  preds, _ = synth.make_study(seed=0, n_users=20, twin="perfect")
  items = data.encode_items(data.normalize_predictions(preds))
  big_k_rq = specs.load_rq_specs({"specs": [{
      "study_id": "s1",
      "rq_id": "rq_big_k",
      "checks": [{"type": "top_k_overlap", "item": synth.Q_PLAN, "k": 100}],
  }]})
  res = parity.grade_rqs(big_k_rq, items, n_resamples=10, seed=0, self_check=True)
  assert bool(res.rqs.iloc[0]["pass"]) is True


# ---------------------------------------------------------------------------
# 7. Data hygiene: survey weights and literal NA/None/null answers
# ---------------------------------------------------------------------------


def test_hygiene_survey_weight_columns_sneak_through():
  """SPEC 1.1: any column named like a survey weight must raise ValueError.

  Matters because reject_weights only checks an 8-word exact allowlist, letting
  common survey weighting columns pass silently and misstating unweighted metrics.
  """
  weight_cols = (
      "design_weight",
      "raking_weight",
      "sampling_weight",
      "panel_weight",
      "persona_weight",
      "final_weight",
      "survey weight",
      "survey-weight",
      "wt",
      "pweight",
  )
  sneaked: list[str] = []
  for col in weight_cols:
    df = pd.DataFrame([{
        "user_id": "u1",
        "data_description": "[single] Pick",
        "options": "A; B",
        "ground_truth_point": "A",
        "predicted_response_text": "A",
        col: 1.75,
    }])
    try:
      data.normalize_predictions(df)
      sneaked.append(col)
    except ValueError:
      pass
  assert not sneaked, f"Survey weight columns accepted without error: {sneaked}"


def test_hygiene_literal_na_none_null_options_not_dropped(tmp_path):  # guard
  """SPEC 1.1 & 1.2: literal answer options 'None', 'N/A', 'NA', 'null' must stay valid answers.

  Guards CSV, JSONL, melt_wide, profile, and coded_labels loaders against pandas
  default NA coercion turning real answer strings into missing values.
  """
  opts = ["None", "N/A", "NA", "null", "Yes"]
  rows = [
      {"user_id": f"u{i}", "study_id": "s1", "data_description": "[single] Choice",
       "options": json.dumps(opts), "ground_truth_point": val, "predicted_response_text": val}
      for i, val in enumerate(opts)
  ]
  csv_path = tmp_path / "na_opts.csv"
  pd.DataFrame(rows).to_csv(csv_path, index=False)
  jsonl_path = tmp_path / "na_opts.jsonl"
  jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

  for path in (csv_path, jsonl_path):
    norm = data.load_predictions(path)
    assert norm["ground_truth_point"].tolist() == opts
    assert not norm["twin_missing"].any()
    items = data.encode_items(norm)
    assert len(items) == 1 and len(items[0].users) == 5
    assert bool(items[0].twin_valid.all())

  h_wide = pd.DataFrame({"id": [f"u{i}" for i in range(5)], "Choice": opts})
  t_wide = pd.DataFrame({"id": [f"u{i}" for i in range(5)], "Choice": opts})
  melted = data.melt_wide(h_wide, t_wide, id_col="id")
  m_items = data.encode_items(melted)
  assert len(m_items) == 1 and len(m_items[0].users) == 5 and bool(m_items[0].twin_valid.all())

  prof_path = tmp_path / "prof_na.csv"
  pd.DataFrame({"User": [f"u{i}" for i in range(5)], "Study id": "Profile",
                "Data description": "Tier", "Data point": opts}).to_csv(prof_path, index=False)
  assert data.load_profile(prof_path)["Data point"].tolist() == opts

  coded_path = tmp_path / "coded_na.csv"
  pd.DataFrame([{
      "study_id": "s1", "rq_id": "rq1", "user_id": f"u{i}", "coded_variable": "v",
      "human_label": val, "twin_label": val, "options_json": json.dumps(opts),
  } for i, val in enumerate(opts)]).to_csv(coded_path, index=False)
  coded_loaded = data.load_coded_labels(coded_path)
  assert coded_loaded["human_label"].tolist() == opts
  assert bool(coded_loaded["human_valid"].all()) and bool(coded_loaded["twin_valid"].all())


# ---------------------------------------------------------------------------
# 8. Externalization hygiene & Round-2 adversarial findings (rt-guard-2)
# ---------------------------------------------------------------------------

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_EXAMPLES_DIR = _REPO_ROOT / "examples"


def test_r2_prereg_coded_labels_options_json_tamper_bypasses_lock(tmp_path):
  """SPEC 2 & 10: editing options_json in coded_labels.csv after lock must make score refuse.

  Matters because _merge_coded_items reads options from coded_labels.csv while
  _human_codes_sha256 only hashes 6 columns, so dropping a category shifts coded
  RQ shares while score still stamps Pre-registered: yes.
  """
  out = tmp_path / "run1"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "code", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--coding_spec", str(_EXAMPLES_DIR / "stance_coding.json"),
      "--llm", "examples.offline_llm:make_backend", "--out", str(out),
  ]) == 0
  coded_path = out / "coded_labels.csv"
  common = [
      "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--profile", str(_EXAMPLES_DIR / "profile.csv"),
      "--catalog", str(_EXAMPLES_DIR / "questions_catalog.csv"),
      "--rq_specs", str(_EXAMPLES_DIR / "rq_specs.json"),
      "--coding_spec", str(_EXAMPLES_DIR / "stance_coding.json"),
      "--coded_labels", str(coded_path),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0

  cdf = pd.read_csv(coded_path, dtype=str, keep_default_na=False)
  cdf["options_json"] = '["Positive", "Not expressed"]'
  cdf.to_csv(coded_path, index=False)

  rc = cli.main(["score", *common])
  assert rc == 1, "score accepted coded_labels.csv with tampered options_json"


def test_r2_prereg_foreign_forecast_dir_embeds_as_preregistered(tmp_path):
  """SPEC 2 & 6: score must verify --forecast_dir matches the locked rq_specs before marking pre-registered.

  Matters because locking cherry-picked rq_specs in another directory produces a
  forecast_summary.json with preregistered=True that score embeds into an honest
  scorecard labeled Pre-registered: yes.
  """
  rq_all = json.loads((_EXAMPLES_DIR / "rq_specs.json").read_text(encoding="utf-8"))
  rq_honest = tmp_path / "rq_honest.json"
  rq_h = {"specs": [r for r in rq_all["specs"] if r["rq_id"] == "rq1"]}
  rq_h["specs"][0]["checks"][0]["threshold"] = 0.99
  rq_honest.write_text(json.dumps(rq_h), encoding="utf-8")

  out_honest = tmp_path / "honest" / "run"
  led_honest = tmp_path / "honest" / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--profile", str(_EXAMPLES_DIR / "profile.csv"),
      "--catalog", str(_EXAMPLES_DIR / "questions_catalog.csv"),
      "--rq_specs", str(rq_honest), "--resamples", "20",
      "--out", str(out_honest), "--ledger", str(led_honest),
  ]) == 0

  rq_fake = tmp_path / "other" / "rq_fake.json"
  rq_fake.parent.mkdir()
  rq_f = json.loads(json.dumps(rq_h))
  rq_f["specs"][0]["checks"][0]["threshold"] = 0.01
  rq_fake.write_text(json.dumps(rq_f), encoding="utf-8")
  out_fc = tmp_path / "other" / "fc"
  led_fc = tmp_path / "other" / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--profile", str(_EXAMPLES_DIR / "profile.csv"),
      "--catalog", str(_EXAMPLES_DIR / "questions_catalog.csv"),
      "--rq_specs", str(rq_fake), "--resamples", "20",
      "--out", str(out_fc), "--ledger", str(led_fc),
  ]) == 0
  assert cli.main([
      "forecast", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--profile", str(_EXAMPLES_DIR / "profile.csv"),
      "--catalog", str(_EXAMPLES_DIR / "questions_catalog.csv"),
      "--rq_specs", str(rq_fake), "--llm", "examples.offline_llm:make_backend",
      "--samples", "3", "--out", str(out_fc), "--ledger", str(led_fc),
  ]) == 0

  rc = cli.main([
      "score", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--profile", str(_EXAMPLES_DIR / "profile.csv"),
      "--catalog", str(_EXAMPLES_DIR / "questions_catalog.csv"),
      "--rq_specs", str(rq_honest), "--forecast_dir", str(out_fc),
      "--resamples", "20", "--out", str(out_honest), "--ledger", str(led_honest),
  ])
  first_line = (out_honest / "scorecard.md").read_text(encoding="utf-8").splitlines()[0]
  assert rc == 1 or first_line == "NOT PRE-REGISTERED"


def test_r2_prereg_forecast_missing_preregistered_flag_treated_as_locked(tmp_path):
  """SPEC 2: score must require forecast_summary['preregistered'] is True to keep Pre-registered: yes.

  Matters because an unlocked or API-written forecast_summary.json lacking the
  preregistered field bypasses the `is False` check and embeds under Pre-registered: yes.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]) == 0

  fc_dir = tmp_path / "fc_un"
  assert cli.main([
      "forecast", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--rq_specs", str(f["rq_specs"]), "--llm", "examples.offline_llm:make_backend",
      "--samples", "2", "--allow_unlocked", "--out", str(fc_dir), "--ledger", str(led),
  ]) == 0
  fsum_path = fc_dir / "forecast_summary.json"
  fsum = json.loads(fsum_path.read_text(encoding="utf-8"))
  fsum.pop("preregistered", None)
  fsum_path.write_text(json.dumps(fsum), encoding="utf-8")

  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--forecast_dir", str(fc_dir), "--resamples", "20",
      "--out", str(out), "--ledger", str(led),
  ])
  first_line = (out / "scorecard.md").read_text(encoding="utf-8").splitlines()[0]
  assert rc == 1 or first_line == "NOT PRE-REGISTERED"


def test_r2_prereg_truncate_shared_ledger_hidden_by_new_out_dir(tmp_path):
  """SPEC 2 & 10: truncating an eval_run from a shared ledger must be detected across sibling arm folders.

  Matters because multi-arm runs share one ledger across sibling --out directories,
  and deleting arm1's eval_run currently leaves arm2 scoring as Pre-registered: yes.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  base = tmp_path / "study_runs"
  arm1, arm2 = base / "arm1", base / "arm2"
  led = base / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(arm1), "--ledger", str(led),
  ]) == 0
  pre_score_ledger = led.read_text(encoding="utf-8")
  assert cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(arm1), "--ledger", str(led),
  ]) == 0

  # Truncate arm1's eval_run line from the shared ledger, then score into arm2.
  led.write_text(pre_score_ledger, encoding="utf-8")
  rc = cli.main([
      "score", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--lock_dir", str(arm1 / "00_locked_specs"),
      "--resamples", "20", "--out", str(arm2), "--ledger", str(led),
  ])
  assert rc == 1, "score on arm2 missed truncated eval_run recorded in sibling arm1/run_manifest.json"


def test_r2_prereg_lock_without_allow_relock_overwrites_after_eval_run(tmp_path):
  """SPEC 2: re-locking after an eval_run must be refused unless --allow_relock is passed.

  Matters because running lock again without --allow_relock silently destroys the
  original 00_locked_specs/ snapshot and lock_entry.json.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  common = [
      "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "20", "--out", str(out), "--ledger", str(led),
  ]
  assert cli.main(["lock", *common]) == 0
  orig_lock_entry = (out / "00_locked_specs" / "lock_entry.json").read_text(encoding="utf-8")
  assert cli.main(["score", *common]) == 0

  rq_obj = json.loads(f["rq_specs"].read_text(encoding="utf-8"))
  rq_obj["specs"][0]["checks"][0]["threshold"] = 0.05
  f["rq_specs"].write_text(json.dumps(rq_obj), encoding="utf-8")

  rc = cli.main(["lock", *common])
  assert rc == 1, "lock succeeded after eval_run without --allow_relock"
  assert (out / "00_locked_specs" / "lock_entry.json").read_text(encoding="utf-8") == orig_lock_entry


def test_r2_coding_side_labels_bypass_neutrality_regex(tmp_path):
  """SPEC 4 & 10: side-identifying terms like gpt/ground_truth must be refused by code and flagged by check.

  Matters because coding._SIDE_LABEL_RE and prereg._NON_NEUTRAL_RE have drifted:
  code sends 'GPT' and 'ground_truth' straight into coder prompts, while check
  silently passes 'people's side' wording that code later refuses.
  """
  preds, profile = synth.make_study(seed=0, n_users=10, twin="noisy")
  cs_leak = {
      "rqs": [{
          "study_id": "s1",
          "rq_id": "rq12",
          "research_question": "Do GPT answers match ground_truth on the editor?",
          "linked_items": [synth.Q_WHY],
          "variables": [{
              "name": "stance",
              "coding_question": "Does this real respondent answer like the editor?",
              "categories": synth.STANCES,
              "multi": False,
          }],
      }]
  }
  with pytest.raises(ValueError, match="side label"):
    coding.run_coding(preds, specs.load_coding_specs(cs_leak), llm.FunctionBackend(synth.keyword_coder))

  cs_check = {
      "rqs": [{
          "study_id": "s1",
          "rq_id": "rq12",
          "research_question": "Compare people's side answers on the editor.",
          "linked_items": [synth.Q_WHY],
          "variables": [{
              "name": "stance",
              "coding_question": "What stance does the answer take?",
              "categories": synth.STANCES,
              "multi": False,
          }],
      }]
  }
  cs_path = tmp_path / "people_side.json"
  cs_path.write_text(json.dumps(cs_check), encoding="utf-8")
  rep = prereg.check_inputs(preds, coding_spec_path=str(cs_path), profile=profile)
  assert any("non-neutral" in m.lower() for m in rep.errors + rep.warnings)


def test_r2_coding_retry_splits_inside_respondent_answer_delimiter():
  """SPEC 4: retry correction notes must be placed before the answer block, never inside respondent text.

  Matters because rpartition finds the last '\\nANSWER:\\n', so a respondent answer
  containing that delimiter gets split across the prompt header and retry notice.
  """
  answer_text = "First part\nANSWER:\nSecond part love it"
  preds = pd.DataFrame([{
      "user_id": "u1", "study_id": "s1", "data_description": synth.Q_WHY,
      "ground_truth_point": answer_text, "predicted_response_text": "",
  }])
  cs = specs.load_coding_specs(synth.coding_spec())
  prompts_seen: list[str] = []

  def flaky(prompt: str, system: str | None) -> dict:
    prompts_seen.append(prompt)
    if len(prompts_seen) == 1:
      return {"label": "INVALID_CAT", "evidence": ""}
    return {"label": "Positive", "evidence": "love"}

  coding.run_coding(preds, cs, llm.FunctionBackend(flaky))
  assert len(prompts_seen) == 2
  retry_prompt = prompts_seen[1]
  assert retry_prompt.count("\nANSWER:\n") == 1
  header, _, body = retry_prompt.partition("\nANSWER:\n")
  assert "Correction (retry 1)" in header
  assert body == "First part\nANSWER :\nSecond part love it"


def test_r2_cli_forecast_unknown_item_crashes_with_keyerror(tmp_path):
  """SPEC 6 & 8: forecast with an unknown item ref must exit cleanly instead of raising a raw KeyError.

  Matters because cli.main no longer catches KeyError, so a typo in rq_specs.json
  aborts forecast with an unhandled traceback instead of exit code 1 or 2.
  """
  unk_rq = tmp_path / "unk_rq.json"
  unk_rq.write_text(json.dumps({
      "specs": [{
          "study_id": "s1", "rq_id": "rq_unk",
          "checks": [{"type": "threshold", "stat": {"item": "NO_SUCH_ITEM", "mean": True}, "threshold": 3.0}],
      }]
  }), encoding="utf-8")
  rc = cli.main([
      "forecast", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--rq_specs", str(unk_rq), "--llm", "examples.offline_llm:make_backend",
      "--samples", "2", "--allow_unlocked", "--out", str(tmp_path / "fc_unk"),
  ])
  assert rc in (1, 2)


def test_r2_cli_null_spec_fields_crash_with_typeerror(tmp_path):
  """SPEC 1.5, 1.6 & 8: JSON null for checks/variables/rqs must yield ValueError (exit 2), not TypeError.

  Matters because mutated JSON specs with null arrays bypass cli.main's ValueError
  handler and crash lock, code, and check with raw tracebacks.
  """
  base_rq = json.loads((_EXAMPLES_DIR / "rq_specs.json").read_text(encoding="utf-8"))
  null_checks_rq = tmp_path / "null_checks.json"
  null_checks_rq.write_text(
      json.dumps({"specs": [{**base_rq["specs"][0], "checks": None}]}),
      encoding="utf-8",
  )
  rc_lock = cli.main([
      "lock", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--rq_specs", str(null_checks_rq), "--out", str(tmp_path / "o_lock"),
  ])
  assert rc_lock == 2

  null_vars_cs = tmp_path / "null_vars.json"
  null_vars_cs.write_text(
      json.dumps({"rqs": [{"study_id": "s1", "rq_id": "rq1", "linked_items": ["x"], "variables": None}]}),
      encoding="utf-8",
  )
  rc_code = cli.main([
      "code", "--predictions", str(_EXAMPLES_DIR / "predictions.csv"),
      "--coding_spec", str(null_vars_cs), "--llm", "examples.offline_llm:make_backend",
      "--out", str(tmp_path / "o_code"),
  ])
  assert rc_code == 2


def test_r2_cli_corrupt_lock_artifacts_crash_status_and_score(tmp_path):
  """SPEC 2 & 8: corrupt or non-object JSON in lock/manifest/forecast artifacts must be reported, not crash.

  Matters because hashes.json='[]' or forecast_summary.json='[]' raises raw
  AttributeError, and corrupt 00_locked_specs/rq_specs.json aborts status with exit 2.
  """
  f = _write_study_files(tmp_path, rq_ids=("rq1",))
  out = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(f["preds"]), "--profile", str(f["profile"]),
      "--catalog", str(f["catalog"]), "--rq_specs", str(f["rq_specs"]),
      "--resamples", "10", "--out", str(out), "--ledger", str(led),
  ]) == 0

  (out / "00_locked_specs" / "hashes.json").write_text("[]", encoding="utf-8")
  assert cli.main(["status", "--out", str(out), "--ledger", str(led)]) == 0

  fc_bad = tmp_path / "fc_bad"
  fc_bad.mkdir()
  (fc_bad / "forecast_summary.json").write_text("[]", encoding="utf-8")
  rc_score = cli.main([
      "score", "--predictions", str(f["preds"]), "--forecast_dir", str(fc_bad),
      "--allow_unlocked", "--resamples", "10", "--out", str(tmp_path / "o_sc"),
  ])
  assert rc_score == 2


def test_r2_leaks_scanner_misses_large_json_ndjson_svg_and_internal_paths(tmp_path):
  """SPEC 11: check_leaks.py must catch >20 KB JSON/NDJSON data files, SVG leaks, and internal paths/hosts.

  Matters because examples/*.json, .ndjson tables (supported by read_table), and
  .svg figures bypass size or regex checks in tools/check_leaks.py today.
  """
  scanner = _REPO_ROOT / "tools" / "check_leaks.py"
  # Construct synthetic leak strings dynamically so this test file stays leak-free.
  internal_host = "devbox.c." + "googlers" + ".com"
  internal_path = "/" + "google" + "/src/cloud/demo/ws/file.py"
  internal_tag = "in" + "ternal-only"
  cases = {
      "examples/big_data.json": json.dumps([{"u": f"u{i}", "v": "x" * 100} for i in range(300)]),
      "examples/big_data.ndjson": "\n".join(json.dumps({"u": f"u{i}", "v": "x" * 100}) for i in range(300)) + "\n",
      "examples/figure.svg": f"<svg><text>{internal_tag}</text></svg>",
      "examples/host_leak.json": json.dumps({"host": internal_host, "path": internal_path}),
  }
  missed: list[str] = []
  for idx, (rel, content) in enumerate(cases.items()):
    repo = tmp_path / f"repo_{idx}"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", rel], cwd=repo, check=True)
    proc = subprocess.run(
        [sys.executable, str(scanner), str(repo)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode == 0:
      missed.append(rel)
  assert not missed, f"check_leaks.py missed leaks in: {missed}"


def test_r2_docs_quickstart_and_references_drift_from_code(tmp_path):
  """SPEC 2, 6 & 8: README quickstart and reference docs must match v1 CLI flags and output formats.

  Matters because users following README/reference docs hit ModuleNotFoundError on
  examples/offline_llm:make_backend, unknown-flag errors on --iteration_policy,
  overwritten score run_manifest.json, or wrong frozen_ceilings.json schemas.
  """
  readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
  assert "examples/offline_llm:make_backend" not in readme

  schemas_doc = (
      _REPO_ROOT / "skills" / "synthetic-respondent-eval" / "references" / "schemas_and_check_dsl.md"
  ).read_text(encoding="utf-8")
  assert "--iteration_policy" not in schemas_doc

  dict_doc = (
      _REPO_ROOT / "skills" / "synthetic-respondent-eval" / "references" / "output_csv_dictionary.md"
  ).read_text(encoding="utf-8")
  assert "Map of `<study_id>/<rq_id>`" not in dict_doc
  assert "lock_entry.json" in dict_doc

  qs_match = re.search(
      r"<!--\s*quickstart:start\s*-->\s*```bash\n(.*?)```\s*<!--\s*quickstart:end\s*-->",
      readme, re.DOTALL,
  )
  assert qs_match is not None
  repo_copy = tmp_path / "repo"
  shutil.copytree(_EXAMPLES_DIR, repo_copy / "examples")
  shutil.copytree(_REPO_ROOT / "src", repo_copy / "src")
  bin_dir = tmp_path / "bin"
  bin_dir.mkdir()
  shim = bin_dir / "synthetic-respondent-eval"
  shim.write_text(
      "#!/usr/bin/env bash\n"
      f"PYTHONPATH=\"src:${{PYTHONPATH:-.}}\" exec {shlex.quote(sys.executable)} -m synthetic_respondent_eval.cli \"$@\"\n",
      encoding="utf-8",
  )
  shim.chmod(0o755)
  env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
  proc = subprocess.run(
      ["bash", "-euo", "pipefail", "-c", qs_match.group(1)],
      cwd=repo_copy, env=env, capture_output=True, text=True, check=False,
  )
  assert proc.returncode == 0
  manifest = json.loads((repo_copy / "eval_out" / "run1" / "run_manifest.json").read_text(encoding="utf-8"))
  assert "counts" in manifest, "quickstart forecast overwrote score's run_manifest.json"



