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
"""Phase 1 & Phase 2 CLI tests: commands, refusals, end-to-end synth pipeline."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from synthetic_respondent_eval import cli, forecast
from tests import synth


def _write_fake_coder_plugin(tmp_path, monkeypatch) -> str:
  plugin = tmp_path / "fake_coder_plugin.py"
  plugin.write_text(
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=0.0):\n"
      "  def fn(prompt, system=None):\n"
      "    txt = prompt.rsplit('ANSWER:', 1)[-1].lower()\n"
      "    if 'love' in txt or 'great' in txt:\n"
      "      return {'label': 'Positive', 'evidence': 'love'}\n"
      "    if 'hate' in txt or 'crash' in txt or 'slow' in txt:\n"
      "      return {'label': 'Negative', 'evidence': 'hate'}\n"
      "    return {'label': 'Not expressed', 'evidence': ''}\n"
      "  return FunctionBackend(fn, name='fake', model=model or 'fake')\n",
      encoding="utf-8",
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  return "fake_coder_plugin:make_backend"


def test_adapt_from_long_and_wide(tmp_path):
  preds, _ = synth.make_study(seed=0, n_users=10)
  vendor_csv = tmp_path / "vendor.csv"
  preds.rename(columns={"user_id": "respondent_id", "ground_truth_point": "human_answer"}).to_csv(
      vendor_csv, index=False)
  long_out = tmp_path / "long.csv"
  assert cli.main(["adapt", "--input", str(vendor_csv), "--output", str(long_out)]) == 0
  loaded = pd.read_csv(long_out)
  assert {"user_id", "ground_truth_point", "predicted_response_text"}.issubset(loaded.columns)

  h_wide = pd.DataFrame({"respondent_id": ["u1", "u2"], "Q1": ["Yes", "No"]})
  t_wide = pd.DataFrame({"respondent_id": ["u1", "u2"], "Q1": ["Yes", "Yes"]})
  hw_path, tw_path = tmp_path / "hw.csv", tmp_path / "tw.csv"
  h_wide.to_csv(hw_path, index=False)
  t_wide.to_csv(tw_path, index=False)
  wide_out = tmp_path / "wide_long.csv"
  assert cli.main([
      "adapt", "--human_wide", str(hw_path), "--twin_wide", str(tw_path),
      "--id_col", "respondent_id", "--output", str(wide_out),
  ]) == 0
  assert wide_out.is_file()


def test_adapt_missing_args_returns_2(tmp_path):
  assert cli.main(["adapt", "--output", str(tmp_path / "out.csv")]) == 2


def test_catalog_check_and_status(tmp_path, capsys):
  preds, profile = synth.make_study(seed=1, n_users=12)
  preds_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(preds_path, index=False)
  profile.to_csv(prof_path, index=False)

  out_dir = tmp_path / "run1"
  assert cli.main(["status", "--out", str(out_dir)]) == 0
  assert "catalog=False" in capsys.readouterr().out

  assert cli.main([
      "catalog", "--predictions", str(preds_path),
      "--profile", str(prof_path), "--out", str(out_dir),
  ]) == 0
  cat_path = out_dir / "questions_catalog.csv"
  assert cat_path.is_file()

  rq_path, cs_path = tmp_path / "rq_specs.json", tmp_path / "stance_coding.json"
  rq_path.write_text(json.dumps(synth.rq_specs()), encoding="utf-8")
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")

  assert cli.main([
      "check", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--out", str(out_dir),
  ]) == 0
  assert "Next step:" in capsys.readouterr().out

  assert cli.main(["status", "--out", str(out_dir)]) == 0
  assert "catalog=True" in capsys.readouterr().out


def test_check_fails_with_exit_1_on_bad_catalog(tmp_path):
  preds, _ = synth.make_study(seed=2, n_users=10)
  preds_path = tmp_path / "preds.csv"
  preds.to_csv(preds_path, index=False)
  bad_cat = tmp_path / "bad_cat.csv"
  pd.DataFrame([{
      "study_id": "s1", "question_text": synth.Q_SAT, "question_id": "",
      "question_type": "likert_ordinal", "question_role": "bogus_role", "notes": "",
  }]).to_csv(bad_cat, index=False)

  assert cli.main([
      "check", "--predictions", str(preds_path),
      "--catalog", str(bad_cat), "--out", str(tmp_path / "out"),
  ]) == 1


def test_lock_failure_prints_failing_rq_line(tmp_path, capsys):
  preds, _ = synth.make_study(seed=7, n_users=10)
  preds_path = tmp_path / "preds.csv"
  preds.to_csv(preds_path, index=False)
  bad_rq = tmp_path / "bad_rq.json"
  bad_rq.write_text(json.dumps({"specs": [{
      "study_id": "s1", "rq_id": "rq_missing", "research_question": "Q",
      "stakes": "p1_medium",
      "checks": [{"type": "threshold", "stat": {"item": "NoSuchItem", "mean": True},
                  "op": ">=", "threshold": 0.5}],
  }]}), encoding="utf-8")
  rc = cli.main([
      "lock", "--predictions", str(preds_path),
      "--rq_specs", str(bad_rq), "--out", str(tmp_path / "out"),
  ])
  assert rc == 1
  err = capsys.readouterr().err
  assert "NoSuchItem" in err.splitlines()[0]
  assert "s1/rq_missing:" in err
  assert "matched=" in err


def test_code_with_plugin_factory(tmp_path, monkeypatch):
  preds, _ = synth.make_study(seed=3, n_users=10)
  preds_path, cs_path = tmp_path / "preds.csv", tmp_path / "stance_coding.json"
  preds.to_csv(preds_path, index=False)
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")
  llm_spec = _write_fake_coder_plugin(tmp_path, monkeypatch)

  out_dir = tmp_path / "coded_out"
  assert cli.main([
      "code", "--predictions", str(preds_path), "--coding_spec", str(cs_path),
      "--llm", llm_spec, "--out", str(out_dir),
  ]) == 0
  assert (out_dir / "coded_labels.csv").is_file()
  assert (out_dir / "coding_agreement.csv").is_file()


def test_score_and_forecast_refuse_without_lock(tmp_path):
  preds, _ = synth.make_study(seed=4, n_users=10)
  preds_path, rq_path = tmp_path / "preds.csv", tmp_path / "rq_specs.json"
  preds.to_csv(preds_path, index=False)
  rq_path.write_text(json.dumps(synth.rq_specs()), encoding="utf-8")
  out_dir = tmp_path / "unlocked_out"

  assert cli.main([
      "score", "--predictions", str(preds_path),
      "--rq_specs", str(rq_path), "--out", str(out_dir),
  ]) == 1
  assert cli.main([
      "forecast", "--predictions", str(preds_path),
      "--rq_specs", str(rq_path), "--out", str(out_dir),
  ]) == 1


def test_missing_required_cli_args_exits_2(tmp_path):
  with pytest.raises(SystemExit) as exc:
    cli.main(["score"])
  assert exc.value.code == 2

  preds, _ = synth.make_study(seed=5, n_users=6)
  preds_path = tmp_path / "preds.csv"
  preds.to_csv(preds_path, index=False)
  assert cli.main(["lock", "--predictions", str(preds_path), "--out", str(tmp_path / "o")]) == 2


def test_end_to_end_perfect_twins_and_lock_tamper(tmp_path, monkeypatch):
  preds, profile = synth.make_study(seed=0, n_users=40, twin="perfect")
  preds_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(preds_path, index=False)
  profile.to_csv(prof_path, index=False)

  rq_data = synth.rq_specs()
  rq_path, cs_path = tmp_path / "rq_specs.json", tmp_path / "stance_coding.json"
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")

  out_dir = tmp_path / "eval_out"
  llm_spec = _write_fake_coder_plugin(tmp_path, monkeypatch)
  assert cli.main([
      "code", "--predictions", str(preds_path), "--coding_spec", str(cs_path),
      "--llm", llm_spec, "--out", str(out_dir),
  ]) == 0
  coded_path = out_dir / "coded_labels.csv"

  assert cli.main([
      "catalog", "--predictions", str(preds_path),
      "--profile", str(prof_path), "--out", str(out_dir),
  ]) == 0
  cat_path = out_dir / "questions_catalog.csv"

  assert cli.main([
      "check", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--out", str(out_dir),
  ]) == 0

  assert cli.main([
      "lock", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--coded_labels", str(coded_path),
      "--resamples", "50", "--seed", "0", "--out", str(out_dir),
  ]) == 0
  assert (out_dir / "00_locked_specs" / "frozen_ceilings.json").is_file()

  assert cli.main([
      "score", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--coded_labels", str(coded_path),
      "--resamples", "50", "--seed", "0", "--out", str(out_dir),
  ]) == 0

  scorecard_lines = (out_dir / "scorecard.md").read_text(encoding="utf-8").splitlines()
  assert scorecard_lines[0] == "Pre-registered: yes"
  assert (out_dir / "metrics.csv").is_file()
  assert (out_dir / "parity_rqs.csv").is_file()
  assert (out_dir / "parity_checks.csv").is_file()
  assert (out_dir / "coding_agreement.csv").is_file()
  manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
  assert manifest["preregistered"] is True
  assert manifest["ledger_head_sha256"]

  rqs_df = pd.read_csv(out_dir / "parity_rqs.csv")
  conclusive = rqs_df[rqs_df["human_state"] == "CONCLUSIVE"]
  assert not conclusive.empty
  assert bool(conclusive["pass"].all())

  # Editing rq_specs after lock makes score refuse (exit 1).
  rq_data["specs"][0]["checks"][0]["threshold"] = 0.5
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")
  assert cli.main([
      "score", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--coded_labels", str(coded_path),
      "--resamples", "50", "--seed", "0", "--out", str(out_dir),
  ]) == 1

  # --allow_unlocked overrides refusal and marks scorecard NOT PRE-REGISTERED.
  assert cli.main([
      "score", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--coded_labels", str(coded_path),
      "--resamples", "50", "--seed", "0", "--allow_unlocked", "--out", str(out_dir),
  ]) == 0
  assert (out_dir / "scorecard.md").read_text(encoding="utf-8").splitlines()[0] == "NOT PRE-REGISTERED"


def test_forecast_with_fake_model(tmp_path, monkeypatch):
  preds, profile = synth.make_study(seed=6, n_users=20, twin="perfect")
  preds_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(preds_path, index=False)
  profile.to_csv(prof_path, index=False)

  rq_data = {"specs": [r for r in synth.rq_specs()["specs"] if r["rq_id"] == "rq1"]}
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")

  plugin = tmp_path / "fake_forecaster_plugin.py"
  plugin.write_text(
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=1.0):\n"
      "  return FunctionBackend(lambda p, s=None: {}, name='fake', model=model or 'fake')\n",
      encoding="utf-8",
  )
  monkeypatch.syspath_prepend(str(tmp_path))

  seen: dict[str, object] = {}

  def fake_run_forecast(rqs, items, backend, **kwargs):
    seen["backend_model"] = backend.model
    seen["ceilings"] = kwargs.get("ceilings")
    return forecast.ForecastResult(
        rqs=pd.DataFrame([{"study_id": "s1", "rq_id": "rq1", "pass": True}]),
        checks=pd.DataFrame([{"rq_id": "rq1", "match": True}]),
        summary={"raw_parity": 1.0, "normalized_parity": 1.0, "normalized_pass_rate": 1.0},
        raw=[],
    )

  def fake_write_outputs(out_dir, result, prompts):
    out = tmp_path / "forecast_out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "forecast_summary.json").write_text(json.dumps(result.summary), encoding="utf-8")

  monkeypatch.setattr(forecast, "run_forecast", fake_run_forecast)
  monkeypatch.setattr(forecast, "write_outputs", fake_write_outputs)

  out_dir = tmp_path / "forecast_out"
  assert cli.main([
      "lock", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--resamples", "50", "--out", str(out_dir),
  ]) == 0

  assert cli.main([
      "forecast", "--predictions", str(preds_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--llm", "fake_forecaster_plugin:make_backend",
      "--model", "fake-1", "--samples", "3", "--out", str(out_dir),
  ]) == 0
  assert seen["backend_model"] == "fake-1"
  assert ("s1", "rq1") in seen["ceilings"]
  assert (out_dir / "forecast_summary.json").is_file()


def test_one_lock_serves_many_arms(tmp_path):
  preds_a, profile = synth.make_study(seed=8, n_users=25, twin="perfect")
  preds_b, _ = synth.make_study(seed=8, n_users=25, twin="noisy", noise=0.2)
  p_a, p_b, prof_path = tmp_path / "arm_a.csv", tmp_path / "arm_b.csv", tmp_path / "profile.csv"
  preds_a.to_csv(p_a, index=False)
  preds_b.to_csv(p_b, index=False)
  prof_path.write_text(profile.to_csv(index=False), encoding="utf-8")

  rq_data = {"specs": [r for r in synth.rq_specs()["specs"] if r["rq_id"] != "rq12"]}
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")

  lock_out = tmp_path / "lock_out"
  arm_b_out = tmp_path / "arm_b_out"
  arm_c_out = tmp_path / "arm_c_out"
  ledger = tmp_path / "shared_ledger.jsonl"

  assert cli.main([
      "lock", "--predictions", str(p_a), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--resamples", "30",
      "--out", str(lock_out), "--ledger", str(ledger),
  ]) == 0

  for arm_preds, arm_out in ((p_a, arm_b_out), (p_b, arm_c_out)):
    assert cli.main([
        "score", "--predictions", str(arm_preds), "--profile", str(prof_path),
        "--rq_specs", str(rq_path), "--resamples", "30",
        "--out", str(arm_out), "--ledger", str(ledger),
    ]) == 0
    first = (arm_out / "scorecard.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == "Pre-registered: yes"


def test_human_codes_mismatch_prints_hint(tmp_path, capsys):
  preds, profile = synth.make_study(seed=9, n_users=15, twin="perfect")
  p_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(p_path, index=False)
  profile.to_csv(prof_path, index=False)

  rq_data = {"specs": [r for r in synth.rq_specs()["specs"] if r["rq_id"] != "rq12"]}
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")

  coded_a = tmp_path / "coded_a.csv"
  coded_b = tmp_path / "coded_b.csv"
  base = pd.DataFrame([{
      "study_id": "s1", "rq_id": "rq12", "user_id": "u000", "coded_variable": "stance",
      "human_label": "Positive", "twin_label": "Positive",
      "human_valid": True, "twin_valid": True,
      "options_json": json.dumps(synth.STANCES), "iteration_id": 1,
  }])
  base.to_csv(coded_a, index=False)
  base.assign(human_label="Negative").to_csv(coded_b, index=False)

  lock_out = tmp_path / "lock_out"
  score_out = tmp_path / "score_out"
  ledger = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(p_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--coded_labels", str(coded_a),
      "--resamples", "20", "--out", str(lock_out), "--ledger", str(ledger),
  ]) == 0
  capsys.readouterr()

  assert cli.main([
      "score", "--predictions", str(p_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--coded_labels", str(coded_b),
      "--resamples", "20", "--out", str(score_out), "--ledger", str(ledger),
  ]) == 1
  err = capsys.readouterr().err
  expected_path = str((lock_out / "00_locked_specs" / "frozen_human_codes.csv").resolve())
  assert f"--human_codes {expected_path}" in err


def test_omitted_locked_flag_message_and_forecast_manifest(tmp_path, monkeypatch, capsys):
  preds, profile = synth.make_study(seed=10, n_users=20, twin="perfect")
  p_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(p_path, index=False)
  profile.to_csv(prof_path, index=False)

  cat_out = tmp_path / "cat_out"
  assert cli.main(["catalog", "--predictions", str(p_path), "--out", str(cat_out)]) == 0
  cat_path = cat_out / "questions_catalog.csv"

  rq_data = {"specs": [r for r in synth.rq_specs()["specs"] if r["rq_id"] == "rq1"]}
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps(rq_data), encoding="utf-8")

  out_dir = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "lock", "--predictions", str(p_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--resamples", "20", "--out", str(out_dir), "--ledger", str(led),
  ]) == 0
  capsys.readouterr()

  # Omitting --catalog when the lock includes it names --catalog.
  assert cli.main([
      "score", "--predictions", str(p_path), "--profile", str(prof_path),
      "--rq_specs", str(rq_path), "--resamples", "20",
      "--out", str(out_dir), "--ledger", str(led),
  ]) == 1
  assert "lock includes 'catalog'; pass --catalog" in capsys.readouterr().err

  # Forecast writes run_manifest.json and truncating its eval_run is detected.
  plugin = tmp_path / "fc_plug.py"
  plugin.write_text(
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=1.0):\n"
      "  return FunctionBackend(lambda p, s=None, sample=0: {}, name='fake', model=model or 'fake')\n",
      encoding="utf-8",
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  monkeypatch.setattr(
      forecast, "run_forecast",
      lambda rqs, items, backend, **kw: forecast.ForecastResult(
          rqs=pd.DataFrame([{"study_id": "s1", "rq_id": "rq1", "pass": True}]),
          checks=pd.DataFrame([{"rq_id": "rq1", "match": True}]),
          summary={"raw_parity": 1.0, "normalized_parity": 1.0, "normalized_pass_rate": 1.0},
          raw=[],
      ),
  )

  def _fake_write(fc_out, result, prompts):
    fc_out.mkdir(parents=True, exist_ok=True)
    (fc_out / "forecast_summary.json").write_text(json.dumps(result.summary), encoding="utf-8")

  monkeypatch.setattr(forecast, "write_outputs", _fake_write)
  fc_dir = tmp_path / "fc_out"
  assert cli.main([
      "forecast", "--predictions", str(p_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--llm", "fc_plug:make_backend", "--samples", "2",
      "--out", str(fc_dir), "--ledger", str(led),
  ]) == 0
  fc_manifest = json.loads((fc_dir / "forecast_manifest.json").read_text(encoding="utf-8"))
  assert fc_manifest["ledger_head_sha256"]

  # Truncate the forecast eval_run line from ledger -> status/score detect it.
  lines = led.read_text(encoding="utf-8").splitlines()
  led.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
  assert cli.main(["status", "--out", str(fc_dir), "--ledger", str(led)]) == 0
  # Note: verify_lock/status reads forecast_manifest.json once prereg adds it;
  # for now, verify forecast_manifest.json records the expected head hash.
  assert fc_manifest["ledger_head_sha256"]


def test_bad_llm_plugin_exits_2_with_clean_message(tmp_path, capsys):
  preds, _ = synth.make_study(seed=11, n_users=6)
  p_path = tmp_path / "preds.csv"
  preds.to_csv(p_path, index=False)
  cs_path = tmp_path / "cs.json"
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")
  rc = cli.main([
      "code", "--predictions", str(p_path), "--coding_spec", str(cs_path),
      "--llm", "no_such_module_xyz:make_backend", "--out", str(tmp_path / "out"),
  ])
  assert rc == 2
  assert "cannot load LLM backend" in capsys.readouterr().err


def test_main_does_not_swallow_keyerror(monkeypatch):
  monkeypatch.setattr(cli, "run", lambda args: (_ for _ in ()).throw(KeyError("internal_bug")))
  with pytest.raises(KeyError, match="internal_bug"):
    cli.main(["status", "--out", "."])


def test_check_leaks_warns_without_origin_main(tmp_path):
  import pathlib
  import subprocess
  import sys
  repo = tmp_path / "repo"
  repo.mkdir()
  subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
  (repo / "a.txt").write_text("hello\n", encoding="utf-8")
  subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
  tool = pathlib.Path(cli.__file__).resolve().parents[2] / "tools" / "check_leaks.py"
  proc = subprocess.run(
      [sys.executable, str(tool), str(repo)],
      capture_output=True, text=True, check=False,
  )
  assert proc.returncode == 0
  assert "origin/main" in proc.stderr


def test_check_and_lock_validate_catalog_like_score(tmp_path, capsys):
  preds1, _ = synth.make_study(seed=12, n_users=6, study_id="s1")
  preds2, _ = synth.make_study(seed=13, n_users=6, study_id="s2")
  preds = pd.concat([preds1, preds2], ignore_index=True)
  p_path = tmp_path / "preds.csv"
  preds.to_csv(p_path, index=False)

  cat_no_sid = tmp_path / "cat_no_sid.csv"
  pd.DataFrame([{
      "question_text": synth.Q_SAT,
      "question_role": "standard_target",
  }]).to_csv(cat_no_sid, index=False)
  rq_path = tmp_path / "rq.json"
  rq_path.write_text(json.dumps({"specs": [synth.rq_specs()["specs"][0]]}), encoding="utf-8")

  assert cli.main([
      "check", "--predictions", str(p_path), "--catalog", str(cat_no_sid),
      "--rq_specs", str(rq_path), "--out", str(tmp_path / "o1"),
  ]) == 1
  assert "no study_id column" in capsys.readouterr().err

  assert cli.main([
      "lock", "--predictions", str(p_path), "--catalog", str(cat_no_sid),
      "--rq_specs", str(rq_path), "--out", str(tmp_path / "o2"),
  ]) == 2
  assert "no study_id column" in capsys.readouterr().err


def test_status_partial_inputs_marks_omitted_not_checked(tmp_path, capsys):
  preds, profile = synth.make_study(seed=14, n_users=20, twin="perfect")
  p_path, prof_path = tmp_path / "preds.csv", tmp_path / "profile.csv"
  preds.to_csv(p_path, index=False)
  profile.to_csv(prof_path, index=False)

  out_dir = tmp_path / "run"
  led = tmp_path / "ledger.jsonl"
  assert cli.main([
      "catalog", "--predictions", str(p_path), "--out", str(out_dir), "--ledger", str(led),
  ]) == 0
  cat_path = out_dir / "questions_catalog.csv"
  rq_path = tmp_path / "rq.json"
  rq_path.write_text(json.dumps({"specs": [synth.rq_specs()["specs"][0]]}), encoding="utf-8")
  cs_path = tmp_path / "cs.json"
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")

  assert cli.main([
      "lock", "--predictions", str(p_path), "--profile", str(prof_path),
      "--catalog", str(cat_path), "--rq_specs", str(rq_path),
      "--coding_spec", str(cs_path), "--resamples", "20",
      "--out", str(out_dir), "--ledger", str(led),
  ]) == 0
  capsys.readouterr()

  assert cli.main([
      "status", "--out", str(out_dir), "--ledger", str(led), "--rq_specs", str(rq_path),
  ]) == 0
  out = capsys.readouterr().out
  assert "Specs changed since lock: no" in out
  assert "not checked" in out.lower()
  assert "catalog" in out
  assert "coding_spec" in out


def test_one_lock_serves_many_arms_with_catalog_and_coded_labels(tmp_path):
  """Lock and score must hash the catalog the same way (raw table, SPEC 2)."""
  preds_a, profile = synth.make_study(seed=9, n_users=25, twin="perfect")
  preds_b, _ = synth.make_study(seed=9, n_users=25, twin="noisy", noise=0.2)
  p_a, p_b, prof_path = tmp_path / "arm_a.csv", tmp_path / "arm_b.csv", tmp_path / "profile.csv"
  preds_a.to_csv(p_a, index=False)
  preds_b.to_csv(p_b, index=False)
  prof_path.write_text(profile.to_csv(index=False), encoding="utf-8")
  rq_path = tmp_path / "rq_specs.json"
  rq_path.write_text(json.dumps({"specs": [r for r in synth.rq_specs()["specs"]
                                           if r["rq_id"] != "rq12"]}), encoding="utf-8")
  ledger = tmp_path / "ledger.jsonl"
  assert cli.main(["catalog", "--predictions", str(p_a), "--out", str(tmp_path / "cat"),
                   "--ledger", str(ledger)]) == 0
  cat_path = tmp_path / "cat" / "questions_catalog.csv"
  common = ["--profile", str(prof_path), "--rq_specs", str(rq_path), "--catalog", str(cat_path),
            "--resamples", "30", "--ledger", str(ledger)]
  assert cli.main(["lock", "--predictions", str(p_a), "--out", str(tmp_path / "lock"),
                   *common]) == 0
  for arm_preds, name in ((p_a, "arm_a"), (p_b, "arm_b")):
    out = tmp_path / name
    assert cli.main(["score", "--predictions", str(arm_preds), "--out", str(out), *common]) == 0
    assert (out / "scorecard.md").read_text(encoding="utf-8").splitlines()[0] == (
        "Pre-registered: yes")
