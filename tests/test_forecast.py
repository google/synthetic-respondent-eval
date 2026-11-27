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
"""Tests for the zero-shot forecaster (SPEC section 6)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import data as data_lib
from synthetic_respondent_eval import forecast as fc
from synthetic_respondent_eval import llm as llm_lib
from synthetic_respondent_eval import parity
from synthetic_respondent_eval import specs as specs_lib


def _items_from_study(twin: str = "noisy"):
  preds, profile = synth.make_study(seed=0, n_users=40, twin=twin)
  norm = data_lib.normalize_predictions(preds)
  items = data_lib.encode_items(norm)
  rqs = specs_lib.load_rq_specs(synth.rq_specs())
  return items, {it.key: it for it in items}, profile, rqs


def _fill_template(prompt: str, filler) -> dict:
  raw = prompt.rsplit("RESPONSE TEMPLATE:", 1)[1].strip()
  tmpl = json.loads(raw)
  out = {}
  for t_key, entries in tmpl.items():
    opts = [e["option"] for e in entries]
    pcts = filler(t_key, opts)
    out[t_key] = [{"option": o, "percent": p} for o, p in zip(opts, pcts, strict=True)]
  return out


def test_build_prompt_sections_and_template():
  _, items_map, _, _ = _items_from_study()
  seg = specs_lib.SegmentSpec(
      item=synth.Q_REGION, group_a=("North",), group_b=("South",), study_id="Profile")
  rq = specs_lib.load_rq_specs(synth.rq_specs())[0]
  targets = [
      (f"{synth.Q_SAT}", synth.Q_SAT, None, None),
      (f"{synth.Q_SAT}|seg=A", synth.Q_SAT, seg, "A"),
      (f"{synth.Q_FEAT}", synth.Q_FEAT, None, None),
  ]
  prompt = fc.build_prompt(
      rq, targets, items_map,
      panel_description="Adults aged 18+.",
      study_name="Example Study",
      study_design="Cross-sectional survey.",
  )
  assert "PANEL\nAdults aged 18+." in prompt
  assert "TARGET SURVEY\nExample Study: Cross-sectional survey." in prompt
  assert "TASK" in prompt
  assert "Everyone in the panel." in prompt
  assert f'Only respondents whose answer to "{synth.Q_REGION}" is one of: North.' in prompt
  assert "sum to 100" in prompt
  assert "need not sum to 100" in prompt
  for opt in synth.LIKERT + synth.FEATURES:
    assert opt in prompt
  # No respondent ids leaked into prompt
  assert "u000" not in prompt
  assert "u039" not in prompt

  tmpl = json.loads(prompt.rsplit("RESPONSE TEMPLATE:", 1)[1])
  assert set(tmpl) == {t[0] for t in targets}
  assert tmpl[synth.Q_SAT] == [{"option": o, "percent": None} for o in synth.LIKERT]
  assert tmpl[synth.Q_FEAT] == [{"option": o, "percent": None} for o in synth.FEATURES]


def test_parse_sample_renormalization_and_multiselect():
  _, items_map, _, _ = _items_from_study()
  targets = [
      ("sat", synth.Q_SAT, None, None),
      ("feat", synth.Q_FEAT, None, None),
  ]
  resp = {
      "sat": [{"option": o, "percent": p} for o, p in zip(synth.LIKERT, [10, 10, 20, 20, 20], strict=True)],
      "feat": [{"option": o, "percent": p} for o, p in zip(synth.FEATURES, [80, 60, 50, 50], strict=True)],
  }
  parsed = fc.parse_sample(resp, targets, items_map)
  assert np.isclose(parsed["sat"].sum(), 1.0)
  assert np.allclose(parsed["sat"], [0.125, 0.125, 0.25, 0.25, 0.25])
  # Multi-select percentages become independent rates (sum > 100 allowed)
  assert np.allclose(parsed["feat"], [0.8, 0.6, 0.5, 0.5])


@pytest.mark.parametrize("mutator", [
    lambda r: r.pop("sat"),
    lambda r: r["sat"].append({"option": "Bogus", "percent": 0}),
    lambda r: r["sat"].pop(),
    lambda r: r["sat"].__setitem__(0, {"option": synth.LIKERT[1], "percent": 20}),
    lambda r: r["sat"].__setitem__(0, {"option": synth.LIKERT[0], "percent": -1}),
    lambda r: r["sat"].__setitem__(0, {"option": synth.LIKERT[0], "percent": 101}),
    lambda r: r["sat"].__setitem__(0, {"option": synth.LIKERT[0], "percent": True}),
    lambda r: r.__setitem__("sat", [{"option": o, "percent": 5} for o in synth.LIKERT]),  # sum=25 < 50
    lambda r: r.__setitem__("sat", [{"option": o, "percent": 40} for o in synth.LIKERT]),  # sum=200 > 150
])
def test_parse_sample_rejects_invalid(mutator):
  _, items_map, _, _ = _items_from_study()
  targets = [("sat", synth.Q_SAT, None, None)]
  base = {"sat": [{"option": o, "percent": 20.0} for o in synth.LIKERT]}
  mutator(base)
  with pytest.raises(ValueError):
    fc.parse_sample(base, targets, items_map)


def _install_fake_parity(monkeypatch):
  class FakeView:
    def __init__(self, shares, items):
      self.shares = shares
      self.items = items

  def fake_targets(rq, items_map):
    if rq.rq_id == "rq11":
      raise parity.NotScorable("correlation not scorable from aggregate shares")
    return [(synth.Q_SAT, synth.Q_SAT, None, None)]

  def fake_grade_views(rq_specs, items, other_views, *, ceilings, profile=None):
    rq = rq_specs[0]
    ceil = ceilings.get((rq.study_id, rq.rq_id), 0.8)
    # Pass if first view's Q_SAT top-2 share >= 0.5
    s0 = other_views[0].shares[synth.Q_SAT]
    passed = float(s0[-2] + s0[-1]) >= 0.5
    concl = "TRUE" if passed else "FALSE"
    rqs_df = pd.DataFrame([{
        "study_id": rq.study_id, "rq_id": rq.rq_id, "stakes": rq.stakes,
        "stakes_weight": rq.stakes_weight, "status": "scored",
        "detail": "", "human_state": "CONCLUSIVE",
        "pass": passed, "ceiling": ceil, "pass_rate": 1.0 if passed else 0.0,
        "modal_share": 1.0, "mean_forecast_pass": passed,
        "num_valid_samples": len(other_views),
    }])
    checks_df = pd.DataFrame([{
        "study_id": rq.study_id, "rq_id": rq.rq_id,
        "check_id": rq.checks[0].check_id, "check_type": rq.checks[0].check_type,
        "human": "TRUE", "other": concl, "human_stat": 0.6,
        "other_stat": float(s0[-2] + s0[-1]), "match": passed,
    }])
    return parity.ParityResult(rqs=rqs_df, checks=checks_df, summary={}, ceilings=dict(ceilings))

  monkeypatch.setattr(parity, "DistributionView", FakeView)
  monkeypatch.setattr(parity, "forecast_targets", fake_targets)
  monkeypatch.setattr(parity, "grade_views", fake_grade_views)


def test_run_forecast_drops_within_threshold_and_aborts_above(monkeypatch):
  _install_fake_parity(monkeypatch)
  items, _, profile, rqs = _items_from_study()
  rqs_sub = [r for r in rqs if r.rq_id in ("rq1", "rq11")]
  calls = {"n": 0}

  def fn(prompt, system):
    calls["n"] += 1
    if calls["n"] == 1:
      return {}  # 1 invalid out of 20 = 5% <= 0.05
    return _fill_template(prompt, lambda _k, opts: [10, 10, 20, 30, 30])

  res = fc.run_forecast(
      rqs_sub, items, llm_lib.FunctionBackend(fn),
      ceilings={("s1", "rq1"): 0.8}, profile=profile, k_samples=20, max_invalid_share=0.05,
  )
  assert calls["n"] == 20  # rq11 was not_scorable so no LLM call
  assert res.summary["n_scored"] == 1
  assert res.summary["n_not_scorable"] == 1
  assert np.isclose(res.summary["raw_parity"], 1.0)
  assert np.isclose(res.summary["normalized_parity"], 1.25)
  assert np.isclose(res.summary["normalized_pass_rate"], 1.25)
  rq1 = res.rqs[res.rqs["rq_id"] == "rq1"].iloc[0]
  assert rq1["num_valid_samples"] == 19
  assert bool(rq1["pass"]) is True
  assert bool(rq1["mean_forecast_pass"]) is True

  # > 5% invalid aborts with ValueError
  bad_calls = {"n": 0}

  def bad_fn(prompt, system):
    bad_calls["n"] += 1
    if bad_calls["n"] <= 2:
      return {}
    return _fill_template(prompt, lambda _k, opts: [20] * len(opts))

  with pytest.raises(ValueError, match="max_invalid_share"):
    fc.run_forecast(rqs_sub, items, llm_lib.FunctionBackend(bad_fn), k_samples=20, max_invalid_share=0.05)


def test_write_outputs_creates_all_files(monkeypatch, tmp_path):
  _install_fake_parity(monkeypatch)
  items, _, profile, rqs = _items_from_study()
  rqs_sub = [r for r in rqs if r.rq_id == "rq1"]
  backend = llm_lib.FunctionBackend(
      lambda p, _s: _fill_template(p, lambda _k, opts: [10, 10, 20, 30, 30]))
  res = fc.run_forecast(rqs_sub, items, backend, ceilings={("s1", "rq1"): 0.8},
                        profile=profile, k_samples=3)
  fc.write_outputs(tmp_path, res, [{"study_id": "s1", "rq_id": "rq1", "prompt": "p"}])
  for name in ("prompts.jsonl", "raw_forecasts.jsonl", "forecast_rqs.csv",
               "forecast_checks.csv", "forecast_summary.json"):
    assert (tmp_path / name).is_file()
  summary = json.loads((tmp_path / "forecast_summary.json").read_text(encoding="utf-8"))
  assert summary["n_scored"] == 1


def _exact_human_backend(items, profile):
  items_map = {it.key: it for it in items}
  hv = parity.RespondentView(items_map, "human", profile=profile)
  seg = specs_lib.SegmentSpec(
      item=synth.Q_REGION, group_a=("North",), group_b=("South",), study_id="Profile")
  seg_a, seg_b = hv.segment_users(seg)
  lookup = {}
  for it in items:
    lookup[parity.target_key(it.key)] = hv.shares(it.key) * 100.0
    lookup[parity.target_key(it.key, seg, "A")] = hv.shares(it.key, seg_a) * 100.0
    lookup[parity.target_key(it.key, seg, "B")] = hv.shares(it.key, seg_b) * 100.0

  def fn(prompt, system):
    return _fill_template(prompt, lambda k, _opts: lookup[k].tolist())

  return llm_lib.FunctionBackend(fn, name="exact_human", model="exact")


def test_end_to_end_exact_human_reproduces_conclusions():
  items, items_map, profile, rqs = _items_from_study(twin="perfect")
  rqs_closed = [r for r in rqs if r.rq_id != "rq12"]
  human_res = parity.grade_rqs(rqs_closed, items, profile=profile, n_resamples=50, seed=0)

  # Segment targets are generated for rq6 and rq10
  for rid in ("rq6", "rq10"):
    rq = next(r for r in rqs_closed if r.rq_id == rid)
    tgts = parity.forecast_targets(rq, items_map)
    assert any(grp == "A" for _, _, _, grp in tgts)
    assert any(grp == "B" for _, _, _, grp in tgts)

  res = fc.run_forecast(
      rqs_closed, items, _exact_human_backend(items, profile),
      ceilings=human_res.ceilings, profile=profile, k_samples=4,
  )
  assert res.summary["n_not_scorable"] == 1
  rq11 = res.rqs[res.rqs["rq_id"] == "rq11"].iloc[0]
  assert rq11["status"] == "not_scorable"
  assert np.isclose(res.summary["raw_parity"], 1.0)
  assert np.isclose(res.summary["mean_pass_rate"], 1.0)


def test_end_to_end_uniform_lower_parity_and_determinism(tmp_path):
  items, _, profile, rqs = _items_from_study(twin="perfect")
  rqs_closed = [r for r in rqs if r.rq_id != "rq12"]
  human_res = parity.grade_rqs(rqs_closed, items, profile=profile, n_resamples=50, seed=0)

  def uniform_fn(prompt, _system):
    return _fill_template(prompt, lambda _k, opts: [100.0 / len(opts)] * len(opts))

  backend = llm_lib.FunctionBackend(uniform_fn, name="uniform", model="uniform")
  res1 = fc.run_forecast(rqs_closed, items, backend, ceilings=human_res.ceilings,
                         profile=profile, k_samples=3)
  res2 = fc.run_forecast(rqs_closed, items, backend, ceilings=human_res.ceilings,
                         profile=profile, k_samples=3)
  assert res1.summary["raw_parity"] < 1.0
  pd.testing.assert_frame_equal(res1.rqs, res2.rqs)
  pd.testing.assert_frame_equal(res1.checks, res2.checks)
  assert json.dumps(res1.summary, sort_keys=True) == json.dumps(res2.summary, sort_keys=True)
  fc.write_outputs(tmp_path, res1)
  assert (tmp_path / "forecast_rqs.csv").is_file()
  prompt_lines = [
      json.loads(line)
      for line in (tmp_path / "prompts.jsonl").read_text(encoding="utf-8").splitlines()
      if line.strip()
  ]
  # rq11 is not_scorable so only the 10 scorable RQs were sampled
  assert len(prompt_lines) == 10
  for rec in prompt_lines:
    assert {"study_id", "rq_id", "prompt_sha256", "prompt", "system"} <= set(rec)
    assert "u000" not in rec["prompt"]
    for texts in synth.TEXTS.values():
      for txt in texts:
        if txt:
          assert txt not in rec["prompt"]


def test_summarize_normalizes_over_rqs_with_ceiling():
  rq_df = pd.DataFrame([
      {"status": "scored", "human_state": "CONCLUSIVE", "pass": True,
       "pass_rate": 1.0, "mean_forecast_pass": True, "ceiling": 0.8},
      {"status": "scored", "human_state": "CONCLUSIVE", "pass": False,
       "pass_rate": 0.0, "mean_forecast_pass": False, "ceiling": float("nan")},
  ])
  summary = fc._summarize(rq_df, invalid_samples=0, total_samples=4)
  assert np.isclose(summary["raw_parity"], 0.5)
  assert np.isclose(summary["mean_pass_rate"], 0.5)
  assert np.isclose(summary["normalized_parity"], 1.25)
  assert np.isclose(summary["normalized_pass_rate"], 1.25)


def test_dead_rq_counts_as_failure_and_warns(capsys):
  items, _, profile, rqs = _items_from_study(twin="perfect")
  rqs_sub = [r for r in rqs if r.rq_id in ("rq1", "rq2")]
  exact_fn = _exact_human_backend(items, profile)._fn

  def fn(prompt, system):
    if synth.Q_FEAT in prompt:
      return {}
    return exact_fn(prompt, system)

  res = fc.run_forecast(
      rqs_sub, items, llm_lib.FunctionBackend(fn),
      ceilings={("s1", "rq1"): 0.8, ("s1", "rq2"): 0.8},
      profile=profile, k_samples=4, max_invalid_share=0.6,
  )
  captured = capsys.readouterr()
  assert "WARNING:" in captured.err
  assert "rq2" in captured.err
  assert res.summary["n_rqs_error"] == 1
  assert res.summary["n_scored"] == 1
  assert np.isclose(res.summary["raw_parity"], 0.5)
  assert np.isclose(res.summary["normalized_parity"], 0.5 / 0.8)
  assert np.isclose(res.summary["normalized_pass_rate"], 0.5 / 0.8)
  rq2_row = res.rqs[res.rqs["rq_id"] == "rq2"].iloc[0]
  assert rq2_row["status"] == "error"
  assert rq2_row["human_state"] == "CONCLUSIVE"
  assert bool(rq2_row["pass"]) is False


def test_dead_rq_inconclusive_excluded_from_denominator():
  items, _, profile, rqs = _items_from_study(twin="perfect")
  rq1 = next(r for r in rqs if r.rq_id == "rq1")
  rq2 = next(r for r in rqs if r.rq_id == "rq2")
  same_stat = {"item": synth.Q_PLAN, "options": ["Free"]}
  rq_inconc = specs_lib.load_rq_specs({"specs": [{
      "study_id": "s1", "rq_id": "rq_inconc", "research_question": "Inconclusive",
      "stakes": "p1_medium",
      "checks": [{"type": "order", "stat_a": same_stat, "stat_b": same_stat}],
  }]})[0]
  exact_fn = _exact_human_backend(items, profile)._fn

  def fn(prompt, system):
    if synth.Q_SAT in prompt and synth.Q_FEAT not in prompt and synth.Q_PLAN not in prompt:
      return exact_fn(prompt, system)
    return {}

  res = fc.run_forecast(
      [rq1, rq2, rq_inconc], items, llm_lib.FunctionBackend(fn),
      ceilings={("s1", "rq1"): 0.8, ("s1", "rq2"): 0.8, ("s1", "rq_inconc"): 0.8},
      profile=profile, k_samples=4, max_invalid_share=0.8,
  )
  assert res.summary["n_rqs_error"] == 2
  assert res.summary["n_scored"] == 1
  # rq_inconc is excluded from denominator; rq1 passes, rq2 (conclusive) fails -> 0.5
  assert np.isclose(res.summary["raw_parity"], 0.5)
  assert np.isclose(res.summary["normalized_parity"], 0.5 / 0.8)
  inconc_row = res.rqs[res.rqs["rq_id"] == "rq_inconc"].iloc[0]
  assert inconc_row["status"] == "error"
  assert inconc_row["human_state"] == "INCONCLUSIVE"
  assert np.isnan(inconc_row["ceiling"])


def test_run_forecast_unknown_item_raises_before_sampling():
  items, _, profile, rqs = _items_from_study(twin="perfect")
  rq1 = next(r for r in rqs if r.rq_id == "rq1")
  rq_unk = specs_lib.load_rq_specs({"specs": [{
      "study_id": "s1", "rq_id": "rq_unk", "research_question": "Unknown",
      "stakes": "p1_medium",
      "checks": [{"type": "threshold", "stat": {"item": "NO_SUCH_ITEM", "mean": True}, "threshold": 0.5}],
  }]})[0]
  calls = {"n": 0}

  def fn(_prompt, _system):
    calls["n"] += 1
    return {}

  with pytest.raises(ValueError, match="RQ rq_unk: unknown item"):
    fc.run_forecast([rq1, rq_unk], items, llm_lib.FunctionBackend(fn), profile=profile, k_samples=2)
  assert calls["n"] == 0


def test_forecast_crowd_fidelity_and_scorecard(tmp_path):
  from synthetic_respondent_eval import report as report_lib

  preds, profile = synth.make_study(seed=1, n_users=80, twin="perfect")
  items = data_lib.encode_items(data_lib.normalize_predictions(preds))
  rqs = specs_lib.load_rq_specs(synth.rq_specs())
  rqs_closed = [r for r in rqs if r.rq_id != "rq12"]
  res = fc.run_forecast(rqs_closed, items, _exact_human_backend(items, profile),
                        profile=profile, k_samples=2)
  assert res.summary["forecast_crowd_n_items"] >= 4
  assert res.summary["forecast_crowd_fidelity"] >= 1.0

  def uniform_fn(prompt, _system):
    return _fill_template(prompt, lambda _k, opts: [100.0 / len(opts)] * len(opts))

  uni_res = fc.run_forecast(rqs_closed, items, llm_lib.FunctionBackend(uniform_fn),
                            profile=profile, k_samples=2)
  assert uni_res.summary["forecast_crowd_fidelity"] < res.summary["forecast_crowd_fidelity"]

  sc_path = report_lib.write_scorecard(
      tmp_path, metrics=None, parity_summary=None, coding_agreement=None,
      forecast_summary=res.summary, preregistered=True,
  )
  text = sc_path.read_text(encoding="utf-8")
  assert "forecast_crowd_fidelity" in text

