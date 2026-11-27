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
"""Tests for side-blind open-ended coding and agreement statistics (SPEC section 4)."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest
import synth

from synthetic_respondent_eval import coding, specs
from synthetic_respondent_eval.llm import CachingBackend, FunctionBackend

_FORBIDDEN_SIDE_WORDS = re.compile(r"\b(human|humans|twin|twins|persona|personas|ai|synthetic)\b", re.I)


def _single_var(name: str = "stance") -> specs.CodingVariable:
  return specs.CodingVariable(
      name=name,
      coding_question="What stance does the answer take on the editor?",
      categories=("Positive", "Negative", "Not expressed"),
      multi=False,
  )


def _multi_var(name: str = "themes", max_selected: int | None = None) -> specs.CodingVariable:
  return specs.CodingVariable(
      name=name,
      coding_question="Which themes appear in the answer?",
      categories=("Speed", "Price", "Reliability", "Not expressed"),
      multi=True,
      max_selected=max_selected,
  )


def test_build_prompt_and_side_isolation():
  preds, _ = synth.make_study(seed=0, n_users=12, twin="noisy", noise=0.5)
  # Make human and synthetic texts distinctly identifiable so we can assert
  # neither side's text ever leaks into the other side's prompt.
  mask = preds["data_description"] == synth.Q_WHY
  preds.loc[mask, "ground_truth_point"] = [f"H_UNIQUE_{i} I love it" for i in range(mask.sum())]
  preds.loc[mask, "predicted_response_text"] = [f"T_UNIQUE_{i} I hate it" for i in range(mask.sum())]

  coding_specs = specs.load_coding_specs(synth.coding_spec())
  captured_prompts: list[tuple[str, str | None]] = []

  def fake_fn(prompt: str, system: str | None) -> dict:
    captured_prompts.append((prompt, system))
    return synth.keyword_coder(prompt, system)

  backend = FunctionBackend(fake_fn)
  coded = coding.run_coding(preds, coding_specs, backend)
  assert len(coded) == 12
  assert len(captured_prompts) == 24

  for prompt, system in captured_prompts:
    assert not _FORBIDDEN_SIDE_WORDS.search(prompt)
    if system:
      assert not _FORBIDDEN_SIDE_WORDS.search(system)
    assert "How do respondents feel about the editor?" in prompt
    assert "What stance does the answer take on the editor?" in prompt
    assert "Positive" in prompt and "Not expressed" in prompt
    before, sep, after = prompt.rpartition("\nANSWER:\n")
    assert sep == "\nANSWER:\n"
    assert "H_UNIQUE_" not in before and "T_UNIQUE_" not in before
    if "H_UNIQUE_" in after:
      assert "T_UNIQUE_" not in after
    else:
      assert "T_UNIQUE_" in after
      assert "H_UNIQUE_" not in after


def test_parse_codes_single_and_multi():
  sv = _single_var()
  assert coding.parse_codes({"label": "Positive", "evidence": "love"}, sv) == ("Positive", True, "love")
  assert coding.parse_codes({"label": "positive", "evidence": "ok"}, sv) == ("Positive", True, "ok")
  assert coding.parse_codes({"label": "Unknown", "evidence": "x"}, sv) == ("", False, "x")
  assert coding.parse_codes({"evidence": "x"}, sv) == ("", False, "x")

  mv = _multi_var()
  assert coding.parse_codes({"labels": ["Speed", "Price"], "evidence": "fast"}, mv) == (
      "Speed;Price", True, "fast"
  )
  # Not expressed dropped when combined with an expressed category
  assert coding.parse_codes({"labels": ["Not expressed", "Speed"], "evidence": "fast"}, mv) == (
      "Speed", True, "fast"
  )
  # Invalid category invalidates the response
  assert coding.parse_codes({"labels": ["Speed", "Bogus"], "evidence": "fast"}, mv) == (
      "", False, "fast"
  )
  assert coding.parse_codes({"labels": [], "evidence": ""}, mv) == ("", False, "")

  mv_cap = _multi_var(max_selected=2)
  assert coding.parse_codes({"labels": ["Speed", "Price", "Reliability"]}, mv_cap) == (
      "Speed;Price", True, ""
  )


def test_identical_panels_kappa_one():
  preds, _ = synth.make_study(seed=1, n_users=30, twin="perfect")
  coding_specs = specs.load_coding_specs(synth.coding_spec())
  coded = coding.run_coding(preds, coding_specs, FunctionBackend(synth.keyword_coder))
  ag = coding.agreement(coded)
  row = ag[ag["coded_variable"] == "stance"].iloc[0]
  assert row["raw_agreement"] == pytest.approx(1.0)
  assert row["cohens_kappa"] == pytest.approx(1.0)
  assert row["kappa_excl_both_ne"] == pytest.approx(1.0)


def test_cohen_kappa_hand_computed_and_edge_cases():
  # Hand-computed 2-category example:
  # 10 pairs: (A,A)x4, (B,B)x3, (A,B)x2, (B,A)x1
  # po = 7/10 = 0.7
  # p_a(A) = 6/10 = 0.6, p_b(A) = 5/10 = 0.5 -> 0.30
  # p_a(B) = 4/10 = 0.4, p_b(B) = 5/10 = 0.5 -> 0.20
  # pe = 0.50 -> kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4
  a = ["A"] * 4 + ["B"] * 3 + ["A"] * 2 + ["B"] * 1
  b = ["A"] * 4 + ["B"] * 3 + ["B"] * 2 + ["A"] * 1
  assert coding.cohen_kappa(a, b, ["A", "B"]) == pytest.approx(0.4)

  # Chance agreement == 1 -> NaN
  all_a = ["A"] * 6
  assert math.isnan(coding.cohen_kappa(all_a, all_a, ["A", "B"]))

  # Empty -> NaN
  assert math.isnan(coding.cohen_kappa([], [], ["A", "B"]))


def test_agreement_under_5_and_both_ne_exclusion():
  # 4 valid pairs -> under min_pairs=5 -> NaN kappa
  small = pd.DataFrame({
      "study_id": ["s1"] * 4,
      "rq_id": ["rq1"] * 4,
      "user_id": [f"u{i}" for i in range(4)],
      "coded_variable": ["v"] * 4,
      "human_label": ["Positive", "Negative", "Positive", "Negative"],
      "twin_label": ["Positive", "Negative", "Negative", "Positive"],
      "human_valid": [True] * 4,
      "twin_valid": [True] * 4,
      "options_json": ['["Positive", "Negative", "Not expressed"]'] * 4,
      "multi": [False] * 4,
  })
  ag_small = coding.agreement(small, min_pairs=5)
  row_small = ag_small[ag_small["coded_variable"] == "v"].iloc[0]
  assert row_small["n_pairs"] == 4
  assert math.isnan(row_small["cohens_kappa"])
  assert math.isnan(row_small["kappa_excl_both_ne"])

  # 8 pairs total, 5 both-NE and 3 informative -> overall kappa defined, excl_both_ne NaN
  mixed = pd.DataFrame({
      "study_id": ["s1"] * 8,
      "rq_id": ["rq1"] * 8,
      "user_id": [f"u{i}" for i in range(8)],
      "coded_variable": ["v"] * 8,
      "human_label": ["Not expressed"] * 5 + ["Positive", "Negative", "Positive"],
      "twin_label": ["Not expressed"] * 5 + ["Positive", "Negative", "Negative"],
      "human_valid": [True] * 8,
      "twin_valid": [True] * 8,
      "options_json": ['["Positive", "Negative", "Not expressed"]'] * 8,
      "multi": [False] * 8,
  })
  ag_mixed = coding.agreement(mixed, min_pairs=5)
  row_mixed = ag_mixed[ag_mixed["coded_variable"] == "v"].iloc[0]
  assert row_mixed["n_pairs"] == 8
  assert row_mixed["n_pairs_informative"] == 3
  assert math.isfinite(row_mixed["cohens_kappa"])
  assert math.isnan(row_mixed["kappa_excl_both_ne"])


def test_multi_select_kappa_and_jaccard():
  df = pd.DataFrame({
      "study_id": ["s1"] * 6,
      "rq_id": ["rq1"] * 6,
      "user_id": [f"u{i}" for i in range(6)],
      "coded_variable": ["themes"] * 6,
      "human_label": ["Speed;Price", "Speed", "Price", "Not expressed", "Speed;Price", "Price"],
      "twin_label": ["Speed;Price", "Speed;Price", "Price", "Not expressed", "Speed", "Speed"],
      "human_valid": [True] * 6,
      "twin_valid": [True] * 6,
      "options_json": ['["Speed", "Price", "Not expressed"]'] * 6,
      "multi": [True] * 6,
  })
  ag = coding.agreement(df, min_pairs=5)
  row = ag[ag["coded_variable"] == "themes"].iloc[0]
  assert bool(row["multi"]) is True
  assert row["n_pairs"] == 6
  assert row["n_pairs_informative"] == 5
  # Jaccard per pair: 1.0, 0.5, 1.0, 1.0, 0.5, 0.0 -> mean = 4.0 / 6
  assert row["mean_jaccard"] == pytest.approx(4.0 / 6.0)
  assert math.isfinite(row["cohens_kappa"])
  assert math.isfinite(row["kappa_excl_both_ne"])


def test_retries_then_invalid():
  preds = pd.DataFrame({
      "user_id": ["u0", "u1"],
      "study_id": ["s1", "s1"],
      "data_description": [synth.Q_WHY, synth.Q_WHY],
      "ground_truth_point": ["I love it H", "I hate it H"],
      "predicted_response_text": ["I love it T", "I hate it T"],
  })
  cs = specs.load_coding_specs(synth.coding_spec())
  counts: dict[str, int] = {}

  def flaky_fn(prompt: str, system: str | None) -> dict:
    text = prompt.rsplit("ANSWER:", 1)[-1].strip()
    counts[text] = counts.get(text, 0) + 1
    # u0 fails twice, succeeds on 3rd attempt (2nd retry)
    if "love" in text and counts[text] < 3:
      return {"label": "NotACategory", "evidence": ""}
    # u1 always returns invalid
    if "hate" in text:
      return {"label": "StillInvalid", "evidence": ""}
    return {"label": "Positive", "evidence": "love"}

  coded = coding.run_coding(preds, cs, FunctionBackend(flaky_fn))
  u0 = coded[coded["user_id"] == "u0"].iloc[0]
  u1 = coded[coded["user_id"] == "u1"].iloc[0]
  assert bool(u0["human_valid"]) is True and u0["human_label"] == "Positive"
  assert bool(u0["twin_valid"]) is True and u0["twin_label"] == "Positive"
  assert bool(u1["human_valid"]) is False and u1["human_label"] == ""
  assert bool(u1["twin_valid"]) is False and u1["twin_label"] == ""
  assert counts["I hate it H"] == 3
  assert counts["I hate it T"] == 3


def test_frozen_human_codes_and_second_coder_and_caching(tmp_path):
  preds = pd.DataFrame({
      "user_id": [f"u{i}" for i in range(6)],
      "study_id": ["s1"] * 6,
      "data_description": [synth.Q_WHY] * 6,
      "ground_truth_point": ["I love it", "I hate it", "I love it", "I hate it", "weekend", "I love it"],
      "predicted_response_text": ["I love it", "I hate it", "I hate it", "I hate it", "weekend", "I love it"],
  })
  cs = specs.load_coding_specs(synth.coding_spec())

  calls = 0

  def counting_coder(prompt: str, system: str | None) -> dict:
    nonlocal calls
    calls += 1
    return synth.keyword_coder(prompt, system)

  cached = CachingBackend(FunctionBackend(counting_coder), tmp_path / "cache.jsonl")
  coded1 = coding.run_coding(preds, cs, cached)
  assert calls == 3  # 3 unique texts across both sides

  # Rerun with same CachingBackend -> 0 new calls, identical result
  coded1_rerun = coding.run_coding(preds, cs, cached)
  assert calls == 3
  pd.testing.assert_frame_equal(coded1, coded1_rerun)

  # Reuse frozen human_codes on a fresh backend -> only 6 synthetic calls
  calls2 = 0

  def counting_coder2(prompt: str, system: str | None) -> dict:
    nonlocal calls2
    calls2 += 1
    return synth.keyword_coder(prompt, system)

  coded2 = coding.run_coding(
      preds,
      cs,
      FunctionBackend(counting_coder2),
      human_codes=coded1,
      second_backend=FunctionBackend(synth.keyword_coder, name="coder2", model="m2"),
  )
  assert calls2 == 6
  assert "human_label_coder2" in coded2.columns

  ag = coding.agreement(coded2)
  row = ag[ag["coded_variable"] == "stance"].iloc[0]
  assert row["coder_kappa"] == pytest.approx(1.0)
  all_row = ag[ag["coded_variable"] == "ALL"].iloc[0]
  assert all_row["coder_kappa"] == pytest.approx(1.0)

  out_dir = tmp_path / "out"
  coding.write_outputs(out_dir, coded2, ag)
  assert (out_dir / "coded_labels.csv").is_file()
  assert (out_dir / "coding_agreement.csv").is_file()


def test_random_independent_labels_near_zero_kappa():
  rng = np.random.default_rng(42)
  cats = ("Positive", "Negative", "Not expressed")
  a = list(rng.choice(cats, size=5000))
  b = list(rng.choice(cats, size=5000))
  k = coding.cohen_kappa(a, b, cats)
  assert abs(k) < 0.1


def test_retry_with_cache_and_runtime_error_and_side_refusal(tmp_path):
  preds = pd.DataFrame({
      "user_id": ["u0", "u1"],
      "study_id": ["s1", "s1"],
      "data_description": [synth.Q_WHY, synth.Q_WHY],
      "ground_truth_point": ["I love it", "CRASH_ME"],
      "predicted_response_text": ["I love it", "I hate it"],
  })
  cs = specs.load_coding_specs(synth.coding_spec())
  attempts = 0

  def fn(prompt: str, system: str | None) -> dict:
    nonlocal attempts
    text = prompt.rsplit("ANSWER:", 1)[-1].strip()
    if "CRASH_ME" in text:
      raise RuntimeError("backend down")
    if "I love it" in text:
      attempts += 1
      if "Correction (retry" not in prompt:
        return {"label": "BogusCategory", "evidence": ""}
      return {"label": "Positive", "evidence": "love"}
    return synth.keyword_coder(prompt, system)

  cached = CachingBackend(FunctionBackend(fn, temperature=0.0), tmp_path / "c.jsonl")
  coded = coding.run_coding(preds, cs, cached)
  assert attempts == 2  # retry had different prompt so cache did not replay invalid output
  u0 = coded[coded["user_id"] == "u0"].iloc[0]
  u1 = coded[coded["user_id"] == "u1"].iloc[0]
  assert bool(u0["human_valid"]) is True and u0["human_label"] == "Positive"
  assert bool(u1["human_valid"]) is False and u1["human_label"] == ""
  assert bool(u1["twin_valid"]) is True and u1["twin_label"] == "Negative"
  assert coded.attrs["backend_errors"] == 1

  # Cache key includes temperature and sample
  b0 = FunctionBackend(fn, temperature=0.0)
  b1 = FunctionBackend(fn, temperature=0.7)
  c0 = CachingBackend(b0, tmp_path / "k.jsonl")
  c1 = CachingBackend(b1, tmp_path / "k.jsonl")
  assert c0.key("p", "s", sample=0) != c0.key("p", "s", sample=1)
  assert c0.key("p", "s", sample=0) != c1.key("p", "s", sample=0)

  # Refusal on side labels in research_question or coding_question
  bad_rq = [specs.RQCodingSpec("s1", "rq1", "Do personas match?", (synth.Q_WHY,), (_single_var(),))]
  with pytest.raises(ValueError, match="side label"):
    coding.run_coding(preds, bad_rq, FunctionBackend(synth.keyword_coder))
  bad_var = specs.CodingVariable("stance", "What does the AI model say?", ("Positive", "Not expressed"))
  bad_cq = [specs.RQCodingSpec("s1", "rq1", "What is the sentiment?", (synth.Q_WHY,), (bad_var,))]
  with pytest.raises(ValueError, match="side label"):
    coding.run_coding(preds, bad_cq, FunctionBackend(synth.keyword_coder))


def test_backend_errors_never_abort(tmp_path):
  import http.client
  import io
  import urllib.error
  import warnings

  from synthetic_respondent_eval.llm import GeminiBackend, RetryingBackend

  class CustomPluginError(Exception):
    pass

  preds = pd.DataFrame([
      {"user_id": "u0", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "ERR_INDEX", "predicted_response_text": "I love it"},
      {"user_id": "u1", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "ERR_CONN", "predicted_response_text": "ERR_DISC"},
      {"user_id": "u2", "study_id": "s1", "data_description": synth.Q_WHY,
       "ground_truth_point": "ERR_CUSTOM", "predicted_response_text": "I hate it"},
  ])
  cs = specs.load_coding_specs(synth.coding_spec())

  def err_fn(prompt: str, system: str | None) -> dict:
    text = prompt.rsplit("ANSWER:", 1)[-1].strip()
    if "ERR_INDEX" in text:
      raise IndexError("list index out of range")
    if "ERR_CONN" in text:
      raise ConnectionResetError("connection reset")
    if "ERR_DISC" in text:
      raise http.client.RemoteDisconnected("remote closed")
    if "ERR_CUSTOM" in text:
      raise CustomPluginError("plugin boom")
    return synth.keyword_coder(prompt, system)

  coded = coding.run_coding(preds, cs, FunctionBackend(err_fn))
  assert len(coded) == 3
  assert not bool(coded.loc[coded["user_id"] == "u0", "human_valid"].iloc[0])
  assert bool(coded.loc[coded["user_id"] == "u0", "twin_valid"].iloc[0])
  assert not bool(coded.loc[coded["user_id"] == "u1", "human_valid"].iloc[0])
  assert not bool(coded.loc[coded["user_id"] == "u1", "twin_valid"].iloc[0])
  assert not bool(coded.loc[coded["user_id"] == "u2", "human_valid"].iloc[0])
  assert bool(coded.loc[coded["user_id"] == "u2", "twin_valid"].iloc[0])
  assert "IndexError: list index out of range" in coded.loc[coded["user_id"] == "u0", "coding_error"].iloc[0]
  assert "CustomPluginError: plugin boom" in coded.loc[coded["user_id"] == "u2", "coding_error"].iloc[0]
  ag = coding.agreement(coded)
  assert int(ag[ag["coded_variable"] == "stance"]["n_backend_errors"].iloc[0]) == 3
  assert int(ag[ag["coded_variable"] == "ALL"]["n_backend_errors"].iloc[0]) == 3

  # CLI _run_code prints backend error summary when N > 0
  import json

  from synthetic_respondent_eval import cli

  p_path = tmp_path / "preds.csv"
  preds.to_csv(p_path, index=False)
  cs_path = tmp_path / "cs.json"
  cs_path.write_text(json.dumps(synth.coding_spec()), encoding="utf-8")
  plug_path = tmp_path / "err_plug.py"
  plug_path.write_text(
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make_backend(model=None, temperature=0.0):\n"
      "  def fn(prompt, system=None):\n"
      "    if 'ERR_' in prompt:\n"
      "      raise RuntimeError('x' * 300)\n"
      "    return {'label': 'Positive', 'evidence': ''}\n"
      "  return FunctionBackend(fn)\n",
      encoding="utf-8",
  )
  with pytest.MonkeyPatch.context() as mp:
    mp.syspath_prepend(str(tmp_path))
    out_dir = tmp_path / "cli_out"
    rc = cli.main([
        "code", "--predictions", str(p_path), "--coding_spec", str(cs_path),
        "--out", str(out_dir), "--llm", "err_plug:make_backend",
    ])
  assert rc == 0
  cli_coded = pd.read_csv(out_dir / "coded_labels.csv", keep_default_na=False)
  assert all(len(e) <= 200 for e in cli_coded["coding_error"])
  assert cli_coded.loc[cli_coded["user_id"] == "u0", "coding_error"].iloc[0].startswith("RuntimeError:")

  calls_400 = 0

  def fn_400(prompt: str, system: str | None) -> dict:
    nonlocal calls_400
    calls_400 += 1
    raise urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(b""))

  rb400 = RetryingBackend(FunctionBackend(fn_400), attempts=3, base_delay_s=0.0)
  with pytest.raises(urllib.error.HTTPError):
    rb400.complete_json("p")
  assert calls_400 == 1

  calls_429 = 0

  def fn_429(prompt: str, system: str | None) -> dict:
    nonlocal calls_429
    calls_429 += 1
    if calls_429 < 2:
      raise urllib.error.HTTPError("http://x", 429, "Too Many Requests", {}, io.BytesIO(b""))
    return {"label": "Positive"}

  rb429 = RetryingBackend(FunctionBackend(fn_429), attempts=3, base_delay_s=0.0)
  assert rb429.complete_json("p") == {"label": "Positive"}
  assert calls_429 == 2

  gem = GeminiBackend.__new__(GeminiBackend)
  gem.model, gem.temperature, gem._key = "m", 0.0, "k"
  with pytest.MonkeyPatch.context() as mp:
    mp.setattr("synthetic_respondent_eval.llm._post_json", lambda u, p, h: {"candidates": []})
    with pytest.raises(ValueError, match="Empty response from gemini"):
      gem.complete_json("p")

  cache_file = tmp_path / "corrupt.jsonl"
  cache_file.write_text('{"key":"k1","response":{"label":"Positive"}}\n{corrupt\n{"bad":1}\n',
                        encoding="utf-8")
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    cb = CachingBackend(FunctionBackend(synth.keyword_coder), cache_file)
  assert len(w) == 1
  assert "Skipped 2 corrupt cache line" in str(w[0].message)
  assert "k1" in cb._cache


def test_refs_neutrality_nits():
  import warnings

  preds = pd.DataFrame([
      {"user_id": "u0", "study_id": "s1", "question_id": "Q9",
       "data_description": "[open] Any final thoughts?",
       "ground_truth_point": "I love it", "predicted_response_text": "I hate it"},
  ])
  cs_qid = [specs.RQCodingSpec("s1", "rq1", "Sentiment?", ("Q9",), (_single_var(),))]
  coded = coding.run_coding(preds, cs_qid, FunctionBackend(synth.keyword_coder))
  assert coded.iloc[0]["human_label"] == "Positive"
  assert coded.iloc[0]["twin_label"] == "Negative"

  # Neutrality phrases and category screening
  for bad_q in ("Which side is people's side?", "Are these real people's answers?",
                "Guess which respondent wrote this", "Is this AI-generated?", "Is this a model answer?"):
    bad_rq = [specs.RQCodingSpec("s1", "rq1", bad_q, ("Q9",), (_single_var(),))]
    with pytest.raises(ValueError, match="side label"):
      coding.run_coding(preds, bad_rq, FunctionBackend(synth.keyword_coder))
  bad_cat_var = specs.CodingVariable("stance", "What is the tone?", ("Twin-like", "Not expressed"))
  with warnings.catch_warnings(record=True) as w_cat:
    warnings.simplefilter("always")
    coding.run_coding(preds, [specs.RQCodingSpec("s1", "rq1", "Tone?", ("Q9",), (bad_cat_var,))],
                      FunctionBackend(synth.keyword_coder))
  assert any("Twin-like" in str(x.message) for x in w_cat)

  # Out-of-range var.items names variable
  bad_idx = specs.CodingVariable("my_var", "What is the tone?", ("Positive", "Not expressed"), items=(2,))
  with pytest.raises(ValueError, match="my_var"):
    coding.run_coding(preds, [specs.RQCodingSpec("s1", "rq1", "Tone?", ("Q9",), (bad_idx,))],
                      FunctionBackend(synth.keyword_coder))

  # Missing study_id emits warning
  missing_study = [specs.RQCodingSpec("no_such_study", "rq1", "Tone?", ("Q9",), (_single_var(),))]
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    coding.run_coding(preds, missing_study, FunctionBackend(synth.keyword_coder))
  assert any("no_such_study" in str(x.message) for x in w)


def test_llm_backends_and_loader(tmp_path, monkeypatch):
  import json

  from synthetic_respondent_eval import llm

  # parse_json_text with fences and non-object
  assert llm.parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
  with pytest.raises(ValueError, match="not a JSON object"):
    llm.parse_json_text("[1, 2]")

  # _post_json via monkeypatched urllib.request.urlopen
  class FakeResp:
    def __init__(self, payload):
      self._data = json.dumps(payload).encode("utf-8")

    def read(self):
      return self._data

    def __enter__(self):
      return self

    def __exit__(self, *args):
      return False

  monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=120: FakeResp({"ok": True}))
  assert llm._post_json("https://example.test", {"x": 1}, {"h": "v"}) == {"ok": True}

  # GeminiBackend init and complete_json
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  with pytest.raises(ValueError, match="GEMINI_API_KEY"):
    llm.GeminiBackend()
  monkeypatch.setenv("GEMINI_API_KEY", "test-key")
  monkeypatch.setattr(
      "urllib.request.urlopen",
      lambda req, timeout=120: FakeResp({"candidates": [{"content": {"parts": [{"text": '{"label":"Positive"}'}]}}]}),
  )
  gb = llm.GeminiBackend(model="g-test", temperature=0.2)
  assert gb.complete_json("p", system="sys") == {"label": "Positive"}

  # OpenAIBackend init and complete_json
  monkeypatch.delenv("OPENAI_API_KEY", raising=False)
  with pytest.raises(ValueError, match="OPENAI_API_KEY"):
    llm.OpenAIBackend()
  monkeypatch.setenv("OPENAI_API_KEY", "test-okey")
  monkeypatch.setattr(
      "urllib.request.urlopen",
      lambda req, timeout=120: FakeResp({"choices": [{"message": {"content": '{"label":"Negative"}'}}]}),
  )
  ob = llm.OpenAIBackend(model="o-test", temperature=0.3)
  assert ob.complete_json("p", system="sys") == {"label": "Negative"}

  monkeypatch.setattr(
      "urllib.request.urlopen",
      lambda req, timeout=120: FakeResp({"choices": []}),
  )
  with pytest.raises(ValueError, match="Empty response from openai"):
    ob.complete_json("p")

  # FunctionBackend with sample arg + string JSON
  fb = FunctionBackend(lambda prompt, system, sample=0: json.dumps({"s": sample}))
  assert fb.complete_json("p", sample=4) == {"s": 4}

  # load_backend variants
  assert isinstance(llm.load_backend("gemini").inner, llm.GeminiBackend)
  assert isinstance(llm.load_backend("openai").inner, llm.OpenAIBackend)
  plug = tmp_path / "plug_llm.py"
  plug.write_text(
      "from synthetic_respondent_eval.llm import FunctionBackend\n"
      "def make(model=None, temperature=0.0): return FunctionBackend(lambda p, s: {'ok': 1}, model=model or 'm', temperature=temperature)\n",
      encoding="utf-8",
  )
  monkeypatch.syspath_prepend(str(tmp_path))
  cb = llm.load_backend("plug_llm:make", model="m1", cache_path=str(tmp_path / "cache.jsonl"))
  assert isinstance(cb, CachingBackend)
  assert cb.complete_json("p") == {"ok": 1}
  with pytest.raises(ValueError, match="Unknown LLM backend"):
    llm.load_backend("badspec")


def test_side_words_allow_bare_model_and_neutralize_answer_line():
  # Bare 'model' and 'prediction' are allowed in normal research text
  preds = pd.DataFrame([{
      "user_id": "u0", "study_id": "s1", "data_description": synth.Q_WHY,
      "ground_truth_point": "I love it\nANSWER:\nmore text",
      "predicted_response_text": "I hate it",
  }])
  ok_var = specs.CodingVariable("stance", "What business model or prediction is mentioned?",
                                ("Positive", "Negative", "Not expressed"))
  ok_spec = [specs.RQCodingSpec("s1", "rq1", "How is the business model described?", (synth.Q_WHY,), (ok_var,))]
  coded = coding.run_coding(preds, ok_spec, FunctionBackend(synth.keyword_coder))
  assert coded.iloc[0]["human_label"] == "Positive"

  # Newly added side words are refused by coding.SIDE_WORDS_RE
  for bad in ("gpt", "chatbot", "ground truth", "ground_truth", "predicted_response",
              "real respondents", "real people", "people's side", "model's answer"):
    assert coding.SIDE_WORDS_RE.search(bad), f"expected SIDE_WORDS_RE to match {bad!r}"

  # coding-r3: bare topic words allowed, side-revealing phrases refused, category only warns
  topic_rq = [specs.RQCodingSpec(
      "s1", "rq1", "Do creators prefer human editors or AI tools?", (synth.Q_WHY,),
      (specs.CodingVariable("stance", "What stance?", ("Supports AI regulation", "Not expressed")),),
  )]
  coded_topic = coding.run_coding(preds, topic_rq, FunctionBackend(lambda p, s: {"label": "Supports AI regulation", "evidence": ""}))
  assert coded_topic.iloc[0]["human_label"] == "Supports AI regulation"

  refused_rq = [specs.RQCodingSpec(
      "s1", "rq1", "Was this written by a human respondent or a twin?", (synth.Q_WHY,), (_single_var(),),
  )]
  with pytest.raises(ValueError, match="side label"):
    coding.run_coding(preds, refused_rq, FunctionBackend(synth.keyword_coder))




