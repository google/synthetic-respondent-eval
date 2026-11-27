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
"""Tests for decision parity (SPEC sections 1.5, 5, 6)."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import pytest

from synthetic_respondent_eval import data, parity, specs


def _toy_item(
    key: str,
    options: list[str],
    human_ans: list[str],
    twin_ans: list[str],
    *,
    study_id: str = "s1",
    question_id: str = "",
    qtype: str = "",
    twin_valid: list[bool] | None = None,
) -> data.Item:
  users = tuple(f"u{i:02d}" for i in range(len(human_ans)))
  opt_t = tuple(options)
  if not qtype:
    qtype = data.infer_question_type(key, opt_t)
  h_mat = np.array([data._encode_answer(a, opt_t, qtype) for a in human_ans], dtype=bool)
  t_rows = []
  valids = []
  for i, a in enumerate(twin_ans):
    enc = data._encode_answer(a, opt_t, qtype)
    ok = (twin_valid[i] if twin_valid is not None else True) and (enc is not None)
    valids.append(bool(ok))
    t_rows.append(enc if enc is not None else np.zeros(len(opt_t), dtype=bool))
  return data.Item(
      study_id=study_id, key=key, question_id=question_id, qtype=qtype,
      options=opt_t, users=users, human=h_mat, twin=np.array(t_rows, dtype=bool),
      twin_valid=np.array(valids, dtype=bool),
  )


def _check(raw: dict) -> specs.CheckSpec:
  return specs._normalize_check(raw, 0)


def _rq(rq_id: str, checks: list[dict], *, min_checks_pass: int | None = None,
        stakes: str = "p1_medium", study_id: str = "s1") -> specs.RQSpec:
  raw = {"study_id": study_id, "rq_id": rq_id, "research_question": f"RQ {rq_id}",
         "stakes": stakes, "checks": checks}
  if min_checks_pass is not None:
    raw["min_checks_pass"] = min_checks_pass
  return specs.load_rq_specs({"specs": [raw]})[0]


def _make_study_with_coded(twin: str = "perfect", n_users: int = 40, seed: int = 0):
  preds, profile = synth_mod().make_study(seed=seed, n_users=n_users, twin=twin)
  # Add deterministic coded labels derived from open-ended text as closed items.
  oe = preds[preds["data_description"] == synth_mod().Q_WHY].copy()
  def _lbl(txt: str) -> str:
    low = str(txt).lower()
    if any(w in low for w in ("love", "great")):
      return "Positive"
    if any(w in low for w in ("hate", "crash", "slow")):
      return "Negative"
    return "Not expressed"

  oe["data_description"] = specs.coded_item_description("s1", "rq12", "stance")
  oe["question_type"] = "categorical_nominal"
  oe["options"] = json.dumps(synth_mod().STANCES)
  oe["ground_truth_point"] = oe["ground_truth_point"].map(_lbl)
  oe["predicted_response_text"] = oe["predicted_response_text"].map(lambda t: _lbl(t) if t else "")
  oe["is_dropped"] = False
  full = pd.concat([preds, oe], ignore_index=True)
  norm = data.normalize_predictions(full)
  items = data.encode_items(norm)
  return items, profile, norm


def synth_mod():
  import synth
  return synth


def test_all_ten_check_types_on_toy_panels():
  likert = ["1", "2", "3", "4", "5"]
  cats = ["A", "B", "C", "D"]
  it_lik = _toy_item("Q1", likert, ["5", "5", "4", "4", "1", "1"], ["5", "4", "4", "4", "2", "1"])
  it_lik2 = _toy_item("Q2", likert, ["4", "4", "3", "3", "1", "1"], ["4", "3", "3", "3", "1", "2"])
  it_lik3 = _toy_item("Q3", likert, ["2", "2", "2", "2", "1", "1"], ["2", "2", "2", "2", "1", "1"])
  it_cat = _toy_item("Qcat", cats, ["A", "A", "A", "B", "B", "C"], ["A", "A", "B", "B", "B", "C"])
  it_grp = _toy_item("Qgrp", ["G1", "G2"], ["G1", "G1", "G1", "G2", "G2", "G2"], ["G1"] * 6)
  it_multi = _toy_item("Qmul", ["X", "Y", "Z"], ["X; Y", "X; Y", "X", "Y", "Z", "X"],
                       ["X; Y", "X", "X", "Y", "Z", "X"], qtype="multi_select")

  items = {it.key: it for it in (it_lik, it_lik2, it_lik3, it_cat, it_grp, it_multi)}
  hv = parity.RespondentView(items, "human")
  tv = parity.RespondentView(items, "twin")

  # 1. threshold
  r = parity.evaluate_check(_check({"type": "threshold", "stat": {"item": "Q1", "options": ["4", "5"]},
                                    "op": ">=", "threshold": 0.5}), hv, tv)
  assert (r.human, r.other, r.match) == (parity.TRUE, parity.TRUE, True)
  r_f = parity.evaluate_check(_check({"type": "threshold", "stat": {"item": "Q1", "options": ["5"]},
                                      "op": ">", "threshold": 0.25}), hv, tv)
  assert (r_f.human, r_f.other, r_f.match) == (parity.TRUE, parity.FALSE, False)

  # 2. order (both FALSE matches!)
  r_ord = parity.evaluate_check(_check({"type": "order",
                                        "stat_a": {"item": "Qcat", "options": ["C"]},
                                        "stat_b": {"item": "Qcat", "options": ["A"]}}), hv, tv)
  assert (r_ord.human, r_ord.other, r_ord.match) == (parity.FALSE, parity.FALSE, True)

  # 3. top_k targeted & untargeted
  r_tk_t = parity.evaluate_check(_check({"type": "top_k", "item": "Qcat", "k": 1, "target_option": "A"}), hv, tv)
  assert (r_tk_t.human, r_tk_t.other, r_tk_t.match) == (parity.TRUE, parity.FALSE, False)
  r_tk_u = parity.evaluate_check(_check({"type": "top_k", "item": "Qcat", "k": 2}), hv, tv)
  assert (r_tk_u.human, r_tk_u.other, r_tk_u.match) == (parity.TRUE, parity.TRUE, True)

  # 4. top_k_overlap
  r_ov = parity.evaluate_check(_check({"type": "top_k_overlap", "item": "Qcat", "k": 2, "min_overlap": 2}), hv, tv)
  assert (r_ov.human, r_ov.other, r_ov.match) == (parity.TRUE, parity.TRUE, True)
  r_ov_f = parity.evaluate_check(_check({"type": "top_k_overlap", "item": "Qcat", "k": 1, "min_overlap": 1}), hv, tv)
  assert (r_ov_f.human, r_ov_f.other, r_ov_f.match) == (parity.TRUE, parity.FALSE, False)

  # 5. rank_corr (exclude_options works too)
  r_rc = parity.evaluate_check(_check({"type": "rank_corr", "item": "Qcat", "min_tau": 0.5}), hv, tv)
  assert r_rc.human == parity.TRUE and r_rc.other == parity.TRUE and r_rc.match

  # 6. segment_order (using survey item as segment)
  seg = {"item": "Qgrp", "group_a": ["G1"], "group_b": ["G2"]}
  r_so = parity.evaluate_check(_check({"type": "segment_order", "stat": {"item": "Q1", "mean": True},
                                       "segment": seg}), hv, tv)
  assert (r_so.human, r_so.other, r_so.match) == (parity.TRUE, parity.TRUE, True)

  # 7. diff_threshold
  r_dt = parity.evaluate_check(_check({"type": "diff_threshold",
                                       "stat_a": {"item": "Q1", "mean": True},
                                       "stat_b": {"item": "Q3", "mean": True},
                                       "threshold": 0.3}), hv, tv)
  assert (r_dt.human, r_dt.other, r_dt.match) == (parity.TRUE, parity.TRUE, True)

  # 8. in_band (band and tolerance)
  r_ib = parity.evaluate_check(_check({"type": "in_band", "stat": {"item": "Qmul", "options": ["X"]},
                                       "band": [0.5, 0.9]}), hv, tv)
  assert (r_ib.human, r_ib.other, r_ib.match) == (parity.TRUE, parity.TRUE, True)
  r_tol = parity.evaluate_check(_check({"type": "in_band", "stat": {"item": "Q1", "mean": True},
                                        "tolerance": 0.1}), hv, tv)
  assert (r_tol.human, r_tol.other, r_tol.match) == (parity.TRUE, parity.TRUE, True)

  # 9. cross_item_rank_corr
  r_ci = parity.evaluate_check(_check({"type": "cross_item_rank_corr", "min_tau": 0.9,
                                       "stats": [{"item": "Q1", "mean": True},
                                                 {"item": "Q2", "mean": True},
                                                 {"item": "Q3", "mean": True}]}), hv, tv)
  assert (r_ci.human, r_ci.other, r_ci.match) == (parity.TRUE, parity.TRUE, True)

  # 10. diff_of_diffs (segment mode & 4-stat mode)
  r_dod = parity.evaluate_check(_check({"type": "diff_of_diffs",
                                        "stat_a": {"item": "Q1", "mean": True},
                                        "stat_b": {"item": "Q3", "mean": True},
                                        "segment": seg}), hv, tv)
  assert (r_dod.human, r_dod.other, r_dod.match) == (parity.TRUE, parity.TRUE, True)
  r_dod4 = parity.evaluate_check(_check({"type": "diff_of_diffs",
                                         "stat_a": {"item": "Q1", "mean": True},
                                         "stat_b": {"item": "Q2", "mean": True},
                                         "stat_c": {"item": "Q2", "mean": True},
                                         "stat_d": {"item": "Q3", "mean": True},
                                         "threshold": 0.0}), hv, tv)
  assert (r_dod4.human, r_dod4.other, r_dod4.match) == (parity.FALSE, parity.FALSE, True)

  # Correlation (Pearson & Spearman) inside threshold check
  r_corr = parity.evaluate_check(_check({"type": "threshold",
                                         "stat": {"corr": {"item_x": "Q1", "item_y": "Q2", "method": "pearson"}},
                                         "op": ">=", "threshold": 0.8}), hv, tv)
  assert (r_corr.human, r_corr.other, r_corr.match) == (parity.TRUE, parity.TRUE, True)
  r_sp = parity.evaluate_check(_check({"type": "threshold",
                                       "stat": {"corr": {"item_x": "Q1", "item_y": "Q2", "method": "spearman"}},
                                       "op": ">=", "threshold": 0.8}), hv, tv)
  assert (r_sp.human, r_sp.other, r_sp.match) == (parity.TRUE, parity.TRUE, True)


def test_ties_empty_segments_and_degenerate_panels_give_inconclusive():
  it_tie = _toy_item("Qtie", ["A", "B", "C"], ["A", "B", "A", "B"], ["A", "A", "A", "A"])
  it_grp = _toy_item("Qgrp", ["G1", "G2"], ["G1", "G1", "G1", "G1"], ["G1", "G1", "G1", "G1"])
  items = {it.key: it for it in (it_tie, it_grp)}
  hv = parity.RespondentView(items, "human")
  tv = parity.RespondentView(items, "twin")

  # Tie across rank k=1 on human -> INCONCLUSIVE on both, match=False
  r_top1 = parity.evaluate_check(_check({"type": "top_k", "item": "Qtie", "k": 1, "target_option": "A"}), hv, tv)
  assert (r_top1.human, r_top1.other, r_top1.match) == (parity.INCONCLUSIVE, parity.TRUE, False)

  r_top1_u = parity.evaluate_check(_check({"type": "top_k", "item": "Qtie", "k": 1}), hv, tv)
  assert (r_top1_u.human, r_top1_u.other, r_top1_u.match) == (parity.INCONCLUSIVE, parity.INCONCLUSIVE, False)

  # Equal order -> INCONCLUSIVE
  r_ord = parity.evaluate_check(_check({"type": "order",
                                        "stat_a": {"item": "Qtie", "options": ["A"]},
                                        "stat_b": {"item": "Qtie", "options": ["B"]}}), hv, tv)
  assert (r_ord.human, r_ord.other, r_ord.match) == (parity.INCONCLUSIVE, parity.TRUE, False)

  # Empty segment (G2 has 0 users) -> INCONCLUSIVE
  r_seg = parity.evaluate_check(_check({"type": "segment_order",
                                        "stat": {"item": "Qtie", "options": ["A"]},
                                        "segment": {"item": "Qgrp", "group_a": ["G1"], "group_b": ["G2"]}}), hv, tv)
  assert (r_seg.human, r_seg.other, r_seg.match) == (parity.INCONCLUSIVE, parity.INCONCLUSIVE, False)

  # Collapsed panel in rank_corr -> other INCONCLUSIVE
  it_ok = _toy_item("Qok", ["A", "B", "C"], ["A", "A", "B", "C"], ["A", "A", "A", "A"])
  hv2 = parity.RespondentView({"Qok": it_ok}, "human")
  tv2 = parity.RespondentView({"Qok": it_ok}, "twin")
  r_rc = parity.evaluate_check(_check({"type": "rank_corr", "item": "Qok"}), hv2, tv2)
  assert (r_rc.human, r_rc.other, r_rc.match) == (parity.TRUE, parity.INCONCLUSIVE, False)

  # Fewer than 3 defined stats in cross_item_rank_corr -> INCONCLUSIVE (the spec
  # needs 3 stats; here the synthetic side has no valid answers on one item).
  it_nan = _toy_item("Qnan", ["A", "B"], ["A", "A", "B", "B"], ["", "", "", ""],
                     twin_valid=[False] * 4)
  views = {"Qok": it_ok, "Qnan": it_nan}
  hv3 = parity.RespondentView(views, "human")
  tv3 = parity.RespondentView(views, "twin")
  r_ci = parity.evaluate_check(_check({"type": "cross_item_rank_corr",
                                       "stats": [{"item": "Qok", "options": ["A"]},
                                                 {"item": "Qok", "options": ["B"]},
                                                 {"item": "Qnan", "options": ["A"]}]}), hv3, tv3)
  assert r_ci.other == parity.INCONCLUSIVE and not r_ci.match


def test_rq_verdict_rule_k_of_m_and_inconclusive_exclusion():
  # Use 3 checks with k=2:
  # rq_true: (TRUE, TRUE, FALSE) -> human_verdict=TRUE
  # rq_false: (TRUE, FALSE, FALSE) -> #TRUE+#INCONCLUSIVE=1 < 2 -> human_verdict=FALSE
  # rq_inconc: (TRUE, INCONCLUSIVE, FALSE) -> #TRUE=1 < 2, #TRUE+#INCONCLUSIVE=2 -> INCONCLUSIVE
  it = _toy_item("Q", ["A", "B"], ["A", "A", "A", "B"], ["A", "A", "A", "B"])
  it_tie = _toy_item("Qt", ["A", "B"], ["A", "A", "B", "B"], ["A", "A", "B", "B"])
  c_t = {"type": "threshold", "stat": {"item": "Q", "options": ["A"]}, "op": ">=", "threshold": 0.6}
  c_f = {"type": "threshold", "stat": {"item": "Q", "options": ["B"]}, "op": ">=", "threshold": 0.6}
  c_i = {"type": "order", "stat_a": {"item": "Qt", "options": ["A"]}, "stat_b": {"item": "Qt", "options": ["B"]}}

  rqs = [
      _rq("rq_true", [c_t, c_t, c_f], min_checks_pass=2, stakes="p0_high"),
      _rq("rq_false", [c_t, c_f, c_f], min_checks_pass=2, stakes="p2_low"),
      _rq("rq_inconc", [c_t, c_i, c_f], min_checks_pass=2, stakes="p1_medium"),
  ]
  res = parity.grade_rqs(rqs, [it, it_tie], n_resamples=50, seed=0)
  by_id = res.rqs.set_index("rq_id")
  assert by_id.loc["rq_true", "human_verdict"] == parity.TRUE
  assert by_id.loc["rq_true", "human_state"] == "CONCLUSIVE"
  assert bool(by_id.loc["rq_true", "pass"]) is True
  assert 0.0 <= by_id.loc["rq_true", "ceiling"] <= 1.0

  assert by_id.loc["rq_false", "human_verdict"] == parity.FALSE
  assert by_id.loc["rq_false", "human_state"] == "CONCLUSIVE"
  assert bool(by_id.loc["rq_false", "pass"]) is True

  assert by_id.loc["rq_inconc", "human_verdict"] == parity.INCONCLUSIVE
  assert by_id.loc["rq_inconc", "human_state"] == "INCONCLUSIVE"
  assert math.isnan(by_id.loc["rq_inconc", "ceiling"])
  assert res.summary["n_rqs_conclusive"] == 2
  assert res.summary["n_rqs_inconclusive"] == 1
  assert res.summary["raw_parity"] == pytest.approx(1.0)


def test_self_check_and_perfect_twin_give_full_parity(study):
  preds, profile = study
  norm = data.normalize_predictions(preds)
  items_no_coded = data.encode_items(norm)
  items_with_coded, profile_c, _ = _make_study_with_coded(twin="noisy", n_users=40, seed=0)
  rqs = specs.load_rq_specs(synth_mod().rq_specs())

  # self_check on noisy study -> 100% parity on human-conclusive RQs
  sc = parity.grade_rqs(rqs, items_with_coded, profile=profile_c, n_resamples=100, seed=7, self_check=True)
  assert sc.summary["n_rqs_error"] == 0
  assert sc.summary["raw_parity"] == pytest.approx(1.0)
  assert sc.summary["stakes_weighted_parity"] == pytest.approx(1.0)
  conc = sc.rqs[sc.rqs["human_state"] == "CONCLUSIVE"]
  assert ((conc["ceiling"] >= 0.0) & (conc["ceiling"] <= 1.0)).all()

  # Missing coded item triggers status="error" on rq12 only
  err_res = parity.grade_rqs(rqs, items_no_coded, profile=profile, n_resamples=20, seed=0, self_check=True)
  assert err_res.rqs.set_index("rq_id").loc["rq12", "status"] == "error"

  # Perfect synthetic panel -> raw parity 1.0
  perf_items, perf_profile, _ = _make_study_with_coded(twin="perfect", n_users=40, seed=1)
  perf = parity.grade_rqs(rqs, perf_items, profile=perf_profile, n_resamples=100, seed=3)
  assert perf.summary["n_rqs_error"] == 0
  assert perf.summary["raw_parity"] == pytest.approx(1.0)
  assert perf.summary["stakes_weighted_parity"] == pytest.approx(1.0)


def test_ceilings_frozen_min_personas_and_small_n():
  it = _toy_item("Q", ["A", "B"], ["A", "A", "B", "A", "A", "B"], ["A", "A", "B", "B", "A", "B"])
  rqs = [_rq("r1", [{"type": "threshold", "stat": {"item": "Q", "options": ["A"]}, "op": ">=", "threshold": 0.5}],
             stakes="p0_high"),
         _rq("r2", [{"type": "threshold", "stat": {"item": "Q", "options": ["B"]}, "op": ">=", "threshold": 0.5}],
             stakes="p2_low")]
  frozen = {("s1", "r1"): 0.8, ("s1", "r2"): 0.8}
  res = parity.grade_rqs(rqs, [it], n_resamples=50, seed=0, frozen_ceilings=frozen)
  assert res.rqs["ceiling"].tolist() == [0.8, 0.8]
  assert res.summary["mean_ceiling"] == pytest.approx(0.8)
  assert res.summary["normalized_parity"] == pytest.approx(0.5 / 0.8)
  # Stakes weights: r1 (p0=9, pass=True), r2 (p2=1, pass=False) -> 9/10 = 0.9
  assert res.summary["stakes_weighted_parity"] == pytest.approx(0.9)

  # min_personas -> not_scored
  ns = parity.grade_rqs(rqs, [it], min_personas=10)
  assert (ns.rqs["status"] == "not_scored").all()
  assert math.isnan(ns.summary["raw_parity"])

  # n_users <= 2 -> ceiling NaN
  it2 = _toy_item("Q", ["A", "B"], ["A", "A"], ["A", "A"])
  res2 = parity.grade_rqs(rqs[:1], [it2], n_resamples=50, seed=0)
  assert math.isnan(res2.rqs.iloc[0]["ceiling"])


def test_distribution_view_and_grade_views():
  items_list, profile, _ = _make_study_with_coded(twin="noisy", n_users=40, seed=2)
  items_map = {it.key: it for it in items_list}
  hv = parity.RespondentView(items_map, "human", profile=profile)
  all_rqs = specs.load_rq_specs(synth_mod().rq_specs())

  # rq11 is correlation -> forecast_targets raises NotScorable
  rq_corr = [r for r in all_rqs if r.rq_id == "rq11"][0]
  with pytest.raises(parity.NotScorable):
    parity.forecast_targets(rq_corr, items_map)

  # Multi-select mean also raises NotScorable
  rq_ms_mean = _rq("ms_mean", [{"type": "threshold", "stat": {"item": synth_mod().Q_FEAT, "mean": True},
                                "op": ">=", "threshold": 0.5}])
  with pytest.raises(parity.NotScorable):
    parity.forecast_targets(rq_ms_mean, items_map)

  # Build exact human shares for all scorable targets across non-corr RQs
  scorable_rqs = [r for r in all_rqs if r.rq_id != "rq11"]
  shares: dict[str, np.ndarray] = {}
  for rq in scorable_rqs:
    for tk, ik, seg, grp in parity.forecast_targets(rq, items_map):
      if seg is None:
        shares[tk] = hv.shares(ik)
      else:
        ga, gb = hv.segment_users(seg)
        shares[tk] = hv.shares(ik, ga if grp == "A" else gb)

  dv = parity.DistributionView(shares, items_map)
  # Exact human DistributionView reproduces human conclusions on all scorable RQs
  for rq in scorable_rqs:
    for chk in rq.checks:
      cr = parity.evaluate_check(chk, hv, dv)
      if cr.human != parity.INCONCLUSIVE:
        assert cr.match, f"Mismatch on {rq.rq_id} {chk.check_type}: {cr}"

  # grade_views across exact views + correlation RQ -> rq11 not_scorable, others pass
  ceilings = {(r.study_id, r.rq_id): 0.9 for r in all_rqs}
  gv = parity.grade_views(all_rqs, items_list, [dv, dv], ceilings=ceilings, profile=profile)
  assert gv.rqs.set_index("rq_id").loc["rq11", "status"] == "not_scorable"
  assert gv.summary["raw_parity"] == pytest.approx(1.0)
  assert gv.summary["normalized_parity"] == pytest.approx(1.0 / 0.9)
  assert gv.summary["normalized_pass_rate"] == pytest.approx(1.0 / 0.9)

  # Modal tie across views where samples disagree on pass -> check & RQ verdict INCONCLUSIVE, pass=False
  dv_pass = parity.DistributionView({synth_mod().Q_SAT: np.array([0.0, 0.0, 0.0, 0.5, 0.5])}, items_map)
  dv_fail = parity.DistributionView({synth_mod().Q_SAT: np.array([0.5, 0.5, 0.0, 0.0, 0.0])}, items_map)
  rq1 = [r for r in all_rqs if r.rq_id == "rq1"][0]
  tied = parity.grade_views([rq1], items_list, [dv_pass, dv_fail], ceilings=ceilings, profile=profile)
  assert tied.checks.iloc[0]["other"] == parity.INCONCLUSIVE
  assert tied.rqs.iloc[0]["other_verdict"] == parity.INCONCLUSIVE
  assert bool(tied.rqs.iloc[0]["pass"]) is False
  assert tied.rqs.iloc[0]["pass_rate"] == pytest.approx(0.5)
  assert tied.rqs.iloc[0]["modal_share"] == pytest.approx(0.5)

  # Modal tie where tied modal tuples agree on pass -> uses agreed pass regardless of order
  rq_agree = _rq("rq_agree", [
      {"type": "threshold", "stat": {"item": synth_mod().Q_SAT, "options": ["Satisfied", "Very satisfied"]},
       "op": ">=", "threshold": 0.3},
      {"type": "threshold", "stat": {"item": synth_mod().Q_EASE, "options": ["Satisfied", "Very satisfied"]},
       "op": ">=", "threshold": 0.3},
  ], min_checks_pass=1)
  dv_tf = parity.DistributionView({
      synth_mod().Q_SAT: np.array([0.0, 0.0, 0.0, 0.5, 0.5]),
      synth_mod().Q_EASE: np.array([0.5, 0.5, 0.0, 0.0, 0.0]),
  }, items_map)
  dv_ft = parity.DistributionView({
      synth_mod().Q_SAT: np.array([0.5, 0.5, 0.0, 0.0, 0.0]),
      synth_mod().Q_EASE: np.array([0.0, 0.0, 0.0, 0.5, 0.5]),
  }, items_map)
  agreed = parity.grade_views([rq_agree], items_list, [dv_tf, dv_ft],
                              ceilings={(rq_agree.study_id, rq_agree.rq_id): 0.9}, profile=profile)
  assert bool(agreed.rqs.iloc[0]["pass"]) is True
  assert agreed.rqs.iloc[0]["other_verdict"] == parity.TRUE

  # Likert mean excludes unranked options on DistributionView
  it_dk = _toy_item("Qdk", ["Disagree", "Neutral", "Agree", "Don't know"],
                    ["Disagree", "Neutral", "Agree", "Don't know"], ["Agree"] * 4)
  dv_dk = parity.DistributionView({"Qdk": np.array([0.0, 0.25, 0.25, 0.5])}, {"Qdk": it_dk})
  assert dv_dk.mean("Qdk") == pytest.approx(2.5)  # mean rank on the 1..3 scale


def test_bad_and_ambiguous_item_refs_produce_error_status():
  it1 = _toy_item("Same prefix A", ["Yes", "No"], ["Yes", "No", "Yes"], ["Yes", "No", "Yes"])
  it2 = _toy_item("Same prefix B", ["Yes", "No"], ["Yes", "No", "Yes"], ["Yes", "No", "Yes"])
  rqs = [
      _rq("missing", [{"type": "threshold", "stat": {"item": "NoSuchItem", "options": ["Yes"]}, "threshold": 0.5}]),
      _rq("ambig", [{"type": "threshold", "stat": {"item": "Same prefix", "options": ["Yes"]}, "threshold": 0.5}]),
  ]
  res = parity.grade_rqs(rqs, [it1, it2], n_resamples=20, seed=0)
  assert (res.rqs["status"] == "error").all()


def test_determinism_relabeling_and_vectorized_parity_match():
  items_a, prof_a, norm_a = _make_study_with_coded(twin="noisy", n_users=40, seed=4)
  rqs = specs.load_rq_specs(synth_mod().rq_specs())

  r1 = parity.grade_rqs(rqs, items_a, profile=prof_a, n_resamples=100, seed=42)
  r2 = parity.grade_rqs(rqs, items_a, profile=prof_a, n_resamples=100, seed=42)
  pd.testing.assert_frame_equal(r1.rqs, r2.rqs)
  pd.testing.assert_frame_equal(r1.checks, r2.checks)
  assert r1.ceilings == r2.ceilings

  # Relabel user_ids with an order-reversing bijection + shuffle DataFrame rows
  rng = np.random.default_rng(99)
  orig_users = sorted(norm_a["user_id"].unique())
  perm_labels = [f"re_{i:03d}" for i in rng.permutation(len(orig_users))]
  relabel = dict(zip(orig_users, perm_labels, strict=True))
  norm_b = norm_a.copy()
  norm_b["user_id"] = norm_b["user_id"].map(relabel)
  norm_b = norm_b.sample(frac=1.0, random_state=7).reset_index(drop=True)
  prof_b = prof_a.copy()
  prof_b["User"] = prof_b["User"].map(relabel)
  prof_b = prof_b.sample(frac=1.0, random_state=8).reset_index(drop=True)
  items_b = data.encode_items(norm_b)

  r3 = parity.grade_rqs(rqs, items_b, profile=prof_b, n_resamples=100, seed=42)
  pd.testing.assert_frame_equal(r1.rqs, r3.rqs)
  pd.testing.assert_frame_equal(r1.checks, r3.checks)
  assert r1.ceilings == r3.ceilings

  # Verify vectorized _eval_check_batch matches scalar evaluate_check on bootstrap weights
  s_items = {it.key: it for it in items_a}
  hv = parity.RespondentView(s_items, "human", profile=prof_a)
  tv = parity.RespondentView(s_items, "twin", profile=prof_a)
  users = hv._users
  w_mat = np.zeros((10, len(users)), dtype=float)
  idx = rng.integers(0, len(users), size=(10, len(users)))
  np.add.at(w_mat, (np.arange(10)[:, None], idx), 1.0)
  tv_batch = tv._with_batch_weights(users, w_mat)
  for rq in rqs:
    for chk in rq.checks:
      batch_matches = parity._eval_check_batch(chk, hv, tv_batch)[4]
      for b in range(10):
        w_dict = {u: float(w_mat[b, i]) for i, u in enumerate(users)}
        tv_single = parity.RespondentView(s_items, "twin", profile=prof_a, weights=w_dict)
        assert bool(batch_matches[b]) == parity.evaluate_check(chk, hv, tv_single).match


def test_performance_40_users_500_resamples_under_10s():
  items, profile, _ = _make_study_with_coded(twin="noisy", n_users=40, seed=5)
  rqs = specs.load_rq_specs(synth_mod().rq_specs())
  t0 = time.perf_counter()
  res = parity.grade_rqs(rqs, items, profile=profile, n_resamples=500, seed=0)
  elapsed = time.perf_counter() - t0
  assert elapsed < 10.0, f"grade_rqs took {elapsed:.2f}s (limit 10s)"
  assert res.summary["n_rqs_error"] == 0


def test_additional_edge_cases():
  likert = ["1", "2", "3", "4", "5"]
  it_lik = _toy_item("Q1", likert, ["5", "5", "4", "1", "1", "2"], ["5", "5", "4", "1", "1", "2"],
                     question_id="qid_1", twin_valid=[True, True, True, False, False, False])
  it_grp = _toy_item("Qgrp", ["G1", "G2"], ["G1", "G1", "G1", "G2", "G2", "G2"], ["G1"] * 6)
  it_cat = _toy_item("Qcat", ["A", "B", "C"], ["A", "A", "A", "B", "B", "C"], ["A", "A", "A", "B", "B", "C"])
  items = {"Q1": it_lik, "Qgrp": it_grp, "Qcat": it_cat}
  hv = parity.RespondentView(items, "human")
  tv = parity.RespondentView(items, "twin")

  # Human panel ignores twin_valid=False; twin panel excludes dropped rows
  # Means are mean Likert ranks on the 1..5 scale (SPEC 1.5).
  assert hv.mean("Q1") == pytest.approx((5 + 5 + 4 + 1 + 1 + 2) / 6.0)
  assert tv.mean("Q1") == pytest.approx((5 + 5 + 4) / 3.0)

  # Exact question_id resolution
  assert hv._resolve("qid_1").key == "Q1"

  # threshold and diff_threshold with segment
  seg = {"item": "Qgrp", "group_a": ["G1"], "group_b": ["G2"]}
  r_ts = parity.evaluate_check(_check({"type": "threshold", "stat": {"item": "Q1", "mean": True},
                                       "segment": seg, "op": ">=", "threshold": 0.5}), hv, hv)
  assert r_ts.human == parity.TRUE and r_ts.match
  r_ds = parity.evaluate_check(_check({"type": "diff_threshold", "stat": {"item": "Q1", "mean": True},
                                       "segment": seg, "threshold": 0.5}), hv, hv)
  assert r_ds.human == parity.TRUE and r_ds.match

  # exclude_options removes "A" so "B" becomes top-1
  r_ex = parity.evaluate_check(_check({"type": "top_k", "item": "Qcat", "k": 1,
                                       "target_option": "B", "exclude_options": ["A"]}), hv, hv)
  assert r_ex.human == parity.TRUE and r_ex.match

  # DistributionView missing segment target -> not_scorable
  dv_partial = parity.DistributionView({"Q1": hv.shares("Q1")}, items)
  rq_seg = _rq("seg", [{"type": "segment_order", "stat": {"item": "Q1", "mean": True}, "segment": seg}])
  gv_ns = parity.grade_views([rq_seg], [it_lik, it_grp], [dv_partial], ceilings={("s1", "seg"): 1.0})
  assert gv_ns.rqs.iloc[0]["status"] == "not_scorable"

  # Empty rq_specs
  empty_res = parity.grade_rqs([], [it_lik])
  assert empty_res.summary["n_rqs_total"] == 0
  assert math.isnan(empty_res.summary["raw_parity"])


def test_unranked_likert_options_excluded_from_mean_and_corr():
  opts = ["1", "2", "3", "4", "5", "Don't know"]
  it_x = _toy_item("Qx", opts, ["1", "3", "5", "Don't know", "Don't know"],
                   ["1", "3", "5", "4", "Don't know"], qtype="likert_ordinal")
  it_y = _toy_item("Qy", opts, ["1", "3", "5", "2", "4"],
                   ["1", "3", "5", "2", "4"], qtype="likert_ordinal")
  items = {"Qx": it_x, "Qy": it_y}
  hv = parity.RespondentView(items, "human")

  # Shares include "Don't know" (2/5 = 0.4), while the mean rank ignores it -> (1 + 3 + 5)/3
  sh = hv.shares("Qx")
  assert sh[-1] == pytest.approx(0.4)
  assert hv.mean("Qx") == pytest.approx(3.0)

  # DistributionView from exact human shares gives the exact same mean
  dv = parity.DistributionView({"Qx": sh}, items)
  assert dv.mean("Qx") == pytest.approx(hv.mean("Qx"))

  # Correlation ignores rows where either item is "Don't know" (3 exact pairs (0,0), (0.5,0.5), (1,1))
  assert hv.corr("Qx", "Qy", "pearson") == pytest.approx(1.0)
  assert hv.corr("Qx", "Qy", "spearman") == pytest.approx(1.0)

  # All-invalid twin side does not crash argmax
  it_all_drop = _toy_item("Qdrop", opts, ["1", "3", "5"], ["", "", ""],
                          qtype="likert_ordinal", twin_valid=[False, False, False])
  tv_drop = parity.RespondentView({"Qdrop": it_all_drop}, "twin")
  assert math.isnan(tv_drop.mean("Qdrop"))


def test_threshold_with_segment_uses_group_difference():
  """SPEC 1.5: threshold + segment evaluates stat|A - stat|B op threshold."""
  it_q = _toy_item("Q", ["A", "B"], ["A", "A", "A", "B", "B", "B"], ["A", "A", "B", "A", "B", "B"])
  it_g = _toy_item("G", ["G1", "G2"], ["G1", "G1", "G1", "G2", "G2", "G2"], ["G1"] * 6)
  items = {"Q": it_q, "G": it_g}
  hv = parity.RespondentView(items, "human")
  tv = parity.RespondentView(items, "twin")
  seg = {"item": "G", "group_a": ["G1"], "group_b": ["G2"]}
  # Human: share(A|G1)=1.0, share(A|G2)=0.0 -> diff = 1.0 >= 0.5 -> TRUE
  # Twin: share(A|G1)=2/3, share(A|G2)=1/3 -> diff = 1/3 < 0.5 -> FALSE
  res = parity.evaluate_check(_check({"type": "threshold", "stat": {"item": "Q", "options": ["A"]},
                                      "segment": seg, "op": ">=", "threshold": 0.5}), hv, tv)
  assert res.human_stat == pytest.approx(1.0)
  assert res.other_stat == pytest.approx(1.0 / 3.0)
  assert (res.human, res.other, res.match) == (parity.TRUE, parity.FALSE, False)

  # Empty segment group -> INCONCLUSIVE
  seg_empty = {"item": "G", "group_a": ["G1"], "group_b": ["Missing"]}
  res_e = parity.evaluate_check(_check({"type": "threshold", "stat": {"item": "Q", "options": ["A"]},
                                        "segment": seg_empty, "op": ">=", "threshold": 0.5}), hv, tv)
  assert (res_e.human, res_e.other, res_e.match) == (parity.INCONCLUSIVE, parity.INCONCLUSIVE, False)


def test_pass_rule_ignores_undecided_human_checks():
  """SPEC 5: checks (FALSE, FALSE, INCONCLUSIVE) with k=3 passes when conclusive checks match."""
  # Humans: Q1 A=0.2 (<0.5 -> FALSE), Q2 A=0.2 (<0.5 -> FALSE), Qtie A=0.5 == B=0.5 (INCONCLUSIVE)
  h_ans = ["A", "B", "B", "B", "B"] * 2
  it1 = _toy_item("Q1", ["A", "B"], h_ans, ["A", "B", "B", "B", "B"] * 2)
  it2_pass = _toy_item("Q2", ["A", "B"], h_ans, ["A", "B", "B", "B", "B"] * 2)
  it2_flip = _toy_item("Q2", ["A", "B"], h_ans, ["A"] * 6 + ["B"] * 4)
  it_tie_to_t = _toy_item("Qt", ["A", "B"], ["A", "B"] * 5, ["A"] * 6 + ["B"] * 4)

  checks = [
      {"type": "threshold", "stat": {"item": "Q1", "options": ["A"]}, "op": ">=", "threshold": 0.5},
      {"type": "threshold", "stat": {"item": "Q2", "options": ["A"]}, "op": ">=", "threshold": 0.5},
      {"type": "order", "stat_a": {"item": "Qt", "options": ["A"]}, "stat_b": {"item": "Qt", "options": ["B"]}},
  ]
  rq = _rq("r_false_inc", checks, min_checks_pass=3)

  # 1. self_check passes on (FALSE, FALSE, INCONCLUSIVE) with k=3
  sc = parity.grade_rqs([rq], [it1, it2_pass, it_tie_to_t], n_resamples=50, seed=0, self_check=True)
  row_sc = sc.rqs.iloc[0]
  assert (row_sc["human_verdict"], row_sc["other_verdict"]) == (parity.FALSE, parity.FALSE)
  assert bool(row_sc["pass"]) is True
  assert row_sc["checks_matched"] == 2
  assert row_sc["ceiling"] > 0.0

  # 2. Twin with (FALSE, FALSE, TRUE): verdict FALSE == FALSE, 2 matches >= min(3, 2) -> passes
  res_pass = parity.grade_rqs([rq], [it1, it2_pass, it_tie_to_t], n_resamples=50, seed=0)
  row_p = res_pass.rqs.iloc[0]
  assert (row_p["human_verdict"], row_p["other_verdict"]) == (parity.FALSE, parity.FALSE)
  assert bool(row_p["pass"]) is True
  assert row_p["twin_boot_pass_rate"] > 0.0

  # 3. Twin with (FALSE, TRUE, TRUE): verdict FALSE == FALSE, but only 1 match < min(3, 2) -> fails
  res_fail = parity.grade_rqs([rq], [it1, it2_flip, it_tie_to_t], n_resamples=50, seed=0)
  row_f = res_fail.rqs.iloc[0]
  assert (row_f["human_verdict"], row_f["other_verdict"]) == (parity.FALSE, parity.FALSE)
  assert bool(row_f["pass"]) is False

  # 4. grade_views applies the same min(k, c) rule on DistributionView
  items_map = {"Q1": it1, "Q2": it2_pass, "Qt": it_tie_to_t}
  dv_pass = parity.DistributionView({"Q1": np.array([0.2, 0.8]), "Q2": np.array([0.2, 0.8]),
                                     "Qt": np.array([0.6, 0.4])}, items_map)
  dv_fail = parity.DistributionView({"Q1": np.array([0.2, 0.8]), "Q2": np.array([0.6, 0.4]),
                                     "Qt": np.array([0.6, 0.4])}, items_map)
  gv_p = parity.grade_views([rq], list(items_map.values()), [dv_pass], ceilings={("s1", "r_false_inc"): 1.0})
  gv_f = parity.grade_views([rq], list(items_map.values()), [dv_fail], ceilings={("s1", "r_false_inc"): 1.0})
  assert bool(gv_p.rqs.iloc[0]["pass"]) is True
  assert bool(gv_f.rqs.iloc[0]["pass"]) is False


def test_per_study_content_seeded_ceilings_invariance():
  """SPEC 5/10: shuffling RQ order, adding another study, or renaming study_id keeps ceilings."""
  p1, prof1 = synth_mod().make_study(seed=0, n_users=25, study_id="s1", twin="noisy")
  p2, prof2 = synth_mod().make_study(seed=1, n_users=20, study_id="s2", twin="noisy")
  rqs_1 = [r for r in specs.load_rq_specs(synth_mod().rq_specs("s1")) if r.rq_id not in ("rq11", "rq12")]
  rqs_2 = [r for r in specs.load_rq_specs(synth_mod().rq_specs("s2")) if r.rq_id not in ("rq11", "rq12")]

  base = parity.grade_rqs(rqs_1, data.encode_items(data.normalize_predictions(p1)),
                          profile=prof1, n_resamples=200, seed=7)
  base_rqs = base.rqs.set_index("rq_id")

  # 1. Shuffled RQ order in the same study
  shuffled = parity.grade_rqs(list(reversed(rqs_1)), data.encode_items(data.normalize_predictions(p1)),
                              profile=prof1, n_resamples=200, seed=7)
  shuf_rqs = shuffled.rqs.set_index("rq_id").loc[base_rqs.index]
  assert shuf_rqs["ceiling"].tolist() == pytest.approx(base_rqs["ceiling"].tolist(), nan_ok=True)
  assert shuf_rqs["twin_boot_pass_rate"].tolist() == pytest.approx(
      base_rqs["twin_boot_pass_rate"].tolist(), nan_ok=True)

  # 2. Adding another study's RQs before s1 (distinct user ids per study in shared Profile)
  p2_u = p2.assign(user_id="s2_" + p2["user_id"])
  prof2_u = prof2.assign(User="s2_" + prof2["User"])
  both_items = data.encode_items(data.normalize_predictions(pd.concat([p2_u, p1], ignore_index=True)))
  both_prof = pd.concat([prof2_u, prof1], ignore_index=True)
  with_other = parity.grade_rqs(rqs_2 + rqs_1, both_items, profile=both_prof, n_resamples=200, seed=7)
  s1_rows = with_other.rqs[with_other.rqs["study_id"] == "s1"].set_index("rq_id").loc[base_rqs.index]
  assert s1_rows["ceiling"].tolist() == pytest.approx(base_rqs["ceiling"].tolist(), nan_ok=True)
  assert s1_rows["twin_boot_pass_rate"].tolist() == pytest.approx(
      base_rqs["twin_boot_pass_rate"].tolist(), nan_ok=True)

  # 3. Renaming study_id consistently (s1 -> z_renamed)
  p1_ren = p1.assign(study_id="z_renamed")
  rqs_ren = [r for r in specs.load_rq_specs(synth_mod().rq_specs("z_renamed"))
             if r.rq_id not in ("rq11", "rq12")]
  ren = parity.grade_rqs(rqs_ren, data.encode_items(data.normalize_predictions(p1_ren)),
                         profile=prof1, n_resamples=200, seed=7)
  ren_rqs = ren.rqs.set_index("rq_id").loc[base_rqs.index]
  assert ren_rqs["ceiling"].tolist() == pytest.approx(base_rqs["ceiling"].tolist(), nan_ok=True)
  assert ren_rqs["twin_boot_pass_rate"].tolist() == pytest.approx(
      base_rqs["twin_boot_pass_rate"].tolist(), nan_ok=True)


def test_top_k_overlap_min_overlap_capped_at_k_eff():
  it = _toy_item("Q1", ["A", "B", "C", "D"],
                 ["A"] * 5 + ["B"] * 4 + ["C"] * 2 + ["D"] * 1,
                 ["B"] * 5 + ["A"] * 4 + ["D"] * 2 + ["C"] * 1,
                 qtype="categorical_nominal")
  hv = parity.RespondentView({"Q1": it}, "human")
  tv = parity.RespondentView({"Q1": it}, "twin")
  chk_over_k = specs.CheckSpec(check_id="ov1", check_type="top_k_overlap",
                               item="Q1", k=2, min_overlap=3)
  res = parity.evaluate_check(chk_over_k, hv, tv)
  assert (res.human, res.other, res.match) == (parity.TRUE, parity.TRUE, True)

  chk_excl = specs.CheckSpec(check_id="ov2", check_type="top_k_overlap",
                             item="Q1", k=5, min_overlap=3, exclude_options=("C", "D"))
  res_excl = parity.evaluate_check(chk_excl, hv, tv)
  assert (res_excl.other, res_excl.match) == (parity.TRUE, True)

  it_diff = _toy_item("Q1", ["A", "B", "C", "D"],
                      ["A"] * 5 + ["B"] * 4 + ["C"] * 2 + ["D"] * 1,
                      ["A"] * 5 + ["C"] * 4 + ["B"] * 2 + ["D"] * 1,
                      qtype="categorical_nominal")
  res_diff = parity.evaluate_check(
      chk_over_k, parity.RespondentView({"Q1": it_diff}, "human"),
      parity.RespondentView({"Q1": it_diff}, "twin"))
  assert (res_diff.other, res_diff.match) == (parity.FALSE, False)


def test_ceilings_depend_on_human_answers_only():
  p_perf, prof = synth_mod().make_study(seed=0, n_users=30, twin="perfect")
  p_noisy, _ = synth_mod().make_study(seed=0, n_users=30, twin="noisy")
  # Verify human answers match and twin answers differ.
  assert p_perf["ground_truth_point"].equals(p_noisy["ground_truth_point"])
  assert not p_perf["predicted_response_text"].equals(p_noisy["predicted_response_text"])
  # Also build a dropped/perturbed third twin arm with identical humans.
  p_drop = p_noisy.copy()
  p_drop.loc[::3, "predicted_response_text"] = ""

  rqs = [r for r in specs.load_rq_specs(synth_mod().rq_specs("s1")) if r.rq_id not in ("rq11", "rq12")]
  res_perf = parity.grade_rqs(rqs, data.encode_items(data.normalize_predictions(p_perf)),
                              profile=prof, n_resamples=200, seed=11)
  res_noisy = parity.grade_rqs(rqs, data.encode_items(data.normalize_predictions(p_noisy)),
                               profile=prof, n_resamples=200, seed=11)
  res_drop = parity.grade_rqs(rqs, data.encode_items(data.normalize_predictions(p_drop)),
                              profile=prof, n_resamples=200, seed=11)
  res_sc = parity.grade_rqs(rqs, data.encode_items(data.normalize_predictions(p_noisy)),
                            profile=prof, n_resamples=200, seed=11, self_check=True)

  c_perf = res_perf.rqs.set_index("rq_id")["ceiling"]
  for other in (res_noisy, res_drop, res_sc):
    c_other = other.rqs.set_index("rq_id").loc[c_perf.index, "ceiling"]
    assert c_other.tolist() == pytest.approx(c_perf.tolist(), nan_ok=True)

  # Renaming study_id or reordering RQs still changes nothing for ceilings or stability.
  p_ren = p_noisy.assign(study_id="renamed_arm")
  rqs_ren_rev = list(reversed([
      r for r in specs.load_rq_specs(synth_mod().rq_specs("renamed_arm"))
      if r.rq_id not in ("rq11", "rq12")
  ]))
  res_ren = parity.grade_rqs(rqs_ren_rev, data.encode_items(data.normalize_predictions(p_ren)),
                             profile=prof, n_resamples=200, seed=11)
  ren_rqs = res_ren.rqs.set_index("rq_id").loc[c_perf.index]
  assert ren_rqs["ceiling"].tolist() == pytest.approx(c_perf.tolist(), nan_ok=True)
  assert ren_rqs["twin_boot_pass_rate"].tolist() == pytest.approx(
      res_noisy.rqs.set_index("rq_id").loc[c_perf.index, "twin_boot_pass_rate"].tolist(), nan_ok=True)


def test_top_k_overlap_guaranteed_and_contested_ties():
  # Human top-2 is strictly {A, B} (5, 4, 2, 1)
  it_guar = _toy_item("Q1", ["A", "B", "C", "D"],
                      ["A"] * 5 + ["B"] * 4 + ["C"] * 2 + ["D"] * 1,
                      ["A"] * 5 + ["B"] * 3 + ["C"] * 3 + ["D"] * 1,
                      qtype="categorical_nominal")
  hv = parity.RespondentView({"Q1": it_guar}, "human")
  tv = parity.RespondentView({"Q1": it_guar}, "twin")
  # Guaranteed tie: twin ties rank 2 between B and C, so every top-2 ({A, B} or {A, C}) overlaps >= 1
  r_guar_t = parity.evaluate_check(
      specs.CheckSpec(check_id="gt", check_type="top_k_overlap", item="Q1", k=2, min_overlap=1), hv, tv)
  assert (r_guar_t.human, r_guar_t.other, r_guar_t.match) == (parity.TRUE, parity.TRUE, True)
  # Contested tie: min_overlap=2 -> {A, B} overlaps 2 (TRUE) while {A, C} overlaps 1 (FALSE) -> INCONCLUSIVE
  r_cont = parity.evaluate_check(
      specs.CheckSpec(check_id="ct", check_type="top_k_overlap", item="Q1", k=2, min_overlap=2), hv, tv)
  assert (r_cont.human, r_cont.other, r_cont.match) == (parity.TRUE, parity.INCONCLUSIVE, False)

  # Guaranteed FALSE tie: twin top-2 is {C, B} or {C, D}, so max overlap with {A, B} is 1 < 2
  it_gf = _toy_item("Q1", ["A", "B", "C", "D"],
                    ["A"] * 5 + ["B"] * 4 + ["C"] * 2 + ["D"] * 1,
                    ["C"] * 5 + ["B"] * 3 + ["D"] * 3 + ["A"] * 1,
                    qtype="categorical_nominal")
  r_gf = parity.evaluate_check(
      specs.CheckSpec(check_id="gf", check_type="top_k_overlap", item="Q1", k=2, min_overlap=2),
      parity.RespondentView({"Q1": it_gf}, "human"), parity.RespondentView({"Q1": it_gf}, "twin"))
  assert (r_gf.human, r_gf.other, r_gf.match) == (parity.TRUE, parity.FALSE, False)
  # Untargeted top_k also gives FALSE when every tie-break differs from human top-k
  r_gf_u = parity.evaluate_check(
      specs.CheckSpec(check_id="gfu", check_type="top_k", item="Q1", k=2),
      parity.RespondentView({"Q1": it_gf}, "human"), parity.RespondentView({"Q1": it_gf}, "twin"))
  assert (r_gf_u.human, r_gf_u.other, r_gf_u.match) == (parity.TRUE, parity.FALSE, False)

  # Human itself ties at rank 2 between B and C, k=2, min_overlap=1 -> guaranteed self-overlap >= 1
  it_htie = _toy_item("Q1", ["A", "B", "C", "D"],
                      ["A"] * 5 + ["B"] * 3 + ["C"] * 3 + ["D"] * 1,
                      ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
                      qtype="categorical_nominal")
  r_htie = parity.evaluate_check(
      specs.CheckSpec(check_id="ht", check_type="top_k_overlap", item="Q1", k=2, min_overlap=1),
      parity.RespondentView({"Q1": it_htie}, "human"), parity.RespondentView({"Q1": it_htie}, "twin"))
  assert (r_htie.human, r_htie.other, r_htie.match) == (parity.TRUE, parity.TRUE, True)


def test_item_rename_invariance_with_identical_marginals():
  rng = np.random.default_rng(7)
  opts = ["OptA", "OptB", "OptC"]
  h1 = np.repeat(opts, 8)
  h2 = rng.permutation(h1)
  t1 = rng.choice(opts, size=24)
  t2 = rng.choice(opts, size=24)

  def _run(first_name: str):
    items = [
        _toy_item(first_name, opts, list(h1), list(t1), qtype="categorical_nominal"),
        _toy_item("[single] qb", opts, list(h2), list(t2), qtype="categorical_nominal"),
    ]
    rqs = [
        _rq("r1", [{"type": "threshold", "stat": {"item": first_name, "options": ["OptA"]}, "threshold": 0.2}]),
        _rq("r2", [{"type": "threshold", "stat": {"item": "[single] qb", "options": ["OptB"]}, "threshold": 0.2}]),
    ]
    return parity.grade_rqs(rqs, items, n_resamples=200, seed=3)

  base, ren = _run("[single] qa"), _run("[single] qz")
  assert ren.rqs["ceiling"].tolist() == pytest.approx(base.rqs["ceiling"].tolist(), nan_ok=True)
  assert ren.rqs["twin_boot_pass_rate"].tolist() == pytest.approx(
      base.rqs["twin_boot_pass_rate"].tolist(), nan_ok=True)


def test_multi_select_union_share_and_distribution_view_not_scorable():
  it = _toy_item("[multiple] Features", ["Search", "Upload", "None"],
                 ["Search; Upload"] * 8 + ["None"] * 2,
                 ["Search"] * 5 + ["Upload"] * 3 + ["None"] * 2,
                 qtype="multi_select")
  rq = _rq("ms_set", [{"type": "threshold", "stat": {"item": "[multiple] Features", "options": ["Search", "Upload"]},
                       "op": ">=", "threshold": 0.7}])
  res = parity.grade_rqs([rq], [it], n_resamples=20, seed=0)
  assert res.checks.iloc[0]["human_stat"] == pytest.approx(0.8)
  assert res.checks.iloc[0]["other_stat"] == pytest.approx(0.8)
  assert bool(res.rqs.iloc[0]["pass"]) is True

  items_map = {it.key: it}
  with pytest.raises(parity.NotScorable):
    parity.forecast_targets(rq, items_map)
  dv = parity.DistributionView({it.key: np.array([0.8, 0.8, 0.2])}, items_map)
  gv = parity.grade_views([rq], [it], [dv], ceilings={("s1", "ms_set"): 1.0})
  assert gv.rqs.iloc[0]["status"] == "not_scorable"


def test_fractional_weights_shares_and_zero_weight_nan():
  it_cat = _toy_item("Qcat", ["A", "B", "C"], ["A", "B", "C"], ["A", "B", "C"], qtype="categorical_nominal")
  it_ms = _toy_item("[multiple] M", ["A", "B", "C"], ["A; B", "C", "A"], ["A; B", "C", "A"], qtype="multi_select")
  weights = {"u00": 0.1, "u01": 0.2, "u02": 0.0}
  items = {"Qcat": it_cat, "[multiple] M": it_ms}
  hv = parity.RespondentView(items, "human", weights=weights)
  tv = parity.RespondentView(items, "twin", weights=weights)

  assert hv.shares("Qcat") == pytest.approx([0.1 / 0.3, 0.2 / 0.3, 0.0])
  cr = parity.evaluate_check(
      _check({"type": "threshold", "stat": {"item": "[multiple] M", "options": ["A", "B"]},
              "op": ">=", "threshold": 0.3}),
      hv, tv,
  )
  assert cr.human_stat == pytest.approx(0.1 / 0.3)
  assert cr.human == parity.TRUE

  z_weights = {"u00": 0.0, "u01": 0.0, "u02": 0.0}
  hz = parity.RespondentView(items, "human", weights=z_weights)
  tz = parity.RespondentView(items, "twin", weights=z_weights)
  assert np.isnan(hz.shares("Qcat")).all()
  cr_z = parity.evaluate_check(
      _check({"type": "threshold", "stat": {"item": "[multiple] M", "options": ["A", "B"]},
              "op": ">=", "threshold": 0.3}),
      hz, tz,
  )
  assert math.isnan(cr_z.human_stat)
  assert cr_z.human == parity.INCONCLUSIVE





