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
"""Red-team findings on statistical validity (synthetic data only).

Each test is one finding against SPEC.md. Tests without a "# guard" comment
fail on the code they were written against; tests marked "# guard" pass and
pin an invariant that was not covered elsewhere. Round 2 findings at the end of
the file were fixed after they were filed and now guard against regressions.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import synth  # noqa: E402

from synthetic_respondent_eval import coding, data, forecast, metrics, parity, specs  # noqa: E402
from synthetic_respondent_eval.data import Item  # noqa: E402

Q_PICK = "[single] Pick one"
ABC = ["A", "B", "C"]
LIKERT5 = ["Very dissatisfied", "Dissatisfied", "Neutral", "Satisfied", "Very satisfied"]
REGION_SEGMENT = {"item": "Region", "study_id": "Profile", "group_a": ["North"],
                  "group_b": ["South"]}


def _rows(study, question, options, humans, twins, users=None, iteration=1):
  users = users or [f"u{i:03d}" for i in range(len(humans))]
  return [{"user_id": u, "study_id": study, "data_description": question,
           "options": json.dumps(options), "ground_truth_point": h,
           "predicted_response_text": t, "iteration_id": iteration}
          for u, h, t in zip(users, humans, twins, strict=True)]


def _items(rows, **kwargs):
  return data.encode_items(data.normalize_predictions(pd.DataFrame(rows), **kwargs))


def _rq(rq_id, checks, *, k=None, study="s1"):
  raw = {"study_id": study, "rq_id": rq_id, "research_question": f"RQ {rq_id}",
         "stakes": "p1_medium", "checks": checks}
  if k is not None:
    raw["min_checks_pass"] = k
  return specs.load_rq_specs({"specs": [raw]})[0]


def _share_at_least(option, threshold, question=Q_PICK):
  return {"type": "threshold", "stat": {"item": question, "options": [option]}, "op": ">=",
          "threshold": threshold}


def _profile(users, regions):
  return pd.DataFrame({"User": users, "Study id": "Profile", "Data description": "Region",
                       "Data point": regions})


def _metric(df, name, qtype="all_closed"):
  sel = df[(df["metric"] == name) & (df["question_type"] == qtype)]
  assert len(sel) == 1, f"metric row {name}/{qtype} missing"
  return sel.iloc[0]


def _index_item(human, twin, k, *, key="[single] q", qtype="categorical_nominal", options=None):
  n = len(human)
  eye = np.eye(k, dtype=bool)
  return Item(study_id="s1", key=key, question_id="", qtype=qtype,
              options=tuple(options or [f"o{i}" for i in range(k)]),
              users=tuple(f"u{i:04d}" for i in range(n)), human=eye[np.asarray(human)],
              twin=eye[np.asarray(twin)], twin_valid=np.ones(n, dtype=bool))


def _two_studies():
  a, _ = synth.make_study(seed=1, n_users=40, study_id="s1")
  b, _ = synth.make_study(seed=2, n_users=30, study_id="s2")
  return pd.concat([a, b], ignore_index=True)


def _key_metrics(preds, n_resamples=100):
  return metrics.compute_key_metrics(_items(preds.to_dict("records")), n_resamples=n_resamples,
                                     seed=0)


def _simulate_metric(seed, n_users, probs_per_item, copy_rate, metric, n_resamples=200):
  """One simulated panel: humans iid from `probs`, synthetic = human with prob `copy_rate`."""
  rng = np.random.default_rng(seed)
  items = []
  for j, probs in enumerate(probs_per_item):
    k = len(probs)
    human = rng.choice(k, size=n_users, p=probs)
    twin = np.where(rng.random(n_users) < copy_rate, human, rng.integers(0, k, size=n_users))
    items.append(_index_item(human, twin, k, key=f"[single] q{j}"))
  row = _metric(metrics.compute_key_metrics(items, n_resamples=n_resamples, seed=seed), metric)
  return float(row["estimate"]), float(row["ci_low"]), float(row["ci_high"])


# ----------------------------------------------------------------------------
# Section 10 invariants: renaming and relabeling
# ----------------------------------------------------------------------------


def test_invariance_study_rename_changes_fidelity_estimates():
  """SPEC 10: renaming studies consistently must not change any metric.

  Items are processed in sorted (study_id, key) order and every item draws its
  ceiling panels from one shared random stream, so renaming studies in a way
  that changes their sort order changes the ceilings and with them the
  headline crowd, spread, and relationship fidelity point estimates.
  """
  preds = _two_studies()
  renamed = preds.assign(study_id=preds["study_id"].map({"s1": "zz", "s2": "aa"}))
  base, other = _key_metrics(preds, 0), _key_metrics(renamed, 0)
  for name in ("crowd_fidelity", "spread_fidelity"):
    assert _metric(other, name)["estimate"] == pytest.approx(
        _metric(base, name)["estimate"], abs=1e-9), name


def test_invariance_user_relabel_changes_bootstrap_cis():
  """SPEC 10 and 3.6: relabeling user ids must not change any metric row.

  Bootstrap weights are assigned by the sort position of the user id, so a
  relabeling that reorders users gives every respondent different resampling
  weights and the reported ci_low / ci_high move (point estimates do not).
  """
  preds = _two_studies()
  users = sorted(preds["user_id"].unique())
  perm = np.random.default_rng(5).permutation(len(users))
  relabel = {u: f"p{perm[i]:04d}" for i, u in enumerate(users)}
  base = _key_metrics(preds)
  other = _key_metrics(preds.assign(user_id=preds["user_id"].map(relabel)))
  for name in ("twin_accuracy", "persona_lift", "crowd_fidelity"):
    b_row, o_row = _metric(base, name), _metric(other, name)
    assert o_row["estimate"] == pytest.approx(b_row["estimate"], abs=1e-9)
    assert (o_row["ci_low"], o_row["ci_high"]) == pytest.approx(
        (b_row["ci_low"], b_row["ci_high"]), abs=1e-9), name


def test_parity_user_relabel_changes_ceiling_when_humans_tie():
  """SPEC 10 and 5: relabeling user ids must not change ceilings or stability.

  The canonical bootstrap order sorts respondents by their human answers and
  breaks ties by user id. Respondents with identical human answers can still
  differ in profile segment and in synthetic answer, so with few items (many
  ties) a relabeling changes the human ceiling of segment checks and the
  twin_boot_pass_rate.
  """
  rng = np.random.default_rng(0)
  n = 30
  humans = [ABC[i] for i in rng.choice(3, size=n, p=[0.5, 0.3, 0.2])]
  twins = [ABC[i] for i in rng.choice(3, size=n, p=[0.4, 0.35, 0.25])]
  users = [f"u{i:03d}" for i in range(n)]
  regions = [["North", "South"][i] for i in rng.integers(0, 2, size=n)]
  rqs = [_rq("seg", [{"type": "segment_order", "stat": {"item": Q_PICK, "options": ["A"]},
                      "segment": REGION_SEGMENT}]),
         _rq("thr", [_share_at_least("A", 0.45)])]
  perm = rng.permutation(n)
  relabel = {u: f"p{perm[i]:03d}" for i, u in enumerate(users)}
  new_users = [relabel[u] for u in users]

  base = parity.grade_rqs(rqs, _items(_rows("s1", Q_PICK, ABC, humans, twins, users)),
                          profile=_profile(users, regions), n_resamples=300, seed=0)
  other = parity.grade_rqs(rqs, _items(_rows("s1", Q_PICK, ABC, humans, twins, new_users)),
                           profile=_profile(new_users, regions), n_resamples=300, seed=0)
  assert other.rqs["ceiling"].tolist() == pytest.approx(base.rqs["ceiling"].tolist())
  assert other.rqs["twin_boot_pass_rate"].tolist() == pytest.approx(
      base.rqs["twin_boot_pass_rate"].tolist())


def test_crowd_fidelity_option_order_permutation_changes_estimate():
  """Metamorphic (SPEC 3.3): the display order of nominal options is arbitrary.

  1 - TVD does not depend on option order, but the ceiling panels are drawn
  from a seeded multinomial over options in display order, so permuting the
  options of a categorical item moves the crowd fidelity point estimate (here
  by about 0.1) while accuracy and the shuffled baseline stay identical.
  """
  rng = np.random.default_rng(1)
  n = 80
  human = rng.choice(4, size=n, p=[0.4, 0.3, 0.2, 0.1])
  twin = np.where(rng.random(n) < 0.6, human, rng.integers(0, 4, size=n))
  perm = np.array([2, 0, 3, 1])
  inv = np.argsort(perm)
  base = metrics.compute_key_metrics([_index_item(human, twin, 4)], n_resamples=0)
  other = metrics.compute_key_metrics(
      [_index_item(inv[human], inv[twin], 4, options=[f"o{i}" for i in perm])], n_resamples=0)
  assert _metric(other, "twin_accuracy")["estimate"] == pytest.approx(
      _metric(base, "twin_accuracy")["estimate"])
  assert _metric(other, "crowd_fidelity")["estimate"] == pytest.approx(
      _metric(base, "crowd_fidelity")["estimate"], abs=0.02)


# ----------------------------------------------------------------------------
# Section 3: key metrics and their uncertainty
# ----------------------------------------------------------------------------


def test_crowd_fidelity_perfect_twin_likert_is_nan_on_ordinary_panel():
  """SPEC 10 and 3.6: perfect panel scores >= 100% when pooled gap >= 0.02 (NaN otherwise).

  At n=40 on bell-shaped five-point items the pooled anchor gap is < 0.02 so
  SPEC 3.6 returns NaN; at n=80 the pooled gap is >= 0.02 and a perfect panel
  scores >= 1.0.
  """
  p40, _ = synth.make_study(seed=3, n_users=40, twin="perfect")
  r40 = _metric(_key_metrics(p40, 0), "crowd_fidelity", "likert_ordinal")
  assert math.isnan(float(r40["estimate"]))
  assert int(r40["n_items"]) == 3 and int(r40["n_items_uninformative"]) >= 1

  p80, _ = synth.make_study(seed=3, n_users=80, twin="perfect")
  r80 = _metric(_key_metrics(p80, 0), "crowd_fidelity", "likert_ordinal")
  assert math.isfinite(float(r80["estimate"]))
  assert float(r80["estimate"]) >= 1.0


def test_crowd_fidelity_uniform_twin_outside_band_when_humans_are_near_flat():
  """SPEC 3.6 and 10: uninformative near-flat items stay included, and pooled gap < 0.02 gives NaN.

  With near-flat human distributions (26/25/25/24%) F_ceil - F_uni < 0.02 on
  every item, so all 3 items remain included (n_items == 3) with
  n_items_uninformative == 3, and the pooled ratio returns NaN rather than
  exploding.
  """
  rng = np.random.default_rng(0)
  n = 3000
  items = [_index_item(rng.choice(4, size=n, p=[0.26, 0.25, 0.25, 0.24]),
                       rng.integers(0, 4, size=n), 4, key=f"[single] q{j}") for j in range(3)]
  row = _metric(metrics.compute_key_metrics(items, n_resamples=0), "crowd_fidelity")
  assert math.isnan(float(row["estimate"]))
  assert int(row["n_items"]) == 3
  assert int(row["n_items_uninformative"]) == 3


def test_crowd_fidelity_dont_know_position_changes_likert_similarity():
  """SPEC 1.2: unranked options count in shares but not in distance-based scores.

  The Likert similarity runs W1 over every listed option in display order, so
  "Don't know" acts as a scale point next to whichever end it is displayed at.
  The same answers score about 84% crowd fidelity when "Don't know" is listed
  after "Very satisfied" and about 40% when it is listed first.
  """
  dk = "Don't know"
  humans = ["Very satisfied"] * 199 + ["Satisfied"]
  twins = [dk] * 60 + ["Very satisfied"] * 140
  question = "[single] How satisfied are you with the editor?"
  last = metrics.compute_key_metrics(
      _items(_rows("s1", question, LIKERT5 + [dk], humans, twins)), n_resamples=0)
  first = metrics.compute_key_metrics(
      _items(_rows("s1", question, [dk] + LIKERT5, humans, twins)), n_resamples=0)
  assert _metric(first, "twin_accuracy")["estimate"] == pytest.approx(
      _metric(last, "twin_accuracy")["estimate"])
  assert _metric(first, "crowd_fidelity")["estimate"] == pytest.approx(
      _metric(last, "crowd_fidelity")["estimate"], abs=0.05)


def test_bootstrap_persona_lift_ci_undercovers_when_top_options_are_close():
  """SPEC 3.6: every metric is recomputed fully per resample; CIs are 95% intervals.

  The leave-one-out crowd guess is computed once on the full panel and held
  fixed across resamples. When the two most popular options are close
  (40/35/25%, 30 respondents) the crowd guess itself flips between panels, the
  estimator's spread is far larger than the bootstrap shows, and the nominal
  95% interval covers the estimator's expected value only about 75% of the
  time. Truth is taken as the mean estimate over the simulated panels.
  """
  sims = np.array([_simulate_metric(s, 30, [[0.4, 0.35, 0.25]] * 5, 0.5, "persona_lift")
                   for s in range(200)])
  truth = sims[:, 0].mean()
  coverage = float(np.mean((sims[:, 1] <= truth) & (truth <= sims[:, 2])))
  assert coverage >= 0.88, f"coverage {coverage:.3f}"


def test_bootstrap_spread_fidelity_estimate_falls_outside_its_own_ci():
  """SPEC 3.6: ci_low and ci_high are estimate +/- 1.96 * bootstrap_se.

  With normal-approximation intervals centered on the estimate, the estimate
  always lies inside [ci_low, ci_high], even on near-flat items where the
  folded error |S(P_t) - S(P_h)| shifts resample draws away from the estimate.
  """
  # guard
  for probs in ([[0.26, 0.25, 0.25, 0.24]] * 4, [[0.5, 0.3, 0.15, 0.05]] * 4):
    sims = np.array([_simulate_metric(s, 40, probs, 0.5,
                                      "spread_fidelity") for s in range(80)])
    inside = float(np.mean((sims[:, 1] <= sims[:, 0]) & (sims[:, 0] <= sims[:, 2])))
    assert inside == 1.0, f"estimate outside normal CI in {1.0 - inside:.2f} of panels"




# ----------------------------------------------------------------------------
# Section 1.2: types, ranks, and missing flags
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [
    ["Satisfied", "Neutral", "Dissatisfied"],
    ["Likely", "Neutral", "Unlikely"],
    ["Often", "Sometimes", "Rarely", "Never"],
    ["Extremely satisfied", "Somewhat satisfied", "Not satisfied"],
    ["Very satisfied", "Satisfied", "Neither", "Unsatisfied", "Very unsatisfied"],
])
def test_likert_descending_scale_not_reversed(scale):
  """SPEC 1.2: a list running from a positive to a negative end is reversed.

  Reversal only triggers for a short list of "very ..." / "strongly ..." first
  labels and a short list of negative last labels, so common descending scales
  keep rank 1 on their most positive option. Likert-mean RQ checks ("mean above
  4") then read the scale upside down, and one survey can mix both directions.
  """
  ranks = data.likert_ranks(scale)
  assert ranks[0] == len(scale)
  assert ranks[-1] == 1


def test_likert_inference_misses_plain_agree_disagree_scale():
  """SPEC 1.2: options containing agreement scale stems are likert_ordinal.

  Only "strongly agree" and "somewhat agree" style stems are recognized, so a
  three-point "Agree / Neither agree nor disagree / Disagree" item is typed
  categorical_nominal and scored by exact match instead of distance.
  """
  options = ["Agree", "Neither agree nor disagree", "Disagree"]
  assert data.infer_question_type("[single] The editor is easy to use.", options) == (
      "likert_ordinal")


def test_likert_unranked_prefix_match_drops_real_scale_point():
  """SPEC 1.2: only non-scale options such as "None" or "Other" are unranked.

  Unranked detection is a prefix match, so the lowest point of the frequency
  scale "None of the time ... All of the time" is treated like "None" and
  left out of ranks, means, correlations, and distance-based accuracy.
  """
  scale = ["None of the time", "Some of the time", "Most of the time", "All of the time"]
  assert np.isfinite(data.likert_ranks(scale)).all()


def test_data_numeric_is_dropped_flag_is_ignored():
  """SPEC 1.1: is_dropped true means the synthetic answer failed and is missing.

  The flag is compared as text against "true" / "1" / "yes", so a numeric
  column holding 1.0 (what pandas produces for a boolean column with gaps)
  reads as "1.0" and the failed answers are scored as if they were valid.
  """
  frame = pd.DataFrame(_rows("s1", Q_PICK, ABC, ["A", "B", "C"], ["A", "A", "A"]))
  frame["is_dropped"] = [1.0, 0.0, float("nan")]
  assert data.normalize_predictions(frame)["twin_missing"].tolist() == [True, False, False]


# ----------------------------------------------------------------------------
# Section 5: decision parity
# ----------------------------------------------------------------------------


def test_parity_k_of_m_passes_with_opposite_rq_verdicts():
  """SPEC 5: the k-of-m verdict rule versus the k-matching-checks pass rule.

  With min_checks_pass = 1 of 2, the human panel answers FALSE (no check is
  TRUE) and the synthetic panel answers TRUE (one check is TRUE), yet the RQ
  passes because one check still matches. A panel that reaches the opposite
  research conclusion is counted toward parity. The bundled check reference
  says an RQ passes only when the two verdicts agree.
  """
  humans = ["A"] * 6 + ["B"] * 2 + ["C"] * 2
  twins = ["A"] * 6 + ["B"] * 4
  rq = _rq("k", [_share_at_least("A", 0.9), _share_at_least("B", 0.3)], k=1)
  row = parity.grade_rqs([rq], _items(_rows("s1", Q_PICK, ABC, humans, twins)),
                         n_resamples=0).rqs.iloc[0]
  assert (row["human_verdict"], row["other_verdict"]) == ("FALSE", "TRUE")
  assert not row["pass"]




def test_parity_normalized_parity_mixes_different_rq_sets():
  """SPEC 5: normalized_parity = raw parity / mean ceiling over the same RQs.

  RQs of a study with two respondents have a NaN ceiling. They still enter the
  raw parity numerator, while the mean ceiling silently skips them, so the
  ratio divides a pass rate over two RQs by a ceiling over one.
  """
  big_h, big_t = ["A"] * 14 + ["B"] * 6, ["A"] * 13 + ["B"] * 7
  rows = _rows("s1", Q_PICK, ABC, big_h, big_t) + _rows(
      "s2", Q_PICK, ABC, ["A", "B"], ["B", "B"], ["x1", "x2"])
  res = parity.grade_rqs([_rq("big", [_share_at_least("A", 0.5)]),
                          _rq("tiny", [_share_at_least("A", 0.4)], study="s2")],
                         _items(rows), n_resamples=200, seed=0)
  with_ceiling = res.rqs[res.rqs["ceiling"].notna()]
  assert len(with_ceiling) == 1 and bool(with_ceiling["pass"].iloc[0])
  expected = with_ceiling["pass"].mean() / with_ceiling["ceiling"].mean()
  assert res.summary["normalized_parity"] == pytest.approx(expected)


def test_parity_min_personas_ignores_one_respondent_segment_group():
  """SPEC 5: RQs whose smallest check involves fewer than min_personas are not_scored.

  For segment checks the respondent count is the union of both groups, so a
  segment_order check comparing nine respondents with a single respondent is
  scored at min_personas = 8, although its verdict rests on one person.
  """
  users = [f"u{i:03d}" for i in range(10)]
  humans = ["A"] * 6 + ["B"] * 4
  rq = _rq("s", [{"type": "segment_order", "stat": {"item": Q_PICK, "options": ["A"]},
                  "segment": REGION_SEGMENT}])
  res = parity.grade_rqs([rq], _items(_rows("s1", Q_PICK, ABC, humans, humans, users)),
                         profile=_profile(users, ["North"] * 9 + ["South"]), n_resamples=50,
                         min_personas=8)
  assert res.rqs["status"].iloc[0] == "not_scored"




# ----------------------------------------------------------------------------
# Guards: invariants that hold today and were not pinned elsewhere
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".csv", ".jsonl"])
def test_data_missing_like_strings_stay_real_answer_options(tmp_path, suffix):
  """SPEC 1.2: answers match options exactly; nothing may turn them into missing."""
  # guard
  options = ["None", "N/A", "NA", "null", "nan", "Yes"]
  frame = pd.DataFrame(_rows("s1", "[single] Which one?", options, options * 3, options * 3))
  path = tmp_path / f"preds{suffix}"
  if suffix == ".csv":
    frame.to_csv(path, index=False)
  else:
    path.write_text("\n".join(json.dumps(r) for r in frame.to_dict("records")),
                    encoding="utf-8")
  item = data.encode_items(data.load_predictions(path))[0]
  assert item.human.sum(axis=0).tolist() == [3] * 6
  assert item.twin.sum(axis=0).tolist() == [3] * 6
  assert bool(item.twin_valid.all())


def test_forecast_sample_sum_and_percent_boundaries():
  """SPEC 6: single-answer sums must lie in [50, 150]; percents in [0, 100]."""
  # guard
  item = _items(_rows("s1", Q_PICK, ABC, ["A", "B", "C"], ["A", "B", "C"]))[0]
  items_map = {item.key: item}
  targets = parity.forecast_targets(_rq("f", [_share_at_least("A", 0.5)]), items_map)
  key = targets[0][0]

  def sample(*percents, options=ABC):
    return {key: [{"option": o, "percent": p} for o, p in zip(options, percents, strict=True)]}

  assert forecast.parse_sample(sample(25, 25, 0), targets, items_map)[key].tolist() == (
      pytest.approx([0.5, 0.5, 0.0]))
  assert forecast.parse_sample(sample(50, 50, 50), targets, items_map)[key].sum() == (
      pytest.approx(1.0))
  invalid = [sample(20, 20, 9), sample(50, 50, 51), sample(-1, 60, 41), sample(101, 0, 0),
             sample(True, 50, 49), sample(float("nan"), 50, 50), sample("50", 25, 25),
             sample(50, 50, options=["A", "B"]), sample(50, 50, 0, options=["A", "A", "C"]),
             sample(50, 50, 0, options=["a", "B", "C"]), {}]
  for bad in invalid:
    with pytest.raises(ValueError):
      forecast.parse_sample(bad, targets, items_map)


@pytest.mark.parametrize("n_users", [1, 2])
def test_parity_ceiling_is_nan_for_two_or_fewer_respondents(n_users):
  """SPEC 5: the human ceiling is NaN when the study has 2 or fewer respondents."""
  # guard
  answers = ["A", "B"][:n_users]
  res = parity.grade_rqs([_rq("c", [_share_at_least("A", 0.5)])],
                         _items(_rows("s1", Q_PICK, ABC, answers, answers)), n_resamples=100)
  assert math.isnan(res.rqs["ceiling"].iloc[0])
  assert math.isnan(res.rqs["twin_boot_pass_rate"].iloc[0])
  assert math.isnan(res.summary["normalized_parity"])


@pytest.mark.parametrize("check", [
    {"type": "segment_order", "stat": {"item": Q_PICK, "options": ["A"]},
     "segment": REGION_SEGMENT},
    {"type": "diff_threshold", "stat": {"item": Q_PICK, "options": ["A"]},
     "segment": REGION_SEGMENT, "threshold": 0.0},
    {"type": "diff_of_diffs", "stat_a": {"item": Q_PICK, "options": ["A"]},
     "stat_b": {"item": Q_PICK, "options": ["B"]}, "segment": REGION_SEGMENT},
])
def test_parity_empty_segment_group_is_inconclusive_and_excluded(check):
  """SPEC 5: an empty segment makes the check INCONCLUSIVE and the RQ unscored for parity."""
  # guard
  users = [f"u{i:03d}" for i in range(10)]
  humans = ["A"] * 6 + ["B"] * 4
  res = parity.grade_rqs([_rq("e", [check])],
                         _items(_rows("s1", Q_PICK, ABC, humans, humans, users)),
                         profile=_profile(users, ["North"] * 10), n_resamples=50)
  assert res.checks["human"].iloc[0] == "INCONCLUSIVE"
  assert res.rqs["human_state"].iloc[0] == "INCONCLUSIVE"
  assert res.summary["n_rqs_conclusive"] == 0
  assert math.isnan(res.summary["raw_parity"])


def test_coding_kappa_undefined_below_five_pairs_or_chance_agreement_one():
  """SPEC 4: kappa is NaN with fewer than 5 pairs or when chance agreement is 1."""
  # guard
  def coded(human, twin):
    return pd.DataFrame({
        "study_id": "s1", "rq_id": "r", "user_id": [f"u{i}" for i in range(len(human))],
        "coded_variable": "v", "human_label": human, "twin_label": twin,
        "options_json": json.dumps(["Positive", "Negative", "Not expressed"])})

  mixed = ["Positive", "Negative", "Positive", "Negative"]
  few = coding.agreement(coded(mixed, mixed)).iloc[0]
  assert few["raw_agreement"] == 1.0 and math.isnan(few["cohens_kappa"])
  constant = coding.agreement(coded(["Positive"] * 6, ["Positive"] * 6)).iloc[0]
  assert constant["raw_agreement"] == 1.0 and math.isnan(constant["cohens_kappa"])
  enough = coding.agreement(coded(mixed + ["Not expressed"] * 2,
                                  mixed + ["Not expressed"] * 2)).iloc[0]
  assert enough["cohens_kappa"] == pytest.approx(1.0)
  assert math.isnan(enough["kappa_excl_both_ne"])  # only 4 informative pairs


def test_bootstrap_persona_lift_ci_covers_when_mode_is_stable():
  """SPEC 3.6: with a clear modal option the 95% persona lift interval covers."""
  # guard
  sims = np.array([_simulate_metric(s, 60, [[0.6, 0.25, 0.15]] * 5, 0.5, "persona_lift")
                   for s in range(200)])
  truth = 0.5 + 0.5 / 3 - 0.6  # synthetic accuracy minus share of the modal option
  coverage = float(np.mean((sims[:, 1] <= truth) & (truth <= sims[:, 2])))
  assert 0.90 <= coverage <= 0.99, f"coverage {coverage:.3f}"


def test_loo_likert_guess_is_lower_median_of_other_answers():
  """SPEC 3.2: the Likert LOO crowd guess is the lower median of the others' indices."""
  # guard
  scale = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
  for seed in range(150):
    rng = np.random.default_rng(seed)
    human = rng.integers(0, 5, size=int(rng.integers(2, 9)))
    item = _index_item(human, human, 5, qtype="likert_ordinal", options=scale)
    guess = np.argmax(metrics.loo_crowd_answers(item), axis=1)
    for i in range(len(human)):
      others = np.sort(np.delete(human, i))
      assert guess[i] == others[(len(others) - 1) // 2]


# ----------------------------------------------------------------------------
# Round 2 findings (fixed; kept as regression tests)
# ----------------------------------------------------------------------------


class _ShareBackend:
  """Fake forecaster: answers every prompt with the next percent for option A."""

  def __init__(self, percents_a):
    self._percents, self._calls = list(percents_a), 0

  def complete_json(self, prompt, *, system=None, **_kwargs):
    pct = self._percents[self._calls % len(self._percents)]
    self._calls += 1
    key = next(iter(json.loads(prompt.rsplit("RESPONSE TEMPLATE:", 1)[1])))
    return {key: [{"option": "A", "percent": pct}, {"option": "B", "percent": 100 - pct},
                  {"option": "C", "percent": 0}]}


def _forecast_split(percents_a):
  humans = ["A"] * 6 + ["B"] * 4
  items = _items(_rows("s1", Q_PICK, ABC, humans, humans))
  return forecast.run_forecast([_rq("f", [_share_at_least("A", 0.5)])], items,
                               _ShareBackend(percents_a), k_samples=4)


def _permute_nominal_options(preds, seed=1):
  out, rng = preds.copy(), np.random.default_rng(seed)
  for question in (synth.Q_PLAN, synth.Q_FEAT):
    sel = out["data_description"] == question
    options = json.loads(out.loc[sel, "options"].iloc[0])
    out.loc[sel, "options"] = json.dumps([options[i] for i in rng.permutation(len(options))])
  return out


def test_zero_shot_lift_is_not_paired_on_rows():
  """SPEC 3.7: lift over zero-shot is a paired comparison.

  Each arm is averaged over its own valid rows. Here both arms give the same
  answers on the five rows the zero-shot arm answered, so the paired lift is 0,
  but the synthetic arm is also scored on five harder rows the zero-shot arm
  skipped and the reported lift is -0.5. A zero-shot arm that fails on hard
  rows looks better than it is.
  """
  humans = ["A"] * 10
  twin = _items(_rows("s1", Q_PICK, ABC, humans, ["A"] * 5 + ["B"] * 5))
  zero = _items(_rows("s1", Q_PICK, ABC, humans, ["A"] * 5 + [""] * 5))
  lift = metrics.zero_shot_lift(twin, zero, n_resamples=50)
  assert _metric(lift, "twin_accuracy_lift_over_zero_shot")["estimate"] == pytest.approx(0.0)


def test_parity_ceiling_changes_when_nominal_options_are_reordered():
  """SPEC 5 and 10: ceilings depend on human answers only, not on labels or order.

  The canonical respondent order is built from one-hot answer rows in option
  display order, so listing the options of a categorical or multi-select item
  in another order reassigns bootstrap multiplicities and moves human ceilings
  (here by up to 0.05), which are the frozen denominators of normalized parity.
  """
  preds, profile = synth.make_study(seed=4, n_users=30, twin="noisy")
  rqs = [r for r in specs.load_rq_specs(synth.rq_specs()) if r.rq_id != "rq12"]
  base = parity.grade_rqs(rqs, _items(preds.to_dict("records")), profile=profile,
                          n_resamples=200, seed=0)
  other = parity.grade_rqs(rqs, _items(_permute_nominal_options(preds).to_dict("records")),
                           profile=profile, n_resamples=200, seed=0)
  assert other.rqs["pass"].tolist() == base.rqs["pass"].tolist()
  assert other.rqs["ceiling"].tolist() == pytest.approx(base.rqs["ceiling"].tolist(),
                                                        nan_ok=True)


def test_forecast_pass_depends_on_sample_order_when_samples_split():
  """SPEC 6: per-RQ `pass` is the pass of the modal sample, ties to the earliest.

  With two samples TRUE and two FALSE there is no mode. `pass` then follows
  whichever sample the model happened to return first, so the same four
  forecasts give raw parity 1.0 or 0.0 depending on their order, while
  forecast_checks reports the same check as INCONCLUSIVE and unmatched. A tie
  should not pass (or should be reported as inconclusive) in both outputs.
  """
  first, second = _forecast_split([60, 40]), _forecast_split([40, 60])
  assert first.rqs["pass_rate"].iloc[0] == second.rqs["pass_rate"].iloc[0] == 0.5
  assert bool(first.rqs["pass"].iloc[0]) == bool(second.rqs["pass"].iloc[0])


def test_parity_multi_select_option_share_exceeds_one():
  """SPEC 1.5: an option share over several options is a share of respondents.

  For multi-select items the statistic adds the per-option selection rates, so
  when 80% of respondents pick both listed options the "share" is 1.6. A
  threshold written as "at least half pick Search or Upload" is then compared
  with a number that is not a share.
  """
  question = "[multiple] Which features do you use?"
  options = ["Search", "Upload", "None of these"]
  humans = ["Search; Upload"] * 8 + ["None of these"] * 2
  check = {"type": "threshold", "stat": {"item": question, "options": ["Search", "Upload"]},
           "op": ">=", "threshold": 0.5}
  res = parity.grade_rqs([_rq("m", [check])],
                         _items(_rows("s1", question, options, humans, humans)), n_resamples=0)
  assert res.checks["human_stat"].iloc[0] <= 1.0


def test_forecast_reports_crowd_fidelity():
  """SPEC 3.7: forecaster output gives forecast crowd fidelity next to parity.

  No forecast output carries a crowd fidelity number: the summary and the RQ
  table only hold parity fields, so the forecaster baseline cannot be compared
  with the synthetic panel on the headline distribution metric.
  """
  result = _forecast_split([60, 60])
  fields = set(result.summary) | set(result.rqs.columns)
  assert any("crowd_fidelity" in name for name in fields)


def test_metrics_cis_change_when_nominal_options_are_reordered():
  """SPEC 3.6: results must not depend on labels or order.

  Respondents are sorted by answer rows in option display order before
  bootstrap multiplicities are assigned. Reordering the options of the
  categorical and multi-select items therefore changes the CIs of every
  metric, including the untouched Likert items (estimates are unchanged).
  """
  preds, _ = synth.make_study(seed=5, n_users=30, twin="noisy")
  base, other = _key_metrics(preds), _key_metrics(_permute_nominal_options(preds))
  for qtype in ("likert_ordinal", "all_closed"):
    b_row, o_row = _metric(base, "twin_accuracy", qtype), _metric(other, "twin_accuracy", qtype)
    assert o_row["estimate"] == pytest.approx(b_row["estimate"], abs=1e-12)
    assert o_row["ci_low"] == pytest.approx(b_row["ci_low"], abs=1e-9), qtype


def test_metrics_cis_change_on_item_rename_when_marginals_coincide():
  """SPEC 3.6: draws never depend on item names or their sort order.

  Items are ordered by type, options, and human counts, then by name. Two
  items with the same options and the same human counts tie, so renaming one
  of them swaps their order in the respondent signature and changes the
  bootstrap CIs (0.261..0.489 becomes 0.248..0.502 here).
  """
  rng = np.random.default_rng(2)
  h1 = np.repeat([0, 1, 2], 8)
  h2 = rng.permutation(h1)
  t1, t2 = rng.integers(0, 3, size=24), rng.integers(0, 3, size=24)

  def run(first_key):
    items = [_index_item(h1, t1, 3, key=first_key), _index_item(h2, t2, 3, key="[single] qb")]
    return _metric(metrics.compute_key_metrics(items, n_resamples=200), "twin_accuracy")

  base, renamed = run("[single] qa"), run("[single] qz")
  assert renamed["estimate"] == pytest.approx(base["estimate"])
  assert renamed["ci_low"] == pytest.approx(base["ci_low"], abs=1e-9)


def test_metrics_single_resample_reports_zero_width_ci():
  """SPEC 3.6: bootstrap_se is the SD of the finite resamples.

  With a single finite resample the SD is undefined, but the code reports
  bootstrap_se = 0 and ci_low = ci_high = estimate, which reads as certainty
  (and trips the bias flag, since any bias exceeds an SE of 0).
  """
  rng = np.random.default_rng(0)
  human = rng.integers(0, 3, size=30)
  twin = np.where(rng.random(30) < 0.6, human, rng.integers(0, 3, size=30))
  row = _metric(metrics.compute_key_metrics([_index_item(human, twin, 3)], n_resamples=1),
                "twin_accuracy")
  assert math.isnan(row["bootstrap_se"])
  assert math.isnan(row["ci_low"]) and math.isnan(row["ci_high"])


def test_metrics_accuracy_ci_leaves_unit_interval():
  """SPEC 3.1 and 3.6: accuracies lie in [0, 1], and so should their intervals.

  The normal interval is symmetric around the estimate, so a panel with 29 of
  30 answers right reports twin_accuracy 0.967 with ci_high above 1. Bounded
  metrics need their interval clipped to the metric's range.
  """
  human = np.array([0, 1, 2] * 10)
  twin = human.copy()
  twin[0] = 1
  row = _metric(metrics.compute_key_metrics([_index_item(human, twin, 3)], n_resamples=200),
                "twin_accuracy")
  assert row["ci_low"] >= 0.0 and row["ci_high"] <= 1.0


def test_likert_descending_numeric_scale_not_reversed():
  """SPEC 1.2: a list running from the positive to the negative end is reversed.

  A 0..10 scale listed as 10, 9, ..., 0 keeps rank 1 on "10" and rank 11 on
  "0", so its Likert mean reads upside down relative to the same scale listed
  ascending, and RQ thresholds on the mean flip meaning.
  """
  descending = [str(i) for i in range(10, -1, -1)]
  ranks = data.likert_ranks(descending)
  assert ranks[0] == 11 and ranks[-1] == 1
