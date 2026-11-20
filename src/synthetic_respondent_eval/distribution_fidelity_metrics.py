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

"""Distribution-fidelity and mode-collapse metrics for twin vs. human answers.

Item-level metrics (`item_accuracy_metrics`, `baseline_skill_metrics`) score
each (persona, question) pair separately, so a twin that always answers the
modal option looks good while erasing the spread of opinion that survey
inference depends on ("pick a number 1-10": humans spread out, the LLM is a
spike). This module compares, per question, the *distribution* of twin answers
across personas with the distribution of human answers across the *same*
personas.

Aggregation of Monte Carlo iterations (one answer per persona-question):
  A persona-question can be held out in several iterations, i.e. the twin was
  sampled several times. The primary ("persona") variant gives every persona
  total mass 1, split evenly across its valid twin samples (the persona's
  empirical answer distribution). The population twin distribution is the
  mean of those per-persona distributions: the distribution of one random
  twin draw for a random persona, which matches how the human distribution
  (one answer per persona) is formed. Taking the per-persona mode instead
  would manufacture extra collapse. The "pooled" variant counts every
  iteration sample equally (personas held out more often weigh more).
  Only personas with both a human answer and >= 1 valid twin sample enter a
  question's comparison.

Metrics per question type:
  * Likert / ordinal (`likert_ordinal`): TVD over scale points, 1-D
    Wasserstein distance on the [0, 1]-normalized scale, entropy ratio
    H_twin / H_human, SD ratio of the answer distributions, SD ratio of
    per-persona means (same estimand as `likert_bias_calibration`'s
    dispersion ratio), top-1 share twin vs. human, plurality agreement.
  * Categorical single choice (`categorical_nominal`): TVD, entropy ratio,
    effective-number-of-options (exp entropy) ratio, top-1 share twin vs.
    human, plurality agreement (twin argmax == human argmax; ties count as
    agreement when the tied sets intersect).
  * Multi-select: mean absolute error of per-option selection rates, mean
    number of options selected per persona (twin vs. human), top-k option
    set overlap, and the ratio of summed Bernoulli variances r(1-r) (< 1
    means options are chosen more uniformly across personas by the twin).
  * Within-persona collapse (all types): over persona-questions with >= 2
    twin samples, the share where all samples are identical and the mean
    pairwise disagreement (label mismatch; Jaccard distance for
    multi-select). Compare with the Gini-Simpson index of the human
    distribution (the probability that two random personas disagree) to judge
    whether Monte Carlo spread is real.
  * Collapse alarm (single-choice types): human top-1 share below a threshold
    (plurality, not majority) AND twin entropy ratio below a threshold.

Optional V2 column `predicted_distribution`: a JSON object mapping option
label / scale value -> probability per row (for multi-select: per-option
selection probability). When present, the per-persona mean of those
distributions is averaged over personas into an expected twin distribution
and compared with the human distribution (`tvd_expected`,
`entropy_ratio_expected`, `selection_rate_mae_expected`).

Crowd fidelity (baseline-to-ceiling): raw TVD / Wasserstein / MAE have no
natural zero, so each question gets a fidelity score F = 1 - wasserstein_norm
(Likert), 1 - tvd (categorical), 1 - selection_rate_mae (multi-select), and
two reference panels built from the human distribution h and the number n of
personas in the question's comparison:
  * `fidelity_uniform`: a know-nothing panel. Likert / categorical: uniform over
    the options. Multi-select: every option selected at the human mean
    selection rate across options (knows how many options people pick, not
    which).
  * `fidelity_ceiling`: expected F of a person-blind panel that draws n answers
    from h, compared with an independent n-person draw from h (parametric
    bootstrap: multinomial for single choice, independent Bernoulli per option
    for multi-select; fixed seed, `fidelity_ceiling_draws` draws). This is the
    sampling-noise ceiling at that n: a real second human panel of the same
    size would score about this.
`crowd_fidelity` = (mean F - mean F_uniform) / (mean F_ceiling - mean
F_uniform) over the questions of a slice (ratio of means, not mean of ratios):
0 = no better than uniform, 1 = as close to the crowd as a fresh human panel
of the same size (> 1 is possible; NaN when the denominator is below
MIN_RATIO_DENOMINATOR, e.g. near-uniform human answers at small n). The
"ceiling" columns are a same-N human reference, not an upper bound. In the
bootstrap, F and F_uniform are recomputed from the
resampled personas; the per-question ceiling is held at its full-sample value
(re-simulating it for every resample is ~num_resamples x more expensive and
its sampling variation is second order next to the twin/human resampling).

Spread fidelity (baseline-to-reference for answer dispersion, a normalized
ladder diagnostic next to the median entropy ratio): per question, the
normalized spread S = H / log(K) (single choice, natural log) or, for
multi-select, the summed per-option Bernoulli entropy / (K * log 2). Every
entropy here is the Miller-Madow estimate H_plugin + (m - 1) / (2 N) (m =
occupied bins, N = panel size; per option for multi-select), applied
identically to the human panel, the twin panel and both panels of the
reference simulation, so the small-N downward bias of plug-in entropy cancels
in the normalized score. The twin side is an n-matched panel: one draw per
persona from that persona's twin answer distribution (its Monte Carlo samples;
`spread_twin_draws` such panels, seeded per question), so the twin panel has
the same size and lumpiness as the human one (averaging several samples per
persona would make the twin look wider than a same-N human panel). Error
E = mean over twin panels of |S(twin panel) - S(human)|. References:
`spread_error_collapse` = S(human) (every twin gives the same answer, S = 0)
and `spread_error_ceiling` = expected |S(a) - S(b)| for two independent
n-person panels drawn from h (the same-N human reference; same parametric
bootstrap and seeds as `fidelity_ceiling`).
`spread_fidelity` = (mean E_collapse - mean E) / (mean E_collapse - mean
E_ceiling) (ratio of means; 1 = same-n human panel, 0 = collapsed, < 0 =
worse than collapse, e.g. over-dispersed).
`spread_direction` is -1 (too narrow), 0 (mean S_twin / S_human within
[0.8, 1.25]) or +1 (too wide), summarized as `share_too_narrow` /
`share_within_band` / `share_too_wide`.

Ratio guard: `crowd_fidelity` / `spread_fidelity` rows also carry their
`numerator` and `denominator`, and are NaN when the denominator is below
MIN_RATIO_DENOMINATOR (also inside bootstrap resamples).

Fixed reference (optional `reference` = full-panel human answers, e.g. the
N=329 consolidated panel via `reference_from_consolidated`): adds
`*_fixed_ref` variants of every crowd / spread column and summary row. The
human side is then the fixed reference distribution h_ref of N_ref
respondents (held fixed across persona resamples; only the twin panel is
resampled), and the same-N human reference is two-sample at (n_twin, N_ref):
an n_twin-person panel vs. an N_ref-person panel, both drawn from h_ref.
Without a reference the output is unchanged (Wave 0 comparability).

Persona weights (optional, e.g. post-stratification weights): every persona's
mass is multiplied by its weight (normalized to mean 1 over the run's
personas; personas without a weight get 1) in the point estimate and in every
bootstrap / jackknife resample. Without weights the output is unchanged.

Uncertainty: persona-cluster bootstrap (personas are the independent unit);
every resample reweights personas consistently across all questions. CIs are
BCa by default (`ci_method` column): top-1 share, entropy and Gini-Simpson are
biased plug-in functionals whose bootstrap distribution is shifted away from
the estimate, so plain percentile intervals were skewed or excluded it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import io
import json
import math
import os
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import scale_value_parser
from synthetic_respondent_eval import _io as gfile

LIKERT = baseline_skill_metrics.LIKERT
CATEGORICAL = baseline_skill_metrics.CATEGORICAL
MULTI_SELECT = baseline_skill_metrics.MULTI_SELECT
SINGLE_CHOICE_TYPES: tuple[str, ...] = (LIKERT, CATEGORICAL)
DISTRIBUTION_TYPES: tuple[str, ...] = (LIKERT, CATEGORICAL, MULTI_SELECT)

PREDICTED_DISTRIBUTION_COLUMN = "predicted_distribution"

PER_QUESTION_CSV = "distribution_fidelity_per_question.csv"
SUMMARY_CSV = "distribution_fidelity_summary.csv"
DISTRIBUTIONS_CSV = "distribution_fidelity_distributions.csv"
FIGURE_PNG = "distribution_fidelity_worst_questions.png"

SLICE_ALL = "all"
_MAX_LIKERT_POINTS = 21
_EPS = 1e-12
# Parametric-bootstrap draws for the per-question sampling-noise ceiling.
DEFAULT_FIDELITY_CEILING_DRAWS = 2000
CROWD_FIDELITY = "crowd_fidelity"
SPREAD_FIDELITY = "spread_fidelity"
# Twin/human spread ratio band counted as "within band" (spread_direction 0).
SPREAD_BAND: tuple[float, float] = (0.8, 1.25)
# n-matched single-draw twin panels per question for the spread error.
DEFAULT_SPREAD_TWIN_DRAWS = 20
# crowd_fidelity / spread_fidelity are NaN when their denominator (reference
# gap between the know-nothing panel and the same-N human reference) is below
# this: tiny gaps make the ratio explode at small n.
MIN_RATIO_DENOMINATOR = 0.02
# Suffix of the fixed-reference variants (twin vs. a full-panel reference).
FIXED_REF_SUFFIX = "_fixed_ref"
# Single-choice reference questions must keep at least this share of their
# mass on the run's option labels; otherwise the question has no reference.
_MIN_REFERENCE_COVERAGE = 0.95

# Canonical persona-cluster bootstrap settings (see bootstrap_intervals).
BootstrapConfig = bootstrap_intervals.BootstrapConfig


@dataclasses.dataclass(frozen=True)
class CollapseAlarmConfig:
  """Thresholds for the mode-collapse alarm (single-choice questions only)."""

  max_human_top1_share: float = 0.5
  max_entropy_ratio: float = 0.6


# --------------------------------------------------------------------------
# Row parsing
# --------------------------------------------------------------------------


@dataclasses.dataclass
class _QuestionData:
  """Persona-level answer matrices for one question (rows = personas)."""

  question_key: str
  study_id: str
  question_type: str
  labels: tuple[str, ...]
  positions: Optional[np.ndarray]  # Likert scale points on [0, 1].
  user_idx: np.ndarray  # Indices into the global persona list.
  human: np.ndarray  # One-hot (single choice) or 0/1 selections.
  twin: np.ndarray  # Per-persona mean over samples.
  twin_counts: np.ndarray  # Per-persona sum over samples (pooled variant).
  n_samples: np.ndarray
  within_multi: np.ndarray  # 1.0 when the persona has >= 2 twin samples.
  within_identical: np.ndarray
  within_disagreement: np.ndarray
  expected: Optional[np.ndarray] = None  # V2 predicted distributions.
  expected_mask: Optional[np.ndarray] = None


# `run_report(twin_mass=...)` values.
TWIN_MASS_SAMPLE = "sample"
TWIN_MASS_EXPECTED = "expected"
TWIN_MASSES = (TWIN_MASS_SAMPLE, TWIN_MASS_EXPECTED)
DEFAULT_EXPECTED_SMOOTHING_ALPHA = 0.05


def with_expected_twin_mass(
    q: _QuestionData, alpha: float = DEFAULT_EXPECTED_SMOOTHING_ALPHA
) -> _QuestionData:
  """Replaces sampled twin mass by the V2 predicted distribution ("V2 expected").

  Personas with a parsed `predicted_distribution` get their (Laplace-smoothed)
  expected distribution, (1 - alpha) * expected + alpha * prior, as twin mass
  instead of the one-hot decoded sample; prior is uniform over the options
  (single choice) or 0.5 per option (multi-select). Personas without a
  distribution keep their sampled mass.

  Args:
    q: Question data from `build_question_data`.
    alpha: Smoothing weight in [0, 1].

  Returns:
    `q` unchanged when it has no expected distributions, else a copy.
  """
  if q.expected is None or q.expected_mask is None:
    return q
  mask = q.expected_mask.astype(bool)
  if not mask.any():
    return q
  twin = q.twin.copy()
  k = twin.shape[1]
  prior = 0.5 if q.question_type == MULTI_SELECT else 1.0 / max(k, 1)
  twin[mask] = (1.0 - alpha) * q.expected[mask] + alpha * prior
  return dataclasses.replace(q, twin=twin)


def question_id(question_key: str) -> str:
  """Short stable id for a question that does not reveal its text."""
  return hashlib.sha1(question_key.encode("utf-8")).hexdigest()[:10]


def _is_missing(value: Any) -> bool:
  if value is None:
    return True
  if isinstance(value, (list, tuple, np.ndarray, dict)):
    return False
  try:
    return bool(pd.isna(value))
  except (TypeError, ValueError):
    return False


def _as_float(value: Any) -> Optional[float]:
  if _is_missing(value):
    return None
  try:
    f = float(value)
  except (TypeError, ValueError):
    return None
  return None if math.isnan(f) or math.isinf(f) else f


# Shared with persona_level_frames so both modules bucket answers identically.
_canonical_label = persona_level_frames.canonical_label


def _parse_distribution(value: Any) -> Optional[dict[str, float]]:
  """Parses a `predicted_distribution` cell into {raw label: probability}."""
  if _is_missing(value):
    return None
  obj = value
  if isinstance(value, (str, bytes)):
    try:
      obj = json.loads(value)
    except (TypeError, ValueError):
      return None
  if not isinstance(obj, Mapping):
    return None
  out: dict[str, float] = {}
  for k, v in obj.items():
    p = _as_float(v)
    if p is not None and p >= 0:
      out[str(k)] = out.get(str(k), 0.0) + p
  return out or None


def _likert_scale_points(
    desc: str, observed: Sequence[float]
) -> tuple[np.ndarray, float, float]:
  """Integer scale points and (lo, hi) for a Likert question."""
  lo: Optional[float] = None
  hi: Optional[float] = None
  try:
    lo, hi = scale_value_parser.get_scale_range_for_item(desc)
  except (TypeError, ValueError):
    pass
  if (
      lo is None
      or hi is None
      or hi <= lo
      or hi - lo + 1 > _MAX_LIKERT_POINTS
      or lo != round(lo)
      or hi != round(hi)
  ):
    if not observed:
      return np.array([0.0]), 0.0, 1.0
    lo, hi = float(min(observed)), float(max(observed))
    if hi <= lo:
      hi = lo + 1.0
  points = np.arange(round(lo), round(hi) + 1, dtype=float)
  return points, float(lo), float(hi)


def _snap(value: Optional[float], points: np.ndarray) -> Optional[int]:
  if value is None:
    return None
  return int(np.argmin(np.abs(points - value)))


def _within_stats(
    samples: Sequence[Any], multi_select: bool
) -> tuple[float, float, float]:
  """(has >= 2 samples, all identical, mean pairwise disagreement)."""
  n = len(samples)
  if n < 2:
    return 0.0, 0.0, 0.0
  identical = float(all(s == samples[0] for s in samples[1:]))
  dis: list[float] = []
  for i in range(n):
    for j in range(i + 1, n):
      a, b = samples[i], samples[j]
      if multi_select:
        union = len(a | b)
        dis.append(0.0 if union == 0 else 1.0 - len(a & b) / union)
      else:
        dis.append(float(a != b))
  return 1.0, identical, float(np.mean(dis))


def _build_single_choice(
    qkey: str,
    group: pd.DataFrame,
    qtype: str,
    labels: tuple[str, ...],
    gt_bins: Sequence[Optional[int]],
    pred_bins: Sequence[Optional[int]],
    exp_dists: Sequence[Optional[np.ndarray]],
    user_index: Mapping[str, int],
    positions: Optional[np.ndarray],
) -> Optional[_QuestionData]:
  """Assembles persona-level matrices for a Likert/categorical question."""
  k = len(labels)
  per_user: dict[str, dict[str, Any]] = {}
  for uid, g, p, e in zip(group["user_id"], gt_bins, pred_bins, exp_dists):
    rec = per_user.setdefault(str(uid), {"gt": None, "preds": [], "exps": []})
    if rec["gt"] is None and g is not None:
      rec["gt"] = g
    if p is not None:
      rec["preds"].append(p)
    if e is not None:
      rec["exps"].append(e)
  rows = [
      (u, r) for u, r in per_user.items() if r["gt"] is not None and r["preds"]
  ]
  if not rows:
    return None
  n = len(rows)
  human = np.zeros((n, k))
  twin = np.zeros((n, k))
  counts = np.zeros((n, k))
  n_samples = np.zeros(n)
  within = np.zeros((n, 3))
  expected = np.zeros((n, k))
  expected_mask = np.zeros(n)
  for i, (_, rec) in enumerate(rows):
    human[i, rec["gt"]] = 1.0
    for p in rec["preds"]:
      counts[i, p] += 1.0
    n_samples[i] = len(rec["preds"])
    twin[i] = counts[i] / n_samples[i]
    within[i] = _within_stats(rec["preds"], multi_select=False)
    if rec["exps"]:
      expected[i] = np.mean(rec["exps"], axis=0)
      expected_mask[i] = 1.0
  has_exp = bool(expected_mask.any())
  return _QuestionData(
      question_key=qkey,
      study_id=str(group["study_id"].iloc[0]),
      question_type=qtype,
      labels=labels,
      positions=positions,
      user_idx=np.array([user_index[u] for u, _ in rows], dtype=int),
      human=human,
      twin=twin,
      twin_counts=counts,
      n_samples=n_samples,
      within_multi=within[:, 0],
      within_identical=within[:, 1],
      within_disagreement=within[:, 2],
      expected=expected if has_exp else None,
      expected_mask=expected_mask if has_exp else None,
  )


def _likert_questions(
    df: pd.DataFrame, user_index: Mapping[str, int], has_dist: bool
) -> list[_QuestionData]:
  frame = df[df["question_type"] == LIKERT]
  out: list[_QuestionData] = []
  for qkey, group in frame.groupby("question_key", sort=True):
    desc = str(group["data_description"].iloc[0])
    gts = [_as_float(v) for v in group["ground_truth_numeric"]]
    preds = [_as_float(v) for v in group["predicted_numeric"]]
    observed = [v for v in gts + preds if v is not None]
    points, lo, hi = _likert_scale_points(desc, observed)
    labels = tuple(f"{p:g}" for p in points)
    positions = (points - lo) / (hi - lo)
    exps: list[Optional[np.ndarray]] = []
    dist_col = (
        group[PREDICTED_DISTRIBUTION_COLUMN]
        if has_dist
        else [None] * len(group)
    )
    for cell in dist_col:
      parsed = _parse_distribution(cell)
      vec = np.zeros(len(points))
      if parsed:
        for key, prob in parsed.items():
          b = _snap(_as_float(key), points)
          if b is not None:
            vec[b] += prob
      exps.append(vec / vec.sum() if vec.sum() > 0 else None)
    q = _build_single_choice(
        str(qkey),
        group,
        LIKERT,
        labels,
        [_snap(v, points) for v in gts],
        [_snap(v, points) for v in preds],
        exps,
        user_index,
        positions,
    )
    if q is not None:
      out.append(q)
  return out


def _option_vector(
    d: Optional[dict[str, float]], pos: Mapping[str, int], normalize: bool
) -> Optional[np.ndarray]:
  """Maps {label: prob} to a vector over the option universe."""
  if not d:
    return None
  v = np.zeros(len(pos))
  for lab, prob in d.items():
    v[pos[lab]] += prob
  if normalize:
    return v / v.sum() if v.sum() > 0 else None
  return np.clip(v, 0.0, 1.0)


def _choice_questions(
    df: pd.DataFrame, user_index: Mapping[str, int], has_dist: bool
) -> list[_QuestionData]:
  sets = persona_level_frames.canonical_choice_sets(df)
  out: list[_QuestionData] = []
  if sets.empty:
    return out
  for qkey, group in sets.groupby("question_key", sort=True):
    qtype = str(group["question_type"].iloc[0])
    options = tuple(group["options"].iloc[0])
    raw_opts = list(
        discrete_option_matcher.extract_discrete_options(
            str(group["data_description"].iloc[0]),
            fallback_options=options,
        )
        or []
    )
    parsed_dists: list[Optional[dict[str, float]]] = []
    dist_col = (
        group[PREDICTED_DISTRIBUTION_COLUMN]
        if has_dist
        else [None] * len(group)
    )
    for cell in dist_col:
      parsed = _parse_distribution(cell)
      if parsed is None:
        parsed_dists.append(None)
        continue
      canon: dict[str, float] = {}
      for key, prob in parsed.items():
        lab = _canonical_label(key, raw_opts)
        if lab:
          canon[lab] = canon.get(lab, 0.0) + prob
      parsed_dists.append(canon or None)
    universe = list(dict.fromkeys(o for o in options if o))
    extra: set[str] = set()
    for s in list(group["gt_set"]) + list(group["pred_set"]):
      extra |= set(s)
    for d in parsed_dists:
      if d:
        extra |= set(d)
    universe += sorted(extra - set(universe))
    if not universe:
      continue
    labels = tuple(universe)
    pos = {lab: i for i, lab in enumerate(labels)}

    if qtype == CATEGORICAL:
      gt_bins = [pos[next(iter(s))] if s else None for s in group["gt_set"]]
      pred_bins = [pos[next(iter(s))] if s else None for s in group["pred_set"]]
      q = _build_single_choice(
          str(qkey),
          group,
          CATEGORICAL,
          labels,
          gt_bins,
          pred_bins,
          [_option_vector(d, pos, True) for d in parsed_dists],
          user_index,
          None,
      )
      if q is not None:
        out.append(q)
    else:
      q = _build_multi_select(
          str(qkey),
          group,
          labels,
          pos,
          [_option_vector(d, pos, False) for d in parsed_dists],
          user_index,
      )
      if q is not None:
        out.append(q)
  return out


def _build_multi_select(
    qkey: str,
    group: pd.DataFrame,
    labels: tuple[str, ...],
    pos: Mapping[str, int],
    exp_vecs: Sequence[Optional[np.ndarray]],
    user_index: Mapping[str, int],
) -> Optional[_QuestionData]:
  """Assembles persona-level 0/1 matrices for a multi-select question.

  An empty parsed twin set counts as a valid "selected nothing" sample only if
  the raw prediction text was non-empty; otherwise it is treated as missing.

  Args:
    qkey: Question key.
    group: Rows of `canonical_choice_sets` for this question.
    labels: Option universe.
    pos: Label -> column index.
    exp_vecs: Optional per-row V2 selection probabilities.
    user_index: user_id -> global persona index.

  Returns:
    The question data, or None when no persona has both answers.
  """
  k = len(labels)
  per_user: dict[str, dict[str, Any]] = {}
  for uid, gt, pred, raw, e in zip(
      group["user_id"],
      group["gt_set"],
      group["pred_set"],
      group["predicted_response_text"],
      exp_vecs,
  ):
    rec = per_user.setdefault(str(uid), {"gt": None, "preds": [], "exps": []})
    if rec["gt"] is None and gt:
      rec["gt"] = frozenset(gt)
    if pred or (not _is_missing(raw) and str(raw).strip()):
      rec["preds"].append(frozenset(pred))
    if e is not None:
      rec["exps"].append(e)
  rows = [
      (u, r) for u, r in per_user.items() if r["gt"] is not None and r["preds"]
  ]
  if not rows:
    return None
  n = len(rows)
  human = np.zeros((n, k))
  counts = np.zeros((n, k))
  n_samples = np.zeros(n)
  within = np.zeros((n, 3))
  expected = np.zeros((n, k))
  expected_mask = np.zeros(n)
  for i, (_, rec) in enumerate(rows):
    for lab in rec["gt"]:
      human[i, pos[lab]] = 1.0
    for s in rec["preds"]:
      for lab in s:
        counts[i, pos[lab]] += 1.0
    n_samples[i] = len(rec["preds"])
    within[i] = _within_stats(rec["preds"], multi_select=True)
    if rec["exps"]:
      expected[i] = np.mean(rec["exps"], axis=0)
      expected_mask[i] = 1.0
  has_exp = bool(expected_mask.any())
  return _QuestionData(
      question_key=qkey,
      study_id=str(group["study_id"].iloc[0]),
      question_type=MULTI_SELECT,
      labels=labels,
      positions=None,
      user_idx=np.array([user_index[u] for u, _ in rows], dtype=int),
      human=human,
      twin=counts / n_samples[:, None],
      twin_counts=counts,
      n_samples=n_samples,
      within_multi=within[:, 0],
      within_identical=within[:, 1],
      within_disagreement=within[:, 2],
      expected=expected if has_exp else None,
      expected_mask=expected_mask if has_exp else None,
  )


def build_question_data(
    predictions: pd.DataFrame,
) -> tuple[list[_QuestionData], list[str]]:
  """Parses a predictions frame into per-question persona-level matrices.

  Args:
    predictions: Raw predictions frame (all_predictions.parquet schema),
      optionally with a `predicted_distribution` column.

  Returns:
    (questions, persona ids); `_QuestionData.user_idx` indexes the latter.
  """
  df = baseline_skill_metrics.add_question_key(predictions)
  if "is_dropped" in df.columns:
    df = df[~df["is_dropped"].fillna(False).astype(bool)]
  df = df[df["question_type"].isin(DISTRIBUTION_TYPES)].reset_index(drop=True)
  users = sorted(df["user_id"].astype(str).unique())
  user_index = {u: i for i, u in enumerate(users)}
  df = df.assign(user_id=df["user_id"].astype(str))
  has_dist = PREDICTED_DISTRIBUTION_COLUMN in df.columns
  questions = _likert_questions(df, user_index, has_dist)
  questions += _choice_questions(df, user_index, has_dist)
  return questions, users


# --------------------------------------------------------------------------
# Vectorized metrics (rows = bootstrap resamples)
# --------------------------------------------------------------------------


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    out = np.asarray(a, dtype=float) / np.asarray(b, dtype=float)
  return np.where(np.asarray(b) > _EPS, out, np.nan)


def _weighted_mean(w: np.ndarray, x: np.ndarray) -> np.ndarray:
  """Rows of w (B x P) applied to x (P x K) -> B x K weighted means."""
  return _safe_div(w @ x, w.sum(axis=1, keepdims=True))


def _entropy(p: np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    terms = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.0)), 0.0)
  out = terms.sum(axis=-1)
  return np.where(np.isnan(p).any(axis=-1), np.nan, out)


def _tvd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
  return 0.5 * np.abs(p - q).sum(axis=-1)


def _plurality_agreement(p: np.ndarray, q: np.ndarray) -> np.ndarray:
  pm = p >= p.max(axis=-1, keepdims=True) - 1e-9
  qm = q >= q.max(axis=-1, keepdims=True) - 1e-9
  agree = (pm & qm).any(axis=-1).astype(float)
  bad = np.isnan(p).any(axis=-1) | np.isnan(q).any(axis=-1)
  return np.where(bad, np.nan, agree)


def _sd(p: np.ndarray, v: np.ndarray) -> np.ndarray:
  m = p @ v
  return np.sqrt(np.maximum(p @ (v**2) - m**2, 0.0))


def _wasserstein(p: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
  if len(v) < 2:
    return np.zeros(p.shape[0])
  cdf_diff = np.abs(np.cumsum(p, axis=-1) - np.cumsum(q, axis=-1))[:, :-1]
  return cdf_diff @ np.diff(v)


def _topk_overlap(p: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
  k = min(k, p.shape[-1])
  if k <= 0:
    return np.full(p.shape[0], np.nan)
  tp = np.argsort(-p, axis=-1, kind="stable")[:, :k]
  tq = np.argsort(-q, axis=-1, kind="stable")[:, :k]
  inter = np.array([len(set(a) & set(b)) for a, b in zip(tp, tq)], dtype=float)
  out = inter / k
  bad = np.isnan(p).any(axis=-1) | np.isnan(q).any(axis=-1)
  return np.where(bad, np.nan, out)


def fidelity_score(
    question_type: str,
    p: np.ndarray,
    h: np.ndarray,
    positions: Optional[np.ndarray] = None,
) -> np.ndarray:
  """Per-question fidelity F of panel distribution(s) `p` vs. human `h`.

  Args:
    question_type: LIKERT, CATEGORICAL or MULTI_SELECT.
    p: (B, K) panel shares (single choice) or selection rates (multi-select).
    h: (B, K) human shares / selection rates (broadcastable to `p`).
    positions: Likert scale points on [0, 1] (for the Wasserstein distance).

  Returns:
    (B,) array: 1 - wasserstein_norm (Likert), 1 - tvd (categorical; also
    Likert without positions), 1 - mean |p - h| (multi-select).
  """
  p = np.atleast_2d(np.asarray(p, dtype=float))
  h = np.broadcast_to(np.atleast_2d(np.asarray(h, dtype=float)), p.shape)
  if question_type == MULTI_SELECT:
    return 1.0 - np.abs(p - h).mean(axis=-1)
  if question_type == LIKERT and positions is not None:
    return 1.0 - _wasserstein(p, h, np.asarray(positions, dtype=float))
  return 1.0 - _tvd(p, h)


def uniform_reference(question_type: str, h: np.ndarray) -> np.ndarray:
  """Know-nothing reference panel for human distribution(s) `h` (B x K).

  Likert / categorical: uniform over the K options. Multi-select: every option
  selected at the human mean selection rate across options.
  """
  h = np.atleast_2d(np.asarray(h, dtype=float))
  k = h.shape[-1]
  if question_type == MULTI_SELECT:
    return np.repeat(h.mean(axis=-1, keepdims=True), k, axis=-1)
  return np.full(h.shape, 1.0 / max(k, 1))


def fidelity_ceiling(
    question_type: str,
    h: np.ndarray,
    n: int,
    positions: Optional[np.ndarray] = None,
    num_draws: int = DEFAULT_FIDELITY_CEILING_DRAWS,
    seed: Any = 0,
    n_ref: Optional[int] = None,
) -> float:
  """Expected F of a person-blind n-person panel drawn from `h`.

  Both the panel and the "truth" are independent draws from `h` (multinomial
  for single choice, independent Bernoulli per option for multi-select), so
  this is the fidelity a fresh human panel of the same size would get: the
  same-N human reference (sampling noise at that n; not an upper bound).

  Args:
    question_type: LIKERT, CATEGORICAL or MULTI_SELECT.
    h: (K,) human shares (single choice) or selection rates (multi-select).
    n: Personas in the question's comparison (size of the scored panel).
    positions: Likert scale points on [0, 1].
    num_draws: Parametric-bootstrap draws.
    seed: Seed (anything `np.random.default_rng` accepts).
    n_ref: Size of the "truth" panel; None = n (same-N, two equal panels). With
      a fixed full-panel reference this is N_ref.

  Returns:
    Mean F over the draws (NaN when n < 1, num_draws < 1 or h is invalid).
  """
  draws = _two_panel_draws(question_type, h, n, num_draws, seed, n_ref)
  if draws is None:
    return math.nan
  a, b = draws
  return float(np.mean(fidelity_score(question_type, a, b, positions)))


def _two_panel_draws(
    question_type: str,
    h: np.ndarray,
    n: int,
    num_draws: int,
    seed: Any,
    n_ref: Optional[int] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
  """Two independent panels drawn from `h` (num_draws x K each).

  Multinomial for single choice, independent Bernoulli per option for
  multi-select. Shared by `fidelity_ceiling` and `spread_ceiling` so both use
  the same parametric bootstrap (and, for the same seed, the same draws).

  Args:
    question_type: LIKERT, CATEGORICAL or MULTI_SELECT.
    h: (K,) human shares / selection rates.
    n: Size of panel a.
    num_draws: Draws.
    seed: Seed (anything `np.random.default_rng` accepts).
    n_ref: Size of panel b; None = n.

  Returns:
    (a, b) share / rate matrices, or None when the inputs are invalid.
  """
  h = np.asarray(h, dtype=float).ravel()
  m = n if n_ref is None else int(n_ref)
  if n < 1 or m < 1 or num_draws < 1 or h.size == 0 or not np.isfinite(h).all():
    return None
  rng = np.random.default_rng(seed)
  if question_type == MULTI_SELECT:
    rates = np.clip(h, 0.0, 1.0)
    a = rng.binomial(n, rates, size=(num_draws, h.size)) / n
    b = rng.binomial(m, rates, size=(num_draws, h.size)) / m
  else:
    total = np.clip(h, 0.0, None).sum()
    if total <= 0:
      return None
    probs = np.clip(h, 0.0, None) / total
    a = rng.multinomial(n, probs, size=num_draws) / n
    b = rng.multinomial(m, probs, size=num_draws) / m
  return a, b


def spread_entropy(
    question_type: str, p: np.ndarray, n: Any = None
) -> np.ndarray:
  """Normalized answer spread of panel distribution(s) `p` (B x K).

  Single choice: Shannon entropy H(p) / log(K) (natural log; NaN for K < 2).
  Multi-select: options are not exclusive, so the spread is the sum over
  options of the Bernoulli entropy of each selection rate, normalized by its
  maximum K * log(2).

  Args:
    question_type: LIKERT, CATEGORICAL or MULTI_SELECT.
    p: (B, K) shares / selection rates.
    n: Optional panel size(s) (scalar or (B,)). When given, every entropy is the
      Miller-Madow estimate H_plugin + (m - 1) / (2 n), m = occupied bins (per
      option for multi-select: + 1 / (2 n) when 0 < rate < 1), which removes the
      first-order small-n downward bias of the plug-in entropy. Values can then
      slightly exceed 1.

  Returns:
    (B,) normalized spread.
  """
  p = np.atleast_2d(np.asarray(p, dtype=float))
  k = p.shape[-1]
  inv2n = None
  if n is not None:
    nn = np.broadcast_to(np.asarray(n, dtype=float), (p.shape[0],))
    inv2n = np.where(nn > 0, 1.0 / (2.0 * np.where(nn > 0, nn, 1.0)), np.nan)
  if question_type == MULTI_SELECT:
    r = np.clip(p, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
      terms = np.where(r > 0, -r * np.log(np.where(r > 0, r, 1.0)), 0.0)
      terms += np.where(
          r < 1, -(1 - r) * np.log(np.where(r < 1, 1 - r, 1.0)), 0.0
      )
    total = terms.sum(axis=-1)
    if inv2n is not None:
      total = total + ((r > _EPS) & (r < 1 - _EPS)).sum(axis=-1) * inv2n
    out = total / (k * math.log(2.0)) if k else np.full(p.shape[0], np.nan)
    return np.where(np.isnan(p).any(axis=-1), np.nan, out)
  if k < 2:
    return np.full(p.shape[0], np.nan)
  h = _entropy(p)
  if inv2n is not None:
    occupied = (np.nan_to_num(p) > _EPS).sum(axis=-1)
    h = h + np.maximum(occupied - 1, 0) * inv2n
  return h / math.log(k)


def spread_ceiling(
    question_type: str,
    h: np.ndarray,
    n: int,
    num_draws: int = DEFAULT_FIDELITY_CEILING_DRAWS,
    seed: Any = 0,
    n_ref: Optional[int] = None,
) -> float:
  """Expected spread error between two independent panels drawn from `h`.

  Two-sample (human vs. human), exactly like `fidelity_ceiling`: mean
  |S(a) - S(b)| over the draws, panel a of size n and panel b of size n_ref
  (None = n), each spread estimated with Miller-Madow at its own size (the
  estimator used for the twin and human panels).
  """
  m = n if n_ref is None else int(n_ref)
  draws = _two_panel_draws(question_type, h, n, num_draws, seed, n_ref)
  if draws is None:
    return math.nan
  a, b = draws
  d = np.abs(
      spread_entropy(question_type, a, n) - spread_entropy(question_type, b, m)
  )
  return float(np.nanmean(d)) if np.isfinite(d).any() else math.nan


def _question_seed(q: _QuestionData, seed: int, stream: int = 0) -> list[int]:
  """RNG seed for one question (independent of question order)."""
  out = [int(seed), int(question_id(q.question_key), 16)]
  return out + [int(stream)] if stream else out


def question_spread_ceiling(
    q: _QuestionData,
    num_draws: int = DEFAULT_FIDELITY_CEILING_DRAWS,
    seed: int = 0,
    h: Optional[np.ndarray] = None,
    n_ref: Optional[int] = None,
) -> float:
  """`spread_ceiling` at the full-sample h and n (same seed scheme as F).

  Args:
    q: Question data.
    num_draws: Parametric-bootstrap draws.
    seed: Base seed.
    h: Distribution to draw from; None = the (unweighted) human mean.
    n_ref: Size of the reference panel (fixed-reference mode); None = n.

  Returns:
    The same-N (or (n, n_ref)) human reference spread error.
  """
  return spread_ceiling(
      q.question_type,
      q.human.mean(axis=0) if h is None else h,
      len(q.user_idx),
      num_draws,
      seed=_question_seed(q, seed),
      n_ref=n_ref,
  )


def question_fidelity_ceiling(
    q: _QuestionData,
    num_draws: int = DEFAULT_FIDELITY_CEILING_DRAWS,
    seed: int = 0,
    h: Optional[np.ndarray] = None,
    n_ref: Optional[int] = None,
) -> float:
  """`fidelity_ceiling` at the full-sample h and n of one question.

  The RNG is seeded by (seed, question id), so the value does not depend on
  question order or on which other questions are in the run.

  Args:
    q: Question data.
    num_draws: Parametric-bootstrap draws.
    seed: Base seed.
    h: Distribution to draw from; None = the (unweighted) human mean.
    n_ref: Size of the reference panel (fixed-reference mode); None = n.

  Returns:
    The same-N (or (n, n_ref)) human reference fidelity.
  """
  return fidelity_ceiling(
      q.question_type,
      q.human.mean(axis=0) if h is None else h,
      len(q.user_idx),
      q.positions,
      num_draws,
      seed=_question_seed(q, seed),
      n_ref=n_ref,
  )


def twin_single_draws(
    q: _QuestionData, num_draws: int = DEFAULT_SPREAD_TWIN_DRAWS, seed: int = 0
) -> Optional[np.ndarray]:
  """n-matched twin panels: one draw per persona from its twin distribution.

  Single choice: one category per persona from its empirical twin answer
  distribution (`q.twin`, the share of its Monte Carlo samples on each
  option), i.e. one of its samples at random. Multi-select: each option
  independently with the persona's selection rate (the per-option margins are
  what the spread uses).

  Args:
    q: Question data.
    num_draws: Number of panels R.
    seed: Base seed (combined with the question id).

  Returns:
    (R, P, K) 0/1 array, or None when num_draws < 1.
  """
  if num_draws < 1:
    return None
  rng = np.random.default_rng(_question_seed(q, seed, stream=2))
  p = np.clip(np.nan_to_num(q.twin), 0.0, 1.0)
  n, k = p.shape
  if q.question_type == MULTI_SELECT:
    return (rng.random((num_draws, n, k)) < p[None, :, :]).astype(float)
  tot = p.sum(axis=1, keepdims=True)
  probs = np.where(tot > 0, p / np.where(tot > 0, tot, 1.0), 1.0 / max(k, 1))
  cdf = np.cumsum(probs, axis=1)
  u = rng.random((num_draws, n, 1))
  idx = np.minimum((u > cdf[None, :, :]).sum(axis=2), k - 1)
  out = np.zeros((num_draws, n, k))
  np.put_along_axis(out, idx[:, :, None], 1.0, axis=2)
  return out


@dataclasses.dataclass(frozen=True)
class QuestionReference:
  """Fixed full-panel human reference for one question.

  Attributes:
    h: (K,) reference shares / selection rates on the run's option labels.
    n: Reference respondents N_ref.
    fidelity_ceiling: Two-sample (n_twin, N_ref) reference F (or None).
    spread_error_ceiling: Two-sample (n_twin, N_ref) spread error (or None).
  """

  h: np.ndarray
  n: int
  fidelity_ceiling: Optional[float] = None
  spread_error_ceiling: Optional[float] = None


def _crowd_spread_columns(
    out: dict[str, np.ndarray],
    suffix: str,
    q: _QuestionData,
    t: np.ndarray,
    h: np.ndarray,
    n_h: np.ndarray,
    twin_spreads: Optional[np.ndarray],
    t_spread: np.ndarray,
    fidelity_ceiling_value: Optional[float],
    spread_error_ceiling_value: Optional[float],
) -> None:
  """Fills fidelity / spread columns (with `suffix`) for one question.

  Args:
    out: Output dict, updated in place.
    suffix: "" (run's own humans) or FIXED_REF_SUFFIX.
    q: Question data.
    t: (B, K) twin shares / rates.
    h: (B, K) human (or reference) shares / rates.
    n_h: (B,) human panel size(s) for the Miller-Madow correction.
    twin_spreads: Optional (B, R) Miller-Madow spreads of the n-matched
      single-draw twin panels.
    t_spread: (B,) fallback twin spread (used when twin_spreads is None).
    fidelity_ceiling_value: Optional fixed reference F.
    spread_error_ceiling_value: Optional fixed reference spread error.
  """
  qtype = q.question_type
  missing = np.isnan(h).any(axis=-1) | np.isnan(t).any(axis=-1)
  out["fidelity" + suffix] = fidelity_score(qtype, t, h, q.positions)
  out["fidelity_uniform" + suffix] = fidelity_score(
      qtype, uniform_reference(qtype, h), h, q.positions
  )
  if fidelity_ceiling_value is not None:
    out["fidelity_ceiling" + suffix] = np.where(
        missing, np.nan, float(fidelity_ceiling_value)
    )
  hn = spread_entropy(qtype, h, n_h)
  if twin_spreads is not None:
    with np.errstate(invalid="ignore"):
      err = np.abs(twin_spreads - hn[:, None])
    valid = np.isfinite(err)
    cnt = valid.sum(axis=1)
    err_m = _safe_div(np.where(valid, err, 0.0).sum(axis=1), cnt)
    tn = _safe_div(np.where(valid, twin_spreads, 0.0).sum(axis=1), cnt)
  else:
    tn = t_spread
    err_m = np.abs(tn - hn)
  out["spread_error" + suffix] = err_m
  out["spread_error_collapse" + suffix] = hn
  if spread_error_ceiling_value is not None:
    out["spread_error_ceiling" + suffix] = np.where(
        np.isnan(hn) | missing, np.nan, float(spread_error_ceiling_value)
    )
  ratio = _safe_div(tn, hn)
  direction = np.where(
      hn <= _EPS,
      np.where(tn <= _EPS, 0.0, 1.0),
      np.where(
          ratio < SPREAD_BAND[0],
          -1.0,
          np.where(ratio > SPREAD_BAND[1], 1.0, 0.0),
      ),
  )
  direction = np.where(np.isnan(hn) | np.isnan(tn), np.nan, direction)
  out["spread_direction" + suffix] = direction
  valid_d = ~np.isnan(direction)
  out["share_too_narrow" + suffix] = np.where(
      valid_d, (direction < 0).astype(float), np.nan
  )
  out["share_within_band" + suffix] = np.where(
      valid_d, (direction == 0).astype(float), np.nan
  )
  out["share_too_wide" + suffix] = np.where(
      valid_d, (direction > 0).astype(float), np.nan
  )


def question_metric_arrays(
    q: _QuestionData,
    weights: np.ndarray,
    alarm: CollapseAlarmConfig = CollapseAlarmConfig(),
    top_k: int = 3,
    fidelity_ceiling_value: Optional[float] = None,
    spread_error_ceiling_value: Optional[float] = None,
    twin_draws: Optional[np.ndarray] = None,
    reference: Optional[QuestionReference] = None,
) -> dict[str, np.ndarray]:
  """Distribution metrics for one question under persona weights.

  Args:
    q: Persona-level question data.
    weights: B x n_personas_total persona weights (all ones = point estimate;
      multinomial counts = one bootstrap resample per row).
    alarm: Collapse-alarm thresholds.
    top_k: k for multi-select top-k set overlap.
    fidelity_ceiling_value: Optional precomputed `question_fidelity_ceiling`;
      when given it is emitted as `fidelity_ceiling` (held fixed across
      resamples, NaN where the resample drops every persona of the question).
    spread_error_ceiling_value: Optional precomputed `question_spread_ceiling`,
      emitted as `spread_error_ceiling` (held fixed like the F ceiling).
    twin_draws: Optional `twin_single_draws` (R, P, K) n-matched twin panels for
      the spread error; None falls back to the twin mean distribution.
    reference: Optional fixed full-panel reference; adds the FIXED_REF_SUFFIX
      crowd / spread columns (reference held fixed, twin resampled).

  Returns:
    {metric: array of length B}; metrics that do not apply are absent.
  """
  w = weights[:, q.user_idx]
  b = w.shape[0]
  out: dict[str, np.ndarray] = {}
  multi_w = w @ q.within_multi
  out["n_within_multi_personas"] = multi_w
  out["within_identical_share"] = _safe_div(
      w @ (q.within_multi * q.within_identical), multi_w
  )
  out["within_mean_pairwise_disagreement"] = _safe_div(
      w @ (q.within_multi * q.within_disagreement), multi_w
  )
  h = _weighted_mean(w, q.human)
  t = _weighted_mean(w, q.twin)
  tp = _safe_div(w @ q.twin_counts, (w @ q.n_samples)[:, None])
  # Crowd / spread fidelity (Miller-Madow spreads at the panel sizes).
  sw = w.sum(axis=1)
  twin_spreads: Optional[np.ndarray] = None
  if twin_draws is not None and twin_draws.size:
    r, p_q, k = twin_draws.shape
    td = (w @ twin_draws.transpose(1, 0, 2).reshape(p_q, r * k)).reshape(
        b, r, k
    )
    td = td / np.where(sw > 0, sw, np.nan)[:, None, None]
    twin_spreads = spread_entropy(
        q.question_type, td.reshape(b * r, k), np.repeat(sw, r)
    ).reshape(b, r)
  t_spread = spread_entropy(q.question_type, t, sw)
  _crowd_spread_columns(
      out,
      "",
      q,
      t,
      h,
      sw,
      twin_spreads,
      t_spread,
      fidelity_ceiling_value,
      spread_error_ceiling_value,
  )
  if reference is not None:
    h_ref = np.broadcast_to(
        np.asarray(reference.h, dtype=float)[None, :], t.shape
    )
    _crowd_spread_columns(
        out,
        FIXED_REF_SUFFIX,
        q,
        t,
        h_ref,
        np.full(b, float(reference.n)),
        twin_spreads,
        t_spread,
        reference.fidelity_ceiling,
        reference.spread_error_ceiling,
    )

  if q.question_type in SINGLE_CHOICE_TYPES:
    hh, ht, htp = _entropy(h), _entropy(t), _entropy(tp)
    out["tvd"] = _tvd(t, h)
    out["entropy_twin"] = ht
    out["entropy_human"] = hh
    out["entropy_ratio"] = _safe_div(ht, hh)
    out["effective_options_twin"] = np.exp(ht)
    out["effective_options_human"] = np.exp(hh)
    out["effective_options_ratio"] = np.exp(ht) / np.exp(hh)
    out["top1_share_twin"] = t.max(axis=-1)
    out["top1_share_human"] = h.max(axis=-1)
    out["top1_share_gap"] = out["top1_share_twin"] - out["top1_share_human"]
    out["plurality_agreement"] = _plurality_agreement(t, h)
    out["gini_simpson_twin"] = 1.0 - (t**2).sum(axis=-1)
    out["gini_simpson_human"] = 1.0 - (h**2).sum(axis=-1)
    out["tvd_pooled"] = _tvd(tp, h)
    out["entropy_ratio_pooled"] = _safe_div(htp, hh)
    out["top1_share_twin_pooled"] = tp.max(axis=-1)
    flagged = (out["top1_share_human"] < alarm.max_human_top1_share) & (
        out["entropy_ratio"] < alarm.max_entropy_ratio
    )
    out["collapse_flag"] = np.where(
        np.isnan(out["entropy_ratio"]), 0.0, flagged.astype(float)
    )
    if q.question_type == LIKERT and q.positions is not None:
      v = q.positions
      out["wasserstein_norm"] = _wasserstein(t, h, v)
      out["mean_shift_norm"] = t @ v - h @ v
      out["sd_ratio"] = _safe_div(_sd(t, v), _sd(h, v))
      # Same estimand as likert_bias_calibration._dispersion_ratio: SD across
      # personas of the iteration-averaged twin answer vs. the human answer.
      xt, xh = q.twin @ v, q.human @ v
      sw = w.sum(axis=1)
      mt, mh = _safe_div(w @ xt, sw), _safe_div(w @ xh, sw)
      vt = np.maximum(_safe_div(w @ xt**2, sw) - mt**2, 0.0)
      vh = np.maximum(_safe_div(w @ xh**2, sw) - mh**2, 0.0)
      out["sd_ratio_persona_mean"] = _safe_div(np.sqrt(vt), np.sqrt(vh))
    if q.expected is not None and q.expected_mask is not None:
      wm = w * q.expected_mask[None, :]
      he = _weighted_mean(wm, q.human)
      te = _weighted_mean(wm, q.expected)
      out["tvd_expected"] = _tvd(te, he)
      out["entropy_ratio_expected"] = _safe_div(_entropy(te), _entropy(he))
      out["top1_share_twin_expected"] = te.max(axis=-1)
  else:
    out["selection_rate_mae"] = np.abs(t - h).mean(axis=-1)
    out["selection_rate_mae_pooled"] = np.abs(tp - h).mean(axis=-1)
    out["mean_count_twin"] = t.sum(axis=-1)
    out["mean_count_human"] = h.sum(axis=-1)
    out["mean_count_gap"] = out["mean_count_twin"] - out["mean_count_human"]
    out["topk_overlap"] = _topk_overlap(t, h, top_k)
    out["selection_variance_ratio"] = _safe_div(
        (t * (1 - t)).sum(axis=-1), (h * (1 - h)).sum(axis=-1)
    )
    if q.expected is not None and q.expected_mask is not None:
      wm = w * q.expected_mask[None, :]
      he = _weighted_mean(wm, q.human)
      te = _weighted_mean(wm, q.expected)
      out["selection_rate_mae_expected"] = np.abs(te - he).mean(axis=-1)
  return {
      k: np.broadcast_to(np.asarray(v, dtype=float), (b,))
      for k, v in out.items()
  }


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------

# (metric, aggregation across questions). Booleans/shares use the mean.
SUMMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("tvd", "mean"),
    ("tvd_pooled", "mean"),
    ("tvd_expected", "mean"),
    ("wasserstein_norm", "median"),
    ("entropy_ratio", "median"),
    ("entropy_ratio_pooled", "median"),
    ("entropy_ratio_expected", "median"),
    ("effective_options_ratio", "median"),
    ("sd_ratio", "median"),
    ("sd_ratio_persona_mean", "median"),
    ("mean_shift_norm", "mean"),
    ("top1_share_twin", "mean"),
    ("top1_share_human", "mean"),
    ("top1_share_gap", "mean"),
    ("top1_share_twin_pooled", "mean"),
    ("plurality_agreement", "mean"),
    ("gini_simpson_twin", "mean"),
    ("gini_simpson_human", "mean"),
    ("selection_rate_mae", "median"),
    ("selection_rate_mae_pooled", "median"),
    ("selection_rate_mae_expected", "median"),
    ("mean_count_twin", "mean"),
    ("mean_count_human", "mean"),
    ("topk_overlap", "mean"),
    ("selection_variance_ratio", "median"),
    ("within_identical_share", "mean"),
    ("within_mean_pairwise_disagreement", "mean"),
    ("collapse_flag", "sum"),
    ("collapse_flag", "mean"),
    ("fidelity", "mean"),
    ("fidelity_uniform", "mean"),
    ("fidelity_ceiling", "mean"),
    ("spread_error", "mean"),
    ("spread_error_collapse", "mean"),
    ("spread_error_ceiling", "mean"),
    ("share_too_narrow", "mean"),
    ("share_within_band", "mean"),
    ("share_too_wide", "mean"),
)
_CROWD_SPREAD_COLUMNS: tuple[str, ...] = (
    "fidelity",
    "fidelity_uniform",
    "fidelity_ceiling",
    "spread_error",
    "spread_error_collapse",
    "spread_error_ceiling",
    "share_too_narrow",
    "share_within_band",
    "share_too_wide",
)
# Fixed-reference variants (present only when a reference is given).
SUMMARY_METRICS += tuple(
    (c + FIXED_REF_SUFFIX, "mean") for c in _CROWD_SPREAD_COLUMNS
)


def crowd_fidelity_from_arrays(
    fidelity: np.ndarray, uniform: np.ndarray, ceiling: np.ndarray
) -> np.ndarray:
  """(mean F - mean F_uniform) / (mean F_ceiling - mean F_uniform), per row.

  Args:
    fidelity: B x Q per-question twin fidelity.
    uniform: B x Q per-question uniform-panel fidelity.
    ceiling: B x Q per-question sampling-noise ceiling.

  Returns:
    (B,) ratio of means over the questions where all three are finite (NaN
    when there are none or the denominator is below MIN_RATIO_DENOMINATOR).
  """
  num, den = crowd_fidelity_parts(fidelity, uniform, ceiling)
  with np.errstate(divide="ignore", invalid="ignore"):
    out = num / den
  return np.where(
      np.isfinite(den) & (den >= MIN_RATIO_DENOMINATOR), out, np.nan
  )


def crowd_fidelity_parts(
    fidelity: np.ndarray, uniform: np.ndarray, ceiling: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """(mean F - mean F_uniform, mean F_ceiling - mean F_uniform), per row.

  Means are over the questions where all three are finite (NaN when none).
  """
  valid = np.isfinite(fidelity) & np.isfinite(uniform) & np.isfinite(ceiling)
  cnt = valid.sum(axis=1)

  def _m(x: np.ndarray) -> np.ndarray:
    return _safe_div(np.where(valid, x, 0.0).sum(axis=1), cnt)

  mu = _m(uniform)
  return _m(fidelity) - mu, _m(ceiling) - mu


def spread_fidelity_from_arrays(
    error: np.ndarray, collapse: np.ndarray, ceiling: np.ndarray
) -> np.ndarray:
  """(mean E_collapse - mean E) / (mean E_collapse - mean E_ceiling), per row.

  1 = the twin's spread is as close to the humans' as a fresh same-n human
  panel, 0 = no better than a fully collapsed twin (one answer for everyone),
  < 0 = worse than collapse (e.g. strong over-dispersion). Ratio of means over
  questions where all three are finite; NaN if the denominator is below
  MIN_RATIO_DENOMINATOR.

  Args:
    error: B x Q per-question twin spread error.
    collapse: B x Q per-question collapse spread error (= human spread).
    ceiling: B x Q per-question same-n human-vs-human spread error.

  Returns:
    (B,) spread fidelity.
  """
  # Same algebra as crowd fidelity with F = -E and F_uniform = -E_collapse.
  return crowd_fidelity_from_arrays(-error, -collapse, -ceiling)


def _aggregate(values: np.ndarray, how: str) -> np.ndarray:
  """Aggregates B x Q -> B, ignoring NaN; all-NaN rows give NaN."""
  valid = ~np.isnan(values)
  any_valid = valid.any(axis=1)
  filled = np.where(valid, values, 0.0)
  if how == "sum":
    out = filled.sum(axis=1)
  elif how == "mean":
    out = _safe_div(filled.sum(axis=1), valid.sum(axis=1))
  else:
    out = np.full(values.shape[0], np.nan)
    rows = np.where(any_valid)[0]
    if rows.size:
      out[rows] = np.nanmedian(values[rows], axis=1)
  return np.where(any_valid, out, np.nan)


def _bootstrap_bias(samples: np.ndarray, estimate: float) -> float:
  """mean(bootstrap) - estimate; estimate - bias is the bias-corrected value.

  When `ci_method` is "basic" the bootstrap was shifted so far (|bias| of the
  order of the standard error or more, typical for the human top-1 share
  averaged over many questions) that the bias-corrected interval need not
  contain the raw plug-in estimate; it brackets estimate - bootstrap_bias.
  """
  s = samples[np.isfinite(samples)]
  return float(s.mean() - estimate) if s.size else math.nan


def _bootstrap_ci(
    samples: np.ndarray,
    estimate: float,
    cfg: BootstrapConfig,
    jackknife: Optional[np.ndarray] = None,
) -> tuple[float, float, str]:
  """CI per `cfg.ci_method` (BCa by default; see bootstrap_intervals)."""
  return bootstrap_intervals.interval_with_method(
      samples, estimate, cfg.confidence, cfg.ci_method, jackknife
  )


def _summary_rows(
    questions: Sequence[_QuestionData],
    point: Sequence[Mapping[str, np.ndarray]],
    boot: Sequence[Mapping[str, np.ndarray]],
    slice_type: str,
    slice_value: str,
    cfg: BootstrapConfig,
    n_resamples: int,
    jack: Sequence[Mapping[str, np.ndarray]] = (),
) -> list[dict[str, Any]]:
  """Summary rows (one per metric/aggregation) for a set of questions.

  `jack` holds the per-question metric arrays under grouped-jackknife persona
  weights (one row per delete-group), used for the BCa acceleration.
  """
  rows: list[dict[str, Any]] = []
  n_q = len(questions)
  personas = set()
  for q in questions:
    personas |= set(q.user_idx.tolist())

  def _stack(maps: Sequence[Mapping[str, np.ndarray]], metric: str, b: int):
    cols = [m.get(metric, np.full(b, np.nan)) for m in maps]
    return np.stack(cols, axis=1)

  n_jack = 0
  if jack:
    n_jack = len(next(iter(jack[0].values()))) if jack[0] else 0

  for metric, how in SUMMARY_METRICS:
    pt = _stack(point, metric, 1)
    if np.isnan(pt).all():
      continue
    est = float(_aggregate(pt, how)[0])
    ci = (math.nan, math.nan, "")
    bias = math.nan
    if n_resamples > 0:
      jk = _aggregate(_stack(jack, metric, n_jack), how) if n_jack else None
      bs = _aggregate(_stack(boot, metric, n_resamples), how)
      ci = _bootstrap_ci(bs, est, cfg, jk)
      bias = _bootstrap_bias(bs, est)
    rows.append({
        "slice_type": slice_type,
        "slice_value": slice_value,
        "metric": metric,
        "aggregation": how,
        "estimate": est,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "ci_method": ci[2],
        "bootstrap_bias": bias,
        "n_questions": int((~np.isnan(pt)).sum()),
        "n_questions_in_slice": n_q,
        "n_personas": len(personas),
    })
  # Plurality agreement among flagged questions (idea B headline).
  flag_pt = _stack(point, "collapse_flag", 1)
  agree_pt = _stack(point, "plurality_agreement", 1)

  def _flagged_agreement(flag: np.ndarray, agree: np.ndarray) -> np.ndarray:
    num = np.nansum(np.where(flag > 0, agree, 0.0), axis=1)
    return _safe_div(num, np.nansum(flag, axis=1))

  if not np.isnan(flag_pt).all():
    est = float(_flagged_agreement(flag_pt, agree_pt)[0])
    ci = (math.nan, math.nan, "")
    bias = math.nan
    if n_resamples > 0:
      jk = None
      if n_jack:
        jk = _flagged_agreement(
            _stack(jack, "collapse_flag", n_jack),
            _stack(jack, "plurality_agreement", n_jack),
        )
      bs = _flagged_agreement(
          _stack(boot, "collapse_flag", n_resamples),
          _stack(boot, "plurality_agreement", n_resamples),
      )
      ci = _bootstrap_ci(bs, est, cfg, jk)
      bias = _bootstrap_bias(bs, est)
    rows.append({
        "slice_type": slice_type,
        "slice_value": slice_value,
        "metric": "flagged_plurality_agreement",
        "aggregation": "mean",
        "estimate": est,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "ci_method": ci[2],
        "bootstrap_bias": bias,
        "n_questions": int(np.nansum(flag_pt)),
        "n_questions_in_slice": n_q,
        "n_personas": len(personas),
    })
  # Baseline-to-reference ratios of means (references fixed in resamples).
  ratio_specs = []
  for sfx in ("", FIXED_REF_SUFFIX):
    ratio_specs += [
        (
            CROWD_FIDELITY + sfx,
            tuple(
                c + sfx
                for c in ("fidelity", "fidelity_uniform", "fidelity_ceiling")
            ),
            crowd_fidelity_from_arrays,
            crowd_fidelity_parts,
        ),
        (
            SPREAD_FIDELITY + sfx,
            tuple(
                c + sfx
                for c in (
                    "spread_error",
                    "spread_error_collapse",
                    "spread_error_ceiling",
                )
            ),
            spread_fidelity_from_arrays,
            lambda e, c, ceil: crowd_fidelity_parts(-e, -c, -ceil),
        ),
    ]
  for metric, fid_names, ratio_fn, parts_fn in ratio_specs:
    fid_pt = [_stack(point, m, 1) for m in fid_names]
    if np.isnan(fid_pt[2]).all():
      continue
    est = float(ratio_fn(*fid_pt)[0])
    num_pt, den_pt = parts_fn(*fid_pt)
    ci = (math.nan, math.nan, "")
    bias = math.nan
    if n_resamples > 0:
      jk = None
      if n_jack:
        jk = ratio_fn(*[_stack(jack, m, n_jack) for m in fid_names])
      bs = ratio_fn(*[_stack(boot, m, n_resamples) for m in fid_names])
      ci = _bootstrap_ci(bs, est, cfg, jk)
      bias = _bootstrap_bias(bs, est)
    valid = (
        np.isfinite(fid_pt[0]) & np.isfinite(fid_pt[1]) & np.isfinite(fid_pt[2])
    )
    rows.append({
        "slice_type": slice_type,
        "slice_value": slice_value,
        "metric": metric,
        "aggregation": "ratio_of_means",
        "estimate": est,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "ci_method": ci[2],
        "bootstrap_bias": bias,
        "numerator": float(num_pt[0]),
        "denominator": float(den_pt[0]),
        "n_questions": int(valid.sum()),
        "n_questions_in_slice": n_q,
        "n_personas": len(personas),
    })
  return rows


_CONSOLIDATED_COLUMNS = (
    "User",
    "Study id",
    "Data type",
    "Data description",
    "Data point",
)


def reference_from_consolidated(
    consolidated: pd.DataFrame,
    questions: Sequence[_QuestionData],
) -> dict[str, tuple[np.ndarray, int]]:
  """Full-panel human reference distributions on the run's option labels.

  The consolidated panel (columns User, Study id, Data type, Data
  description, Data point; e.g. the N=329 creator panel) is turned into a
  human-only predictions frame (prediction = human answer, question type taken
  from the run's question) and parsed with `build_question_data`, i.e. the
  same Likert snapping (`data_record.DataRecord.numeric_value`, the path that
  fills `ground_truth_numeric`) and option canonicalization as the run.
  Questions are matched on `study_id||data_description` (whitespace
  stripped). Single-choice reference mass on labels the run does not know is
  dropped and the rest renormalized; questions keeping less than 95% of their
  mass get no reference.

  Args:
    consolidated: Consolidated full-panel frame.
    questions: The run's `build_question_data` questions.

  Returns:
    {run question_key: (h_ref on the run's labels, N_ref respondents)}.
  """
  missing = [c for c in _CONSOLIDATED_COLUMNS if c not in consolidated.columns]
  if missing:
    raise ValueError(f"Consolidated frame is missing columns: {missing}")
  by_key = {
      (
          q.question_key.split("||", 1)[0].strip()
          + "||"
          + q.question_key.split("||", 1)[-1].strip()
      ): q
      for q in questions
  }
  frame = consolidated[list(_CONSOLIDATED_COLUMNS)].fillna("").astype(str)
  frame = frame.apply(lambda col: col.str.strip())
  frame = frame[frame["User"] != ""]
  keys = frame["Study id"] + "||" + frame["Data description"]
  mask = keys.isin(set(by_key))
  frame = frame[mask].assign(question_key=keys[mask])
  if frame.empty:
    return {}
  qtypes = frame["question_key"].map(lambda k: by_key[k].question_type)
  numeric: list[float] = []
  cache: dict[tuple[str, str, str, str], float] = {}
  for sid, dtype, desc, point, qt in zip(
      frame["Study id"],
      frame["Data type"],
      frame["Data description"],
      frame["Data point"],
      qtypes,
  ):
    key = (sid, dtype, desc, point)
    if key not in cache:
      v = math.nan
      if qt == LIKERT:
        num = data_record.DataRecord(
            user_id="",
            study_id=sid,
            data_id="",
            data_type=dtype,
            data_description=desc,
            data_point=point,
        ).numeric_value
        v = math.nan if num is None else float(num)
      cache[key] = v
    numeric.append(cache[key])
  pseudo = pd.DataFrame({
      "user_id": frame["User"].to_numpy(),
      "study_id": frame["Study id"].to_numpy(),
      "data_description": frame["Data description"].to_numpy(),
      "data_type": frame["Data type"].to_numpy(),
      "question_type": qtypes.to_numpy(),
      "ground_truth_point": frame["Data point"].to_numpy(),
      "predicted_response_text": frame["Data point"].to_numpy(),
      "ground_truth_numeric": np.asarray(numeric, dtype=float),
      "predicted_numeric": np.asarray(numeric, dtype=float),
  })
  ref_questions, _ = build_question_data(pseudo)
  out: dict[str, tuple[np.ndarray, int]] = {}
  for rq in ref_questions:
    q = by_key.get(rq.question_key)
    if q is None or rq.question_type != q.question_type:
      continue
    pos = {lab: i for i, lab in enumerate(q.labels)}
    raw = rq.human.mean(axis=0)
    h = np.zeros(len(q.labels))
    kept = 0.0
    for lab, v in zip(rq.labels, raw):
      if lab in pos:
        h[pos[lab]] += v
        kept += v
    if q.question_type != MULTI_SELECT:
      if kept < _MIN_REFERENCE_COVERAGE or kept <= 0:
        continue
      h = h / kept
    out[q.question_key] = (h, len(rq.user_idx))
  return out


def load_persona_weights(frame: pd.DataFrame) -> dict[str, float]:
  """{user_id: weight} from a weights frame (User or user_id, weight)."""
  user_col = "user_id" if "user_id" in frame.columns else "User"
  if user_col not in frame.columns or "weight" not in frame.columns:
    raise ValueError("Weights need columns (User or user_id) and weight.")
  return {
      str(u).strip(): float(w) for u, w in zip(frame[user_col], frame["weight"])
  }


def _persona_weight_vector(
    users: Sequence[str], persona_weights: Optional[Mapping[str, float]]
) -> np.ndarray:
  """Per-persona weights normalized to mean 1 (missing / invalid -> 1)."""
  if not persona_weights:
    return np.ones(len(users))
  w = np.array([float(persona_weights.get(u, 1.0)) for u in users], dtype=float)
  w = np.where(np.isfinite(w) & (w >= 0), w, 1.0)
  return w / w.mean() if w.mean() > 0 else np.ones(len(users))


def run_report(
    predictions: pd.DataFrame,
    *,
    cfg: BootstrapConfig = BootstrapConfig(),
    alarm: CollapseAlarmConfig = CollapseAlarmConfig(),
    top_k: int = 3,
    fidelity_ceiling_draws: int = DEFAULT_FIDELITY_CEILING_DRAWS,
    spread_twin_draws: int = DEFAULT_SPREAD_TWIN_DRAWS,
    reference: Optional[pd.DataFrame] = None,
    persona_weights: Optional[Mapping[str, float]] = None,
    twin_mass: str = TWIN_MASS_SAMPLE,
    expected_smoothing_alpha: float = DEFAULT_EXPECTED_SMOOTHING_ALPHA,
) -> dict[str, pd.DataFrame]:
  """Computes the distribution-fidelity report for a predictions frame.

  Args:
    predictions: Raw predictions frame (all_predictions.parquet schema); an
      optional `predicted_distribution` column (JSON) enables the
      expected-distribution metrics.
    cfg: Persona-cluster bootstrap configuration (num_resamples=0 disables CIs).
    alarm: Collapse-alarm thresholds.
    top_k: k for multi-select top-k option overlap.
    fidelity_ceiling_draws: Parametric-bootstrap draws per question for
      `fidelity_ceiling` and `spread_error_ceiling` (0 disables both ceilings,
      `crowd_fidelity` and `spread_fidelity`).
    spread_twin_draws: n-matched single-draw twin panels per question for the
      spread error (0 = use the twin mean distribution instead).
    reference: Optional consolidated full-panel frame (User, Study id, Data
      type, Data description, Data point); adds the FIXED_REF_SUFFIX crowd /
      spread columns and rows (see `reference_from_consolidated`).
    persona_weights: Optional {user_id: weight} (e.g. post-stratification),
      normalized to mean 1 over the run's personas; applied to every metric.
    twin_mass: TWIN_MASS_SAMPLE scores the decoded answers; TWIN_MASS_EXPECTED
      scores each persona's smoothed V2 `predicted_distribution` instead (see
      `with_expected_twin_mass`; "V2 expected").
    expected_smoothing_alpha: Smoothing weight for TWIN_MASS_EXPECTED.

  Returns:
    {"per_question": one row per question with point metrics (incl.
       fidelity, fidelity_uniform, fidelity_ceiling),
     "summary": tidy rows (slice_type in {all, question_type, study_id},
       metric, aggregation, estimate, ci_low, ci_high, ...; includes
       `crowd_fidelity` and `spread_fidelity` with aggregation
       "ratio_of_means"),
     "distributions": long frame of twin / human shares per option bin}.
  """
  if twin_mass not in TWIN_MASSES:
    raise ValueError(f"Unknown twin_mass {twin_mass!r}; use {TWIN_MASSES}.")
  questions, users = build_question_data(predictions)
  if twin_mass == TWIN_MASS_EXPECTED:
    questions = [
        with_expected_twin_mass(q, expected_smoothing_alpha) for q in questions
    ]
  n_users = len(users)
  base_w = _persona_weight_vector(users, persona_weights)
  ones = base_w[None, :]
  weighted = persona_weights is not None and len(persona_weights) > 0

  def _h(q: _QuestionData) -> Optional[np.ndarray]:
    """Weighted human distribution for the same-N reference (None = mean)."""
    if not weighted:
      return None
    return _weighted_mean(base_w[None, q.user_idx], q.human)[0]

  ceilings: list[tuple[Optional[float], Optional[float]]] = [
      (
          question_fidelity_ceiling(
              q, fidelity_ceiling_draws, cfg.seed, h=_h(q)
          ),
          question_spread_ceiling(q, fidelity_ceiling_draws, cfg.seed, h=_h(q)),
      )
      if fidelity_ceiling_draws > 0
      else (None, None)
      for q in questions
  ]
  ref_map = (
      reference_from_consolidated(reference, questions)
      if reference is not None
      else {}
  )
  extras: list[dict[str, Any]] = []
  for q in questions:
    ex: dict[str, Any] = {
        "twin_draws": twin_single_draws(q, spread_twin_draws, cfg.seed)
    }
    if q.question_key in ref_map:
      h_ref, n_ref = ref_map[q.question_key]
      ex["reference"] = QuestionReference(
          h=h_ref,
          n=n_ref,
          fidelity_ceiling=(
              question_fidelity_ceiling(
                  q, fidelity_ceiling_draws, cfg.seed, h=h_ref, n_ref=n_ref
              )
              if fidelity_ceiling_draws > 0
              else None
          ),
          spread_error_ceiling=(
              question_spread_ceiling(
                  q, fidelity_ceiling_draws, cfg.seed, h=h_ref, n_ref=n_ref
              )
              if fidelity_ceiling_draws > 0
              else None
          ),
      )
    extras.append(ex)
  point = [
      question_metric_arrays(q, ones, alarm, top_k, *c, **ex)
      for q, c, ex in zip(questions, ceilings, extras)
  ]
  n_res = cfg.num_resamples if n_users >= 2 else 0
  boot: list[dict[str, np.ndarray]] = []
  if n_res > 0:
    rng = np.random.default_rng(cfg.seed)
    weights = (
        rng.multinomial(n_users, [1.0 / n_users] * n_users, size=n_res).astype(
            float
        )
        * base_w[None, :]
    )
    boot = [
        question_metric_arrays(q, weights, alarm, top_k, *c, **ex)
        for q, c, ex in zip(questions, ceilings, extras)
    ]
  jack: list[dict[str, np.ndarray]] = []
  if n_res > 0 and cfg.ci_method == bootstrap_intervals.METHOD_BCA:
    jw = bootstrap_intervals.jackknife_weights(
        n_users, cfg.jackknife_groups, cfg.seed
    )
    jw = jw * base_w[None, :]
    jack = [
        question_metric_arrays(q, jw, alarm, top_k, *c, **ex)
        for q, c, ex in zip(questions, ceilings, extras)
    ]

  per_rows: list[dict[str, Any]] = []
  dist_rows: list[dict[str, Any]] = []
  for q, m in zip(questions, point):
    qid = question_id(q.question_key)
    row: dict[str, Any] = {
        "question_id": qid,
        "question_key": q.question_key,
        "study_id": q.study_id,
        "question_type": q.question_type,
        "n_personas": len(q.user_idx),
        "n_twin_samples": int(q.n_samples.sum()),
        "n_options": len(q.labels),
    }
    if reference is not None:
      row["n_reference"] = (
          ref_map[q.question_key][1] if q.question_key in ref_map else 0
      )
    row.update({k: float(v[0]) for k, v in m.items()})
    per_rows.append(row)
    h = q.human.mean(axis=0)
    t = q.twin.mean(axis=0)
    tp = q.twin_counts.sum(axis=0) / q.n_samples.sum()
    e: Optional[np.ndarray] = None
    if q.expected is not None and q.expected_mask is not None:
      e = q.expected[q.expected_mask > 0].mean(axis=0)
    for i, lab in enumerate(q.labels):
      dist_rows.append({
          "question_id": qid,
          "question_key": q.question_key,
          "study_id": q.study_id,
          "question_type": q.question_type,
          "bin_index": i,
          "label": lab,
          "human_share": float(h[i]),
          "twin_share": float(t[i]),
          "twin_pooled_share": float(tp[i]),
          "twin_expected_share": math.nan if e is None else float(e[i]),
      })
  per_question = pd.DataFrame(per_rows)

  summary_rows: list[dict[str, Any]] = []
  slices: list[tuple[str, str, list[int]]] = [
      (SLICE_ALL, SLICE_ALL, list(range(len(questions))))
  ]
  for col in ("question_type", "study_id"):
    keys = sorted({getattr(q, col) for q in questions})
    for key in keys:
      idx = [i for i, q in enumerate(questions) if getattr(q, col) == key]
      slices.append((col, key, idx))
  for slice_type, slice_value, idx in slices:
    if not idx:
      continue
    summary_rows += _summary_rows(
        [questions[i] for i in idx],
        [point[i] for i in idx],
        [boot[i] for i in idx] if boot else [],
        slice_type,
        slice_value,
        cfg,
        n_res,
        [jack[i] for i in idx] if jack else (),
    )
  return {
      "per_question": per_question,
      "summary": pd.DataFrame(summary_rows),
      "distributions": pd.DataFrame(dist_rows),
  }


def format_report(summary: pd.DataFrame) -> str:
  """Compact aggregate-only text summary (no question text or answers)."""
  if summary.empty:
    return "Distribution fidelity: no closed-ended questions."
  lines = ["Distribution fidelity (estimate [95% CI]):"]
  pairs = summary[["slice_type", "slice_value"]].drop_duplicates()
  for st, sv in zip(pairs["slice_type"], pairs["slice_value"]):
    if st == "study_id":
      continue
    g = summary[(summary["slice_type"] == st) & (summary["slice_value"] == sv)]
    lines.append(f"  [{st}={sv}]")
    for _, r in g.iterrows():
      lines.append(
          f"    {r['metric']:<36s} {r['aggregation']:<6s}"
          f" {r['estimate']:8.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
          f" (n_q={r['n_questions']})"
      )
  return "\n".join(lines)


def plot_worst_questions(
    per_question: pd.DataFrame,
    distributions: pd.DataFrame,
    worst_n: int = 12,
    ncols: int = 4,
) -> Optional[Any]:
  """Grid of twin-vs-human bar charts for the worst single-choice questions.

  Panels are titled by `question_id` (a hash), study, and type; categorical
  ticks are option letters, so the figure contains no question text.

  Args:
    per_question: `run_report(...)["per_question"]`.
    distributions: `run_report(...)["distributions"]`.
    worst_n: Number of questions (highest TVD first).
    ncols: Grid columns.

  Returns:
    A matplotlib Figure, or None if there is nothing to plot.
  """
  if per_question.empty or "tvd" not in per_question.columns or worst_n <= 0:
    return None
  worst = (
      per_question.dropna(subset=["tvd"])
      .sort_values("tvd", ascending=False)
      .head(worst_n)
  )
  if worst.empty:
    return None
  import matplotlib  # pylint: disable=g-import-not-at-top

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top

  n = len(worst)
  ncols = max(1, min(ncols, n))
  nrows = int(math.ceil(n / ncols))
  fig, axes = plt.subplots(
      nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), squeeze=False
  )
  by_q = dict(tuple(distributions.groupby("question_id", sort=False)))
  for ax in axes.flat[n:]:
    ax.axis("off")
  for ax, (_, r) in zip(axes.flat, worst.iterrows()):
    d = by_q[r["question_id"]].sort_values("bin_index")
    x = np.arange(len(d))
    ax.bar(x - 0.2, d["human_share"], width=0.4, label="human", color="#4C72B0")
    ax.bar(x + 0.2, d["twin_share"], width=0.4, label="twin", color="#DD8452")
    if r["question_type"] == LIKERT:
      ticks = list(d["label"])
    else:
      ticks = [chr(ord("A") + i) if i < 26 else str(i) for i in range(len(d))]
    ax.set_xticks(x)
    ax.set_xticklabels(ticks, fontsize=7)
    ax.set_ylim(0, 1)
    short = "Lik" if r["question_type"] == LIKERT else "Cat"
    ax.set_title(
        f"{r['question_id']} {short} {r['study_id']}\n"
        f"TVD={r['tvd']:.2f} H-ratio={r['entropy_ratio']:.2f}",
        fontsize=8,
    )
    ax.tick_params(axis="y", labelsize=7)
  axes.flat[0].legend(fontsize=7)
  fig.suptitle("Twin vs. human answer distributions (worst TVD)", fontsize=10)
  fig.tight_layout()
  return fig


def write_report(
    report: Mapping[str, pd.DataFrame],
    output_dir: str,
    *,
    figure_worst_n: int = 12,
) -> list[str]:
  """Writes CSVs (and optionally the figure) to `output_dir` (CNS or local).

  Args:
    report: Output of `run_report`.
    output_dir: Destination directory; created if missing.
    figure_worst_n: Panels in the worst-questions figure (0 = no figure).

  Returns:
    Paths written.
  """
  gfile.MakeDirs(output_dir)
  written: list[str] = []
  for name, key in (
      (PER_QUESTION_CSV, "per_question"),
      (SUMMARY_CSV, "summary"),
      (DISTRIBUTIONS_CSV, "distributions"),
  ):
    path = os.path.join(output_dir, name)
    with gfile.GFile(path, "w") as f:
      report[key].to_csv(f, index=False)
    written.append(path)
  if figure_worst_n > 0:
    fig = plot_worst_questions(
        report["per_question"], report["distributions"], figure_worst_n
    )
    if fig is not None:
      buf = io.BytesIO()
      fig.savefig(buf, format="png", dpi=120)
      import matplotlib.pyplot as plt  # pylint: disable=g-import-not-at-top

      plt.close(fig)
      path = os.path.join(output_dir, FIGURE_PNG)
      with gfile.GFile(path, "wb") as f:
        f.write(buf.getvalue())
      written.append(path)
  return written
