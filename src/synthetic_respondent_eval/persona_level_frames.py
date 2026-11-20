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

"""Persona-level views of a predictions frame plus a persona-cluster bootstrap.

The validity-extension metrics (bias calibration, prediction-powered inference,
conformal intervals, structure / subgroup recovery, Krippendorff's alpha,
context ablations) all need the same few reshapes of `all_predictions.parquet`:

* `likert_rows`: held-out Likert rows on a [0, 1] scale (one row per iteration).
* `likert_persona_question`: one row per (persona, question), the twin
  prediction averaged over the Monte Carlo iterations in which the item was
  held out. Iterations re-split the same items, so they are repeated draws of
  the twin, not independent humans.
* `option_indicators`: categorical and multi-select answers expanded to one 0/1
  row per (persona, question, option), for proportion estimands.

All uncertainty uses a cluster bootstrap over personas, the independent
sampling unit (same convention as `baseline_skill_metrics`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import item_accuracy_metrics

LIKERT = baseline_skill_metrics.LIKERT
CATEGORICAL = baseline_skill_metrics.CATEGORICAL
MULTI_SELECT = baseline_skill_metrics.MULTI_SELECT

# Canonical persona-cluster bootstrap settings (see bootstrap_intervals).
BootstrapConfig = bootstrap_intervals.BootstrapConfig


def _drop_dropped(df: pd.DataFrame) -> pd.DataFrame:
  if "is_dropped" in df.columns:
    return df[~df["is_dropped"].fillna(False).astype(bool)]
  return df


def likert_rows(df: pd.DataFrame) -> pd.DataFrame:
  """Held-out Likert rows with `gt_norm`, `pred_norm`, `err_norm` in [0, 1].

  Args:
    df: Raw predictions frame (all_predictions.parquet schema).

  Returns:
    Frame from `baseline_skill_metrics.likert_normalized` plus
    `err_norm = pred_norm - gt_norm` (positive = twin rates higher).
  """
  frame = baseline_skill_metrics.likert_normalized(df)
  frame = frame.reset_index(drop=True)
  frame["err_norm"] = frame["pred_norm"] - frame["gt_norm"]
  return frame


def likert_persona_question(df: pd.DataFrame) -> pd.DataFrame:
  """One Likert row per (persona, question); twin averaged over iterations."""
  rows = likert_rows(df)
  if rows.empty:
    return pd.DataFrame(
        columns=[
            "user_id",
            "question_key",
            "study_id",
            "gt_norm",
            "pred_norm",
            "n_draws",
        ]
    )
  agg = (
      rows.groupby(["user_id", "question_key"], sort=False)
      .agg(
          study_id=("study_id", "first"),
          gt_norm=("gt_norm", "first"),
          pred_norm=("pred_norm", "mean"),
          n_draws=("pred_norm", "size"),
      )
      .reset_index()
  )
  return agg


def canonical_label(text: Any, options: Optional[Sequence[str]]) -> str:
  """Canonical (prefix-stripped, lower-cased) option label of one answer.

  Shared by `canonical_choice_sets` and `distribution_fidelity_metrics` so
  both modules bucket answers identically.

  Args:
    text: Raw answer text.
    options: Item options (raw labels); may be empty / None.

  Returns:
    The matched option's canonical label, else the canonicalized raw text;
    "" for blank answers.
  """
  s = str(text).strip()
  if not s:
    return ""
  if options:
    idx = discrete_option_matcher.match_option_raw_index(s, list(options))
    if idx is not None and 0 <= idx < len(options):
      return (
          discrete_option_matcher.strip_option_prefix(options[idx])
          .strip()
          .lower()
      )
  return discrete_option_matcher.strip_option_prefix(s).strip().lower()


def _as_text(value: Any) -> str:
  if value is None:
    return ""
  if isinstance(value, (list, tuple, np.ndarray)):
    return json.dumps([str(v) for v in value])
  try:
    if pd.isna(value):
      return ""
  except (TypeError, ValueError):
    pass
  return str(value)


def canonical_choice_sets(df: pd.DataFrame) -> pd.DataFrame:
  """Adds `gt_set` / `pred_set` (frozensets of canonical option labels).

  Categorical rows map to singletons (no comma splitting, since option labels
  may contain commas); multi-select rows use the pipeline's option-set parser.
  Rows whose prediction cannot be parsed get an empty `pred_set`.

  Args:
    df: Raw predictions frame.

  Returns:
    Closed categorical / multi-select rows with `question_key`, `options`
    (tuple of canonical labels, possibly empty), `gt_set`, `pred_set`.
  """
  frame = baseline_skill_metrics.add_question_key(_drop_dropped(df))
  frame = frame[frame["question_type"].isin((CATEGORICAL, MULTI_SELECT))]
  frame = frame.reset_index(drop=True)
  opts_cache: dict[str, list[str]] = {}
  if "options" in frame.columns:
    raw_opts_col = frame["options"]
  elif "Options" in frame.columns:
    raw_opts_col = frame["Options"]
  else:
    raw_opts_col = [None] * len(frame)
  gt_sets: list[frozenset[str]] = []
  pred_sets: list[frozenset[str]] = []
  options_col: list[tuple[str, ...]] = []
  for desc, qtype, gt, pred, raw_opt_cell in zip(
      frame["data_description"].astype(str),
      frame["question_type"],
      frame["ground_truth_point"],
      frame["predicted_response_text"],
      raw_opts_col,
  ):
    if desc not in opts_cache:
      opts_cache[desc] = list(
          discrete_option_matcher.extract_discrete_options(desc) or []
      )
    opts = opts_cache[desc]
    if not opts and raw_opt_cell is not None:
      opts = discrete_option_matcher.parse_options_value(raw_opt_cell)
      if opts:
        opts_cache[desc] = opts
    canon_opts = tuple(
        discrete_option_matcher.strip_option_prefix(o).strip().lower()
        for o in opts
    )
    options_col.append(canon_opts)
    if qtype == CATEGORICAL:
      g = canonical_label(_as_text(gt), opts or None)
      p = canonical_label(_as_text(pred), opts or None)
      gt_sets.append(frozenset([g]) if g else frozenset())
      pred_sets.append(frozenset([p]) if p else frozenset())
    else:
      gt_sets.append(
          frozenset(
              item_accuracy_metrics.normalize_option_set(
                  _as_text(gt), all_options=opts or None
              )
          )
      )
      pred_sets.append(
          frozenset(
              item_accuracy_metrics.normalize_option_set(
                  _as_text(pred), all_options=opts or None
              )
          )
      )
  frame["options"] = options_col
  frame["gt_set"] = gt_sets
  frame["pred_set"] = pred_sets
  return frame


def option_indicators(df: pd.DataFrame) -> pd.DataFrame:
  """Per (persona, question, option): human 0/1 and twin selection rate.

  The option universe for a question is the parsed option list when available,
  otherwise the union of all human and twin answers for that question. Rows
  with an empty human answer are skipped.

  Args:
    df: Raw predictions frame.

  Returns:
    Frame with user_id, question_key, study_id, question_type, option, y
    (human 0/1), f (twin selection rate across held-out draws), n_draws.
  """
  sets = canonical_choice_sets(df)
  cols = [
      "user_id",
      "question_key",
      "study_id",
      "question_type",
      "option",
      "y",
      "f",
      "n_draws",
  ]
  if sets.empty:
    return pd.DataFrame(columns=cols)
  sets = sets[sets["gt_set"].map(len) > 0]
  out: list[dict[str, Any]] = []
  for qkey, group in sets.groupby("question_key", sort=False):
    universe = set(group["options"].iloc[0])
    if not universe:
      for s in list(group["gt_set"]) + list(group["pred_set"]):
        universe |= set(s)
    universe = sorted(universe)
    for uid, ug in group.groupby("user_id", sort=False):
      gt = ug["gt_set"].iloc[0]
      n = len(ug)
      for opt in universe:
        rate = float(sum(opt in s for s in ug["pred_set"])) / n
        out.append({
            "user_id": uid,
            "question_key": qkey,
            "study_id": ug["study_id"].iloc[0],
            "question_type": ug["question_type"].iloc[0],
            "option": opt,
            "y": float(opt in gt),
            "f": rate,
            "n_draws": n,
        })
  return pd.DataFrame(out, columns=cols)


def estimand_frame(predictions: pd.DataFrame) -> pd.DataFrame:
  """Stacks Likert means and option shares as persona-level (y, f) pairs.

  y is the human answer (Likert on [0, 1], or 0/1 option choice); f is the
  twin's prediction averaged over held-out draws.

  Args:
    predictions: Raw predictions frame.

  Returns:
    Frame with estimand_type ('likert_mean' | 'categorical_share' |
    'multi_select_share'), estimand_id, question_key, user_id, y, f.
  """
  parts: list[pd.DataFrame] = []
  lk = likert_persona_question(predictions)
  if not lk.empty:
    parts.append(
        pd.DataFrame({
            "estimand_type": "likert_mean",
            "estimand_id": lk["question_key"].astype(str),
            "question_key": lk["question_key"].astype(str),
            "user_id": lk["user_id"],
            "y": lk["gt_norm"].astype(float),
            "f": lk["pred_norm"].astype(float),
        })
    )
  opt = option_indicators(predictions)
  if not opt.empty:
    parts.append(
        pd.DataFrame({
            "estimand_type": np.where(
                opt["question_type"] == CATEGORICAL,
                "categorical_share",
                "multi_select_share",
            ),
            "estimand_id": (
                opt["question_key"].astype(str)
                + "##"
                + opt["option"].astype(str)
            ),
            "question_key": opt["question_key"].astype(str),
            "user_id": opt["user_id"],
            "y": opt["y"].astype(float),
            "f": opt["f"].astype(float),
        })
    )
  if not parts:
    return pd.DataFrame(
        columns=[
            "estimand_type",
            "estimand_id",
            "question_key",
            "user_id",
            "y",
            "f",
        ]
    )
  return pd.concat(parts, ignore_index=True)


def persona_cluster_bootstrap_many(
    frame: pd.DataFrame,
    stats_fn: Callable[[pd.DataFrame], Mapping[str, float]],
    cfg: BootstrapConfig = BootstrapConfig(),
    relabel: bool = False,
    details: Optional[dict[str, tuple[str, float]]] = None,
) -> dict[str, tuple[float, float, float]]:
  """Point estimates and bootstrap CIs (default BCa) for several statistics.

  If `details` is given it is filled with {name: (ci_method_used,
  bootstrap_bias = mean(bootstrap) - estimate)}. When the method is "basic"
  the bootstrap was shifted too far for BCa and the interval is centred on the
  bias-corrected value estimate - bootstrap_bias, so it need not contain the
  raw estimate.

  Args:
    frame: Any frame with a `user_id` column.
    stats_fn: Returns {name: value} for a (resampled) frame.
    cfg: Bootstrap configuration.
    relabel: If True, a persona drawn k times appears as k distinct user_ids
      (needed when the statistic pivots on user_id, e.g. correlation matrices).

  Returns:
    {name: (estimate, ci_low, ci_high)}; CIs are NaN when < 2 personas.
  """
  point = {k: float(v) for k, v in stats_fn(frame).items()}
  nan_ci = {k: (v, math.nan, math.nan) for k, v in point.items()}
  users = frame["user_id"].unique()
  if len(users) < 2 or cfg.num_resamples <= 0 or not point:
    return nan_ci
  base = frame.reset_index(drop=True)
  positions = base.groupby("user_id", sort=False).indices
  idx_by_user = [np.asarray(positions[u]) for u in users]
  rng = np.random.default_rng(cfg.seed)
  samples: dict[str, list[float]] = {k: [] for k in point}
  for _ in range(cfg.num_resamples):
    draw = rng.integers(0, len(users), size=len(users))
    take = np.concatenate([idx_by_user[d] for d in draw])
    sample = base.iloc[take]
    if relabel:
      labels = np.concatenate(
          [np.full(len(idx_by_user[d]), j) for j, d in enumerate(draw)]
      )
      sample = sample.assign(user_id=labels.astype(str))
    for k, v in stats_fn(sample).items():
      if k in samples and v is not None and np.isfinite(v):
        samples[k].append(float(v))
  jack: dict[str, list[float]] = {}
  if cfg.ci_method == bootstrap_intervals.METHOD_BCA:

    def _leave_group_out(keep: np.ndarray) -> Mapping[str, float]:
      take = np.concatenate([idx_by_user[j] for j in np.flatnonzero(keep)])
      return stats_fn(base.iloc[take])

    jack = bootstrap_intervals.grouped_jackknife_values(
        list(users), _leave_group_out, cfg.jackknife_groups, cfg.seed
    )
  out: dict[str, tuple[float, float, float]] = {}
  for k, est in point.items():
    vals = samples[k]
    if not vals:
      out[k] = (est, math.nan, math.nan)
      if details is not None:
        details[k] = ("", math.nan)
    else:
      lo, hi, used = bootstrap_intervals.interval_with_method(
          np.asarray(vals), est, cfg.confidence, cfg.ci_method, jack.get(k)
      )
      out[k] = (est, lo, hi)
      if details is not None:
        details[k] = (used, float(np.mean(vals)) - est)
  return out


def persona_half_sample_ci(
    frame: pd.DataFrame,
    stats_fn: Callable[[pd.DataFrame], Mapping[str, float]],
    cfg: BootstrapConfig = BootstrapConfig(),
) -> dict[str, tuple[float, float, float]]:
  """Normal-approximation CIs from persona half-sampling (no replacement).

  For statistics built on correlations across personas (e.g. agreement of
  inter-item correlation matrices) the with-replacement bootstrap is biased:
  duplicated personas inflate |r| and attenuate correlation-of-correlations,
  so percentile intervals can exclude the point estimate. Half-sampling
  (m = n // 2 personas without replacement) avoids duplicates; the variance
  of the full-sample statistic is estimated as m / (n - m) times the variance
  across half-samples, and the CI is estimate +/- z * sd.

  Args:
    frame: Any frame with a `user_id` column.
    stats_fn: Returns {name: value} for a (sub-sampled) frame.
    cfg: Resample count, confidence and seed.

  Returns:
    {name: (estimate, ci_low, ci_high)}.
  """
  point = {k: float(v) for k, v in stats_fn(frame).items()}
  users = frame["user_id"].unique()
  n = len(users)
  m = n // 2
  if m < 2 or cfg.num_resamples <= 1 or not point:
    return {k: (v, math.nan, math.nan) for k, v in point.items()}
  base = frame.reset_index(drop=True)
  positions = base.groupby("user_id", sort=False).indices
  idx_by_user = [np.asarray(positions[u]) for u in users]
  rng = np.random.default_rng(cfg.seed)
  samples: dict[str, list[float]] = {k: [] for k in point}
  for _ in range(cfg.num_resamples):
    draw = rng.choice(n, size=m, replace=False)
    sample = base.iloc[np.concatenate([idx_by_user[d] for d in draw])]
    for k, v in stats_fn(sample).items():
      if k in samples and v is not None and np.isfinite(v):
        samples[k].append(float(v))
  z = float(np.sqrt(2.0) * _erfinv(cfg.confidence))
  out: dict[str, tuple[float, float, float]] = {}
  for k, est in point.items():
    vals = samples[k]
    if len(vals) < 2:
      out[k] = (est, math.nan, math.nan)
      continue
    sd = float(np.std(vals, ddof=1)) * math.sqrt(m / (n - m))
    out[k] = (est, est - z * sd, est + z * sd)
  return out


def _erfinv(y: float) -> float:
  """Inverse error function via bisection (avoids a scipy dependency)."""
  lo, hi = 0.0, 6.0
  for _ in range(100):
    mid = (lo + hi) / 2.0
    if math.erf(mid) < y:
      lo = mid
    else:
      hi = mid
  return (lo + hi) / 2.0


def persona_cluster_bootstrap(
    frame: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    cfg: BootstrapConfig = BootstrapConfig(),
    relabel: bool = False,
) -> tuple[float, float, float]:
  """Point estimate and percentile CI of one statistic (resampling personas).

  Args:
    frame: Any frame with a `user_id` column.
    stat_fn: Statistic computed on a (resampled) frame.
    cfg: Bootstrap configuration.
    relabel: See `persona_cluster_bootstrap_many`.

  Returns:
    (estimate, ci_low, ci_high).
  """
  res = persona_cluster_bootstrap_many(
      frame, lambda d: {"v": stat_fn(d)}, cfg, relabel
  )
  return res["v"]


def metric_row(
    analysis: str,
    metric: str,
    estimate: float,
    ci: tuple[float, float] = (math.nan, math.nan),
    **extra: Any,
) -> dict[str, Any]:
  """Tidy output row shared by all validity-extension analyses."""
  row: dict[str, Any] = {
      "analysis": analysis,
      "metric": metric,
      "estimate": float(estimate) if estimate is not None else math.nan,
      "ci_low": ci[0],
      "ci_high": ci[1],
  }
  row.update(extra)
  return row
