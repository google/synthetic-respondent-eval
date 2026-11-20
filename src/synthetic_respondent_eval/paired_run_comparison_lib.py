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

"""Paired comparison of two or more digital-twin pipeline runs.

Phase-2 arm comparisons (full twin vs demographics_only vs no_info; prediction
V1 vs V2) run the same personas, items and seeds under different settings.
Comparing their headline numbers side by side ignores the pairing and badly
overstates uncertainty. This module matches the runs at the
(persona, held-out item) level and reports paired differences with one shared
persona-cluster bootstrap: every resample reweights the same personas in all
runs, so the CI is for the difference itself.

Item level (`item_level_differences`), all on the matched (persona, item) pairs
present and not dropped in both runs, twin predictions averaged over the Monte
Carlo draws in which the item was held out (persona-level estimands):

* closed-item accuracy (`individual_accuracy`) per question type;
* skill vs the leave-one-out population baseline (same baseline for both runs,
  since the matched ground truth is identical);
* within-question Likert r on [0, 1] (persona signal) and pooled r;
* distribution fidelity: median TVD, median entropy ratio and mean top-1 share
  gap (twin - human) over questions (`distribution_fidelity_metrics`);
* qualitative cosine similarity and LLM-judge score.

RQ level (`rq_level_differences`): from each run's
`rq_level/rq_level_rqs.csv` (and `rq_level_checks.csv`), per-RQ pass and
persona-bootstrap pass-rate differences on RQs scored in both runs, decision
parity difference with an RQ bootstrap and an exact McNemar test on discordant
RQs. Re-running the RQ checks under a joint persona bootstrap needs the
research-question module; `twin_boot_pass_rate` (already a persona bootstrap
within each run) is reported instead.

Differences are `run - reference` (reference = first run).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import math
from typing import Any, Optional
import warnings

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import distribution_fidelity_metrics
from synthetic_respondent_eval import questions_catalog

ITERATION_POLICY_FIRST = "first"
ITERATION_POLICY_POOLED = "pooled"
ITERATION_POLICIES = (ITERATION_POLICY_FIRST, ITERATION_POLICY_POOLED)

LIKERT = baseline_skill_metrics.LIKERT
CATEGORICAL = baseline_skill_metrics.CATEGORICAL
MULTI_SELECT = baseline_skill_metrics.MULTI_SELECT
QUALITATIVE = baseline_skill_metrics.QUALITATIVE
CLOSED_TYPES = baseline_skill_metrics.CLOSED_TYPES
ALL_CLOSED = "all_closed"

_PAIR_KEY = ("user_id", "data_id")

ITEM_COLUMNS: tuple[str, ...] = (
    "metric",
    "question_type",
    "reference_run",
    "run",
    "estimate_reference",
    "estimate_run",
    "difference",
    "ci_low",
    "ci_high",
    "p_boot",
    "n_pairs",
    "n_personas",
)


@dataclasses.dataclass(frozen=True)
class PairedConfig:
  num_resamples: int = 1000
  confidence: float = 0.95
  seed: int = 0
  ci_method: str = bootstrap_intervals.METHOD_BCA
  jackknife_groups: int = 20


def _not_dropped(df: pd.DataFrame) -> pd.DataFrame:
  if "is_dropped" in df.columns:
    return df[~df["is_dropped"].fillna(False).astype(bool)]
  return df


def prepare_predictions(
    predictions: pd.DataFrame,
    *,
    iteration_policy: str = ITERATION_POLICY_FIRST,
    headline_drop_roles: Sequence[str] = questions_catalog.HEADLINE_DROP_ROLES,
    catalog: Optional[questions_catalog.QuestionsCatalog] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
  """Applies the evaluate_predictions headline conventions to predictions."""
  if iteration_policy not in ITERATION_POLICIES:
    raise ValueError(f"Unknown iteration policy {iteration_policy!r}.")
  info = {"n_iterations_available": 0, "n_iterations_used": 0}
  out = baseline_skill_metrics.refresh_closed_item_scores(predictions)
  if "iteration_id" in out.columns and not out.empty:
    available = sorted(int(i) for i in out["iteration_id"].unique())
    chosen = (
        available
        if iteration_policy == ITERATION_POLICY_POOLED
        else available[:1]
    )
    out = out[out["iteration_id"].astype(int).isin(chosen)]
    info = {
        "n_iterations_available": len(available),
        "n_iterations_used": len(chosen),
    }
  if {"study_id", "data_description"}.issubset(out.columns) and not out.empty:
    if catalog is None:
      catalog = questions_catalog.propose_questions_catalog(out)
    kept, _ = catalog.split_headline(out, tuple(headline_drop_roles))
    dropped = out.drop(index=kept.index)
    info["n_dropped_rows"] = len(dropped)
    info["n_dropped_questions"] = (
        int(dropped.groupby(["study_id", "data_description"]).ngroups)
        if not dropped.empty
        else 0
    )
    return kept, info
  info["n_dropped_rows"] = 0
  info["n_dropped_questions"] = 0
  return out, info


def matched_pairs(runs: Sequence[pd.DataFrame]) -> pd.DataFrame:
  """(user_id, data_id) pairs held out and not dropped in every run."""
  keys: Optional[pd.DataFrame] = None
  for df in runs:
    k = _not_dropped(df)[list(_PAIR_KEY)].astype(str).drop_duplicates()
    keys = k if keys is None else keys.merge(k, on=list(_PAIR_KEY))
  if keys is None:
    return pd.DataFrame(columns=list(_PAIR_KEY))
  return keys.reset_index(drop=True)


def restrict_to_pairs(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
  """Rows of `df` (not dropped) whose (user_id, data_id) is in `pairs`."""
  d = _not_dropped(df).copy()
  d["user_id"] = d["user_id"].astype(str)
  d["data_id"] = d["data_id"].astype(str)
  return d.merge(pairs, on=list(_PAIR_KEY), how="inner")


def _persona_item_closed(
    df: pd.DataFrame, acc_pop: pd.DataFrame
) -> pd.DataFrame:
  """Persona-item accuracy (mean over draws) with population baseline."""
  d = df[df["question_type"].isin(CLOSED_TYPES)]
  if "individual_accuracy" not in d.columns:
    raise ValueError("Predictions are missing `individual_accuracy`.")
  acc = pd.to_numeric(d["individual_accuracy"], errors="coerce")
  pi = (
      d.assign(acc=acc)
      .groupby(list(_PAIR_KEY), sort=False)
      .agg(question_type=("question_type", "first"), acc=("acc", "mean"))
      .reset_index()
  )
  return pi.merge(acc_pop, on=list(_PAIR_KEY), how="left")


def _population_accuracy(df: pd.DataFrame) -> pd.DataFrame:
  """LOO population-baseline accuracy per (user_id, data_id)."""
  scored = baseline_skill_metrics.score_with_baselines(df)
  if scored.empty:
    return pd.DataFrame(columns=[*_PAIR_KEY, "acc_population"])
  return (
      scored.assign(
          user_id=scored["user_id"].astype(str),
          data_id=scored["data_id"].astype(str),
      )
      .groupby(list(_PAIR_KEY), sort=False)["acc_population"]
      .mean()
      .reset_index()
  )


def _likert_persona_item(df: pd.DataFrame) -> pd.DataFrame:
  norm = baseline_skill_metrics.likert_normalized(df)
  if norm.empty:
    return pd.DataFrame(
        columns=[*_PAIR_KEY, "question_key", "gt_norm", "pred_norm"]
    )
  return (
      norm.assign(
          user_id=norm["user_id"].astype(str),
          data_id=norm["data_id"].astype(str),
      )
      .groupby(list(_PAIR_KEY), sort=False)
      .agg(
          question_key=("question_key", "first"),
          gt_norm=("gt_norm", "first"),
          pred_norm=("pred_norm", "mean"),
      )
      .reset_index()
  )


def _qual_persona_item(df: pd.DataFrame, col: str) -> pd.DataFrame:
  d = df[df["question_type"].isin(baseline_skill_metrics.QUALITATIVE_TYPES)]
  if col not in d.columns or d.empty:
    return pd.DataFrame(columns=[*_PAIR_KEY, "v"])
  return (
      d.assign(v=pd.to_numeric(d[col], errors="coerce"))
      .groupby(list(_PAIR_KEY), sort=False)["v"]
      .mean()
      .reset_index()
  )


def _per_user_sums(
    frame: pd.DataFrame, cols: Sequence[str], users: Sequence[str]
) -> np.ndarray:
  """n_users x len(cols) sums (users with no rows -> 0)."""
  if frame.empty:
    return np.zeros((len(users), len(cols)))
  s = frame.groupby("user_id")[list(cols)].sum()
  return s.reindex(list(users)).fillna(0.0).to_numpy(dtype=float)


def _ratio(w: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    return (w @ num) / (w @ den)


def _skill(acc: np.ndarray, base: np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    return np.where(base < 1.0, (acc - base) / (1.0 - base), np.nan)


def _corr(w: np.ndarray, m: np.ndarray) -> np.ndarray:
  """Weighted correlation from per-user [x, y, xx, yy, xy, n] sums."""
  s = w @ m
  n = s[:, 5]
  with np.errstate(divide="ignore", invalid="ignore"):
    mx, my = s[:, 0] / n, s[:, 1] / n
    cxy = s[:, 4] / n - mx * my
    vx = s[:, 2] / n - mx**2
    vy = s[:, 3] / n - my**2
    return cxy / np.sqrt(vx * vy)


def _moment_sums(
    x: pd.Series, y: pd.Series, users: pd.Series, all_users: Sequence[str]
) -> np.ndarray:
  f = pd.DataFrame({
      "user_id": users.to_numpy(),
      "x": x.to_numpy(dtype=float),
      "y": y.to_numpy(dtype=float),
  })
  f["xx"], f["yy"], f["xy"], f["n"] = f.x**2, f.y**2, f.x * f.y, 1.0
  return _per_user_sums(f, ["x", "y", "xx", "yy", "xy", "n"], all_users)


def _within_frame(lk: pd.DataFrame) -> pd.DataFrame:
  g = lk.groupby("question_key")
  return lk.assign(
      gt_w=lk["gt_norm"] - g["gt_norm"].transform("mean"),
      pred_w=lk["pred_norm"] - g["pred_norm"].transform("mean"),
  )


def _fidelity_stats(
    qdata: Sequence[Any], weights: np.ndarray
) -> dict[str, np.ndarray]:
  """Median TVD / entropy ratio and mean top-1 gap under persona weights."""
  maps = [
      distribution_fidelity_metrics.question_metric_arrays(q, weights)
      for q in qdata
  ]
  out: dict[str, np.ndarray] = {}
  for metric, how in (
      ("tvd", "median"),
      ("entropy_ratio", "median"),
      ("top1_share_gap", "mean"),
  ):
    cols = [m[metric] for m in maps if metric in m]
    if not cols:
      continue
    v = np.stack(cols, axis=1)
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN
      out[metric] = (
          np.nanmedian(v, axis=1) if how == "median" else np.nanmean(v, axis=1)
      )
  return out


def _remap_questions(
    qdata: Sequence[Any], run_users: Sequence[str], index: Mapping[str, int]
) -> list[Any]:
  return [
      dataclasses.replace(
          q, user_idx=np.asarray([index[run_users[i]] for i in q.user_idx])
      )
      for q in qdata
  ]


def _metric_series(
    run: pd.DataFrame,
    pairs: pd.DataFrame,
    acc_pop: pd.DataFrame,
    users: Sequence[str],
    index: Mapping[str, int],
    weights: np.ndarray,
) -> dict[tuple[str, str], tuple[np.ndarray, int]]:
  """{(metric, question_type): (values for each weight row, n_pairs)}."""
  d = restrict_to_pairs(run, pairs)
  out: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
  closed = _persona_item_closed(d, acc_pop)
  for qtype in (*CLOSED_TYPES, ALL_CLOSED):
    sub = (
        closed
        if qtype == ALL_CLOSED
        else closed[closed["question_type"] == qtype]
    )
    sub = sub.dropna(subset=["acc"])
    if sub.empty:
      continue
    sums = _per_user_sums(sub.assign(n=1.0), ["acc", "n"], users)
    acc = _ratio(weights, sums[:, 0], sums[:, 1])
    out[("accuracy", qtype)] = (acc, len(sub))
    sk = sub.dropna(subset=["acc_population"])
    if not sk.empty:
      s2 = _per_user_sums(
          sk.assign(n=1.0), ["acc", "acc_population", "n"], users
      )
      acc_w = _ratio(weights, s2[:, 0], s2[:, 2])
      pop_w = _ratio(weights, s2[:, 1], s2[:, 2])
      out[("skill_vs_population", qtype)] = (
          _skill(acc_w, pop_w),
          len(sk),
      )
      out[("persona_lift", qtype)] = (
          acc_w - pop_w,
          len(sk),
      )
  lk = _likert_persona_item(d)
  if len(lk) >= 3:
    w = _within_frame(lk)
    out[("within_question_r", LIKERT)] = (
        _corr(
            weights, _moment_sums(w["gt_w"], w["pred_w"], w["user_id"], users)
        ),
        len(w),
    )
    out[("pooled_r_normalized", LIKERT)] = (
        _corr(
            weights,
            _moment_sums(lk["gt_norm"], lk["pred_norm"], lk["user_id"], users),
        ),
        len(lk),
    )
  qdata, run_users = distribution_fidelity_metrics.build_question_data(d)
  if qdata:
    qdata = _remap_questions(qdata, run_users, index)
    for metric, vals in _fidelity_stats(qdata, weights).items():
      out[(metric, "distribution")] = (vals, len(qdata))
  for col in ("cosine_similarity", "llm_agreement_score"):
    q = _qual_persona_item(d, col).dropna(subset=["v"])
    if q.empty:
      continue
    s = _per_user_sums(q.assign(n=1.0), ["v", "n"], users)
    out[(col, QUALITATIVE)] = (_ratio(weights, s[:, 0], s[:, 1]), len(q))
  return out


def _p_boot(diff: np.ndarray) -> float:
  d = diff[np.isfinite(diff)]
  if d.size == 0:
    return math.nan
  return float(min(1.0, 2.0 * min(np.mean(d <= 0), np.mean(d >= 0))))


def item_level_differences(
    runs: Mapping[str, pd.DataFrame],
    cfg: PairedConfig = PairedConfig(),
) -> pd.DataFrame:
  """Paired item-level metric differences of every run vs the first one.

  Args:
    runs: Ordered {run_label: predictions frame}; the first is the reference.
    cfg: Shared persona-bootstrap configuration.

  Returns:
    Frame with ITEM_COLUMNS.
  """
  labels = list(runs)
  if len(labels) < 2:
    raise ValueError("Need at least two runs to compare.")
  frames = [runs[k] for k in labels]
  pairs = matched_pairs(frames)
  if pairs.empty:
    raise ValueError("The runs share no (user_id, data_id) held-out pairs.")
  users = sorted(pairs["user_id"].unique())
  index = {u: i for i, u in enumerate(users)}
  n = len(users)
  rng = np.random.default_rng(cfg.seed)
  boot_w = rng.multinomial(n, [1.0 / n] * n, size=cfg.num_resamples).astype(
      float
  )
  jack_w = bootstrap_intervals.jackknife_weights(
      n, cfg.jackknife_groups, cfg.seed
  )
  all_w = np.vstack([np.ones((1, n)), boot_w, jack_w])
  b = cfg.num_resamples
  acc_pop = _population_accuracy(restrict_to_pairs(frames[0], pairs))
  series = {
      k: _metric_series(runs[k], pairs, acc_pop, users, index, all_w)
      for k in labels
  }
  ref = labels[0]
  rows: list[dict[str, Any]] = []
  for k in labels[1:]:
    for key, (vals, n_pairs) in series[k].items():
      if key not in series[ref]:
        continue
      rvals, _ = series[ref][key]
      diff = vals - rvals
      est = float(diff[0])
      lo, hi = bootstrap_intervals.interval(
          diff[1 : 1 + b], est, cfg.confidence, cfg.ci_method, diff[1 + b :]
      )
      rows.append({
          "metric": key[0],
          "question_type": key[1],
          "reference_run": ref,
          "run": k,
          "estimate_reference": float(rvals[0]),
          "estimate_run": float(vals[0]),
          "difference": est,
          "ci_low": lo,
          "ci_high": hi,
          "p_boot": _p_boot(diff[1 : 1 + b]),
          "n_pairs": int(n_pairs),
          "n_personas": n,
      })
  return pd.DataFrame(rows, columns=list(ITEM_COLUMNS))


# --------------------------------------------------------------------------
# RQ level
# --------------------------------------------------------------------------


def _mcnemar_exact(b: int, c: int) -> float:
  """Two-sided exact McNemar p-value for discordant counts b, c."""
  n = b + c
  if n == 0:
    return 1.0
  k = min(b, c)
  tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
  return float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
  """Step-down Holm-Bonferroni multiplicity-adjusted p-values."""
  m = len(p_values)
  if m == 0:
    return []
  order = sorted(range(m), key=lambda i: float(p_values[i]))
  p_adj = [
      min(1.0, (m - rank) * float(p_values[idx]))
      for rank, idx in enumerate(order)
  ]
  for i in range(1, m):
    p_adj[i] = max(p_adj[i], p_adj[i - 1])
  out = [0.0] * m
  for rank, idx in enumerate(order):
    out[idx] = p_adj[rank]
  return out


def rq_level_differences(
    rq_tables: Mapping[str, pd.DataFrame],
    cfg: PairedConfig = PairedConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Per-RQ and summary decision-parity differences vs the first run.

  Args:
    rq_tables: Ordered {run_label: rq_level_rqs.csv frame}.
    cfg: Bootstrap configuration (RQs are resampled for the summary CI).

  Returns:
    (per_rq, summary). per_rq: study_id, rq_id, run, pass_reference,
    pass_run, pass_diff, twin_boot_pass_rate_{reference,run,diff},
    checks_passed_share_diff, human_ceiling. summary: one row per metric
    (decision_parity, mean_twin_boot_pass_rate, parity_share_of_ceiling) with
    difference, RQ-bootstrap CI, discordant counts and McNemar p.
  """
  labels = list(rq_tables)
  if len(labels) < 2:
    raise ValueError("Need at least two runs to compare.")
  ref = labels[0]

  def _scored(t: pd.DataFrame) -> pd.DataFrame:
    t = t[t["status"] == "scored"].copy()
    if "human_state" in t.columns:
      t = t[t["human_state"] == "CONCLUSIVE"].copy()
    t["pass"] = t["pass"].astype(str).str.lower().isin(["true", "1", "1.0"])
    t["checks_share"] = pd.to_numeric(t["checks_passed"], errors="coerce") / (
        pd.to_numeric(t["n_checks"], errors="coerce")
    )
    return t[[
        "study_id",
        "rq_id",
        "pass",
        "twin_boot_pass_rate",
        "checks_share",
        "human_ceiling",
        "separability",
    ]]

  base = _scored(rq_tables[ref])
  per_rows: list[pd.DataFrame] = []
  summary: list[dict[str, Any]] = []
  rng = np.random.default_rng(cfg.seed)
  for k in labels[1:]:
    m = base.merge(
        _scored(rq_tables[k]),
        on=["study_id", "rq_id"],
        suffixes=("_reference", "_run"),
    )
    if m.empty:
      continue
    per = pd.DataFrame({
        "study_id": m["study_id"],
        "rq_id": m["rq_id"],
        "separability": m["separability_reference"],
        "reference_run": ref,
        "run": k,
        "pass_reference": m["pass_reference"],
        "pass_run": m["pass_run"],
        "pass_diff": (
            m["pass_run"].astype(int) - m["pass_reference"].astype(int)
        ),
        "twin_boot_pass_rate_reference": m["twin_boot_pass_rate_reference"],
        "twin_boot_pass_rate_run": m["twin_boot_pass_rate_run"],
        "twin_boot_pass_rate_diff": (
            m["twin_boot_pass_rate_run"] - m["twin_boot_pass_rate_reference"]
        ),
        "checks_passed_share_diff": (
            m["checks_share_run"] - m["checks_share_reference"]
        ),
        "human_ceiling": m["human_ceiling_reference"],
    })
    per_rows.append(per)
    n = len(m)
    idx = rng.integers(0, n, size=(cfg.num_resamples, n))
    pr = m["pass_reference"].to_numpy(dtype=float)
    pk = m["pass_run"].to_numpy(dtype=float)
    br = m["twin_boot_pass_rate_reference"].to_numpy(dtype=float)
    bk = m["twin_boot_pass_rate_run"].to_numpy(dtype=float)
    ceil = m["human_ceiling_reference"].to_numpy(dtype=float)
    jk_groups = bootstrap_intervals.jackknife_groups(
        n, cfg.jackknife_groups, cfg.seed
    )

    def _jk(fn, groups=jk_groups, n_rq=n):
      vals = []
      for g in groups:
        keep = np.ones(n_rq, dtype=bool)
        keep[g] = False
        vals.append(fn(keep))
      return np.asarray(vals)

    b_disc = int(((pr == 1) & (pk == 0)).sum())
    c_disc = int(((pr == 0) & (pk == 1)).sum())
    stats = {
        "decision_parity": (pk, pr, None),
        "mean_twin_boot_pass_rate": (bk, br, None),
        "parity_share_of_ceiling": (pk, pr, ceil),
    }
    for name, (xk, xr, den) in stats.items():
      if den is None:
        est_k, est_r = float(np.nanmean(xk)), float(np.nanmean(xr))
        boot = np.nanmean(xk[idx], axis=1) - np.nanmean(xr[idx], axis=1)
        jk = _jk(
            lambda keep, a=xk, c=xr: np.nanmean(a[keep]) - np.nanmean(c[keep])
        )
      else:
        est_k = float(np.nansum(xk) / np.nansum(den))
        est_r = float(np.nansum(xr) / np.nansum(den))
        boot = (np.nansum(xk[idx], axis=1) - np.nansum(xr[idx], axis=1)) / (
            np.nansum(den[idx], axis=1)
        )
        jk = _jk(
            lambda keep, a=xk, c=xr, d=den: (
                np.nansum(a[keep]) - np.nansum(c[keep])
            )
            / np.nansum(d[keep])
        )
      est = est_k - est_r
      lo, hi = bootstrap_intervals.interval(
          boot, est, cfg.confidence, cfg.ci_method, jk
      )
      summary.append({
          "metric": name,
          "reference_run": ref,
          "run": k,
          "estimate_reference": est_r,
          "estimate_run": est_k,
          "difference": est,
          "ci_low": lo,
          "ci_high": hi,
          "n_rqs": n,
          "ref_pass_run_fail": b_disc if name == "decision_parity" else None,
          "ref_fail_run_pass": c_disc if name == "decision_parity" else None,
          "mcnemar_p": (
              _mcnemar_exact(b_disc, c_disc)
              if name == "decision_parity"
              else None
          ),
          "mcnemar_p_holm": None,
      })
  dp_indices = [
      i
      for i, row in enumerate(summary)
      if row["metric"] == "decision_parity" and row["mcnemar_p"] is not None
  ]
  if dp_indices:
    adj = holm_bonferroni([float(summary[i]["mcnemar_p"]) for i in dp_indices])
    for idx, p_holm in zip(dp_indices, adj):
      summary[idx]["mcnemar_p_holm"] = p_holm
  per_rq = (
      pd.concat(per_rows, ignore_index=True) if per_rows else (pd.DataFrame())
  )
  return per_rq, pd.DataFrame(summary)


def check_level_differences(
    check_tables: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
  """Per-check pass / twin value differences vs the first run."""
  labels = list(check_tables)
  ref = labels[0]
  keys = ["study_id", "rq_id", "check_index"]
  cols = keys + [
      "check_type",
      "pass",
      "twin_value",
      "human_value",
      "twin_boot_pass_rate",
  ]
  base = check_tables[ref][[c for c in cols if c in check_tables[ref]]]
  out: list[pd.DataFrame] = []
  for k in labels[1:]:
    t = check_tables[k][[c for c in cols if c in check_tables[k]]]
    m = base.merge(t, on=keys, suffixes=("_reference", "_run"))
    m.insert(0, "run", k)
    m.insert(0, "reference_run", ref)
    for c in ("pass",):
      m[f"{c}_diff"] = m[f"{c}_run"].astype(str).str.lower().eq("true").astype(
          int
      ) - m[f"{c}_reference"].astype(str).str.lower().eq("true").astype(int)
    if "twin_boot_pass_rate_run" in m:
      m["twin_boot_pass_rate_diff"] = pd.to_numeric(
          m["twin_boot_pass_rate_run"], errors="coerce"
      ) - pd.to_numeric(m["twin_boot_pass_rate_reference"], errors="coerce")
    out.append(m)
  return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def format_item_differences(df: pd.DataFrame) -> str:
  if df.empty:
    return "(no comparable metrics)"
  view = df.assign(
      value=[
          f"{r.estimate_reference:.3f} -> {r.estimate_run:.3f}: "
          f"{r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
          for r in df.itertuples()
      ]
  )
  return view[
      ["run", "metric", "question_type", "value", "p_boot", "n_pairs"]
  ].to_string(index=False)
