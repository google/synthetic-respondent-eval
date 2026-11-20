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

"""Empirical prediction-powered inference (PPI++) for survey estimands.

`assistive_evaluation_metrics` reports the *analytic* CI-width reduction
(1 - sqrt(1 - r^2)) and effective-sample-size boost (r^2 / (1 - r^2)) implied
by a twin/human correlation r. Those are best-case numbers: they assume an
optimally tuned control variate and an infinite unlabeled pool. QuantCon 2026
(Ryan Ritter) recommended actually running PPI and reporting realized
coverage and interval widths.

Setup, per question (a Likert mean on [0, 1], or an option share for
categorical / multi-select): the panel has N personas with both a human answer
y and a twin prediction f. We simulate a study that can only afford `n` human
answers: draw n personas as "labeled", treat the remaining N - n as twin-only,
and compare

* classical: mean of y over the n labeled personas (t interval);
* twin-only (naive): mean of f over all N personas, CI ignoring twin bias;
* PPI++ (Angelopoulos et al. 2023, power-tuned):
    theta = lambda * mean_U(f) + mean_L(y - lambda * f),
    var   = lambda^2 var_U(f) / N_u + var_L(y - lambda f) / n,
    lambda = cov_L(y, f) / ((1 + n / N_u) var(f)), clipped to [0, 1],
  with a t(n - 1) critical value to match the classical small-n interval.

The target is the full-panel human mean. Since the labeled set is part of the
panel, the classical CI is slightly conservative for that finite target.
Repeated over `n_repeats` random labeled draws per question and pooled over
questions.

Reported per (estimand type, n): empirical coverage and mean CI width for each
estimator, the realized width ratio PPI / classical, the realized effective
sample-size multiplier (classical width / PPI width)^2, the analytic
multiplier 1 / (1 - r^2) for comparison, mean lambda and mean absolute error
vs the full-panel truth.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, Optional, cast

import numpy as np
import pandas as pd
from scipy import stats

from synthetic_respondent_eval import persona_level_frames

ANALYSIS = "prediction_powered_inference"
ESTIMATORS: tuple[str, ...] = ("classical", "twin_only", "ppi")


def ppi_mean(
    y_labeled: np.ndarray,
    f_labeled: np.ndarray,
    f_unlabeled: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
  """PPI++ estimate of E[y] with a power-tuned lambda.

  Args:
    y_labeled: Human answers of the labeled personas.
    f_labeled: Twin predictions for the labeled personas.
    f_unlabeled: Twin predictions for the twin-only personas.
    alpha: 1 - confidence level.

  Returns:
    (estimate, ci_low, ci_high, lambda).
  """
  n, n_u = len(y_labeled), len(f_unlabeled)
  if n < 2 or n_u < 2:
    raise ValueError("PPI needs >= 2 labeled and >= 2 unlabeled personas.")
  f_all = np.concatenate([f_labeled, f_unlabeled])
  var_f = float(np.var(f_all, ddof=1))
  if var_f > 0:
    cov = float(np.cov(y_labeled, f_labeled, ddof=1)[0, 1])
    lam = cov / ((1.0 + n / n_u) * var_f)
    lam = float(np.clip(lam, 0.0, 1.0))
  else:
    lam = 0.0
  rect = y_labeled - lam * f_labeled
  est = lam * float(np.mean(f_unlabeled)) + float(np.mean(rect))
  var = (
      lam**2 * float(np.var(f_unlabeled, ddof=1)) / n_u
      + float(np.var(rect, ddof=1)) / n
  )
  crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
  half = crit * math.sqrt(max(var, 0.0))
  return est, est - half, est + half, lam


def _classical(y: np.ndarray, alpha: float) -> tuple[float, float, float]:
  crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=len(y) - 1))
  est = float(np.mean(y))
  half = crit * float(np.std(y, ddof=1)) / math.sqrt(len(y))
  return est, est - half, est + half


def simulate_ppi(
    estimands: pd.DataFrame,
    labeled_sizes: Sequence[int] = (10, 20, 40),
    n_repeats: int = 100,
    alpha: float = 0.05,
    min_unlabeled: int = 20,
    share_range: tuple[float, float] = (0.1, 0.9),
    seed: int = 0,
) -> pd.DataFrame:
  """Per-draw results for every estimand, labeled size and repeat.

  Args:
    estimands: Output of `persona_level_frames.estimand_frame`.
    labeled_sizes: Human-sample budgets n to simulate.
    n_repeats: Random labeled draws per (estimand, n).
    alpha: 1 - confidence level.
    min_unlabeled: Skip (estimand, n) when fewer twin-only personas remain.
    share_range: Option-share estimands are kept only if the full-panel human
      share lies in this range; Wald-type intervals (classical and PPI alike)
      are unreliable for rare options at small n.
    seed: RNG seed.

  Returns:
    Long frame: estimand_type, estimand_id, labeled_n, estimator, truth,
    estimate, ci_low, ci_high, lambda_ppi, r_full.
  """
  rng = np.random.default_rng(seed)
  z = float(stats.norm.ppf(1.0 - alpha / 2.0))
  out: list[dict[str, Any]] = []
  for key, g in estimands.groupby(["estimand_type", "estimand_id"], sort=False):
    etype, eid = cast(tuple[str, str], key)
    y = g["y"].to_numpy(dtype=float)
    f = g["f"].to_numpy(dtype=float)
    big_n = len(y)
    truth = float(np.mean(y))
    if etype != "likert_mean" and not (
        share_range[0] <= truth <= share_range[1]
    ):
      continue
    if np.std(y) > 0 and np.std(f) > 0:
      r_full = float(np.corrcoef(y, f)[0, 1])
    else:
      r_full = math.nan
    for n in labeled_sizes:
      if big_n - n < min_unlabeled or n < 2:
        continue
      for _ in range(n_repeats):
        perm = rng.permutation(big_n)
        lab, unl = perm[:n], perm[n:]
        # A labeled draw with identical answers yields a zero-width classical
        # CI; it is kept (and usually counted as a miss) for honest coverage.
        c = _classical(y[lab], alpha)
        tw_est = float(np.mean(f))
        tw_half = z * float(np.std(f, ddof=1)) / math.sqrt(big_n)
        p_est, p_lo, p_hi, lam = ppi_mean(y[lab], f[lab], f[unl], alpha)
        common = {
            "estimand_type": etype,
            "estimand_id": eid,
            "labeled_n": n,
            "truth": truth,
            "r_full": r_full,
        }
        out.append({
            **common,
            "estimator": "classical",
            "estimate": c[0],
            "ci_low": c[1],
            "ci_high": c[2],
            "lambda_ppi": math.nan,
        })
        out.append({
            **common,
            "estimator": "twin_only",
            "estimate": tw_est,
            "ci_low": tw_est - tw_half,
            "ci_high": tw_est + tw_half,
            "lambda_ppi": math.nan,
        })
        out.append({
            **common,
            "estimator": "ppi",
            "estimate": p_est,
            "ci_low": p_lo,
            "ci_high": p_hi,
            "lambda_ppi": lam,
        })
  return pd.DataFrame(out)


def summarize_ppi(draws: pd.DataFrame) -> pd.DataFrame:
  """Pools per-draw results into coverage / width / ESS rows.

  Args:
    draws: Output of `simulate_ppi`.

  Returns:
    Tidy frame: analysis, metric, estimate, ci_low, ci_high, estimand_type,
    labeled_n, estimator, n_estimands.
  """
  if draws.empty:
    return pd.DataFrame()
  d = draws.copy()
  d["covered"] = (d["ci_low"] <= d["truth"]) & (d["truth"] <= d["ci_high"])
  d["width"] = d["ci_high"] - d["ci_low"]
  d["abs_error"] = (d["estimate"] - d["truth"]).abs()
  out: list[dict[str, Any]] = []
  for key, g in d.groupby(["estimand_type", "labeled_n"]):
    etype, n = cast(tuple[str, int], key)
    n_est = g["estimand_id"].nunique()
    extra = {
        "estimand_type": etype,
        "labeled_n": int(n),
        "n_estimands": int(n_est),
    }
    for est_name, ge in g.groupby("estimator"):
      for metric, col in (
          ("coverage", "covered"),
          ("mean_ci_width", "width"),
          ("mean_abs_error", "abs_error"),
      ):
        out.append(
            persona_level_frames.metric_row(
                ANALYSIS,
                metric,
                float(ge[col].mean()),
                estimator=est_name,
                **extra,
            )
        )
    # Paired width comparison per estimand (median over estimands of the
    # per-estimand mean width ratio).
    w = g.pivot_table(
        index="estimand_id",
        columns="estimator",
        values="width",
        aggfunc="mean",
    )
    w = w[(w.get("classical", 0) > 0) & (w.get("ppi", 0) > 0)]
    if not w.empty:
      ratio = w["ppi"] / w["classical"]
      ess = (w["classical"] / w["ppi"]) ** 2
      out.append(
          persona_level_frames.metric_row(
              ANALYSIS,
              "median_width_ratio_ppi_over_classical",
              float(ratio.median()),
              (float(ratio.quantile(0.25)), float(ratio.quantile(0.75))),
              estimator="ppi",
              **extra,
          )
      )
      out.append(
          persona_level_frames.metric_row(
              ANALYSIS,
              "median_realized_ess_multiplier",
              float(ess.median()),
              (float(ess.quantile(0.25)), float(ess.quantile(0.75))),
              estimator="ppi",
              **extra,
          )
      )
    r = g.drop_duplicates("estimand_id")["r_full"].dropna()
    r = r[np.abs(r) < 1]
    if not r.empty:
      analytic = 1.0 / (1.0 - r**2)
      out.append(
          persona_level_frames.metric_row(
              ANALYSIS,
              "median_analytic_ess_multiplier_1_over_1_minus_r2",
              float(analytic.median()),
              (float(analytic.quantile(0.25)), float(analytic.quantile(0.75))),
              estimator="analytic",
              **extra,
          )
      )
    lam = g.loc[g["estimator"] == "ppi", "lambda_ppi"]
    out.append(
        persona_level_frames.metric_row(
            ANALYSIS, "mean_lambda", float(lam.mean()), estimator="ppi", **extra
        )
    )
  return pd.DataFrame(out)


ITEM_CORRELATION_ANALYSIS = "item_correlation"
ALL_CLOSED_ESTIMANDS = "all_closed"


def item_correlation_report(
    estimand: pd.DataFrame, min_personas: int = 4
) -> pd.DataFrame:
  """Mean per-estimand twin/human Pearson r, the input to 1 / (1 - r^2).

  For every estimand (a Likert item, or one option of a categorical /
  multi-select item) r is the Pearson correlation between the human answers y
  and the twin predictions f across personas. Estimands with fewer than
  `min_personas` personas or a constant y or f have no r and are skipped.

  Args:
    estimand: `persona_level_frames.estimand_frame` output.
    min_personas: Minimum personas per estimand.

  Returns:
    Tidy frame (analysis, metric, estimate, estimand_type) with mean_r,
    median_r, mean_r2, boost_at_mean_r = 1 / (1 - mean_r^2), n_estimands and
    n_estimands_skipped per estimand type and pooled over all closed
    estimands (estimand_type = "all_closed").
  """
  rows: list[dict[str, Any]] = []
  for _, g in estimand.groupby(["estimand_type", "estimand_id"], sort=False):
    y = g["y"].to_numpy(dtype=float)
    f = g["f"].to_numpy(dtype=float)
    r = math.nan
    if len(y) >= min_personas and np.std(y) > 1e-9 and np.std(f) > 1e-9:
      r = float(np.corrcoef(y, f)[0, 1])
    rows.append({"estimand_type": str(g["estimand_type"].iloc[0]), "r": r})
  per = pd.DataFrame(rows, columns=["estimand_type", "r"])
  out: list[dict[str, Any]] = []
  groups = [(t, g) for t, g in per.groupby("estimand_type", sort=True)]
  groups.append((ALL_CLOSED_ESTIMANDS, per))
  for etype, g in groups:
    r = g["r"].dropna()
    mean_r = float(r.mean()) if not r.empty else math.nan
    metrics = {
        "mean_r": mean_r,
        "median_r": float(r.median()) if not r.empty else math.nan,
        "mean_r2": float((r**2).mean()) if not r.empty else math.nan,
        "boost_at_mean_r": (
            1.0 / (1.0 - mean_r**2)
            if math.isfinite(mean_r) and abs(mean_r) < 1.0
            else math.nan
        ),
        "n_estimands": float(len(r)),
        "n_estimands_skipped": float(len(g) - len(r)),
    }
    for metric, value in metrics.items():
      out.append({
          "analysis": ITEM_CORRELATION_ANALYSIS,
          "metric": metric,
          "estimate": value,
          "estimand_type": etype,
      })
  return pd.DataFrame(
      out, columns=["analysis", "metric", "estimate", "estimand_type"]
  )


def ppi_report(
    predictions: pd.DataFrame,
    labeled_sizes: Sequence[int] = (10, 20, 40),
    n_repeats: int = 100,
    alpha: float = 0.05,
    seed: int = 0,
    estimand: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """End-to-end: estimands -> simulated draws -> pooled summary.

  Args:
    predictions: Raw predictions frame.
    labeled_sizes: Human budgets n per draw.
    n_repeats: Random draws per budget.
    alpha: Interval miscoverage level.
    seed: RNG seed.
    estimand: Optional precomputed `persona_level_frames.estimand_frame(
      predictions)` so callers running several analyses build it once.

  Returns:
    Pooled PPI summary frame.
  """
  draws = simulate_ppi(
      (
          persona_level_frames.estimand_frame(predictions)
          if estimand is None
          else estimand
      ),
      labeled_sizes=labeled_sizes,
      n_repeats=n_repeats,
      alpha=alpha,
      seed=seed,
  )
  return summarize_ppi(draws)
