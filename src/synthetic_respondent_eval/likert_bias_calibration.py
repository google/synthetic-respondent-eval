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

"""Likert optimism bias and golden-anchor calibration for digital twins.

QuantCon 2026 panel finding: RLHF-tuned models answer as polite people-pleasers
and inflate Likert ratings (~+0.5 points), but rank order survives, so a small
set of human "golden anchor" answers can recalibrate the scale.

This module answers two questions on a finished run:

1. How large and where is the bias? (`bias_report`): signed error (twin minus
   human) overall, per study and per persona segment, in scale points and on
   the [0, 1] scale, plus the share of questions whose twin mean is above the
   human mean and the dispersion ratio (twin SD / human SD within question;
   < 1 means the twin compresses the scale).
2. Does a cheap global recalibration fix it? (`calibration_report`): draw a
   random subset of questions (or studies) as golden anchors, fit a monotone
   map pred -> human on the anchor rows, apply it to the remaining rows and
   compare RMSE, ICC(A,1), signed error and within-question r against the raw
   twin on the same rows. Repeated over many random anchor draws; the reported
   interval is the 2.5-97.5 percentile over draws (anchor-sampling variability).

Maps: `shift` (subtract mean error), `linear` (OLS), `isotonic` (PAV, the
most flexible monotone map) and `quantile` (match the anchor answer
distribution, which fixes both offset and compression). All maps are monotone,
so they preserve the twin's rank order; within-question r only changes
through the non-linearity.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import intraclass_correlation_agreement
from synthetic_respondent_eval import persona_level_frames

ANALYSIS_BIAS = "likert_bias"
ANALYSIS_CALIBRATION = "likert_calibration"
METHODS: tuple[str, ...] = ("shift", "linear", "isotonic", "quantile")
ANCHOR_UNITS: tuple[str, ...] = ("question", "study")

MapFn = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------------
# Bias description
# --------------------------------------------------------------------------


def _mean_col(col: str) -> Callable[[pd.DataFrame], float]:
  def fn(frame: pd.DataFrame) -> float:
    return float(frame[col].mean()) if len(frame) else math.nan

  return fn


def _share_questions_twin_higher(frame: pd.DataFrame) -> float:
  means = frame.groupby("question_key")[["pred_norm", "gt_norm"]].mean()
  if means.empty:
    return math.nan
  return float((means["pred_norm"] > means["gt_norm"]).mean())


def _dispersion_ratio(frame: pd.DataFrame) -> float:
  """Median over questions of SD(twin) / SD(human) across personas."""
  pq = frame.groupby(["question_key", "user_id"])[["gt_norm", "pred_norm"]]
  per = pq.mean().groupby(level="question_key").std(ddof=1)
  per = per[(per["gt_norm"] > 0) & per["pred_norm"].notna()]
  if per.empty:
    return math.nan
  return float(np.median(per["pred_norm"] / per["gt_norm"]))


def bias_report(
    predictions: pd.DataFrame,
    cfg: persona_level_frames.BootstrapConfig = persona_level_frames.BootstrapConfig(),
) -> pd.DataFrame:
  """Signed-error / optimism-bias table with persona-cluster bootstrap CIs.

  Args:
    predictions: Raw predictions frame (all_predictions.parquet schema).
    cfg: Bootstrap configuration.

  Returns:
    Tidy frame: analysis, metric, estimate, ci_low, ci_high, slice_type,
    slice_value, n_rows, n_personas.
  """
  rows = persona_level_frames.likert_rows(predictions)
  if rows.empty:
    return pd.DataFrame()
  rows["err_points"] = pd.to_numeric(
      rows["predicted_numeric"], errors="coerce"
  ) - pd.to_numeric(rows["ground_truth_numeric"], errors="coerce")
  segments = baseline_skill_metrics.persona_segments(predictions)
  rows["segment"] = rows["user_id"].map(segments)

  slices: list[tuple[str, str, pd.DataFrame]] = [("all", "all", rows)]
  for sid, g in rows.groupby("study_id"):
    slices.append(("study_id", str(sid), g))
  for seg, g in rows.groupby("segment"):
    slices.append(("persona_segment", str(seg), g))

  stats: Sequence[tuple[str, Callable[[pd.DataFrame], float]]] = (
      ("mean_signed_error_points", _mean_col("err_points")),
      ("mean_signed_error_norm", _mean_col("err_norm")),
      ("share_questions_twin_mean_higher", _share_questions_twin_higher),
      ("median_dispersion_ratio_twin_over_human", _dispersion_ratio),
  )
  out: list[dict[str, Any]] = []
  for slice_type, slice_value, g in slices:
    for name, fn in stats:
      est, lo, hi = persona_level_frames.persona_cluster_bootstrap(g, fn, cfg)
      out.append(
          persona_level_frames.metric_row(
              ANALYSIS_BIAS,
              name,
              est,
              (lo, hi),
              slice_type=slice_type,
              slice_value=slice_value,
              n_rows=len(g),
              n_personas=g["user_id"].nunique(),
          )
      )
  return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Monotone calibration maps
# --------------------------------------------------------------------------


def fit_shift(pred: np.ndarray, gt: np.ndarray) -> MapFn:
  delta = float(np.mean(pred - gt))
  return lambda p: np.clip(p - delta, 0.0, 1.0)


def fit_linear(pred: np.ndarray, gt: np.ndarray) -> MapFn:
  if np.var(pred) <= 0:
    return fit_shift(pred, gt)
  slope, intercept = np.polyfit(pred, gt, 1)
  slope = max(float(slope), 0.0)  # Keep the map monotone non-decreasing.
  return lambda p: np.clip(intercept + slope * p, 0.0, 1.0)


def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
  """Weighted pool-adjacent-violators for a non-decreasing fit."""
  vals: list[float] = []
  wts: list[float] = []
  sizes: list[int] = []
  for yi, wi in zip(y.tolist(), w.tolist()):
    vals.append(yi)
    wts.append(wi)
    sizes.append(1)
    while len(vals) > 1 and vals[-2] > vals[-1]:
      wsum = wts[-2] + wts[-1]
      merged = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / wsum
      vals[-2:] = [merged]
      wts[-2:] = [wsum]
      sizes[-2:] = [sizes[-2] + sizes[-1]]
  return np.repeat(np.asarray(vals), sizes)


def fit_isotonic(pred: np.ndarray, gt: np.ndarray) -> MapFn:
  frame = (
      pd.DataFrame({"p": pred, "g": gt}).groupby("p")["g"].agg(["mean", "size"])
  )
  xs = frame.index.to_numpy(dtype=float)
  fitted = _pav(
      frame["mean"].to_numpy(dtype=float), frame["size"].to_numpy(dtype=float)
  )
  if len(xs) == 1:
    return lambda p: np.full_like(np.asarray(p, dtype=float), fitted[0])
  return lambda p: np.interp(p, xs, fitted)


def fit_quantile(pred: np.ndarray, gt: np.ndarray) -> MapFn:
  """Maps p to the human quantile at the twin's mid-CDF position of p."""
  pred_sorted = np.sort(pred)
  gt_sorted = np.sort(gt)
  n = len(pred_sorted)

  def fn(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    left = np.searchsorted(pred_sorted, p, side="left")
    right = np.searchsorted(pred_sorted, p, side="right")
    mid_cdf = (left + right) / (2.0 * n)
    return np.quantile(gt_sorted, np.clip(mid_cdf, 0.0, 1.0))

  return fn


_FITTERS: dict[str, Callable[[np.ndarray, np.ndarray], MapFn]] = {
    "shift": fit_shift,
    "linear": fit_linear,
    "isotonic": fit_isotonic,
    "quantile": fit_quantile,
}


# --------------------------------------------------------------------------
# Evaluation on non-anchor rows
# --------------------------------------------------------------------------


def _within_question_r(frame: pd.DataFrame, pred_col: str) -> float:
  g = frame.groupby("question_key")
  x = frame["gt_norm"] - g["gt_norm"].transform("mean")
  y = frame[pred_col] - g[pred_col].transform("mean")
  denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
  return float((x * y).sum()) / denom if denom > 0 else math.nan


def evaluate_predictions(
    frame: pd.DataFrame, pred_col: str
) -> dict[str, float]:
  """Agreement metrics of `pred_col` against `gt_norm` on [0, 1] scale."""
  err = frame[pred_col] - frame["gt_norm"]
  icc = intraclass_correlation_agreement.compute_icc_a1(
      frame[["gt_norm", pred_col]].to_numpy(dtype=float)
  )
  return {
      "mean_signed_error_norm": float(err.mean()),
      "rmse_norm": float(np.sqrt(np.mean(err**2))),
      "icc_a1": math.nan if icc is None else float(icc),
      "within_question_r": _within_question_r(frame, pred_col),
  }


def _draw_anchor_mask(
    rows: pd.DataFrame,
    unit: str,
    fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
  col = "question_key" if unit == "question" else "study_id"
  units = np.asarray(sorted(rows[col].astype(str).unique()))
  k = int(round(fraction * len(units)))
  k = max(1, min(len(units) - 1, k))
  chosen = set(rng.choice(units, size=k, replace=False).tolist())
  return rows[col].astype(str).isin(chosen).to_numpy()


def calibration_report(
    predictions: pd.DataFrame,
    anchor_fractions: Sequence[float] = (0.1, 0.25, 0.5),
    anchor_unit: str = "question",
    methods: Sequence[str] = METHODS,
    n_repeats: int = 50,
    seed: int = 0,
) -> pd.DataFrame:
  """Raw vs. calibrated agreement on rows not used as golden anchors.

  Args:
    predictions: Raw predictions frame.
    anchor_fractions: Shares of questions/studies used as golden anchors.
    anchor_unit: 'question' (anchors are random questions, transfer within the
      same studies) or 'study' (anchors are whole studies, transfer to unseen
      studies; harder).
    methods: Subset of METHODS.
    n_repeats: Random anchor draws per fraction.
    seed: RNG seed.

  Returns:
    Tidy frame: analysis, metric, estimate (mean over draws), ci_low/ci_high
    (2.5/97.5 percentiles over draws), method ('raw' or a map), anchor_unit,
    anchor_fraction, delta_vs_raw (mean paired improvement), n_repeats.
  """
  if anchor_unit not in ANCHOR_UNITS:
    raise ValueError(f"anchor_unit must be one of {ANCHOR_UNITS}")
  unknown = set(methods) - set(METHODS)
  if unknown:
    raise ValueError(f"Unknown calibration methods: {sorted(unknown)}")
  rows = persona_level_frames.likert_rows(predictions)
  col = "question_key" if anchor_unit == "question" else "study_id"
  if rows.empty or rows[col].nunique() < 2:
    return pd.DataFrame()
  rng = np.random.default_rng(seed)
  out: list[dict[str, Any]] = []
  for fraction in anchor_fractions:
    results: dict[str, list[dict[str, float]]] = {
        m: [] for m in ("raw", *methods)
    }
    for _ in range(n_repeats):
      mask = _draw_anchor_mask(rows, anchor_unit, fraction, rng)
      anchors, test = rows[mask], rows[~mask].copy()
      if anchors.empty or test.empty:
        continue
      results["raw"].append(evaluate_predictions(test, "pred_norm"))
      p_a = anchors["pred_norm"].to_numpy(dtype=float)
      g_a = anchors["gt_norm"].to_numpy(dtype=float)
      for m in methods:
        fn = _FITTERS[m](p_a, g_a)
        test["pred_cal"] = fn(test["pred_norm"].to_numpy(dtype=float))
        results[m].append(evaluate_predictions(test, "pred_cal"))
    raw_df = pd.DataFrame(results["raw"])
    for m, res in results.items():
      if not res:
        continue
      res_df = pd.DataFrame(res)
      for metric in res_df.columns:
        vals = res_df[metric].to_numpy(dtype=float)
        delta = vals - raw_df[metric].to_numpy(dtype=float)
        valid_vals = vals[~np.isnan(vals)]
        valid_delta = delta[~np.isnan(delta)]
        est = float(np.mean(valid_vals)) if valid_vals.size > 0 else math.nan
        ci = (math.nan, math.nan)
        if valid_vals.size > 0:
          ci = (
              float(np.quantile(valid_vals, 0.025)),
              float(np.quantile(valid_vals, 0.975)),
          )
        delta_est = (
            float(np.mean(valid_delta)) if valid_delta.size > 0 else math.nan
        )
        out.append(
            persona_level_frames.metric_row(
                ANALYSIS_CALIBRATION,
                metric,
                est,
                ci,
                method=m,
                anchor_unit=anchor_unit,
                anchor_fraction=float(fraction),
                delta_vs_raw=delta_est,
                n_repeats=len(res),
            )
        )
  return pd.DataFrame(out)
