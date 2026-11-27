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
"""Scorecard and run manifest writers (SPEC section 9)."""

from __future__ import annotations

import math
import pathlib
from typing import Any

import pandas as pd


def _fmt_num(val: Any, digits: int = 3, *, scale: float = 1.0, suffix: str = "") -> str:
  if val is None:
    return "n/a"
  try:
    fval = float(val)
  except (TypeError, ValueError):
    return "n/a"
  if math.isnan(fval):
    return "n/a"
  return f"{fval * scale:.{digits}f}{suffix}"


def _fmt_ci(lo: object, hi: object, digits: int = 3, *,
            scale: float = 1.0, suffix: str = "") -> str:
  s_lo = _fmt_num(lo, digits, scale=scale, suffix=suffix)
  s_hi = _fmt_num(hi, digits, scale=scale, suffix=suffix)
  if s_lo == "n/a" and s_hi == "n/a":
    return "n/a"
  return f"[{s_lo}, {s_hi}]"


def _metric_format(name: str) -> tuple[int, float, str]:
  if "lift" in name:
    return 1, 100.0, " pp"
  if "fidelity" in name:
    return 1, 100.0, "%"
  return 3, 1.0, ""


def _is_biased_row(row: pd.Series) -> bool:
  try:
    bias = float(row.get("bootstrap_bias", math.nan))
    se = float(row.get("bootstrap_se", math.nan))
  except (TypeError, ValueError):
    return False
  return math.isfinite(bias) and math.isfinite(se) and abs(bias) > se


def _add_metric_rows(rows: list[list[str]], metrics: pd.DataFrame | None) -> None:
  if metrics is None or metrics.empty:
    return
  for _, row in metrics.iterrows():
    name = str(row.get("metric", ""))
    digits, scale, suffix = _metric_format(name)
    ci_str = _fmt_ci(row.get("ci_low"), row.get("ci_high"), digits, scale=scale, suffix=suffix)
    if _is_biased_row(row):
      ci_str = f"{ci_str} (bias)"
    n_str = f"{row.get('n_items', '')}/{row.get('n_rows', '')}/{row.get('n_personas', '')}"
    rows.append([
        name,
        str(row.get("question_type", "")),
        str(row.get("bucket", "")),
        _fmt_num(row.get("estimate"), digits, scale=scale, suffix=suffix),
        ci_str,
        n_str,
    ])


def _add_coding_rows(rows: list[list[str]], coding_agreement: pd.DataFrame | None) -> None:
  if coding_agreement is None or coding_agreement.empty:
    return
  pooled = coding_agreement[coding_agreement.get("coded_variable", "") == "ALL"]
  target = pooled.iloc[0] if not pooled.empty else coding_agreement.iloc[0]
  n_pairs = target.get("n_pairs", "")
  rows.append([
      "open_ended_agreement (cohens_kappa)",
      "open_ended_text",
      "headline",
      _fmt_num(target.get("cohens_kappa")),
      "n/a",
      f"-/{n_pairs}/-",
  ])
  rows.append([
      "open_ended_raw_agreement",
      "open_ended_text",
      "headline",
      _fmt_num(target.get("raw_agreement")),
      "n/a",
      f"-/{n_pairs}/-",
  ])


def _add_parity_rows(rows: list[list[str]], parity_summary: dict | None) -> None:
  if not parity_summary:
    return
  n_scored = parity_summary.get(
      "n_rqs_scored",
      parity_summary.get("n_scored", parity_summary.get("n_conclusive", "")),
  )
  for key in ("raw_parity", "normalized_parity", "stakes_weighted_parity"):
    if key in parity_summary:
      rows.append([
          f"decision_{key}",
          "all_rqs",
          "headline",
          _fmt_num(parity_summary[key]),
          "n/a",
          f"{n_scored}/-/-",
      ])


def _add_forecast_rows(rows: list[list[str]], forecast_summary: dict | None) -> None:
  if not forecast_summary:
    return
  bucket = (
      "not pre-registered (different lock)"
      if forecast_summary.get("_lock_mismatch")
      else "zero_shot_forecast"
  )
  if "forecast_crowd_fidelity" in forecast_summary:
    n_it = forecast_summary.get("forecast_crowd_n_items", "")
    rows.append([
        "forecast_crowd_fidelity",
        "pooled",
        bucket,
        _fmt_num(forecast_summary["forecast_crowd_fidelity"], 1, scale=100.0, suffix="%"),
        "n/a",
        f"{n_it}/-/-",
    ])
  for key in ("raw_parity", "normalized_parity", "normalized_pass_rate"):
    if key in forecast_summary:
      rows.append([
          f"forecast_{key}",
          "all_rqs",
          bucket,
          _fmt_num(forecast_summary[key]),
          "n/a",
          "-/-/-",
      ])


def write_scorecard(out_dir: str | pathlib.Path, *, metrics: pd.DataFrame | None,
                    parity_summary: dict | None, coding_agreement: pd.DataFrame | None,
                    forecast_summary: dict | None, preregistered: bool,
                    notes: list[str] | None = None, n_resamples: int = 500) -> pathlib.Path:
  """Writes scorecard.md.

  First line: "Pre-registered: yes" or "NOT PRE-REGISTERED". Then one table
  with the key metrics (estimate and 95% CI, rounded), open-ended agreement,
  decision parity, and zero-shot comparison when available, plus short notes
  (for example small-study or inconclusive-RQ counts). Plain Markdown, no
  colors or emoji.
  """
  out_path = pathlib.Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  dest = out_path / "scorecard.md"

  header = "Pre-registered: yes" if preregistered else "NOT PRE-REGISTERED"
  lines = [header, "", "## Key Metrics", ""]

  rows: list[list[str]] = []
  _add_metric_rows(rows, metrics)
  _add_coding_rows(rows, coding_agreement)
  _add_parity_rows(rows, parity_summary)
  _add_forecast_rows(rows, forecast_summary)

  if rows:
    lines.append("| Metric | Question Type | Bucket | Estimate | 95% CI | N (items/rows/personas) |")
    lines.append("| :--- | :--- | :--- | ---: | :--- | :--- |")
    for r in rows:
      lines.append(f"| {' | '.join(r)} |")
  else:
    lines.append("No metrics available.")

  all_notes = list(notes or [])
  if metrics is not None and not metrics.empty:
    nan_metrics = [
        f"{r.get('metric', '')} ({r.get('question_type', '')})"
        for _, r in metrics.iterrows() if pd.isna(r.get("estimate"))
    ]
    if nan_metrics:
      all_notes.append(f"NaN metrics: {', '.join(nan_metrics[:6])}"
                       + (f" (+{len(nan_metrics) - 6} more)" if len(nan_metrics) > 6 else ""))
    if "metric" in metrics.columns:
      rel_inc = metrics[metrics["metric"] == "relationship_fidelity_incl_collapsed"]
      if not rel_inc.empty and rel_inc["estimate"].isna().any():
        all_notes.append(
            "relationship_fidelity not reported: human correlation structure too noisy (ceiling < 0.2)"
        )
    if "n_items_uninformative" in metrics.columns:
      uninf = pd.to_numeric(metrics["n_items_uninformative"], errors="coerce").fillna(0)
      if (uninf > 0).any():
        all_notes.append(
            f"Items with near-flat human answers (anchor gap < 0.02, kept in pooled metrics): "
            f"{int(uninf.max())} max per row."
        )
    if "n_boot_nonfinite" in metrics.columns and n_resamples > 0:
      nf = pd.to_numeric(metrics["n_boot_nonfinite"], errors="coerce").fillna(0)
      dropped = (metrics["estimate"].notna() & metrics["ci_low"].isna() & (nf > 0.05 * n_resamples))
      if dropped.any():
        max_pct = 100.0 * float(nf[dropped].max()) / float(n_resamples)
        all_notes.append(f"CI unavailable: {round(max_pct, 1):g}% of resamples undefined.")
    biased = list(dict.fromkeys(
        str(r.get("metric", "")) for _, r in metrics.iterrows() if _is_biased_row(r)))
    if biased:
      all_notes.append(
          f"Finite-sample bias on {', '.join(biased)}: at this panel size the population value is "
          "probably on the other side of the estimate from the resample mean. Compare arms on the "
          "same panel rather than reading the level."
      )
  if parity_summary:
    for k in ("n_rqs_inconclusive", "n_rqs_not_scored", "n_rqs_error",
              "n_inconclusive", "n_not_scored", "n_small_study"):
      if k in parity_summary and parity_summary[k]:
        all_notes.append(f"{k}: {parity_summary[k]}")

  if all_notes:
    lines.extend(["", "## Notes", ""])
    for note in all_notes:
      lines.append(f"- {note}")

  dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
  return dest
