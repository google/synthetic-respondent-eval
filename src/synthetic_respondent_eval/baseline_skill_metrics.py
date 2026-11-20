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

"""Chance-corrected skill metrics, baselines, and persona-cluster bootstrap CIs.

Raw item accuracy is not interpretable on its own: on a 1-5 Likert scale
`1 - |d| / range` gives ~0.60 to uniform random guessing and more to a constant
mid-scale answer, and an empty multi-select prediction scores ~0.80 when humans
pick 2 of 10 options. This module scores the twin against two baselines that use
the *same* accuracy functions as the main pipeline:

* Population baseline (leave-one-out): for each held-out (persona, question),
  predict what the *other* personas answered for that question (Likert:
  median; categorical: mode; multi-select: per-option majority vote). A twin
  that only knows the population marginal matches this baseline.
* Shuffled-persona baseline: score another persona's twin prediction for the
  same question (same iteration) against this persona's answer. A twin whose
  persona conditioning carries no signal matches this baseline.

Skill = (acc_twin - acc_baseline) / (1 - acc_baseline); 0 means no better than
the baseline, 1 means perfect, negative means worse than the baseline.

Persona lift = acc_twin - acc_population (and `persona_lift_vs_shuffled` =
acc_twin - acc_shuffled), a difference of mean accuracies in accuracy units:
how much the persona conditioning adds over knowing only the crowd. It is
reported per closed type and for the pooled `all_closed` row set (Likert +
categorical + multi-select rows pooled, row-weighted), which is the headline
person-level metric (cite it together with skill).

For Likert items it also reports correlations on scale-normalized ([0, 1])
values: the pooled r, which rewards predicting question means, and the
within-question r (both series demeaned per question), which only rewards
persona-level signal and is the right estimand for survey inference.

All uncertainty comes from a cluster bootstrap over personas, the independent
sampling unit; Monte Carlo iterations re-split the same items and are not
independent samples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
import types
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import item_accuracy_metrics
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import scale_value_parser
from synthetic_respondent_eval import viability_taxonomy

# Question-type strings come from one place (viability_taxonomy.QuestionType);
# the aliases keep `baseline_skill_metrics.LIKERT` etc. importable.
LIKERT = viability_taxonomy.LIKERT
CATEGORICAL = viability_taxonomy.CATEGORICAL
MULTI_SELECT = viability_taxonomy.MULTI_SELECT
QUALITATIVE = viability_taxonomy.QUALITATIVE
QUALITATIVE_CANONICAL = viability_taxonomy.QUALITATIVE_CANONICAL
QUALITATIVE_TYPES = viability_taxonomy.QUALITATIVE_TYPES
CLOSED_TYPES = viability_taxonomy.CLOSED_TYPES
# Pooled Likert + categorical + multi-select row set (all accuracies on [0, 1]).
ALL_CLOSED = "all_closed"

SEGMENT_ALL = "all"
SEGMENT_SINGLE_STUDY = "single_study_personas"
SEGMENT_MULTI_STUDY = "multi_study_personas"

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "iteration_id",
    "user_id",
    "study_id",
    "data_description",
    "data_type",
    "question_type",
    "ground_truth_point",
    "ground_truth_numeric",
    "predicted_numeric",
    "predicted_response_text",
)

ScoreFn = Callable[..., Optional[float]]

# Canonical persona-cluster bootstrap settings (see bootstrap_intervals).
BootstrapConfig = bootstrap_intervals.BootstrapConfig


def normalize_byop_predictions_columns(df: pd.DataFrame) -> pd.DataFrame:
  """Maps shorthand BYOP column names to canonical SingleItemPrediction columns."""
  if df.empty:
    return df
  out = df.copy()
  aliases = (
      ("User", "user_id"),
      ("Study id", "study_id"),
      ("question_id", "data_description"),
      ("question_text", "data_description"),
      ("Data description", "data_description"),
      ("ground_truth", "ground_truth_point"),
      ("Data point", "ground_truth_point"),
      ("prediction", "predicted_response_text"),
      ("iteration", "iteration_id"),
  )
  for src, dst in aliases:
    if dst not in out.columns and src in out.columns:
      out[dst] = out[src]
  req_core = {
      "user_id",
      "study_id",
      "data_description",
      "ground_truth_point",
      "predicted_response_text",
  }
  if not req_core.issubset(out.columns):
    return out
  if "iteration_id" not in out.columns:
    out["iteration_id"] = 1
  if "question_type" in out.columns:
    qtype_map = {
        "open_ended_text": QUALITATIVE,
        "open_ended": QUALITATIVE,
        "qualitative": QUALITATIVE,
        "open": QUALITATIVE,
        "single_select": CATEGORICAL,
        "categorical_single": CATEGORICAL,
        "categorical": CATEGORICAL,
        "multi": MULTI_SELECT,
        "multiselect": MULTI_SELECT,
        "likert": LIKERT,
        "likert_scale": LIKERT,
        "ordinal": LIKERT,
    }
    out["question_type"] = (
        out["question_type"]
        .fillna("")
        .astype(str)
        .map(lambda q: qtype_map.get(q.strip().lower(), q.strip()))
    )
  else:
    has_opt_col = "options" in out.columns or "Options" in out.columns
    opt_col = (
        out["options"]
        if "options" in out.columns
        else (out["Options"] if "Options" in out.columns else [None] * len(out))
    )
    dtype_col = (
        out["data_type"] if "data_type" in out.columns else [None] * len(out)
    )
    inferred_qtypes: list[str] = []
    for desc, gt, opt_val, dt_val in zip(
        out["data_description"], out["ground_truth_point"], opt_col, dtype_col
    ):
      d_str = "" if pd.isna(desc) else str(desc)
      opts = discrete_option_matcher.extract_discrete_options(
          d_str, fallback_options=opt_val
      )
      desc_for_infer = d_str
      if opts and not discrete_option_matcher.extract_discrete_options(d_str):
        desc_for_infer = f"{d_str} [Options: {'; '.join(opts)}]"
      if dt_val is not None and not pd.isna(dt_val) and str(dt_val).strip():
        row_dtype = str(dt_val).strip()
      elif has_opt_col and not opts:
        row_dtype = ""
      else:
        row_dtype = "Survey response"
      qt = question_type_classifier.infer_question_type(
          types.SimpleNamespace(
              data_description=desc_for_infer,
              data_type=row_dtype,
              data_point="" if pd.isna(gt) else str(gt),
          )
      )
      inferred_qtypes.append(qt.value)
    out["question_type"] = inferred_qtypes
  if "data_type" not in out.columns:
    out["data_type"] = np.where(
        out["question_type"].isin(QUALITATIVE_TYPES),
        "Qualitative",
        "Survey response",
    )
  if "data_id" not in out.columns:
    keys = (
        out["study_id"].astype(str) + "||" + out["data_description"].astype(str)
    )
    uniq = {k: f"item_{i:04d}" for i, k in enumerate(dict.fromkeys(keys))}
    out["data_id"] = keys.map(uniq)
  for num_col in (
      "ground_truth_numeric",
      "predicted_numeric",
      "individual_accuracy",
  ):
    if num_col not in out.columns:
      out[num_col] = np.nan
  return out


def refresh_closed_item_scores(df: pd.DataFrame) -> pd.DataFrame:
  """Refreshes Likert numeric values and closed-item accuracy from raw text."""
  if df.empty:
    return df
  out = normalize_byop_predictions_columns(df)
  req = {
      "question_type",
      "data_description",
      "data_type",
      "ground_truth_point",
      "predicted_response_text",
  }
  if not req.issubset(out.columns):
    return out
  has_gt_num = "ground_truth_numeric" in out.columns
  has_pr_num = "predicted_numeric" in out.columns
  has_acc = "individual_accuracy" in out.columns
  if not (has_gt_num or has_pr_num or has_acc):
    return out

  cache: dict[
      tuple[str, str, str, str, str, tuple[str, ...]],
      tuple[Optional[float], Optional[float], Optional[float]],
  ] = {}
  gt_nums = None
  if has_gt_num:
    gt_nums = pd.to_numeric(
        out["ground_truth_numeric"], errors="coerce"
    ).to_numpy(dtype=float, copy=True)
  pr_nums = None
  if has_pr_num:
    pr_nums = pd.to_numeric(out["predicted_numeric"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
  accs = None
  if has_acc:
    accs = pd.to_numeric(out["individual_accuracy"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
  opt_series = (
      out["options"]
      if "options" in out.columns
      else (out["Options"] if "Options" in out.columns else [None] * len(out))
  )
  for pos, (qtype, desc, dtype, gt_val, pr_val, opt_val) in enumerate(
      zip(
          out["question_type"],
          out["data_description"],
          out["data_type"],
          out["ground_truth_point"],
          out["predicted_response_text"],
          opt_series,
      )
  ):
    qt = "" if pd.isna(qtype) else str(qtype)
    if qt not in CLOSED_TYPES:
      continue
    pr_txt = "" if pd.isna(pr_val) else str(pr_val).strip()
    if not pr_txt:
      continue
    gt_txt = "" if pd.isna(gt_val) else str(gt_val)
    d_str = "" if pd.isna(desc) else str(desc)
    dt_str = "" if pd.isna(dtype) else str(dtype)
    opts = tuple(
        discrete_option_matcher.extract_discrete_options(
            d_str, fallback_options=opt_val
        )
    )
    key = (qt, d_str, dt_str, gt_txt, pr_txt, opts)
    if key not in cache:
      if qt == LIKERT:
        gt_re = scale_value_parser.parse_scale_value(
            gt_txt, d_str, options=opts or None
        )
        pr_re = scale_value_parser.parse_scale_value(
            pr_txt, d_str, options=opts or None
        )
      else:
        gt_re = None
        pr_re = None
      acc_re = default_score_fn(
          data_description=d_str,
          data_type=dt_str,
          ground_truth_point=gt_txt,
          ground_truth_numeric=gt_re,
          predicted_response_text=pr_txt,
          predicted_numeric=pr_re,
          options=opts or None,
      )
      cache[key] = (gt_re, pr_re, acc_re)
    gt_re, pr_re, acc_re = cache[key]
    if gt_nums is not None and gt_re is not None:
      gt_nums[pos] = gt_re
    if pr_nums is not None and pr_re is not None:
      pr_nums[pos] = pr_re
    if (
        accs is not None
        and acc_re is not None
        and (qt != LIKERT or (gt_re is not None and pr_re is not None))
    ):
      accs[pos] = acc_re

  if gt_nums is not None:
    out["ground_truth_numeric"] = gt_nums
  if pr_nums is not None:
    out["predicted_numeric"] = pr_nums
  if accs is not None:
    out["individual_accuracy"] = accs
  return out


def _is_missing(value: Any) -> bool:
  if value is None:
    return True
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


def _as_text(value: Any) -> str:
  if _is_missing(value):
    return ""
  if isinstance(value, (list, tuple, np.ndarray)):
    return json.dumps([str(v) for v in value])
  return str(value)


def default_score_fn(
    *,
    data_description: str,
    data_type: str,
    ground_truth_point: str,
    ground_truth_numeric: Optional[float],
    predicted_response_text: str,
    predicted_numeric: Optional[float],
    options: Optional[Sequence[str]] = None,
) -> Optional[float]:
  """Scores one prediction with the pipeline's own accuracy routing."""
  return item_accuracy_metrics.compute_item_individual_accuracy(
      data_description=data_description,
      data_type=data_type,
      ground_truth_point=ground_truth_point,
      predicted_response_text=predicted_response_text,
      ground_truth_numeric=ground_truth_numeric,
      predicted_numeric=predicted_numeric,
      options=options,
  )


def _validate(df: pd.DataFrame) -> None:
  missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
  if missing:
    raise ValueError(f"Predictions frame is missing columns: {missing}")


def add_question_key(df: pd.DataFrame) -> pd.DataFrame:
  """Adds `question_key` identifying the same question across personas."""
  out = df.copy()
  out["question_key"] = (
      out["study_id"].astype(str) + "||" + out["data_description"].astype(str)
  )
  return out


_PROFILE_STUDY_IDS = frozenset({"profile"})


def persona_study_counts_from_records(
    records: pd.DataFrame | Sequence[Any],
    *,
    user_col: str = "user_id",
    study_col: str = "study_id",
) -> dict[str, int]:
  """Counts each persona's distinct *study* participations in the full data.

  Single- vs. multi-study is a property of the persona's full record set, not
  of the rows that happen to be held out: under `--split_unit=study` a persona
  only ever has one study held out per iteration, so counting from held-out
  rows puts almost everyone in `single_study_personas`.

  Args:
    records: Either a frame (e.g. the consolidated long CSV, with `user_col` /
      `study_col` columns; the consolidated CSV uses "User" / "Study id") or a
      sequence of objects with `user_id`, `study_id` and, optionally,
      `is_study_item` (e.g. `data_record.DataRecord`).
    user_col: Persona column name for frame input.
    study_col: Study column name for frame input.

  Returns:
    Mapping user_id -> number of distinct non-Profile studies.
  """
  if isinstance(records, pd.DataFrame):
    frame = pd.DataFrame({
        "user_id": records[user_col].astype(str),
        "study_id": records[study_col].astype(str),
    })
  else:
    pairs = [
        (str(r.user_id), str(r.study_id))
        for r in records
        if getattr(r, "is_study_item", True)
    ]
    frame = pd.DataFrame(pairs, columns=["user_id", "study_id"])
  frame = frame[
      ~frame["study_id"].str.strip().str.lower().isin(_PROFILE_STUDY_IDS)
  ]
  return {
      str(k): int(v)
      for k, v in frame.groupby("user_id")["study_id"].nunique().items()
  }


def persona_segments(
    df: pd.DataFrame,
    persona_study_counts: Optional[Mapping[str, int]] = None,
) -> pd.Series:
  """Maps user_id -> single/multi-study segment.

  Args:
    df: Predictions frame.
    persona_study_counts: Optional user_id -> number of studies in the FULL
      record set (see `persona_study_counts_from_records`). Strongly preferred:
      without it, studies are counted from the held-out rows in `df`, which
      misclassifies personas under the study split. Personas missing from the
      map fall back to the held-out count.

  Returns:
    Series indexed by user_id with the segment label.
  """
  study_counts = df.groupby("user_id")["study_id"].nunique()
  if persona_study_counts is not None:
    full = pd.Series(
        {str(k): int(v) for k, v in persona_study_counts.items()}, dtype=float
    )
    mapped = study_counts.index.astype(str).map(full)
    study_counts = pd.Series(
        np.where(pd.isna(mapped), study_counts.to_numpy(), mapped),
        index=study_counts.index,
    )
  return pd.Series(
      np.where(study_counts <= 1, SEGMENT_SINGLE_STUDY, SEGMENT_MULTI_STUDY),
      index=study_counts.index,
  )


def _population_answers(df: pd.DataFrame) -> pd.DataFrame:
  """One ground-truth row per (persona, question) across all iterations."""
  cols = [
      "user_id",
      "question_key",
      "question_type",
      "data_description",
      "ground_truth_point",
      "ground_truth_numeric",
  ]
  for opt_col in ("options", "Options"):
    if opt_col in df.columns:
      cols.append(opt_col)
  return df[cols].drop_duplicates(["user_id", "question_key"])


def _likert_loo_median(group: pd.DataFrame) -> dict[str, Optional[float]]:
  vals = {
      uid: _as_float(v)
      for uid, v in zip(group["user_id"], group["ground_truth_numeric"])
  }
  out: dict[str, Optional[float]] = {}
  for uid in vals:
    others = [v for o, v in vals.items() if o != uid and v is not None]
    out[uid] = float(np.median(others)) if others else None
  return out


def _categorical_loo_mode(group: pd.DataFrame) -> dict[str, Optional[str]]:
  answers = {
      uid: _as_text(v).strip()
      for uid, v in zip(group["user_id"], group["ground_truth_point"])
  }
  counts: dict[str, int] = {}
  canonical: dict[str, str] = {}
  for a in answers.values():
    if a:
      k = a.lower()
      counts[k] = counts.get(k, 0) + 1
      canonical.setdefault(k, a)
  out: dict[str, Optional[str]] = {}
  for uid, a in answers.items():
    loo = dict(counts)
    if a:
      loo[a.lower()] -= 1
    loo = {k: c for k, c in loo.items() if c > 0}
    if not loo:
      out[uid] = None
      continue
    best = max(sorted(loo), key=lambda k: loo[k])
    out[uid] = canonical[best]
  return out


def _multiselect_loo_majority(group: pd.DataFrame) -> dict[str, Optional[str]]:
  desc = str(group["data_description"].iloc[0])
  fallback_opts = (
      group["options"].iloc[0]
      if "options" in group.columns
      else (group["Options"].iloc[0] if "Options" in group.columns else None)
  )
  opts = (
      discrete_option_matcher.extract_discrete_options(
          desc, fallback_options=fallback_opts
      )
      or None
  )
  chosen = {
      uid: item_accuracy_metrics.normalize_option_set(
          _as_text(v), all_options=opts
      )
      for uid, v in zip(group["user_id"], group["ground_truth_point"])
  }
  counts: dict[str, int] = {}
  for s in chosen.values():
    for o in s:
      counts[o] = counts.get(o, 0) + 1
  n = len(chosen)
  out: dict[str, Optional[str]] = {}
  for uid, s in chosen.items():
    n_others = n - 1
    if n_others <= 0:
      out[uid] = None
      continue
    picks = sorted(
        o for o, c in counts.items() if (c - (o in s)) / n_others > 0.5
    )
    out[uid] = json.dumps(picks)
  return out


def population_baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
  """Leave-one-out population baseline per (persona, question).

  Args:
    df: Predictions frame with `question_key`.

  Returns:
    Frame keyed by (user_id, question_key) with `pop_pred_text` and
    `pop_pred_numeric`.
  """
  pop = _population_answers(df)
  rows: list[dict[str, Any]] = []
  for qkey, group in pop.groupby("question_key", sort=False):
    qtype = group["question_type"].iloc[0]
    if qtype == LIKERT:
      med = _likert_loo_median(group)
      for uid, v in med.items():
        rows.append({
            "user_id": uid,
            "question_key": qkey,
            "pop_pred_text": "" if v is None else str(v),
            "pop_pred_numeric": v,
        })
    elif qtype == CATEGORICAL:
      for uid, v in _categorical_loo_mode(group).items():
        rows.append({
            "user_id": uid,
            "question_key": qkey,
            "pop_pred_text": v,
            "pop_pred_numeric": None,
        })
    elif qtype == MULTI_SELECT:
      for uid, v in _multiselect_loo_majority(group).items():
        rows.append({
            "user_id": uid,
            "question_key": qkey,
            "pop_pred_text": v,
            "pop_pred_numeric": None,
        })
  return pd.DataFrame(
      rows,
      columns=["user_id", "question_key", "pop_pred_text", "pop_pred_numeric"],
  )


def shuffled_persona_predictions(
    df: pd.DataFrame, seed: int = 0
) -> pd.DataFrame:
  """For each row, another persona's twin prediction for the same question.

  Args:
    df: Predictions frame with `question_key`; index is preserved.
    seed: RNG seed.

  Returns:
    Frame aligned to `df.index` with `shuf_pred_text`, `shuf_pred_numeric`.
  """
  rng = np.random.default_rng(seed)
  text = pd.Series([None] * len(df), index=df.index, dtype=object)
  num = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
  for _, group in df.groupby(["iteration_id", "question_key"], sort=False):
    idx = group.index.to_numpy()
    if len(idx) < 2:
      continue
    # Random derangement: cyclic shift over a random permutation, so no row
    # is ever its own donor.
    perm = rng.permutation(len(idx))
    donor_pos = np.empty(len(idx), dtype=int)
    donor_pos[perm] = np.roll(perm, -1)
    donors = idx[donor_pos]
    text.loc[idx] = group.loc[donors, "predicted_response_text"].to_numpy()
    num.loc[idx] = pd.to_numeric(
        group.loc[donors, "predicted_numeric"], errors="coerce"
    ).to_numpy()
  return pd.DataFrame({"shuf_pred_text": text, "shuf_pred_numeric": num})


def score_with_baselines(
    df: pd.DataFrame,
    score_fn: ScoreFn = default_score_fn,
    seed: int = 0,
) -> pd.DataFrame:
  """Returns closed-ended rows with twin, population, and shuffled accuracy.

  Args:
    df: Raw predictions frame (e.g. all_predictions.parquet).
    score_fn: Accuracy function; defaults to the pipeline's routing.
    seed: RNG seed for the shuffled-persona baseline.

  Returns:
    Frame with acc_twin, acc_population, acc_shuffled for closed item types.
  """
  _validate(df)
  frame = add_question_key(df)
  if "is_dropped" in frame.columns:
    frame = frame[~frame["is_dropped"].fillna(False).astype(bool)]
  frame = frame[frame["question_type"].isin(CLOSED_TYPES)].reset_index(
      drop=True
  )
  frame = frame.merge(
      population_baseline_predictions(frame),
      on=["user_id", "question_key"],
      how="left",
  )
  frame = pd.concat(
      [frame, shuffled_persona_predictions(frame, seed=seed)], axis=1
  )
  if "individual_accuracy" in frame.columns:
    acc_twin = pd.to_numeric(frame["individual_accuracy"], errors="coerce")
    if acc_twin.isna().any():
      recomputed = _score_column(
          frame, "predicted_response_text", "predicted_numeric", score_fn
      )
      acc_twin = acc_twin.fillna(recomputed)
    frame["acc_twin"] = acc_twin
  else:
    frame["acc_twin"] = _score_column(
        frame, "predicted_response_text", "predicted_numeric", score_fn
    )
  frame["acc_population"] = _score_column(
      frame, "pop_pred_text", "pop_pred_numeric", score_fn
  )
  frame["acc_shuffled"] = _score_column(
      frame, "shuf_pred_text", "shuf_pred_numeric", score_fn
  )
  return frame


def _score_column(
    frame: pd.DataFrame, text_col: str, num_col: str, score_fn: ScoreFn
) -> pd.Series:
  """Scores `(text_col, num_col)` against the ground truth, row by row.

  `score_fn` is pure in its six string / float arguments, so identical
  argument tuples (the population baseline repeats per iteration; shuffled
  donors repeat across iterations) are scored once and the result reused.
  This is byte-identical to a per-row `frame.apply(...)` but calls `score_fn`
  only once per distinct argument tuple.

  Args:
    frame: Scored frame with ground-truth and prediction columns.
    text_col: Column holding the predicted text.
    num_col: Column holding the predicted numeric value.
    score_fn: Accuracy function (see `default_score_fn`).

  Returns:
    Float series aligned to `frame.index` (None -> NaN).
  """
  if "options" in frame.columns:
    opt_series = frame["options"]
  elif "Options" in frame.columns:
    opt_series = frame["Options"]
  else:
    opt_series = [None] * len(frame)
  keys = zip(
      (_as_text(v) for v in frame["data_description"]),
      (_as_text(v) for v in frame["data_type"]),
      (_as_text(v) for v in frame["ground_truth_point"]),
      (_as_float(v) for v in frame["ground_truth_numeric"]),
      (_as_text(v) for v in frame[text_col]),
      (_as_float(v) for v in frame[num_col]),
      (
          tuple(discrete_option_matcher.parse_options_value(v))
          for v in opt_series
      ),
  )
  cache: dict[tuple[Any, ...], Optional[float]] = {}
  out: list[Optional[float]] = []
  for key in keys:
    if key not in cache:
      desc, dtype, gt_text, gt_num, pred_text, pred_num, opts = key
      if not pred_text and pred_num is None:
        cache[key] = None
      elif opts and score_fn is default_score_fn:
        cache[key] = score_fn(
            data_description=desc,
            data_type=dtype,
            ground_truth_point=gt_text,
            ground_truth_numeric=gt_num,
            predicted_response_text=pred_text,
            predicted_numeric=pred_num,
            options=opts,
        )
      else:
        cache[key] = score_fn(
            data_description=desc,
            data_type=dtype,
            ground_truth_point=gt_text,
            ground_truth_numeric=gt_num,
            predicted_response_text=pred_text,
            predicted_numeric=pred_num,
        )
    out.append(cache[key])
  return pd.Series(out, index=frame.index, dtype=float)


def _score_with_baselines_rowwise(
    frame: pd.DataFrame, score_fn: ScoreFn
) -> pd.DataFrame:
  """Reference per-row `apply` scorer kept for the equivalence test only."""

  def _score(row: pd.Series, text_col: str, num_col: str) -> Optional[float]:
    pred_text = _as_text(row[text_col])
    pred_num = _as_float(row[num_col])
    if not pred_text and pred_num is None:
      return None
    return score_fn(
        data_description=_as_text(row["data_description"]),
        data_type=_as_text(row["data_type"]),
        ground_truth_point=_as_text(row["ground_truth_point"]),
        ground_truth_numeric=_as_float(row["ground_truth_numeric"]),
        predicted_response_text=pred_text,
        predicted_numeric=pred_num,
    )

  frame = frame.copy()
  for out_col, text_col, num_col in (
      ("acc_twin", "predicted_response_text", "predicted_numeric"),
      ("acc_population", "pop_pred_text", "pop_pred_numeric"),
      ("acc_shuffled", "shuf_pred_text", "shuf_pred_numeric"),
  ):
    frame[out_col] = frame.apply(
        _score, axis=1, text_col=text_col, num_col=num_col
    )
  return frame


def likert_normalized(df: pd.DataFrame) -> pd.DataFrame:
  """Likert rows with ground truth and prediction scaled to [0, 1]."""
  frame = add_question_key(df)
  frame = frame[frame["question_type"] == LIKERT].copy()
  if "is_dropped" in frame.columns:
    frame = frame[~frame["is_dropped"].fillna(False).astype(bool)]
  ranges = {
      d: scale_value_parser.get_scale_range_for_item(d)
      for d in frame["data_description"].astype(str).unique()
  }

  def _norm(value: Any, desc: str) -> float:
    v = _as_float(value)
    lo, hi = ranges[desc]
    if v is None or lo is None or hi is None or hi <= lo:
      return np.nan
    return (v - float(lo)) / (float(hi) - float(lo))

  descs = frame["data_description"].astype(str)
  frame["gt_norm"] = [
      _norm(v, d) for v, d in zip(frame["ground_truth_numeric"], descs)
  ]
  frame["pred_norm"] = [
      _norm(v, d) for v, d in zip(frame["predicted_numeric"], descs)
  ]
  frame = frame.dropna(subset=["gt_norm", "pred_norm"])
  frame["gt_within"] = frame["gt_norm"] - frame.groupby("question_key")[
      "gt_norm"
  ].transform("mean")
  frame["pred_within"] = frame["pred_norm"] - frame.groupby("question_key")[
      "pred_norm"
  ].transform("mean")
  return frame


def _persona_sums(
    frame: pd.DataFrame, columns: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
  grouped = frame.groupby("user_id")
  sums = grouped[list(columns)].sum().to_numpy(dtype=float)
  counts = grouped.size().to_numpy(dtype=float)
  return sums, counts


def _bootstrap_weights(n_personas: int, cfg: BootstrapConfig) -> np.ndarray:
  rng = np.random.default_rng(cfg.seed)
  return rng.multinomial(
      n_personas, [1.0 / n_personas] * n_personas, size=cfg.num_resamples
  ).astype(float)


def _jackknife_weights(n_personas: int, cfg: BootstrapConfig) -> np.ndarray:
  return bootstrap_intervals.jackknife_weights(
      n_personas, cfg.jackknife_groups, cfg.seed
  )


def _ci(
    samples: np.ndarray,
    cfg: BootstrapConfig,
    estimate: float = np.nan,
    jackknife: Optional[np.ndarray] = None,
) -> tuple[float, float]:
  """CI per cfg.ci_method; percentile when no finite estimate is given."""
  return bootstrap_intervals.interval(
      samples, float(estimate), cfg.confidence, cfg.ci_method, jackknife
  )


def _skill(acc: np.ndarray, base: np.ndarray) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    return np.where(base < 1.0, (acc - base) / (1.0 - base), np.nan)


def _corr_from_moments(
    sxy: np.ndarray, sxx: np.ndarray, syy: np.ndarray
) -> np.ndarray:
  with np.errstate(divide="ignore", invalid="ignore"):
    return sxy / np.sqrt(sxx * syy)


def _row(
    segment: str,
    qtype: str,
    metric: str,
    estimate: float,
    ci: tuple[float, float],
    n_rows: int,
    n_personas: int,
) -> dict[str, Any]:
  return {
      "segment": segment,
      "question_type": qtype,
      "metric": metric,
      "estimate": float(estimate),
      "ci_low": ci[0],
      "ci_high": ci[1],
      "n_rows": int(n_rows),
      "n_personas": int(n_personas),
  }


def _closed_rows(
    scored: pd.DataFrame,
    segment: str,
    cfg: BootstrapConfig,
    include_shuffled: bool = True,
    include_all_closed: bool = False,
) -> list[dict[str, Any]]:
  """Accuracy, baseline, skill and persona-lift rows per closed item type.

  Args:
    scored: (Subset of) `score_with_baselines` output.
    segment: Label for the `segment` column.
    cfg: Bootstrap configuration.
    include_shuffled: Whether to emit the shuffled-persona baseline rows.
    include_all_closed: Whether to also emit a pooled row set with question_type
      = ALL_CLOSED (Likert + categorical + multi-select rows pooled; all three
      accuracies live on the same [0, 1] scale).

  Returns:
    Report rows. `persona_lift` = acc_twin - acc_population and
    `persona_lift_vs_shuffled` = acc_twin - acc_shuffled are differences of
    the (row-weighted) mean accuracies, in accuracy units, with the same
    persona-cluster bootstrap as the other rows.
  """
  rows: list[dict[str, Any]] = []
  cols = ["acc_twin", "acc_population"] + (
      ["acc_shuffled"] if include_shuffled else []
  )
  names = ("twin_accuracy", "population_baseline_accuracy") + (
      ("shuffled_persona_accuracy",) if include_shuffled else ()
  )
  skills = ((1, "skill_vs_population"),) + (
      ((2, "skill_vs_shuffled"),) if include_shuffled else ()
  )
  lifts = ((1, "persona_lift"),) + (
      ((2, "persona_lift_vs_shuffled"),) if include_shuffled else ()
  )
  type_sets: list[tuple[str, tuple[str, ...]]] = [
      (qtype, (qtype,)) for qtype in CLOSED_TYPES
  ]
  if include_all_closed:
    type_sets.append((ALL_CLOSED, tuple(CLOSED_TYPES)))
  for qtype, members in type_sets:
    sub = scored[scored["question_type"].isin(members)].dropna(subset=cols)
    if sub.empty:
      continue
    sums, counts = _persona_sums(sub, cols)
    point = sums.sum(axis=0) / counts.sum()
    w = _bootstrap_weights(len(counts), cfg)
    boot = (w @ sums) / (w @ counts)[:, None]
    jw = _jackknife_weights(len(counts), cfg)
    jack = (jw @ sums) / (jw @ counts)[:, None]
    n_rows, n_personas = len(sub), len(counts)
    for j, name in enumerate(names):
      rows.append(
          _row(
              segment,
              qtype,
              name,
              point[j],
              _ci(boot[:, j], cfg, point[j], jack[:, j]),
              n_rows,
              n_personas,
          )
      )
    for j, name in skills:
      est = _skill(point[0:1], point[j : j + 1])[0]
      rows.append(
          _row(
              segment,
              qtype,
              name,
              est,
              _ci(
                  _skill(boot[:, 0], boot[:, j]),
                  cfg,
                  est,
                  _skill(jack[:, 0], jack[:, j]),
              ),
              n_rows,
              n_personas,
          )
      )
    for j, name in lifts:
      est = float(point[0] - point[j])
      rows.append(
          _row(
              segment,
              qtype,
              name,
              est,
              _ci(boot[:, 0] - boot[:, j], cfg, est, jack[:, 0] - jack[:, j]),
              n_rows,
              n_personas,
          )
      )
  return rows


def _within_question_corr_from_weights(
    norm: pd.DataFrame, weights: np.ndarray, user_index: pd.Index
) -> np.ndarray:
  """Within-question r for each row of persona `weights`, re-centred per draw.

  For every resample the question means are recomputed under the resample
  weights (instead of reusing the full-sample `gt_within` / `pred_within`
  residuals), so the bootstrap distribution reflects the uncertainty of the
  centring step as well.

  Args:
    norm: `likert_normalized` output (needs user_id, question_key, gt_norm,
      pred_norm).
    weights: (B, n_personas) non-negative persona weights.
    user_index: Persona order matching the columns of `weights`.

  Returns:
    (B,) array of within-question correlations.
  """
  u_pos = pd.Index(user_index).get_indexer(norm["user_id"].to_numpy())
  q_codes, _ = pd.factorize(norm["question_key"].to_numpy(), sort=False)
  n_q = int(q_codes.max()) + 1 if len(q_codes) else 0
  x = norm["gt_norm"].to_numpy(dtype=float)
  y = norm["pred_norm"].to_numpy(dtype=float)
  out = np.full(weights.shape[0], np.nan)
  if n_q == 0:
    return out
  # Weighted per-question sums via one-hot (n_rows, n_q) indicator.
  onehot = np.zeros((len(q_codes), n_q))
  onehot[np.arange(len(q_codes)), q_codes] = 1.0
  # Chunk the draws so the (chunk, n_rows) temporaries stay small.
  chunk = max(1, int(2_000_000 // max(len(q_codes), 1)))
  for start in range(0, weights.shape[0], chunk):
    rw = weights[start : start + chunk][:, u_pos]  # (b, n_rows)
    w_q = rw @ onehot  # (b, n_q)
    mx_q = (rw * x) @ onehot
    my_q = (rw * y) @ onehot
    with np.errstate(divide="ignore", invalid="ignore"):
      mx_q = np.where(w_q > 0, mx_q / w_q, 0.0)
      my_q = np.where(w_q > 0, my_q / w_q, 0.0)
    xc = x[None, :] - mx_q[:, q_codes]
    yc = y[None, :] - my_q[:, q_codes]
    sxy = (rw * xc * yc).sum(axis=1)
    sxx = (rw * xc * xc).sum(axis=1)
    syy = (rw * yc * yc).sum(axis=1)
    out[start : start + chunk] = _corr_from_moments(sxy, sxx, syy)
  return out


def _likert_corr_rows(
    norm: pd.DataFrame, segment: str, cfg: BootstrapConfig
) -> list[dict[str, Any]]:
  if len(norm) < 3:
    return []
  rows: list[dict[str, Any]] = []
  # Pooled r: persona-sum moments are exact under resampling.
  x = norm["gt_norm"] - norm["gt_norm"].mean()
  y = norm["pred_norm"] - norm["pred_norm"].mean()
  moments = pd.DataFrame({
      "user_id": norm["user_id"].to_numpy(),
      "xy": (x * y).to_numpy(),
      "xx": (x * x).to_numpy(),
      "yy": (y * y).to_numpy(),
  })
  grouped = moments.groupby("user_id")
  sums = grouped[["xy", "xx", "yy"]].sum().to_numpy(dtype=float)
  user_index = grouped.size().index
  tot = sums.sum(axis=0)
  est = _corr_from_moments(tot[0:1], tot[1:2], tot[2:3])[0]
  w = _bootstrap_weights(len(sums), cfg)
  b = w @ sums
  boot = _corr_from_moments(b[:, 0], b[:, 1], b[:, 2])
  jw = _jackknife_weights(len(sums), cfg)
  jb = jw @ sums
  jack = _corr_from_moments(jb[:, 0], jb[:, 1], jb[:, 2])
  rows.append(
      _row(
          segment,
          LIKERT,
          "pooled_r_normalized",
          est,
          _ci(boot, cfg, est, jack),
          len(norm),
          len(sums),
      )
  )
  # Within-question r: question means are re-centred under each draw.
  full_w = np.ones((1, len(sums)))
  est_w = _within_question_corr_from_weights(norm, full_w, user_index)[0]
  boot_w = _within_question_corr_from_weights(norm, w, user_index)
  jack_w = _within_question_corr_from_weights(norm, jw, user_index)
  rows.append(
      _row(
          segment,
          LIKERT,
          "within_question_r",
          est_w,
          _ci(boot_w, cfg, est_w, jack_w),
          len(norm),
          len(sums),
      )
  )
  return rows


def _qualitative_rows(
    df: pd.DataFrame, segment: str, cfg: BootstrapConfig
) -> list[dict[str, Any]]:
  qual = df[df["question_type"].isin(QUALITATIVE_TYPES)]
  if qual.empty:
    return []
  rows: list[dict[str, Any]] = []
  for col, metric in (
      ("cosine_similarity", "cosine_similarity"),
      ("llm_agreement_score", "llm_agreement_score"),
  ):
    if col not in qual.columns:
      continue
    vals = pd.to_numeric(qual[col], errors="coerce")
    coverage = float(vals.notna().mean())
    rows.append(
        _row(
            segment,
            QUALITATIVE,
            f"{metric}_coverage",
            coverage,
            (np.nan, np.nan),
            len(qual),
            qual["user_id"].nunique(),
        )
    )
    sub = pd.DataFrame({"user_id": qual["user_id"], "v": vals}).dropna()
    if sub.empty:
      continue
    sums, counts = _persona_sums(sub, ["v"])
    w = _bootstrap_weights(len(counts), cfg)
    boot = (w @ sums)[:, 0] / (w @ counts)
    jw = _jackknife_weights(len(counts), cfg)
    jack = (jw @ sums)[:, 0] / (jw @ counts)
    est = sums.sum() / counts.sum()
    rows.append(
        _row(
            segment,
            QUALITATIVE,
            metric,
            est,
            _ci(boot, cfg, est, jack),
            len(sub),
            len(counts),
        )
    )
  return rows


def closed_skill_rows(
    scored: pd.DataFrame,
    segment: str,
    cfg: BootstrapConfig = BootstrapConfig(),
    include_shuffled: bool = True,
    include_all_closed: bool = False,
) -> list[dict[str, Any]]:
  """Accuracy / baseline / skill rows for a subset of `score_with_baselines`.

  Slicing the scored frame (instead of re-scoring a subset) keeps the
  population baseline computed over ALL personas, so a slice is not credited
  or penalized for a segment-specific baseline.

  Args:
    scored: (Subset of) `score_with_baselines` output.
    segment: Label for the `segment` column.
    cfg: Bootstrap configuration.
    include_shuffled: If False, skips the shuffled-persona baseline rows (and
      does not require / drop on `acc_shuffled`); the remaining rows are
      identical to the full computation.
    include_all_closed: If True, also emits the pooled ALL_CLOSED row set.

  Returns:
    Report rows (see `compute_skill_report`).
  """
  return _closed_rows(
      scored,
      segment,
      cfg,
      include_shuffled=include_shuffled,
      include_all_closed=include_all_closed,
  )


def likert_correlation_rows(
    norm: pd.DataFrame, segment: str, cfg: BootstrapConfig = BootstrapConfig()
) -> list[dict[str, Any]]:
  """Pooled / within-question r rows for a subset of `likert_normalized`."""
  return _likert_corr_rows(norm, segment, cfg)


def compute_skill_report(
    predictions: pd.DataFrame,
    cfg: BootstrapConfig = BootstrapConfig(),
    score_fn: ScoreFn = default_score_fn,
    persona_study_counts: Optional[Mapping[str, int]] = None,
    scored: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Computes the full baseline / skill / correlation report with CIs.

  Args:
    predictions: Raw predictions frame (all_predictions.parquet schema).
    cfg: Bootstrap configuration.
    score_fn: Accuracy function used for twin and baselines.
    persona_study_counts: Optional user_id -> number of studies in the full
      record set, used for the single/multi-study segments (see
      `persona_segments`). Pass it whenever the full records are available.
    scored: Optional precomputed `score_with_baselines(predictions)` output, so
      callers that also slice the scored frame do not re-score twice.

  Returns:
    Tidy frame with columns segment, question_type, metric, estimate, ci_low,
    ci_high, n_rows, n_personas.
  """
  _validate(predictions)
  segments = persona_segments(predictions, persona_study_counts)
  if scored is None:
    scored = score_with_baselines(predictions, score_fn=score_fn, seed=cfg.seed)
  norm = likert_normalized(predictions)
  rows: list[dict[str, Any]] = []
  for segment in (SEGMENT_ALL, SEGMENT_SINGLE_STUDY, SEGMENT_MULTI_STUDY):
    if segment == SEGMENT_ALL:
      users = set(segments.index)
    else:
      users = set(segments[segments == segment].index)
    if not users:
      continue
    rows += _closed_rows(
        scored[scored["user_id"].isin(users)],
        segment,
        cfg,
        include_all_closed=True,
    )
    rows += _likert_corr_rows(norm[norm["user_id"].isin(users)], segment, cfg)
    rows += _qualitative_rows(
        predictions[predictions["user_id"].isin(users)], segment, cfg
    )
  return pd.DataFrame(
      rows,
      columns=[
          "segment",
          "question_type",
          "metric",
          "estimate",
          "ci_low",
          "ci_high",
          "n_rows",
          "n_personas",
      ],
  )


# --------------------------------------------------------------------------
# Persona lift by sequence position
# --------------------------------------------------------------------------

POSITION_SOURCE_DATA_ID = "data_id"
POSITION_BUCKETS: tuple[tuple[int, Optional[int], str], ...] = (
    (1, 5, "1-5"),
    (6, 15, "6-15"),
    (16, 30, "16-30"),
    (31, None, "31+"),
)
_POSITION_COLUMNS = ("study_id", "question_key", "survey_position")


def _data_id_order(data_id: Any) -> tuple[float, str]:
  """Sort key for `data_id`: trailing integer (e.g. item_00123), then text."""
  text = _as_text(data_id)
  digits = ""
  for ch in reversed(text):
    if not ch.isdigit():
      break
    digits = ch + digits
  return (float(digits) if digits else math.inf, text)


def item_positions(
    predictions: pd.DataFrame,
    item_order: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Rank of each held-out item within (persona, target study).

  The order key is `survey_position` from `item_order` (columns study_id,
  question_key = data_description, survey_position[, source]) when given;
  otherwise the trailing integer of `data_id` (consolidated-CSV row order).
  Items missing from `item_order` get no position. The rank is over the
  persona's distinct non-dropped held-out items of that study (all types, so
  open-ended questions count towards the position).

  Args:
    predictions: Raw predictions frame (needs user_id, study_id,
      data_description, data_id; `target_study_id` is used when present).
    item_order: Optional item-order frame.

  Returns:
    Frame keyed by (user_id, study_id, data_description) with position (1 =
    first), n_items, position_norm in [0, 1] ((position - 1) / (n_items - 1),
    0 for single-item studies) and position_source.
  """
  df = predictions
  if "is_dropped" in df.columns:
    df = df[~df["is_dropped"].fillna(False).astype(bool)]
  if "data_id" not in df.columns:
    df = df.assign(
        data_id=(
            df["study_id"].astype(str)
            + "__"
            + df["data_description"].astype(str)
        )
    )
  cols = ["user_id", "study_id", "data_description", "data_id"]
  if "target_study_id" in df.columns:
    cols.append("target_study_id")
  items = df[cols].drop_duplicates(["user_id", "study_id", "data_description"])
  items = items.assign(
      user_id=items["user_id"].astype(str),
      study_id=items["study_id"].astype(str),
      data_description=items["data_description"].astype(str),
  )
  if "target_study_id" in items.columns:
    target = (
        items["target_study_id"]
        .where(items["target_study_id"].notna(), items["study_id"])
        .astype(str)
    )
  else:
    target = items["study_id"]
  items = items.assign(target_study=target)
  if item_order is not None:
    missing = [c for c in _POSITION_COLUMNS if c not in item_order.columns]
    if missing:
      raise ValueError(f"item order is missing columns: {missing}")
    order = item_order.assign(
        study_id=item_order["study_id"].astype(str),
        question_key=item_order["question_key"].astype(str),
        survey_position=pd.to_numeric(
            item_order["survey_position"], errors="coerce"
        ),
    ).drop_duplicates(["study_id", "question_key"])
    source = (
        "+".join(sorted(set(order["source"].dropna().astype(str))))
        if "source" in order.columns and order["source"].notna().any()
        else "item_order"
    )
    items = items.merge(
        order[["study_id", "question_key", "survey_position"]].rename(
            columns={"question_key": "data_description"}
        ),
        on=["study_id", "data_description"],
        how="left",
    )
    items = items.dropna(subset=["survey_position"])
    items = items.assign(
        _key=items["survey_position"].astype(float),
        _tie=items["data_id"].map(lambda v: _data_id_order(v)[0]),
    )
  else:
    source = POSITION_SOURCE_DATA_ID
    keys = items["data_id"].map(_data_id_order)
    items = items.assign(_key=[k[0] for k in keys], _tie=[k[1] for k in keys])
  items = items.sort_values(["user_id", "target_study", "_key", "_tie"])
  grp = items.groupby(["user_id", "target_study"], sort=False)
  items = items.assign(
      position=grp.cumcount() + 1,
      n_items=grp["data_description"].transform("size"),
  )
  denom = (items["n_items"] - 1).where(items["n_items"] > 1, np.nan)
  items = items.assign(
      position_norm=((items["position"] - 1) / denom).fillna(0.0),
      position_source=source,
  )
  return items[[
      "user_id",
      "study_id",
      "data_description",
      "position",
      "n_items",
      "position_norm",
      "position_source",
  ]].reset_index(drop=True)


def _position_bucket(position: int) -> str:
  for lo, hi, label in POSITION_BUCKETS:
    if position >= lo and (hi is None or position <= hi):
      return label
  return POSITION_BUCKETS[0][2]


def position_lift_report(
    scored: pd.DataFrame,
    positions: pd.DataFrame,
    cfg: BootstrapConfig = BootstrapConfig(),
) -> pd.DataFrame:
  """Persona lift / skill by item sequence position (all closed types pooled).

  Args:
    scored: `score_with_baselines` output.
    positions: `item_positions` output.
    cfg: Persona-cluster bootstrap configuration.

  Returns:
    Tidy frame: position_scheme ('decile' of position_norm, 'bucket' of the
    1-based position, or 'linear'), position_bin, metric (twin_accuracy,
    population_baseline_accuracy, persona_lift, skill_vs_population; for
    'linear': persona_lift_slope = OLS slope of the row-level lift on
    position_norm, plus its intercept), estimate, ci_low, ci_high, n_rows,
    n_personas, position_source.
  """
  cols = [
      "position_scheme",
      "position_bin",
      "metric",
      "estimate",
      "ci_low",
      "ci_high",
      "n_rows",
      "n_personas",
      "position_source",
  ]
  frame = scored.assign(
      user_id=scored["user_id"].astype(str),
      study_id=scored["study_id"].astype(str),
      data_description=scored["data_description"].astype(str),
  ).merge(
      positions, on=["user_id", "study_id", "data_description"], how="inner"
  )
  frame = frame[frame["question_type"].isin(CLOSED_TYPES)].dropna(
      subset=["acc_twin", "acc_population"]
  )
  if frame.empty:
    return pd.DataFrame(columns=cols)
  source = str(frame["position_source"].iloc[0])
  frame = frame.assign(
      decile=np.minimum((frame["position_norm"] * 10).astype(int), 9) + 1,
      bucket=frame["position"].astype(int).map(_position_bucket),
  )
  keep = {
      "twin_accuracy",
      "population_baseline_accuracy",
      "persona_lift",
      "skill_vs_population",
  }
  out: list[dict[str, Any]] = []
  bins: list[tuple[str, str, pd.Series]] = [
      ("decile", f"d{d:02d}", frame["decile"] == d) for d in range(1, 11)
  ] + [
      ("bucket", label, frame["bucket"] == label)
      for _, _, label in POSITION_BUCKETS
  ]
  for scheme, label, mask in bins:
    sub = frame[mask]
    if sub.empty:
      continue
    for r in _closed_rows(
        sub, SEGMENT_ALL, cfg, include_shuffled=False, include_all_closed=True
    ):
      if r["question_type"] != ALL_CLOSED or r["metric"] not in keep:
        continue
      out.append({
          "position_scheme": scheme,
          "position_bin": label,
          "metric": r["metric"],
          "estimate": r["estimate"],
          "ci_low": r["ci_low"],
          "ci_high": r["ci_high"],
          "n_rows": r["n_rows"],
          "n_personas": r["n_personas"],
          "position_source": source,
      })
  # Slope of lift on normalized position from persona-sum moments.
  d = (frame["acc_twin"] - frame["acc_population"]).to_numpy(dtype=float)
  x = frame["position_norm"].to_numpy(dtype=float)
  mom = (
      pd.DataFrame({
          "user_id": frame["user_id"].to_numpy(),
          "n": 1.0,
          "x": x,
          "d": d,
          "xx": x * x,
          "xd": x * d,
      })
      .groupby("user_id")[["n", "x", "d", "xx", "xd"]]
      .sum()
      .to_numpy(float)
  )

  def _fit(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, sx, sd, sxx, sxd = (m[:, i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
      var = sxx / n - (sx / n) ** 2
      slope = np.where(var > 1e-12, (sxd / n - sx * sd / n**2) / var, np.nan)
      intercept = sd / n - slope * sx / n
    return slope, intercept

  pt_s, pt_i = _fit(mom.sum(axis=0, keepdims=True))
  boot_s, boot_i = _fit(_bootstrap_weights(len(mom), cfg) @ mom)
  jack_s, jack_i = _fit(_jackknife_weights(len(mom), cfg) @ mom)
  for name, est, boot, jack in (
      ("persona_lift_slope", pt_s[0], boot_s, jack_s),
      ("persona_lift_intercept", pt_i[0], boot_i, jack_i),
  ):
    lo, hi = _ci(boot, cfg, est, jack)
    out.append({
        "position_scheme": "linear",
        "position_bin": "position_norm",
        "metric": name,
        "estimate": float(est),
        "ci_low": lo,
        "ci_high": hi,
        "n_rows": len(frame),
        "n_personas": len(mom),
        "position_source": source,
    })
  return pd.DataFrame(out, columns=cols)


def format_skill_report(report: pd.DataFrame) -> str:
  """Human-readable rendering: estimate [ci_low, ci_high]."""
  if report.empty:
    return "(no closed-ended or qualitative items to score)"

  def _fmt(r: pd.Series) -> str:
    if np.isnan(r["ci_low"]):
      return f"{r['estimate']:.3f}"
    return f"{r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"

  view = report.assign(value=report.apply(_fmt, axis=1))
  return view[
      ["segment", "question_type", "metric", "value", "n_rows", "n_personas"]
  ].to_string(index=False)
