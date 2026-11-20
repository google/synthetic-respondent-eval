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

"""Slice metrics: segment / concept-test / A-B recovery, ambiguity, cost.

Open item #27/#30 analyses on any `all_predictions.parquet`:

* `attribute_slice_report`: twin accuracy, population-baseline accuracy, skill
  vs population and within-question Likert r by persona attribute (market =
  country, creator tier, content vertical from the profile CSV). The baseline
  is computed once over ALL personas and then sliced, so a slice is compared
  with the same population prior the headline uses. Persona-cluster BCa CIs.
* `item_slice_report`: the same metrics for concept / A-B test items (BPA UI
  copy variants and other "concept"/"prototype" items) vs all other items, per
  study, and excluding target items that near-duplicate screener profile
  fields (`PROFILE_DUPLICATE_ITEMS`, from the ground-truth profile audit:
  partner program status, compensation types, 12-month deal count, formats;
  the per-platform deal grid is a medium-risk extra exclusion).
* `ab_variant_report`: for within-subject A/B items (BPA "UI Copy Variant 1/2"),
  does the twin reproduce the A-vs-B effect? Per persona d = answer(V2) -
  answer(V1) (Likert on [0, 1]; categorical option indicators), for humans
  (d_h) and twins (d_t, averaged over draws). Reports mean effect (the A/B
  decision), whether the twin gets its sign, and corr(d_h, d_t) across personas
  (persona-level heterogeneity), with persona bootstrap CIs.
* `ambiguity_flag_report` (#30, optional, weak signal): per question, the
  twin's Monte Carlo disagreement across draws for the same persona
  (`within_mean_pairwise_disagreement` from distribution_fidelity) as a
  pre-fielding "this item is ambiguous" flag, and how well it tracks the human
  answer spread and the twin's error. Within-persona MC disagreement is far
  below between-human disagreement (0.16-0.22 vs 0.66-0.72), so expect a weak
  correlation; the report states the rank correlation it finds.
* `cost_time_table`: cost and turnaround of a twin run vs a real survey wave.
  Real wave defaults: $3,750 and ~4 weeks (Pierre's figures: "about $3.75k,
  several weeks"). Twin token counts are not logged by the pipeline, so tokens
  are ESTIMATED from prompt / response characters (chars / 4) and priced with
  flag-supplied per-million-token prices; every row is labelled
  `estimate=True` with its assumptions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import re
from typing import Any, Optional, cast

import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import distribution_fidelity_metrics
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import questions_catalog

# Canonical persona-cluster bootstrap settings (see bootstrap_intervals).
BootstrapConfig = bootstrap_intervals.BootstrapConfig
QuestionsCatalog = questions_catalog.QuestionsCatalog

LIKERT = baseline_skill_metrics.LIKERT
CATEGORICAL = baseline_skill_metrics.CATEGORICAL

SLICE_ATTRIBUTES: tuple[tuple[str, str], ...] = (
    ("market", "Country of Residence"),
    ("tier", "Creator Segment Tier"),
    ("vertical", "Primary Content Vertical"),
)

ITEM_SLICE_CONCEPT = "concept_or_ab_test"
ITEM_SLICE_OTHER = "other_items"
# Concept / A-B and profile-duplicate item rules live in questions_catalog
# (one source of truth); the slice_metrics names are kept as aliases.
CONCEPT_PATTERN = questions_catalog.DEFAULT_CONCEPT_PATTERN
PROFILE_DUPLICATE_ITEMS: dict[str, tuple[str, str, re.Pattern[str]]] = (
    questions_catalog.DEFAULT_PROFILE_DUPLICATE_RULES
)
PROFILE_DUP_EXCLUDED_HIGH = "exclude_profile_duplicate_items_high"
PROFILE_DUP_EXCLUDED_ALL = "exclude_profile_duplicate_items_high_medium"
PROFILE_DUP_ONLY = "profile_duplicate_items_only"


def profile_duplicate_item(
    description: str,
    risks: Sequence[str] = ("high",),
    catalog: Optional[QuestionsCatalog] = None,
) -> Optional[str]:
  """Name of the profile field a target item duplicates, else None."""
  if catalog is not None:
    return catalog.profile_duplicate_item(description, risks=risks)
  for name, (risk, _, pattern) in PROFILE_DUPLICATE_ITEMS.items():
    if risk in risks and pattern.search(str(description)):
      return name
  return None


_VARIANT = questions_catalog.DEFAULT_VARIANT_PATTERN

REPORT_COLUMNS: tuple[str, ...] = (
    "slice_type",
    "slice_value",
    "question_type",
    "metric",
    "estimate",
    "ci_low",
    "ci_high",
    "n_rows",
    "n_personas",
)


# --------------------------------------------------------------------------
# Attribute and item slices
# --------------------------------------------------------------------------


def _slice_rows(
    scored: pd.DataFrame,
    norm: pd.DataFrame,
    mask_scored: pd.Series,
    mask_norm: pd.Series,
    slice_type: str,
    slice_value: str,
    cfg: BootstrapConfig,
) -> list[dict[str, Any]]:
  rows = baseline_skill_metrics.closed_skill_rows(
      scored[mask_scored], slice_value, cfg
  )
  rows += baseline_skill_metrics.likert_correlation_rows(
      norm[mask_norm], slice_value, cfg
  )
  keep = {
      "twin_accuracy",
      "population_baseline_accuracy",
      "skill_vs_population",
      "within_question_r",
  }
  out = []
  for r in rows:
    if r["metric"] not in keep:
      continue
    r = dict(r)
    del r["segment"]
    r.update(slice_type=slice_type, slice_value=slice_value)
    out.append(r)
  return out


def _closed_all_rows(
    scored: pd.DataFrame,
    slice_type: str,
    slice_value: str,
    cfg: BootstrapConfig,
) -> list[dict[str, Any]]:
  """Pooled 'all closed types' accuracy and skill (types share one scale)."""
  sub = scored.dropna(subset=["acc_twin", "acc_population"])
  if sub.empty:
    return []
  # Same pooled row set as baseline_skill_metrics.ALL_CLOSED (closed types
  # only; no shuffled baseline needed here).
  rows = baseline_skill_metrics.closed_skill_rows(
      sub, slice_value, cfg, include_shuffled=False, include_all_closed=True
  )
  out = []
  for r in rows:
    if r["question_type"] != baseline_skill_metrics.ALL_CLOSED:
      continue
    if r["metric"] in (
        "twin_accuracy",
        "population_baseline_accuracy",
        "skill_vs_population",
    ):
      r = dict(r)
      del r["segment"]
      r.update(slice_type=slice_type, slice_value=slice_value)
      out.append(r)
  return out


def attribute_slice_report(
    predictions: pd.DataFrame,
    attributes: pd.DataFrame,
    slice_attributes: Sequence[tuple[str, str]] = SLICE_ATTRIBUTES,
    min_personas: int = 10,
    cfg: BootstrapConfig = BootstrapConfig(num_resamples=500),
    scored: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Accuracy / skill / within-question r by persona attribute level.

  Args:
    predictions: Raw predictions frame.
    attributes: user_id-indexed profile attributes (see
      `structure_subgroup_metrics.profile_attributes_from_consolidated`).
    slice_attributes: (slice_type, profile column) pairs.
    min_personas: Levels with fewer held-out personas are pooled as "other".
    cfg: Bootstrap configuration.
    scored: Optional precomputed `score_with_baselines(predictions)`.

  Returns:
    Frame with REPORT_COLUMNS.
  """
  if scored is None:
    scored = baseline_skill_metrics.score_with_baselines(predictions)
  norm = baseline_skill_metrics.likert_normalized(predictions)
  rows: list[dict[str, Any]] = []
  for slice_type, col in slice_attributes:
    if col not in attributes.columns:
      continue
    level = attributes[col].dropna().astype(str)
    held = set(scored["user_id"].astype(str))
    counts = level[level.index.astype(str).isin(held)].value_counts()
    small = set(counts[counts < min_personas].index)
    level = level.where(~level.isin(small), "other")
    s_level = scored["user_id"].astype(str).map(level)
    n_level = norm["user_id"].astype(str).map(level)
    for value in sorted(s_level.dropna().unique()):
      ms, mn = s_level == value, n_level == value
      rows += _slice_rows(scored, norm, ms, mn, slice_type, value, cfg)
      rows += _closed_all_rows(scored[ms], slice_type, value, cfg)
  return pd.DataFrame(rows, columns=list(REPORT_COLUMNS))


def is_concept_item(
    description: str, catalog: Optional[QuestionsCatalog] = None
) -> bool:
  if catalog is not None:
    return catalog.is_concept_item(description)
  return bool(CONCEPT_PATTERN.search(str(description)))


def item_slice_report(
    predictions: pd.DataFrame,
    cfg: BootstrapConfig = BootstrapConfig(num_resamples=500),
    scored: Optional[pd.DataFrame] = None,
    catalog: Optional[QuestionsCatalog] = None,
) -> pd.DataFrame:
  """Concept / A-B test items vs other items (all studies, and BPA only)."""
  if scored is None:
    scored = baseline_skill_metrics.score_with_baselines(predictions)
  norm = baseline_skill_metrics.likert_normalized(predictions)
  rows: list[dict[str, Any]] = []
  s_concept = scored["data_description"].map(
      lambda d: is_concept_item(d, catalog=catalog)
  )
  n_concept = norm["data_description"].map(
      lambda d: is_concept_item(d, catalog=catalog)
  )
  for value, flag in ((ITEM_SLICE_CONCEPT, True), (ITEM_SLICE_OTHER, False)):
    rows += _slice_rows(
        scored,
        norm,
        s_concept == flag,
        n_concept == flag,
        "item_slice",
        value,
        cfg,
    )
    rows += _closed_all_rows(
        scored[s_concept == flag], "item_slice", value, cfg
    )
  # Items duplicated by screener profile fields (groundtruth audit).
  s_hi = scored["data_description"].map(
      lambda d: profile_duplicate_item(d, catalog=catalog) is not None
  )
  n_hi = norm["data_description"].map(
      lambda d: profile_duplicate_item(d, catalog=catalog) is not None
  )
  s_all = scored["data_description"].map(
      lambda d: (
          profile_duplicate_item(d, ("high", "medium"), catalog=catalog)
          is not None
      )
  )
  n_all = norm["data_description"].map(
      lambda d: (
          profile_duplicate_item(d, ("high", "medium"), catalog=catalog)
          is not None
      )
  )
  for value, ms, mn in (
      (PROFILE_DUP_EXCLUDED_HIGH, ~s_hi, ~n_hi),
      (PROFILE_DUP_EXCLUDED_ALL, ~s_all, ~n_all),
      (PROFILE_DUP_ONLY, s_hi, n_hi),
  ):
    rows += _slice_rows(scored, norm, ms, mn, "profile_duplicates", value, cfg)
    rows += _closed_all_rows(scored[ms], "profile_duplicates", value, cfg)
  for study in sorted(scored["study_id"].astype(str).unique()):
    ms = scored["study_id"].astype(str) == study
    mn = norm["study_id"].astype(str) == study
    rows += _slice_rows(scored, norm, ms, mn, "study", study, cfg)
    rows += _closed_all_rows(scored[ms], "study", study, cfg)
  return pd.DataFrame(rows, columns=list(REPORT_COLUMNS))


# --------------------------------------------------------------------------
# A/B variant recovery
# --------------------------------------------------------------------------


def variant_key(
    description: str, catalog: Optional[QuestionsCatalog] = None
) -> Optional[tuple[str, str]]:
  """(question with the variant copy masked, variant label) or None."""
  if catalog is not None:
    return catalog.variant_key(description)
  m = _VARIANT.search(str(description))
  if not m:
    return None
  return _VARIANT.sub("Variant X", str(description)), m.group(1)


def _variant_effects(
    predictions: pd.DataFrame, catalog: Optional[QuestionsCatalog] = None
) -> pd.DataFrame:
  """Per persona and A/B estimand: human and twin V2 - V1 differences."""
  est = persona_level_frames.estimand_frame(predictions)
  if est.empty:
    return pd.DataFrame(
        columns=["ab_id", "estimand_type", "user_id", "d_h", "d_t"]
    )
  qdesc = (
      baseline_skill_metrics.add_question_key(predictions)
      .drop_duplicates("question_key")
      .set_index("question_key")["data_description"]
  )
  keys = est["question_key"].map(
      lambda k: variant_key(qdesc.get(k, ""), catalog=catalog)
  )
  est = est.assign(vk=keys).dropna(subset=["vk"])
  if est.empty:
    return pd.DataFrame(
        columns=["ab_id", "estimand_type", "user_id", "d_h", "d_t"]
    )
  est = est.assign(
      masked=est["vk"].map(lambda t: t[0]),
      variant=est["vk"].map(lambda t: t[1]),
      option=est["estimand_id"].str.split("##").str[1].fillna(""),
  )
  est = est.assign(ab_id=est["masked"] + "##" + est["option"])
  wide = est.pivot_table(
      index=["ab_id", "estimand_type", "user_id"],
      columns="variant",
      values=["y", "f"],
  )
  variants = sorted(est["variant"].unique())
  if len(variants) < 2:
    return pd.DataFrame(
        columns=["ab_id", "estimand_type", "user_id", "d_h", "d_t"]
    )
  a, b = variants[0], variants[1]
  wide = wide.dropna()
  out = pd.DataFrame({
      "d_h": wide[("y", b)] - wide[("y", a)],
      "d_t": wide[("f", b)] - wide[("f", a)],
  }).reset_index()
  return out


def ab_variant_report(
    predictions: pd.DataFrame,
    cfg: persona_level_frames.BootstrapConfig = persona_level_frames.BootstrapConfig(
        num_resamples=500
    ),
    catalog: Optional[QuestionsCatalog] = None,
) -> pd.DataFrame:
  """Does the twin reproduce within-subject A/B effects (V2 - V1)?

  Args:
    predictions: Raw predictions frame.
    cfg: Persona bootstrap configuration.
    catalog: Optional explicit `QuestionsCatalog`.

  Returns:
    Frame: ab_id (masked question ## option, no answer text), estimand_type,
    metric (human_effect, twin_effect, effect_gap, persona_corr,
    sign_agreement), estimate, ci_low, ci_high, n_personas. A final
    ab_id="ALL" block pools estimands: sign agreement of mean effects and
    corr of human vs twin mean effects across estimands.
  """
  eff = _variant_effects(predictions, catalog=catalog)
  rows: list[dict[str, Any]] = []
  means: list[tuple[float, float]] = []
  for key, g in eff.groupby(["ab_id", "estimand_type"]):
    ab_id, etype = cast(tuple[str, str], key)

    def _stats(d: pd.DataFrame) -> dict[str, float]:
      out = {
          "human_effect": float(d["d_h"].mean()),
          "twin_effect": float(d["d_t"].mean()),
      }
      out["effect_gap"] = out["twin_effect"] - out["human_effect"]
      if d["d_h"].std() > 0 and d["d_t"].std() > 0:
        out["persona_corr"] = float(np.corrcoef(d["d_h"], d["d_t"])[0, 1])
      return out

    res = persona_level_frames.persona_cluster_bootstrap_many(g, _stats, cfg)
    for metric, (v, lo, hi) in res.items():
      rows.append({
          "ab_id": ab_id,
          "estimand_type": etype,
          "metric": metric,
          "estimate": v,
          "ci_low": lo,
          "ci_high": hi,
          "n_personas": g["user_id"].nunique(),
      })
    hm, tm = res["human_effect"][0], res["twin_effect"][0]
    means.append((hm, tm))
    rows.append({
        "ab_id": ab_id,
        "estimand_type": etype,
        "metric": "sign_agreement",
        "estimate": float(np.sign(hm) == np.sign(tm)),
        "ci_low": math.nan,
        "ci_high": math.nan,
        "n_personas": g["user_id"].nunique(),
    })
  if means:
    m = np.asarray(means)
    rows.append({
        "ab_id": "ALL",
        "estimand_type": "all",
        "metric": "sign_agreement_of_mean_effects",
        "estimate": float(np.mean(np.sign(m[:, 0]) == np.sign(m[:, 1]))),
        "ci_low": math.nan,
        "ci_high": math.nan,
        "n_personas": eff["user_id"].nunique(),
    })
    if len(m) >= 3 and m[:, 0].std() > 0 and m[:, 1].std() > 0:
      rows.append({
          "ab_id": "ALL",
          "estimand_type": "all",
          "metric": "corr_of_mean_effects",
          "estimate": float(np.corrcoef(m[:, 0], m[:, 1])[0, 1]),
          "ci_low": math.nan,
          "ci_high": math.nan,
          "n_personas": eff["user_id"].nunique(),
      })
  return pd.DataFrame(
      rows,
      columns=[
          "ab_id",
          "estimand_type",
          "metric",
          "estimate",
          "ci_low",
          "ci_high",
          "n_personas",
      ],
  )


# --------------------------------------------------------------------------
# Ambiguity flag (#30)
# --------------------------------------------------------------------------


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
  ok = np.isfinite(x) & np.isfinite(y)
  if ok.sum() < 3:
    return math.nan
  rx = pd.Series(x[ok]).rank().to_numpy()
  ry = pd.Series(y[ok]).rank().to_numpy()
  if rx.std() == 0 or ry.std() == 0:
    return math.nan
  return float(np.corrcoef(rx, ry)[0, 1])


def ambiguity_flag_report(
    predictions: pd.DataFrame,
    flag_quantile: float = 0.8,
    num_resamples: int = 1000,
    seed: int = 0,
    per_question: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Per-question MC-variance ambiguity score and how well it predicts trouble.

  Args:
    predictions: Raw predictions frame (needs >= 2 draws for some personas).
    flag_quantile: Questions at or above this quantile of the score are flagged.
    num_resamples: Question bootstrap for the rank correlations.
    seed: RNG seed.
    per_question: Optional precomputed `distribution_fidelity_metrics.run_report
      (predictions)["per_question"]`, to avoid recomputing it.

  Returns:
    (per_question, summary). per_question: question_id, study_id,
    question_type, ambiguity_score, ambiguity_flag, n_within_multi_personas,
    human_spread (human Gini-Simpson, single-choice only), tvd,
    twin_accuracy. summary: Spearman correlations of the score with
    human_spread, tvd and (1 - twin_accuracy), with question-bootstrap CIs,
    and the mean of each outcome for flagged vs unflagged questions.
  """
  if per_question is None:
    rep = distribution_fidelity_metrics.run_report(
        predictions,
        cfg=distribution_fidelity_metrics.BootstrapConfig(num_resamples=0),
    )
    per_question = rep["per_question"]
  pq = per_question
  empty_pq = pd.DataFrame(
      columns=[
          "question_id",
          "study_id",
          "question_type",
          "ambiguity_score",
          "ambiguity_flag",
          "n_within_multi_personas",
          "human_spread",
          "tvd",
          "twin_accuracy",
      ]
  )
  empty_sum = pd.DataFrame(
      columns=[
          "outcome",
          "spearman_with_ambiguity_score",
          "ci_low",
          "ci_high",
          "mean_if_flagged",
          "mean_if_not_flagged",
          "n_questions",
          "flag_threshold",
      ]
  )
  if pq.empty or "within_mean_pairwise_disagreement" not in pq.columns:
    return empty_pq, empty_sum
  frame = baseline_skill_metrics.add_question_key(predictions)
  if "is_dropped" in frame.columns:
    frame = frame[~frame["is_dropped"].fillna(False).astype(bool)]
  acc = (
      frame.assign(
          a=pd.to_numeric(frame.get("individual_accuracy"), errors="coerce")
      )
      .groupby("question_key")["a"]
      .mean()
  )
  human_spread = (
      pq["gini_simpson_human"]
      if "gini_simpson_human" in pq.columns
      else pd.Series(np.nan, index=pq.index)
  )  # Single-choice only; NaN for multi-select.
  pq = pq.assign(
      ambiguity_score=pq["within_mean_pairwise_disagreement"],
      human_spread=human_spread,
      twin_accuracy=pq["question_key"].map(acc),
  )
  valid = pq[pq["n_within_multi_personas"] >= 3].copy()
  if valid.empty:
    return empty_pq, empty_sum
  thr = float(valid["ambiguity_score"].quantile(flag_quantile))
  valid["ambiguity_flag"] = valid["ambiguity_score"] >= thr
  per_question = valid[[
      "question_id",
      "study_id",
      "question_type",
      "ambiguity_score",
      "ambiguity_flag",
      "n_within_multi_personas",
      "human_spread",
      "tvd",
      "twin_accuracy",
  ]].reset_index(drop=True)
  rng = np.random.default_rng(seed)
  n = len(per_question)
  idx = rng.integers(0, n, size=(num_resamples, n))
  score = per_question["ambiguity_score"].to_numpy(dtype=float)
  summary: list[dict[str, Any]] = []
  for name, outcome in (
      ("human_spread", per_question["human_spread"]),
      ("tvd", per_question["tvd"]),
      ("twin_error", 1.0 - per_question["twin_accuracy"]),
  ):
    y = outcome.to_numpy(dtype=float)
    est = _spearman(score, y)
    boot = np.array([_spearman(score[i], y[i]) for i in idx])
    lo, hi = bootstrap_intervals.interval(boot, est, method="percentile")
    flag = per_question["ambiguity_flag"].to_numpy(dtype=bool)
    summary.append({
        "outcome": name,
        "spearman_with_ambiguity_score": est,
        "ci_low": lo,
        "ci_high": hi,
        "mean_if_flagged": (
            float(np.nanmean(y[flag])) if flag.any() else math.nan
        ),
        "mean_if_not_flagged": (
            float(np.nanmean(y[~flag])) if (~flag).any() else math.nan
        ),
        "n_questions": int(np.isfinite(y).sum()),
        "flag_threshold": thr,
    })
  return per_question, pd.DataFrame(summary)


# --------------------------------------------------------------------------
# Cost / time vs a real wave
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CostAssumptions:
  """All prices / durations are assumptions; override from flags."""

  real_wave_cost_usd: float = 3750.0
  real_wave_weeks: float = 4.0  # "several weeks": recruit, field, clean.
  input_usd_per_mtok: float = 0.30
  output_usd_per_mtok: float = 2.50
  batch_discount: float = 0.5  # Beyond Batch / batch API pricing.
  chars_per_token: float = 4.0
  thinking_tokens_per_call: float = 0.0
  twin_hours_per_iteration: float = 3.0
  judge_tokens_per_qual_item: float = 1500.0
  analyst_hours_per_run: float = 2.0


def _payload_chars(p: Any) -> int:
  if isinstance(p, Mapping):
    return sum(
        len(str(p.get(k) or ""))
        for k in ("system_instruction", "user_prompt", "response_schema")
    )
  if isinstance(p, str):
    try:
      return _payload_chars(json.loads(p))
    except (ValueError, TypeError):
      return len(p)
  return 0


def cost_time_table(
    predictions: pd.DataFrame,
    assumptions: CostAssumptions = CostAssumptions(),
) -> pd.DataFrame:
  """Twin run vs real-wave cost and turnaround (twin tokens are ESTIMATES).

  Args:
    predictions: Raw predictions frame (uses `prompt_payload`,
      `raw_response_json`, `iteration_id`, `study_id`, `user_id`).
    assumptions: Prices and durations.

  Returns:
    Tidy frame: item, value, unit, estimate (bool), basis.
  """
  a = assumptions
  n_calls = len(predictions)
  if (
      "prompt_char_count" in predictions.columns
      and pd.to_numeric(predictions["prompt_char_count"], errors="coerce")
      .dropna()
      .sum()
      > 0
  ):
    char_series = pd.to_numeric(
        predictions["prompt_char_count"], errors="coerce"
    )
    if "prompt_payload" in predictions.columns:
      fallback_chars = predictions["prompt_payload"].map(_payload_chars)
      char_series = char_series.fillna(fallback_chars)
    in_chars = int(char_series.fillna(0).sum())
  else:
    in_chars = (
        predictions["prompt_payload"].map(_payload_chars).sum()
        if "prompt_payload" in predictions.columns
        else 0
    )
  out_chars = (
      predictions["raw_response_json"].astype(str).str.len().sum()
      if "raw_response_json" in predictions.columns
      else 0
  )
  n_qual = int(
      predictions["question_type"]
      .isin(baseline_skill_metrics.QUALITATIVE_TYPES)
      .sum()
  )
  in_tok = in_chars / a.chars_per_token + n_qual * a.judge_tokens_per_qual_item
  out_tok = out_chars / a.chars_per_token + n_calls * a.thinking_tokens_per_call
  price = (
      (in_tok * a.input_usd_per_mtok + out_tok * a.output_usd_per_mtok)
      / 1e6
      * a.batch_discount
  )
  n_iter = int(predictions["iteration_id"].nunique())
  n_personas = int(predictions["user_id"].nunique())
  n_studies = int(predictions["study_id"].nunique())
  per_iter = price / max(n_iter, 1)
  # One "wave-equivalent": all held-out items of one study for its personas,
  # one draw (average over studies).
  per_wave_equiv = per_iter / max(n_studies, 1)
  twin_hours = a.twin_hours_per_iteration * n_iter
  real_hours = a.real_wave_weeks * 7 * 24
  basis_tok = (
      f"chars/{a.chars_per_token:g} of prompt_payload + response "
      f"JSON; +{a.judge_tokens_per_qual_item:g} judge tokens per "
      f"qualitative item; thinking {a.thinking_tokens_per_call:g}/call"
  )
  basis_price = (
      f"${a.input_usd_per_mtok}/M in, ${a.output_usd_per_mtok}/M "
      f"out, x{a.batch_discount} batch discount (ASSUMED list "
      "prices; replace with the model's actual Beyond Batch rate)"
  )
  rows = [
      ("prediction_calls", n_calls, "calls", False, "rows in parquet"),
      ("iterations", n_iter, "iterations", False, "iteration_id"),
      ("personas", n_personas, "personas", False, "user_id"),
      ("input_tokens", in_tok, "tokens", True, basis_tok),
      ("output_tokens", out_tok, "tokens", True, basis_tok),
      ("twin_run_cost", price, "USD", True, basis_price),
      ("twin_cost_per_iteration", per_iter, "USD", True, basis_price),
      (
          "twin_cost_per_study_wave_equivalent",
          per_wave_equiv,
          "USD",
          True,
          "per-iteration cost / number of studies",
      ),
      (
          "real_wave_cost",
          a.real_wave_cost_usd,
          "USD",
          True,
          "Pierre's figure (~$3.75k per wave)",
      ),
      (
          "cost_ratio_real_wave_over_twin_wave",
          a.real_wave_cost_usd / per_wave_equiv
          if per_wave_equiv > 0
          else math.nan,
          "x",
          True,
          "real_wave_cost / twin_cost_per_study_wave_equivalent",
      ),
      (
          "twin_turnaround",
          twin_hours,
          "hours",
          True,
          (
              f"{a.twin_hours_per_iteration:g} h per Beyond Batch iteration "
              "(ASSUMED; the pipeline does not log wall time) x iterations"
          ),
      ),
      (
          "twin_analyst_time",
          a.analyst_hours_per_run,
          "hours",
          True,
          "post-hoc reports + review (ASSUMED)",
      ),
      (
          "real_wave_turnaround",
          real_hours,
          "hours",
          True,
          f'{a.real_wave_weeks:g} weeks ("several weeks", ASSUMED)',
      ),
      (
          "turnaround_ratio_real_over_twin",
          real_hours / (twin_hours + a.analyst_hours_per_run),
          "x",
          True,
          "real / (twin + analyst)",
      ),
  ]
  return pd.DataFrame(
      rows, columns=["item", "value", "unit", "estimate", "basis"]
  )
