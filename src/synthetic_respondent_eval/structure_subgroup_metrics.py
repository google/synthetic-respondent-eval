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

"""Structural-relationship and subgroup recovery of digital twins.

QuantCon 2026 (Yongwei Yang): aggregate accuracy hides failures; check whether
synthetic data reproduces latent structure (correlations between items) and
subgroup differences, where digital twins degrade first.

Two analyses on persona-level estimands (`persona_level_frames.estimand_frame`:
Likert means on [0, 1] and categorical / multi-select option indicators):

1. `structure_report`: inter-item correlation matrix across personas, human vs
   twin, over item pairs with >= `min_overlap` common personas (pairs within
   the same question are skipped: option indicators of one question are
   mechanically related). Reports the correlation between the two sets of
   pairwise correlations, their mean absolute difference, sign agreement on
   pairs with a non-trivial human correlation, and the coherence inflation
   ratio mean|r_twin| / mean|r_human| (> 1: twins answer more "consistently"
   than people, a stereotyping signature). `min_overlap=None` (default) adapts
   to the run size: max(5, min(30, ceil(0.6 * n_personas))).

   At small N (e.g. 10 personas) the run's own human item-pair correlations
   are mostly noise, so `structure_report(..., reference_estimand=...)` also
   compares the twin's item-pair correlations with an external human
   reference (the full panel, `reference_estimand_from_consolidated`):
   `corr_with_reference_twin` vs. the same statistic for real human panels of
   the same size drawn from the reference (`corr_with_reference_same_n_human`),
   their ratio `relationship_fidelity`, sign agreement and the same-N
   coherence ratio (see `reference_structure_stats`). Each panel (twin or
   same-N human) is compared with a reference correlation computed on
   co-respondents outside that panel (`reference_pair_table`), and
   relationship_fidelity carries an item-cluster bootstrap CI and the twin's
   percentile among the same-N human panels.

2. `subgroup_report`: for each profile attribute (country, creator tier,
   vertical, ...) and each level with >= `min_group_n` personas, the deviation
   of the level mean from the overall mean, d = mean(level) - mean(all), for
   humans (d_h) and twins (d_t). Pooled over (item, level): corr(d_h, d_t),
   slope of d_t on d_h (> 1: twins exaggerate group differences; < 1: flatten
   them), spread ratio SD(d_t) / SD(d_h), sign agreement where |d_h| >=
   `min_effect`, and per-level twin mean absolute error.

Persona-cluster bootstrap CIs (BCa, fixed full-sample cell set) for subgroup
metrics; persona half-sampling for
structure metrics (the with-replacement bootstrap is biased for
correlation-of-correlation statistics).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import scale_value_parser

ANALYSIS_STRUCTURE = "structure_recovery"
ANALYSIS_SUBGROUP = "subgroup_recovery"
LIKERT_ESTIMAND = "likert_mean"

DEFAULT_PROFILE_ATTRIBUTES: tuple[str, ...] = (
    "Country of Residence",
    "Creator Segment Tier",
    "Primary Content Vertical",
    "Creator Gender",
    "Creator Age Range",
    "Partner Program Status",
    "Brand Deals Completed in Past 12 Months",
)


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


def _pairwise_corr(
    est: pd.DataFrame, min_overlap: int
) -> tuple[np.ndarray, np.ndarray]:
  """Upper-triangle human and twin correlations over valid item pairs."""
  y = est.pivot_table(index="user_id", columns="estimand_id", values="y")
  f = est.pivot_table(index="user_id", columns="estimand_id", values="f")
  f = f.reindex(index=y.index, columns=y.columns)
  # Drop items with no human or no twin variance.
  keep = (y.std() > 0) & (f.std() > 0)
  y, f = y.loc[:, keep], f.loc[:, keep]
  if y.shape[1] < 2:
    return np.array([]), np.array([])
  ch = y.corr(min_periods=min_overlap).to_numpy()
  ct = f.corr(min_periods=min_overlap).to_numpy()
  qkey = (
      est.drop_duplicates("estimand_id")
      .set_index("estimand_id")["question_key"]
      .reindex(y.columns)
      .to_numpy()
  )
  iu = np.triu_indices(len(qkey), k=1)
  same_q = qkey[iu[0]] == qkey[iu[1]]
  rh, rt = ch[iu][~same_q], ct[iu][~same_q]
  ok = np.isfinite(rh) & np.isfinite(rt)
  return rh[ok], rt[ok]


def resolve_min_overlap(min_overlap: Optional[int], n_personas: int) -> int:
  """Adaptive minimum overlap: max(5, min(30, ceil(0.6 * n))) when None."""
  if min_overlap is not None:
    return int(min_overlap)
  return int(max(5, min(30, math.ceil(0.6 * n_personas))))


def structure_stats(
    est: pd.DataFrame, min_overlap: Optional[int] = None, min_abs_r: float = 0.2
) -> dict[str, float]:
  """Correlation-structure agreement statistics for one estimand frame.

  Args:
    est: Estimand frame (estimand_id, question_key, user_id, y, f).
    min_overlap: Minimum common personas per item pair; None = adaptive
      (`resolve_min_overlap` on the frame's persona count).
    min_abs_r: |r_human| threshold for sign agreement.

  Returns:
    {metric: value}; empty when fewer than 3 item pairs qualify.
  """
  min_overlap = resolve_min_overlap(min_overlap, est["user_id"].nunique())
  rh, rt = _pairwise_corr(est, min_overlap)
  if len(rh) < 3:
    return {}
  strong = np.abs(rh) >= min_abs_r
  mean_abs_h = float(np.mean(np.abs(rh)))
  return {
      "corr_of_item_correlations": float(np.corrcoef(rh, rt)[0, 1]),
      "mean_abs_diff_item_correlation": float(np.mean(np.abs(rh - rt))),
      "sign_agreement_strong_pairs": (
          float(np.mean(np.sign(rh[strong]) == np.sign(rt[strong])))
          if strong.any()
          else math.nan
      ),
      "coherence_inflation_ratio": (
          float(np.mean(np.abs(rt))) / mean_abs_h
          if mean_abs_h > 0
          else math.nan
      ),
      "mean_abs_item_correlation_human": mean_abs_h,
      "mean_abs_item_correlation_twin": float(np.mean(np.abs(rt))),
      "n_item_pairs": float(len(rh)),
      "n_strong_pairs": float(strong.sum()),
  }


def reference_estimand_from_consolidated(
    consolidated: pd.DataFrame,
    question_keys: Optional[Collection[str]] = None,
) -> pd.DataFrame:
  """Human-only Likert estimand frame from a consolidated panel CSV.

  Likert answers are converted with the pipeline's own record parsing
  (`data_record.DataRecord.numeric_value`, i.e. `question_type_classifier` +
  `scale_value_parser`, the same path that fills `ground_truth_numeric`) and
  scaled to [0, 1] with `scale_value_parser.get_scale_range_for_item`, like
  `baseline_skill_metrics.likert_normalized`. Items are keyed by the same
  `question_key` (study_id || data_description) as the predictions.

  Args:
    consolidated: Frame with columns User, Study id, Data type, Data
      description, Data point (the pipeline's ingestion schema).
    question_keys: Optional question keys to keep (e.g. the run's Likert items);
      filtering first avoids parsing the whole panel.

  Returns:
    Estimand frame (estimand_type='likert_mean', estimand_id, question_key,
    user_id, y, f=NaN); one row per (persona, item), first answer kept.
  """
  cols = ["User", "Study id", "Data type", "Data description", "Data point"]
  missing = [c for c in cols if c not in consolidated.columns]
  if missing:
    raise ValueError(f"Consolidated frame is missing columns: {missing}")
  frame = consolidated[cols].fillna("").astype(str)
  frame = frame.apply(lambda s: s.str.strip())
  frame = frame[frame["User"] != ""]
  frame = frame.assign(
      question_key=frame["Study id"] + "||" + frame["Data description"]
  )
  if question_keys is not None:
    frame = frame[frame["question_key"].isin(set(question_keys))]
  values: dict[tuple[str, str, str, str], float] = {}
  ranges: dict[str, tuple[Optional[float], Optional[float]]] = {}
  ys: list[float] = []
  for sid, dtype, desc, point in zip(
      frame["Study id"],
      frame["Data type"],
      frame["Data description"],
      frame["Data point"],
  ):
    key = (sid, dtype, desc, point)
    if key not in values:
      v = math.nan
      rec = data_record.DataRecord(
          user_id="",
          study_id=sid,
          data_id="",
          data_type=dtype,
          data_description=desc,
          data_point=point,
      )
      if (
          rec.is_study_item
          and rec.question_type == data_record.QuestionType.LIKERT_ORDINAL
      ):
        num = rec.numeric_value
        if desc not in ranges:
          ranges[desc] = scale_value_parser.get_scale_range_for_item(desc)
        lo, hi = ranges[desc]
        if num is not None and lo is not None and hi is not None and hi > lo:
          v = (float(num) - float(lo)) / (float(hi) - float(lo))
      values[key] = v
    ys.append(values[key])
  out = pd.DataFrame({
      "estimand_type": LIKERT_ESTIMAND,
      "estimand_id": frame["question_key"].to_numpy(),
      "question_key": frame["question_key"].to_numpy(),
      "user_id": frame["User"].to_numpy(),
      "y": np.asarray(ys, dtype=float),
      "f": np.nan,
  })
  out = out.dropna(subset=["y"]).drop_duplicates(["user_id", "estimand_id"])
  return out.reset_index(drop=True)


def _draw_corrs(
    values: np.ndarray, n: int, n_draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
  """Pearson r of random n-row subsets of (m, 2) and of their complements.

  Args:
    values: (m, 2) answers of the reference co-respondents of one item pair.
    n: Subset size (the run's personas behind the twin r on the pair).
    n_draws: Number of subsets (drawn without replacement).
    rng: Random generator.

  Returns:
    (r_subset, r_complement), each (n_draws,): the same-N human panel's r and
    the reference r computed on the remaining m - n co-respondents (disjoint
    from that panel, so the panel and its target share no sampling noise).
  """
  m = values.shape[0]
  idx = np.argpartition(rng.random((n_draws, m)), n - 1, axis=1)[:, :n]
  a, b = values[idx, 0], values[idx, 1]

  def _r(sx, sy, sxx, syy, sxy, k):
    with np.errstate(divide="ignore", invalid="ignore"):
      cov = sxy - sx * sy / k
      vx = sxx - sx**2 / k
      vy = syy - sy**2 / k
      den = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
      return np.where((den > 1e-12) & (k >= 2), cov / den, np.nan)

  x, y = values[:, 0], values[:, 1]
  tot = (x.sum(), y.sum(), (x**2).sum(), (y**2).sum(), (x * y).sum())
  sub = (
      a.sum(axis=1),
      b.sum(axis=1),
      (a**2).sum(axis=1),
      (b**2).sum(axis=1),
      (a * b).sum(axis=1),
  )
  r_sub = _r(*sub, float(n))
  sx, sy, sxx, syy, sxy = (t - u for t, u in zip(tot, sub))
  r_comp = _r(sx, sy, sxx, syy, sxy, float(m - n))
  return r_sub, r_comp


def _weighted_corr_cols(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> np.ndarray:
  """Weighted Pearson r per column of (P, D) x and y (NaN entries skipped)."""
  ok = np.isfinite(x) & np.isfinite(y) & (w[:, None] > 0)
  ww = np.where(ok, w[:, None], 0.0)
  sw = ww.sum(axis=0)
  xf, yf = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
  with np.errstate(divide="ignore", invalid="ignore"):
    mx, my = (ww * xf).sum(axis=0) / sw, (ww * yf).sum(axis=0) / sw
    dx, dy = np.where(ok, xf - mx, 0.0), np.where(ok, yf - my, 0.0)
    cov = (ww * dx * dy).sum(axis=0)
    den = np.sqrt((ww * dx**2).sum(axis=0) * (ww * dy**2).sum(axis=0))
    out = cov / den
  return np.where((ok.sum(axis=0) >= 3) & (den > 1e-12), out, np.nan)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
  if len(a) < 2 or np.std(a) <= 0 or np.std(b) <= 0:
    return math.nan
  return float(np.corrcoef(a, b)[0, 1])


PAIR_SCOPE_ALL = "all"
PAIR_SCOPE_WITHIN = "within_study"
PAIR_SCOPE_CROSS = "cross_study"
PAIR_SCOPES: tuple[str, ...] = (
    PAIR_SCOPE_ALL,
    PAIR_SCOPE_WITHIN,
    PAIR_SCOPE_CROSS,
)
PAIR_SET_OWN = "own"
PAIR_SET_COMMON = "common"
_PAIR_KEY_SEP = " <=> "


def pair_key(item_a: str, item_b: str) -> str:
  """Order-independent key of an item pair (items = estimand ids)."""
  a, b = sorted((str(item_a), str(item_b)))
  return f"{a}{_PAIR_KEY_SEP}{b}"


def _study_of(question_key: str) -> str:
  """study_id part of a `study_id||data_description` question key."""
  return str(question_key).split("||", 1)[0]


def reference_pair_table(
    est: pd.DataFrame,
    reference: pd.DataFrame,
    min_overlap: Optional[int] = None,
    reference_min_overlap: int = 30,
    n_draws: int = 200,
    seed: int = 0,
    include_collapsed_twin_as_zero: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
  """Qualifying item pairs with twin, reference and same-N human correlations.

  At small N the run's own human panel cannot estimate item-pair
  correlations, so the target is a reference (e.g. full-panel) correlation.
  Every panel is scored against a reference that excludes that panel's own
  personas, so panel and target never share sampling noise:
    * twin: r_twin on the run's personas (>= `min_overlap` with twin answers
      to both items) vs. `r_ref` = the reference r on the co-respondents who
      are NOT run personas;
    * same-N human reference: `n_draws` random panels of n_pair reference
      co-respondents (n_pair = run personas behind r_twin; drawn from all
      co-respondents, run personas' real answers included), each scored
      against the reference r on the co-respondents outside that draw.
  (Previously the target used every co-respondent, so the human panels were
  subsets of their own target: at N=150 out of 329 that inflated the human
  yardstick and biased relationship_fidelity down.) A pair qualifies when
  both targets keep >= `reference_min_overlap` co-respondents (the only
  N-dependence of pair selection; use the common-pair set to compare arms
  with different N on the same pairs). Draws are made for every qualifying
  pair in a fixed order before any scope / common-pair filtering, so
  filtered statistics reuse the same draws.

  Args:
    est: Run estimand frame (user_id, estimand_id, question_key, f).
    reference: Human-only estimand frame (user_id, estimand_id, y).
    min_overlap: Twin minimum overlap; None = adaptive on the run's personas.
    reference_min_overlap: Minimum reference co-respondents per target.
    n_draws: Same-N human panels per pair.
    seed: RNG seed.
    include_collapsed_twin_as_zero: If True, score zero-variance twin pairs as
      r_twin = 0.0 instead of skipping them.

  Returns:
    (pairs, draws): pairs has pair_key, item_a, item_b, study_a, study_b,
    pair_scope ('within_study' | 'cross_study'), n_pair, n_ref_target,
    r_twin, r_ref (twin target, run personas excluded), r_ref_all (all
    co-respondents, informational), r_same_n_human_mean; draws is
    (n_pairs, n_draws, 2): [..., 0] = same-N human r, [..., 1] = reference r
    excluding that draw.
  """
  cols = [
      "pair_key",
      "item_a",
      "item_b",
      "study_a",
      "study_b",
      "pair_scope",
      "n_pair",
      "n_ref_target",
      "r_twin",
      "r_ref",
      "r_ref_all",
      "r_same_n_human_mean",
  ]
  empty = (pd.DataFrame(columns=cols), np.zeros((0, max(n_draws, 0), 2)))
  min_overlap = resolve_min_overlap(min_overlap, est["user_id"].nunique())
  f = est.pivot_table(index="user_id", columns="estimand_id", values="f")
  if not include_collapsed_twin_as_zero:
    f = f.loc[:, f.std() > 0]
  y = reference.pivot_table(index="user_id", columns="estimand_id", values="y")
  items = [c for c in f.columns if c in set(y.columns)]
  if len(items) < 2:
    return empty
  qkey = (
      est.drop_duplicates("estimand_id")
      .set_index("estimand_id")["question_key"]
      .reindex(items)
      .to_numpy()
  )
  ft = f[items].to_numpy(dtype=float)
  yr = y[items].to_numpy(dtype=float)
  ff, yf = np.isfinite(ft), np.isfinite(yr)
  own = y.index.astype(str).isin(set(est["user_id"].astype(str)))
  rng = np.random.default_rng(seed)
  rows: list[dict[str, Any]] = []
  draws: list[np.ndarray] = []
  for i in range(len(items)):
    for j in range(i + 1, len(items)):
      if qkey[i] == qkey[j]:
        continue
      tw = ff[:, i] & ff[:, j]
      n_pair = int(tw.sum())
      if n_pair < max(min_overlap, 3):
        continue
      both = yf[:, i] & yf[:, j]
      target = both & ~own
      n_both = int(both.sum())
      if (
          int(target.sum()) < reference_min_overlap
          or n_both - n_pair < reference_min_overlap
      ):
        continue
      rt = _corr(ft[tw, i], ft[tw, j])
      rr = _corr(yr[target, i], yr[target, j])
      if include_collapsed_twin_as_zero and not np.isfinite(rt):
        rt = 0.0
      if not (np.isfinite(rt) and np.isfinite(rr)):
        continue
      h, hc = _draw_corrs(yr[both][:, [i, j]], n_pair, n_draws, rng)
      sa, sb = _study_of(qkey[i]), _study_of(qkey[j])
      rows.append({
          "pair_key": pair_key(items[i], items[j]),
          "item_a": str(items[i]),
          "item_b": str(items[j]),
          "study_a": sa,
          "study_b": sb,
          "pair_scope": PAIR_SCOPE_WITHIN if sa == sb else PAIR_SCOPE_CROSS,
          "n_pair": n_pair,
          "n_ref_target": int(target.sum()),
          "r_twin": rt,
          "r_ref": rr,
          "r_ref_all": _corr(yr[both, i], yr[both, j]),
          "r_same_n_human_mean": (
              float(np.nanmean(h)) if np.isfinite(h).any() else math.nan
          ),
      })
      draws.append(np.stack([h, hc], axis=-1))
  if not rows:
    return empty
  return pd.DataFrame(rows, columns=cols), np.stack(draws)


def reference_stats_from_pairs(
    pairs: pd.DataFrame,
    draws: np.ndarray,
    min_abs_r: float = 0.2,
    scope: str = PAIR_SCOPE_ALL,
    pair_keys: Optional[Collection[str]] = None,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, float]:
  """Relationship-fidelity statistics on a subset of `reference_pair_table`.

  Args:
    pairs: `reference_pair_table` pairs.
    draws: Matching (n_pairs, n_draws, 2) array ([..., 0] same-N human r, [...,
      1] reference r excluding that draw). A legacy (n_pairs, n_draws) array of
      human r is scored against `r_ref` for every draw.
    min_abs_r: |r_ref| threshold for sign agreement.
    scope: 'all', 'within_study' or 'cross_study'.
    pair_keys: Optional set of pair keys to restrict to (common pairs).
    n_boot: Item-cluster bootstrap resamples for the relationship_fidelity CI (0
      = no CI).
    seed: Bootstrap seed.

  Returns:
    {metric: value}: corr_with_reference_twin, corr_with_reference_same_n_human
    (mean over draws), relationship_fidelity (twin / same-N human) with
    relationship_fidelity_ci_low / _ci_high (percentile item-cluster
    bootstrap: items resampled with replacement, a pair weighted by the
    product of its items' multiplicities; the same-N human draws are kept),
    twin_percentile_in_same_n_human (share of same-N human panels whose
    corr_with_reference is below the twin's; ties count half), sign agreement
    on strong reference pairs (twin, same-N human), coherence_ratio_same_n
    (mean|r_twin| / mean|r same-N human|; twin r uses Monte Carlo averaged
    predictions, so it is biased above 1 relative to raw human answers), mean
    |r| per panel and counts. Correlation-based metrics are NaN with fewer
    than 3 pairs; `n_reference_pairs` is always present.
  """
  if scope not in PAIR_SCOPES:
    raise ValueError(f"Unknown pair scope {scope!r}; use {PAIR_SCOPES}")
  mask = np.ones(len(pairs), dtype=bool)
  if scope != PAIR_SCOPE_ALL:
    mask &= (pairs["pair_scope"] == scope).to_numpy()
  if pair_keys is not None:
    mask &= pairs["pair_key"].isin(set(pair_keys)).to_numpy()
  rt = pairs["r_twin"].to_numpy(dtype=float)[mask]
  rr = pairs["r_ref"].to_numpy(dtype=float)[mask]
  out: dict[str, float] = {"n_reference_pairs": float(mask.sum())}
  if len(rt) < 3:
    return out
  d = np.asarray(draws, dtype=float)
  if d.ndim == 2:  # Legacy: human r only, scored against r_ref.
    d = np.stack(
        [
            d,
            np.broadcast_to(
                pairs["r_ref"].to_numpy(dtype=float)[:, None], d.shape
            ),
        ],
        axis=-1,
    )
  d = d[mask] if len(d) else np.zeros((len(rt), 0, 2))
  hh, hr = d[..., 0], d[..., 1]
  r_twin = _corr(rr, rt)
  if (
      math.isnan(r_twin)
      and len(rt) >= 3
      and np.isfinite(rt).all()
      and np.isfinite(rr).all()
      and float(np.std(rt)) == 0.0
      and float(np.std(rr)) > 0.0
  ):
    r_twin = 0.0
  ones = np.ones(len(rt))
  per_draw = _weighted_corr_cols(hr, hh, ones) if hh.shape[1] else np.zeros(0)
  fin = per_draw[np.isfinite(per_draw)]
  r_human = float(fin.mean()) if fin.size else math.nan
  fidelity = (
      r_twin / r_human if np.isfinite(r_human) and r_human > 0 else math.nan
  )
  pct = (
      float(np.mean(fin < r_twin) + 0.5 * np.mean(fin == r_twin))
      if fin.size and np.isfinite(r_twin)
      else math.nan
  )
  ci_lo = ci_hi = math.nan
  if n_boot > 0 and np.isfinite(fidelity) and hh.shape[1]:
    items_a = pairs["item_a"].to_numpy()[mask]
    items_b = pairs["item_b"].to_numpy()[mask]
    uniq, inv = np.unique(
        np.concatenate([items_a, items_b]), return_inverse=True
    )
    ia, ib = inv[: len(rt)], inv[len(rt) :]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
      mult = np.bincount(
          rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)
      ).astype(float)
      w = mult[ia] * mult[ib]
      if (w > 0).sum() < 3:
        continue
      rt_b = _weighted_corr_cols(rr[:, None], rt[:, None], w)[0]
      ph = _weighted_corr_cols(hr, hh, w)
      ph = ph[np.isfinite(ph)]
      rh_b = ph.mean() if ph.size else math.nan
      if np.isfinite(rt_b) and np.isfinite(rh_b) and rh_b > 0:
        boots.append(rt_b / rh_b)
    if len(boots) >= max(10, n_boot // 4):
      ci_lo, ci_hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
  strong = np.abs(rr) >= min_abs_r
  hs, hrs = hh[strong], hr[strong]
  hs_ok = np.isfinite(hs) & np.isfinite(hrs)
  mean_abs_h = (
      float(np.nanmean(np.abs(hh))) if np.isfinite(hh).any() else math.nan
  )
  out.update({
      "corr_with_reference_twin": r_twin,
      "corr_with_reference_same_n_human": r_human,
      "relationship_fidelity": fidelity,
      "relationship_fidelity_ci_low": ci_lo,
      "relationship_fidelity_ci_high": ci_hi,
      "twin_percentile_in_same_n_human": pct,
      "sign_agreement_reference_twin": (
          float(np.mean(np.sign(rt[strong]) == np.sign(rr[strong])))
          if strong.any()
          else math.nan
      ),
      "sign_agreement_reference_same_n_human": (
          float(np.mean((np.sign(hs) == np.sign(hrs))[hs_ok]))
          if hs_ok.any()
          else math.nan
      ),
      "coherence_ratio_same_n": (
          float(np.mean(np.abs(rt))) / mean_abs_h
          if np.isfinite(mean_abs_h) and mean_abs_h > 0
          else math.nan
      ),
      "mean_abs_r_reference": float(np.mean(np.abs(rr))),
      "mean_abs_r_twin_reference_pairs": float(np.mean(np.abs(rt))),
      "mean_abs_r_same_n_human": mean_abs_h,
      "mean_same_n": float(pairs["n_pair"].to_numpy(dtype=float)[mask].mean()),
      "n_reference_strong_pairs": float(strong.sum()),
  })
  return out


def reference_structure_stats(
    est: pd.DataFrame,
    reference: pd.DataFrame,
    min_overlap: Optional[int] = None,
    reference_min_overlap: int = 30,
    min_abs_r: float = 0.2,
    n_draws: int = 200,
    seed: int = 0,
    scope: str = PAIR_SCOPE_ALL,
    pair_keys: Optional[Collection[str]] = None,
) -> dict[str, float]:
  """Twin item-pair correlations vs. an external human reference panel.

  `reference_pair_table` + `reference_stats_from_pairs` in one call (see
  those for the definitions). Returns an empty dict when fewer than 3 pairs
  qualify in the requested scope / pair set.
  """
  pairs, draws = reference_pair_table(
      est, reference, min_overlap, reference_min_overlap, n_draws, seed
  )
  stats = reference_stats_from_pairs(pairs, draws, min_abs_r, scope, pair_keys)
  return stats if len(stats) > 1 else {}


def structure_report(
    predictions: pd.DataFrame,
    estimand_types: Sequence[Optional[str]] = (None, "likert_mean"),
    min_overlap: Optional[int] = None,
    min_abs_r: float = 0.2,
    cfg: persona_level_frames.BootstrapConfig = persona_level_frames.BootstrapConfig(
        num_resamples=200
    ),
    estimand: Optional[pd.DataFrame] = None,
    reference_estimand: Optional[pd.DataFrame] = None,
    reference_min_overlap: int = 30,
    reference_estimand_types: Sequence[str] = (LIKERT_ESTIMAND,),
    reference_n_draws: int = 200,
    reference_seed: int = 0,
    reference_common_pairs: Optional[Collection[str]] = None,
    details: Optional[dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
  """Human-vs-twin inter-item correlation agreement.

  Args:
    predictions: Raw predictions frame.
    estimand_types: Item pools to analyze; None = all estimand types pooled.
    min_overlap: Minimum common personas for a pairwise correlation. None
      (default) = adaptive max(5, min(30, ceil(0.6 * n_personas))) on the run's
      personas, resolved once on the full sample (also used inside
      half-samples).
    min_abs_r: |r_human| (|r_ref|) threshold for sign agreement.
    cfg: Half-sampling configuration (see `persona_half_sample_ci`).
    estimand: Optional precomputed `persona_level_frames.estimand_frame(
      predictions)` so callers running several analyses build it once.
    reference_estimand: Optional human-only estimand frame of an external
      reference panel (e.g. `reference_estimand_from_consolidated` on the full
      panel). When given, adds reference rows for each pool in
      `reference_estimand_types` and each `pair_scope` in PAIR_SCOPES (all /
      within_study / cross_study; study = study_id of each item), with
      `pair_set` = 'own' (all qualifying pairs of this run). No half-sample CI
      (half-sampling the run's personas would halve n and change the same-N
      yardstick); relationship_fidelity instead gets an item-cluster bootstrap
      CI and `twin_percentile_in_same_n_human`.
    reference_min_overlap: Minimum reference co-respondents per item pair.
    reference_estimand_types: Pools for the reference path. Likert only by
      default: categorical / multi-select option indicators are mechanically
        dependent within a question and the reference conversion only parses
        Likert answers.
    reference_n_draws: Same-N human panels per item pair.
    reference_seed: RNG seed for the same-N draws.
    reference_common_pairs: Optional pair keys (`pair_key`) to compare arms on
      the same pairs; adds rows with `pair_set` = 'common' restricted to their
      intersection with this run's qualifying pairs.
    details: Optional dict; filled with {"reference_pairs": frame of every
      qualifying pair (item_pool, in_common_set, `reference_pair_table`
      columns)} so callers can write `structure_pairs.csv`.

  Returns:
    Tidy frame: analysis, metric, estimate, ci_low, ci_high, item_pool (and
    pair_scope / pair_set on reference rows).
  """
  est_all = (
      persona_level_frames.estimand_frame(predictions)
      if estimand is None
      else estimand
  )
  overlap = resolve_min_overlap(min_overlap, est_all["user_id"].nunique())
  out: list[dict[str, Any]] = []
  for etype in estimand_types:
    est = (
        est_all if etype is None else est_all[est_all["estimand_type"] == etype]
    )
    res = persona_level_frames.persona_half_sample_ci(
        est, lambda d: structure_stats(d, overlap, min_abs_r), cfg
    )
    for metric, (value, lo, hi) in res.items():
      ci = (math.nan, math.nan) if metric.startswith("n_") else (lo, hi)
      out.append(
          persona_level_frames.metric_row(
              ANALYSIS_STRUCTURE, metric, value, ci, item_pool=etype or "all"
          )
      )
    out.append(
        persona_level_frames.metric_row(
            ANALYSIS_STRUCTURE,
            "min_overlap",
            float(overlap),
            item_pool=etype or "all",
        )
    )
  if reference_estimand is not None:
    pair_frames: list[pd.DataFrame] = []
    for etype in reference_estimand_types:
      pairs, draws = reference_pair_table(
          est_all[est_all["estimand_type"] == etype],
          reference_estimand[reference_estimand["estimand_type"] == etype],
          min_overlap=overlap,
          reference_min_overlap=reference_min_overlap,
          n_draws=reference_n_draws,
          seed=reference_seed,
      )
      pair_sets: list[tuple[str, Optional[Collection[str]]]] = [
          (PAIR_SET_OWN, None)
      ]
      if reference_common_pairs is not None:
        pair_sets.append((PAIR_SET_COMMON, set(reference_common_pairs)))
      for set_name, keys in pair_sets:
        for scope in PAIR_SCOPES:
          stats = reference_stats_from_pairs(
              pairs, draws, min_abs_r, scope, keys, seed=reference_seed
          )
          for metric, value in stats.items():
            out.append(
                persona_level_frames.metric_row(
                    ANALYSIS_STRUCTURE,
                    metric,
                    value,
                    item_pool=etype,
                    pair_scope=scope,
                    pair_set=set_name,
                )
            )
      pairs_incl, draws_incl = reference_pair_table(
          est_all[est_all["estimand_type"] == etype],
          reference_estimand[reference_estimand["estimand_type"] == etype],
          min_overlap=overlap,
          reference_min_overlap=reference_min_overlap,
          n_draws=reference_n_draws,
          seed=reference_seed,
          include_collapsed_twin_as_zero=True,
      )
      for set_name, keys in pair_sets:
        for scope in PAIR_SCOPES:
          stats_incl = reference_stats_from_pairs(
              pairs_incl,
              draws_incl,
              min_abs_r,
              scope,
              keys,
              n_boot=0,
              seed=reference_seed,
          )
          for src_m, dst_m in (
              ("n_reference_pairs", "n_reference_pairs_incl_collapsed"),
              ("relationship_fidelity", "relationship_fidelity_incl_collapsed"),
          ):
            if src_m in stats_incl:
              out.append(
                  persona_level_frames.metric_row(
                      ANALYSIS_STRUCTURE,
                      dst_m,
                      stats_incl[src_m],
                      item_pool=etype,
                      pair_scope=scope,
                      pair_set=set_name,
                  )
              )
      in_common = (
          pairs["pair_key"].isin(set(reference_common_pairs))
          if reference_common_pairs is not None
          else pd.Series(np.nan, index=pairs.index)
      )
      pair_frames.append(pairs.assign(item_pool=etype, in_common_set=in_common))
    if details is not None and pair_frames:
      details["reference_pairs"] = pd.concat(pair_frames, ignore_index=True)
  return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Subgroups
# --------------------------------------------------------------------------


def profile_attributes_from_consolidated(
    consolidated: pd.DataFrame,
    attributes: Sequence[str] = DEFAULT_PROFILE_ATTRIBUTES,
) -> pd.DataFrame:
  """Pivots consolidated panel data (User, Data type, ...) to user attributes.

  Args:
    consolidated: Frame with columns User, Data type, Data description, Data
      point (the pipeline's Google Sheet / CSV ingestion schema).
    attributes: Profile `Data description` values to keep.

  Returns:
    Frame indexed by user_id with one column per attribute.
  """
  prof = consolidated[
      consolidated["Data type"].astype(str).str.lower() == "profile"
  ]
  prof = prof[prof["Data description"].isin(list(attributes))]
  wide = prof.pivot_table(
      index="User",
      columns="Data description",
      values="Data point",
      aggfunc="first",
  )
  wide.index.name = "user_id"
  wide.columns.name = None
  return wide


def subgroup_deviations(
    est: pd.DataFrame,
    groups: pd.Series,
    min_group_n: int = 20,
) -> pd.DataFrame:
  """Per (item, level) human and twin deviation from the item mean.

  Args:
    est: Estimand frame (estimand_id, user_id, y, f).
    groups: user_id -> attribute level.
    min_group_n: Minimum personas per (item, level).

  Returns:
    Frame: estimand_id, level, n, d_h, d_t, mae_twin.
  """
  d = est.assign(level=est["user_id"].map(groups)).dropna(subset=["level"])
  if d.empty:
    return pd.DataFrame(
        columns=["estimand_id", "level", "n", "d_h", "d_t", "mae_twin"]
    )
  d = d.assign(abs_err=(d["f"] - d["y"]).abs())
  item_mean = d.groupby("estimand_id")[["y", "f"]].transform("mean")
  d = d.assign(dy=d["y"] - item_mean["y"], df=d["f"] - item_mean["f"])
  agg = (
      d.groupby(["estimand_id", "level"])
      .agg(
          n=("user_id", "nunique"),
          d_h=("dy", "mean"),
          d_t=("df", "mean"),
          mae_twin=("abs_err", "mean"),
      )
      .reset_index()
  )
  return agg[agg["n"] >= min_group_n]


def subgroup_cells(
    est: pd.DataFrame,
    groups: pd.Series,
    min_group_n: int = 20,
    min_effect: float = 0.05,
) -> pd.DataFrame:
  """Full-sample (item, level) cells used by `subgroup_stats`.

  Keeping the cell set (and the |d_h| >= min_effect "strong" subset) fixed
  across bootstrap resamples matters: re-applying `min_group_n` on a resample
  counts duplicated personas, admits extra small, noisy cells and changes the
  statistic being bootstrapped, which pushed the old percentile CIs below
  their own point estimates.

  Args:
    est: Estimand frame.
    groups: user_id -> attribute level.
    min_group_n: Minimum distinct personas per (item, level).
    min_effect: |d_h| threshold for the strong subset.

  Returns:
    Frame: estimand_id, level, strong (bool).
  """
  dev = subgroup_deviations(est, groups, min_group_n)
  dev = dev[dev.groupby("estimand_id")["level"].transform("size") >= 2]
  return pd.DataFrame({
      "estimand_id": dev["estimand_id"].to_numpy(),
      "level": dev["level"].to_numpy(),
      "strong": (dev["d_h"].abs() >= min_effect).to_numpy(),
  })


def subgroup_stats(
    est: pd.DataFrame,
    groups: pd.Series,
    min_group_n: int = 20,
    min_effect: float = 0.05,
    cells: Optional[pd.DataFrame] = None,
) -> dict[str, float]:
  """Pooled subgroup-difference recovery statistics for one attribute.

  Args:
    est: Estimand frame (possibly a persona resample).
    groups: user_id -> attribute level.
    min_group_n: Minimum personas per (item, level) (ignored with `cells`).
    min_effect: |d_h| threshold for sign agreement (ignored with `cells`).
    cells: Optional fixed cell set from `subgroup_cells` (full sample).

  Returns:
    {metric: value}; empty when there are too few cells.
  """
  if cells is None:
    cells = subgroup_cells(est, groups, min_group_n, min_effect)
  dev = subgroup_deviations(est, groups, min_group_n=0).merge(
      cells, on=["estimand_id", "level"], how="inner"
  )
  if len(dev) < 3 or dev["d_h"].std() <= 0:
    return {}
  dh, dt = dev["d_h"].to_numpy(), dev["d_t"].to_numpy()
  strong = dev["strong"].to_numpy(dtype=bool)
  slope = float(np.polyfit(dh, dt, 1)[0])
  return {
      "corr_subgroup_deviation": (
          float(np.corrcoef(dh, dt)[0, 1]) if np.std(dt) > 0 else math.nan
      ),
      "slope_twin_on_human_deviation": slope,
      "spread_ratio_twin_over_human": float(np.std(dt) / np.std(dh)),
      "sign_agreement_strong_deviations": (
          float(np.mean(np.sign(dh[strong]) == np.sign(dt[strong])))
          if strong.any()
          else math.nan
      ),
      "n_item_levels": float(len(dev)),
      "n_strong_item_levels": float(strong.sum()),
  }


def subgroup_report(
    predictions: pd.DataFrame,
    attributes: pd.DataFrame,
    estimand_types: Sequence[Optional[str]] = (None, "likert_mean"),
    min_group_n: int = 20,
    min_effect: float = 0.05,
    cfg: persona_level_frames.BootstrapConfig = persona_level_frames.BootstrapConfig(
        num_resamples=200
    ),
    estimand: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Subgroup-difference recovery for every attribute column.

  Args:
    predictions: Raw predictions frame.
    attributes: user_id-indexed frame, one column per profile attribute.
    estimand_types: Item pools; None = all pooled.
    min_group_n: Minimum personas per (item, level).
    min_effect: |d_h| threshold for sign agreement.
    cfg: Bootstrap configuration.
    estimand: Optional precomputed `persona_level_frames.estimand_frame(
      predictions)` so callers running several analyses build it once.

  Returns:
    Tidy frame: analysis, metric, estimate, ci_low, ci_high, attribute,
    item_pool, level (for per-level MAE rows).
  """
  est_all = (
      persona_level_frames.estimand_frame(predictions)
      if estimand is None
      else estimand
  )
  out: list[dict[str, Any]] = []
  for attr in attributes.columns:
    groups = attributes[attr].dropna().astype(str)
    for etype in estimand_types:
      est = (
          est_all
          if etype is None
          else est_all[est_all["estimand_type"] == etype]
      )
      extra = {"attribute": attr, "item_pool": etype or "all"}
      cells = subgroup_cells(est, groups, min_group_n, min_effect)
      details: dict[str, tuple[str, float]] = {}
      res = persona_level_frames.persona_cluster_bootstrap_many(
          est,
          lambda d, g=groups, c=cells: subgroup_stats(
              d, g, min_group_n, min_effect, cells=c
          ),
          cfg,
          details=details,
      )
      for metric, (value, lo, hi) in res.items():
        ci = (math.nan, math.nan) if metric.startswith("n_") else (lo, hi)
        used, bias = details.get(metric, ("", math.nan))
        out.append(
            persona_level_frames.metric_row(
                ANALYSIS_SUBGROUP,
                metric,
                value,
                ci,
                level="all",
                ci_method=used,
                bootstrap_bias=bias,
                **extra,
            )
        )
      dev = subgroup_deviations(est, groups, min_group_n)
      for level, g in dev.groupby("level"):
        w = g["n"].to_numpy(dtype=float)
        out.append(
            persona_level_frames.metric_row(
                ANALYSIS_SUBGROUP,
                "twin_mae_in_level",
                float(np.average(g["mae_twin"], weights=w)),
                level=str(level),
                **extra,
            )
        )
  return pd.DataFrame(out)
