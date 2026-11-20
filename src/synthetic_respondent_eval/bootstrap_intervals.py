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

"""Bootstrap confidence intervals: percentile, basic, BC and BCa.

The digital-twin metrics are mostly smooth functions of persona-level means
(skill ratios, correlations) or plug-in functionals of a distribution (top-1
share = max of shares, entropy, Gini-Simpson). Plug-in functionals are biased
and their persona-bootstrap distribution is shifted away from the point
estimate (e.g. the bootstrap top-1 share is larger than the sample top-1 share,
because resampling adds noise and `max` is convex). Percentile intervals then
sit on one side of the estimate, sometimes excluding it entirely.

`interval(..., method="bca")` (the default) uses the bias-corrected and
accelerated interval (Efron 1987): the bias correction z0 is estimated from the
share of bootstrap draws below the estimate, the acceleration `a` from
(grouped) jackknife values. Without jackknife values it reduces to BC (a = 0).
When the bias is so large that the adjusted percentiles leave the bootstrap
support (fewer than ~1/B draws on one side of the estimate), BCa is unreliable
and the function falls back to the basic (reverse-percentile) interval
2*est - q, which reflects a constant shift. The method actually used is
returned so reports can record it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import statistics
from typing import Optional

import numpy as np

METHOD_PERCENTILE = "percentile"
METHOD_BASIC = "basic"
METHOD_BC = "bc"
METHOD_BCA = "bca"
METHODS: tuple[str, ...] = (
    METHOD_PERCENTILE,
    METHOD_BASIC,
    METHOD_BC,
    METHOD_BCA,
)

_NORMAL = statistics.NormalDist()


@dataclasses.dataclass(frozen=True)
class BootstrapConfig:
  """Canonical persona-cluster bootstrap settings for all evaluation modules.

  `baseline_skill_metrics`, `persona_level_frames`,
  `distribution_fidelity_metrics` and `slice_metrics` re-export this class;
  `research_question_metrics.BootstrapConfig` subclasses it with RQ-grading
  extras. `num_resamples` defaults to 500 everywhere (baseline_skill_metrics
  used 1000 before unification; `evaluate_predictions` and the report CLIs
  always pass the flag value explicitly, so only ad-hoc callers of the default
  are affected).

  Attributes:
    num_resamples: Number of persona-cluster bootstrap resamples (0 = off).
    seed: RNG seed for resampling and the grouped jackknife.
    confidence: Two-sided confidence level of the intervals.
    ci_method: One of METHODS ("bca" default: bias-corrected and accelerated
      with a grouped persona jackknife of `jackknife_groups` delete-groups;
      "percentile" reproduces the old CIs).
    jackknife_groups: Delete-groups of the grouped jackknife used for the BCa
      acceleration.
  """

  num_resamples: int = 500
  seed: int = 0
  confidence: float = 0.95
  ci_method: str = METHOD_BCA
  jackknife_groups: int = 20


def _quantiles(s: np.ndarray, probs: Sequence[float]) -> tuple[float, float]:
  lo, hi = np.quantile(s, list(probs))
  return float(lo), float(hi)


def acceleration(jackknife_values: Sequence[float] | np.ndarray) -> float:
  """BCa acceleration from (leave-one- or leave-group-out) jackknife values."""
  jk = np.asarray(jackknife_values, dtype=float)
  jk = jk[np.isfinite(jk)]
  if jk.size < 3:
    return 0.0
  d = jk.mean() - jk
  den = 6.0 * float(np.sum(d**2)) ** 1.5
  return float(np.sum(d**3)) / den if den > 0 else 0.0


def interval_with_method(
    boot: Sequence[float] | np.ndarray,
    estimate: float,
    confidence: float = 0.95,
    method: str = METHOD_BCA,
    jackknife: Optional[Sequence[float] | np.ndarray] = None,
    max_abs_acceleration: float = 0.1,
) -> tuple[float, float, str]:
  """Bootstrap CI for one statistic.

  Args:
    boot: Bootstrap replicates (non-finite values are ignored).
    estimate: Full-sample point estimate.
    confidence: Two-sided confidence level.
    method: One of METHODS.
    jackknife: Optional jackknife replicates for the BCa acceleration.
    max_abs_acceleration: Larger |a| is treated as unreliable (a = 0, BC).

  Returns:
    (ci_low, ci_high, method_used). NaNs if there are no finite replicates.
  """
  if method not in METHODS:
    raise ValueError(f"Unknown bootstrap CI method {method!r}; use {METHODS}")
  s = np.asarray(boot, dtype=float)
  s = s[np.isfinite(s)]
  if s.size == 0:
    return math.nan, math.nan, method
  alpha = (1.0 - confidence) / 2.0
  if method == METHOD_PERCENTILE or not np.isfinite(estimate):
    lo, hi = _quantiles(s, (alpha, 1.0 - alpha))
    return lo, hi, METHOD_PERCENTILE
  if method == METHOD_BASIC:
    qlo, qhi = _quantiles(s, (alpha, 1.0 - alpha))
    return 2.0 * estimate - qhi, 2.0 * estimate - qlo, METHOD_BASIC
  b = s.size
  if np.ptp(s) == 0.0:
    lo, hi = _quantiles(s, (alpha, 1.0 - alpha))
    return lo, hi, method
  # Mid-rank share below the estimate (ties count half): discrete statistics
  # often equal the estimate exactly in many replicates.
  share = (np.sum(s < estimate) + 0.5 * np.sum(s == estimate)) / b
  share = min(max(share, 0.5 / b), 1.0 - 0.5 / b)
  z0 = _NORMAL.inv_cdf(share)
  a = 0.0
  if method == METHOD_BCA and jackknife is not None:
    a = acceleration(jackknife)
    # For n >~ 100 units a smooth statistic has |a| ~ skew / (6 sqrt(n)), well
    # below 0.1. Larger values come from non-smooth statistics (medians over
    # questions, shares of 0/1 flags) whose jackknife is unreliable; use BC.
    if abs(a) > max_abs_acceleration:
      a = 0.0
  probs = []
  for z in (_NORMAL.inv_cdf(alpha), _NORMAL.inv_cdf(1.0 - alpha)):
    den = 1.0 - a * (z0 + z)
    if den <= 0:
      probs = []
      break
    probs.append(_NORMAL.cdf(z0 + (z0 + z) / den))
  floor = 1.0 / b
  if len(probs) != 2 or probs[0] < floor or probs[1] > 1.0 - floor:
    # Adjusted percentiles outside the bootstrap support: fall back.
    qlo, qhi = _quantiles(s, (alpha, 1.0 - alpha))
    return 2.0 * estimate - qhi, 2.0 * estimate - qlo, METHOD_BASIC
  lo, hi = _quantiles(s, probs)
  return lo, hi, method


def interval(
    boot: Sequence[float] | np.ndarray,
    estimate: float,
    confidence: float = 0.95,
    method: str = METHOD_BCA,
    jackknife: Optional[Sequence[float] | np.ndarray] = None,
) -> tuple[float, float]:
  """`interval_with_method` without the method label."""
  lo, hi, _ = interval_with_method(
      boot, estimate, confidence, method, jackknife
  )
  return lo, hi


def jackknife_groups(
    n_units: int, max_groups: int = 20, seed: int = 0
) -> list[np.ndarray]:
  """Splits unit indices 0..n-1 into <= max_groups random delete-groups."""
  if n_units <= 0:
    return []
  g = min(max_groups, n_units)
  perm = np.random.default_rng(seed).permutation(n_units)
  return [np.sort(part) for part in np.array_split(perm, g)]


def jackknife_weights(
    n_units: int, max_groups: int = 20, seed: int = 0
) -> np.ndarray:
  """G x n weight rows: ones with one delete-group zeroed per row."""
  groups = jackknife_groups(n_units, max_groups, seed)
  w = np.ones((len(groups), n_units))
  for i, idx in enumerate(groups):
    w[i, idx] = 0.0
  return w


def grouped_jackknife_values(
    units: Sequence[object],
    stat_on_units: Callable[[np.ndarray], Mapping[str, float]],
    max_groups: int = 20,
    seed: int = 0,
) -> dict[str, list[float]]:
  """Leave-group-out statistics; `stat_on_units` takes a kept-unit mask."""
  n = len(units)
  out: dict[str, list[float]] = {}
  for idx in jackknife_groups(n, max_groups, seed):
    keep = np.ones(n, dtype=bool)
    keep[idx] = False
    for k, v in stat_on_units(keep).items():
      if v is not None and np.isfinite(v):
        out.setdefault(k, []).append(float(v))
  return out
