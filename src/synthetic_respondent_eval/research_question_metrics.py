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

"""Research-question (RQ) level agreement between digital twins and humans.

Item accuracy asks "did the twin give this persona's answer?". A study is used
for decisions, though, through a handful of research questions ("Which
touchpoint
matters most to creators?", "Does copy variant 2 improve comprehension?"). This
module asks "would a researcher reading the twin panel reach the same answer to
each research question as from the human panel?".

Each RQ is described by a declarative spec (JSON) with one or more checks over
closed-ended survey items. Every check computes the same statistic twice on the
same held-out (persona, item) rows: once from the human ground truth and once
from the twin predictions, and passes if the conclusion is the same. The human
numbers are never hard-coded in the spec; they are recomputed from the data.

Spec format::

  {"specs": [{
     "study_id": "STUDY_X", "rq_id": "RQ1", "research_question": "...",
     "separability": "high" | "low",
     "not_scored_reason": null,            # set to skip (e.g. qualitative RQs)
     "checks": [ <check>, ... ]}]}

  <stat>  := {"item": <ref>, "options": [<option label>, ...]}   # share picking
                                                                  # any option
           | {"item": <ref>, "mean": true}    # mean polarity rank (Likert)
  <ref>   := exact `data_description` or a prefix unique within the study.

  Checks:
    {"type": "top_k_overlap", "item": <ref>, "k": 1, "min_overlap": 1,
     "exclude_options": [...]}           # top-k option sets overlap enough
    {"type": "threshold", "stat": <stat>, "threshold": 0.5}
                                         # same side of the threshold
    {"type": "order", "stat_a": <stat>, "stat_b": <stat>}
                                         # sign(a - b) identical
    {"type": "rank_corr", "item": <ref>, "min_tau": 0.6,
     "exclude_options": [...]}           # Kendall tau of option shares
    {"type": "segment_order", "stat": <stat>,
     "segment": {"item": <ref>, "study_id": "Profile" (optional),
                 "group_a": [<option>...], "group_b": [<option>...]}}
                                         # sign(stat|A - stat|B) identical;
                                         # membership from human answers.
    {"type": "diff_threshold", "stat_a": <stat>, "stat_b": <stat>,
     "threshold": 0.15}                  # same side of (a - b) >= threshold
    {"type": "diff_threshold", "stat": <stat>, "segment": <segment>,
     "threshold": 0.10}                  # same side of (stat|A - stat|B) >= t
    {"type": "in_band", "stat": <stat>, "band": [lo, hi]}
                                         # both inside / both outside [lo, hi]
    {"type": "in_band", "stat": <stat>, "tolerance": 0.4}
                                         # |cand - ref| <= tolerance (the
                                         # band is centred on the reference
                                         # value, so no human number is
                                         # hard-coded in the spec)
    {"type": "cross_item_rank_corr", "stats": [<stat>, <stat>, ...],
     "min_tau": 0.6}                     # Kendall tau between the vectors of
                                         # stats (e.g. Likert means of several
                                         # items) >= min_tau
    {"type": "diff_of_diffs", "stat_a": <stat>, "stat_b": <stat>,
     "segment": <segment>, "threshold": null}
                                         # (a|A - b|A) - (a|B - b|B); sign
                                         # identical, or same side of the
                                         # threshold when one is given
    {"type": "diff_of_diffs", "stat_a": ..., "stat_b": ..., "stat_c": ...,
     "stat_d": ..., "threshold": null}   # (a - b) - (c - d), no segment

  `<segment>` is the `segment` object of `segment_order`. There is no limit on
  the number of checks per RQ; an RQ passes only if every check passes, unless
  the spec sets `"min_checks_pass": k` (match rules such as "pass if >= 3 of 4
  concepts match"), in which case k passing checks suffice (also inside the
  bootstrap).

Uncertainty: a persona-cluster bootstrap gives (a) `twin_boot_pass_rate`, the
share of resamples in which the twin panel reaches the human panel's conclusion
on the same resampled personas, and (b) `human_ceiling`, the share of resamples
in which a resampled *human* panel reaches the full human panel's conclusion. A
low ceiling flags RQs whose human answer is itself not robust (near ties).
The human panel (and so the human conclusion and ceiling) never depends on the
twin: personas whose twin answer is dropped or unparseable stay on the human
side. Pass `human_ceiling_ref` to normalize every arm of a cohort by one
reference ceiling.
(c) `twin_boot_pass_rate_fixed_ref` compares each resampled twin panel with the
*full-panel* human conclusion instead. Its semantics match the forecaster's
`forecast_pass_rate` (share of draws reaching the fixed human conclusion), so
use it when twin and forecaster probabilities must be on the same footing
(direct_decision_forecaster: draws = model samples; twins: draws = persona
resamples).

Checks are decided from option-share distributions (`ShareDistribution`,
`check_conclusion`, `check_passes`), so the same logic scores answer rows here
and model-forecast distributions in direct_decision_forecaster.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import json
import re
from typing import Any, Optional, cast

import numpy as np
import pandas as pd

from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import rank_stats
from synthetic_respondent_eval import viability_taxonomy

# Question-type strings come from viability_taxonomy; aliases keep
# `rqm.LIKERT` etc. importable.
LIKERT = viability_taxonomy.LIKERT
CATEGORICAL = viability_taxonomy.CATEGORICAL
MULTI_SELECT = viability_taxonomy.MULTI_SELECT
CLOSED_TYPES = viability_taxonomy.CLOSED_TYPES

HUMAN = "human"
TWIN = "twin"

CHECK_TYPES: tuple[str, ...] = (
    "top_k",
    "top_k_overlap",
    "threshold",
    "order",
    "rank_corr",
    "segment_order",
    "diff_threshold",
    "in_band",
    "cross_item_rank_corr",
    "diff_of_diffs",
)
_SEGMENTED_TYPES: tuple[str, ...] = (
    "segment_order",
    "diff_threshold",
    "diff_of_diffs",
    "threshold",
)
_RANK_TYPES: tuple[str, ...] = ("rank_corr", "cross_item_rank_corr")

SAMPLING_RISK_LOW_STABILITY = "LOW_SAMPLE_STABILITY"
SAMPLING_RISK_NONE = "NONE"

STAKES_WEIGHT_BY_LEVEL: dict[str, float] = {
    "p0_high": 9.0,
    "p0": 9.0,
    "high": 9.0,
    "p1_medium": 3.0,
    "p1": 3.0,
    "medium": 3.0,
    "p2_low": 1.0,
    "p2": 1.0,
    "low": 1.0,
}

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "iteration_id",
    "user_id",
    "study_id",
    "data_description",
    "question_type",
    "ground_truth_point",
    "predicted_response_text",
)


class SpecError(ValueError):
  """Raised when an RQ spec cannot be resolved against the data."""


def resolve_stakes(
    spec: Mapping[str, Any],
    stakes_lookup: Optional[Mapping[tuple[str, str], tuple[str, float]]] = None,
) -> tuple[str, float]:
  """Resolves `(stakes_level, stakes_weight)` for an RQ spec (`P0=9, P1=3, P2=1`)."""
  sid = str(spec.get("study_id", ""))
  rid = str(spec.get("rq_id", ""))
  if stakes_lookup and (sid, rid) in stakes_lookup:
    return stakes_lookup[(sid, rid)]
  raw_level = (
      str(spec.get("stakes") or spec.get("stakes_level") or "p2_low")
      .strip()
      .lower()
  )
  raw_weight = spec.get("stakes_weight")
  if raw_weight is not None:
    return raw_level, float(raw_weight)
  return raw_level, STAKES_WEIGHT_BY_LEVEL.get(raw_level, 1.0)


@dataclasses.dataclass(frozen=True)
class BootstrapConfig(bootstrap_intervals.BootstrapConfig):
  """Canonical bootstrap settings plus RQ-grading extras.

  Inherits `num_resamples` (500), `seed`, `confidence`, `ci_method` and
  `jackknife_groups` from `bootstrap_intervals.BootstrapConfig`; only
  `num_resamples` and `seed` drive the RQ bootstrap (pass rates need no CI
  method), the rest is carried so one config can be shared across modules.
  """

  conclusive_threshold: float = 0.0
  sampling_risk_ceiling_threshold: float = 0.80
  # RQs whose smallest check has fewer paired personas than this are reported
  # as `not_scored` (`insufficient_personas`) instead of being graded on a
  # handful of respondents (e.g. interview RQs coded on 2-4 personas).
  min_personas: int = 0


def grade_check_conclusion(
    check: Mapping[str, Any],
    concl: Any,
    val: float = float("nan"),
    *,
    is_candidate: bool = False,
    passed: Optional[bool] = None,
) -> str:
  """Grades a single check conclusion as `TRUE`, `FALSE`, or `INCONCLUSIVE`.

  Hypotheses grade `TRUE` or
  `FALSE` directly on the observed panel point estimate. `INCONCLUSIVE` is
  strictly reserved for exceptional cases where the check rule cannot be
  resolved (e.g., all item responses missing or an exact tie `stat_a ==
  stat_b`).

  Args:
    check: Check spec dict.
    concl: Conclusion returned by `check_conclusion`.
    val: Headline numeric value returned by `check_conclusion`.
    is_candidate: Whether grading the synthetic/candidate panel on a relative
      check (`top_k_overlap` without `target_option`, `rank_corr`, etc.).
    passed: Whether `check_passes` succeeded when `is_candidate` is True.

  Returns:
    One of `'TRUE'`, `'FALSE'`, or `'INCONCLUSIVE'`.
  """
  ctype = check["type"]
  if concl is None:
    return "INCONCLUSIVE"
  if ctype in ("threshold", "diff_threshold"):
    return "TRUE" if bool(concl) else "FALSE"
  if ctype == "in_band" and "band" in check:
    return "TRUE" if bool(concl) else "FALSE"
  if ctype == "diff_of_diffs" and check.get("threshold") is not None:
    return "TRUE" if bool(concl) else "FALSE"
  if ctype in ("order", "segment_order") or (
      ctype == "diff_of_diffs" and check.get("threshold") is None
  ):
    if int(concl) == 0:
      return "INCONCLUSIVE"
    return "TRUE" if int(concl) > 0 else "FALSE"
  if ctype in ("top_k", "top_k_overlap") and "target_option" in check:
    return "TRUE" if bool(concl) else "FALSE"
  # Relative / set-overlap checks without a single-option boolean predicate:
  if ctype in ("top_k", "top_k_overlap"):
    if not concl or np.isnan(val):
      return "INCONCLUSIVE"
    if is_candidate and passed is not None:
      return "TRUE" if passed else "FALSE"
    return "TRUE"
  if ctype in _RANK_TYPES:
    if isinstance(concl, np.ndarray) and (
        concl.size == 0 or np.isnan(concl).all()
    ):
      return "INCONCLUSIVE"
    if is_candidate and passed is not None:
      return "TRUE" if passed else "FALSE"
    return "TRUE"
  if ctype == "in_band":
    if np.isnan(val):
      return "INCONCLUSIVE"
    if is_candidate and passed is not None:
      return "TRUE" if passed else "FALSE"
    return "TRUE"
  return "TRUE" if bool(concl) else "FALSE"


def grade_rq_conclusion(
    check_grades: Sequence[str], min_checks_pass: int
) -> str:
  """Grades an RQ (`k_of_m` compound rule) from its check grades."""
  if not check_grades:
    return "INCONCLUSIVE"
  n_true = sum(1 for g in check_grades if g == "TRUE")
  n_inc = sum(1 for g in check_grades if g == "INCONCLUSIVE")
  if n_true >= min_checks_pass:
    return "TRUE"
  if n_true + n_inc < min_checks_pass:
    return "FALSE"
  return "INCONCLUSIVE"


ERROR_DIRECTIONAL_REVERSAL = "DIRECTIONAL_REVERSAL"
ERROR_MODE_MISMATCH = "MODE_MISMATCH"
ERROR_THRESHOLD_MISS = "THRESHOLD_MISS"
ERROR_CHECK_MISS_SAME_VERDICT = "CHECK_MISS_SAME_VERDICT"
_SIGNED_CHECK_TYPES = ("order", "segment_order", "diff_of_diffs")
_MODE_CHECK_TYPES = ("top_k", "top_k_overlap")


def subtype_conclusive_fail(
    human_verdict: str,
    twin_verdict: str,
    failing_checks: Sequence[tuple[str, bool]],
) -> str:
  """Error type of a FAIL where both panels reached a conclusion.

  Precedence: both panels give the same verdict on the hypothesis but a check
  rule still misses (`CHECK_MISS_SAME_VERDICT`); a sign flip on a signed check
  (`DIRECTIONAL_REVERSAL`); a different modal / top-k option set
  (`MODE_MISMATCH`); otherwise a threshold / band / rank-correlation miss
  (`THRESHOLD_MISS`).

  Args:
    human_verdict: RQ- or check-level human verdict (`TRUE` / `FALSE`).
    twin_verdict: Twin verdict (`TRUE` / `FALSE`).
    failing_checks: `(check_type, sign_flip)` of every failing check.

  Returns:
    One of the `ERROR_*` constants above.
  """
  if human_verdict in ("TRUE", "FALSE") and human_verdict == twin_verdict:
    return ERROR_CHECK_MISS_SAME_VERDICT
  if any(t in _SIGNED_CHECK_TYPES and flip for t, flip in failing_checks):
    return ERROR_DIRECTIONAL_REVERSAL
  if any(t in _MODE_CHECK_TYPES for t, _ in failing_checks):
    return ERROR_MODE_MISMATCH
  return ERROR_THRESHOLD_MISS


def _check_failure(
    check: Mapping[str, Any], result: Mapping[str, Any]
) -> tuple[str, bool]:
  """`(check_type, sign_flip)` of a check result (sign flip: opposite grades)."""
  hg, tg = str(result.get("human_grade", "")), str(result.get("twin_grade", ""))
  flip = hg in ("TRUE", "FALSE") and tg in ("TRUE", "FALSE") and hg != tg
  return str(check["type"]), flip


def classify_three_state_outcome(
    point_pass: bool,
    human_ceiling: float,
    twin_self_stability: float,
    *,
    conclusive_threshold: float = 0.0,
    separability: str = "high",
    human_grade: Optional[str] = None,
    twin_grade: Optional[str] = None,
    sampling_risk_ceiling_threshold: float = 0.80,
    failing_checks: Optional[Sequence[tuple[str, bool]]] = None,
) -> dict[str, Any]:
  """Classifies an RQ or check under hypothesis grading and decision parity.

  By default (`conclusive_threshold <= 0.0`
  Step D), hypotheses grade `TRUE` or `FALSE` directly on the observed panel
  point estimate (`human_grade`, `twin_grade`), reserving `INCONCLUSIVE`
  strictly for missing data or exact mathematical ties (`stat_a == stat_b`).
  Bootstrap stability (`human_ceiling`) is surfaced alongside as
  `sampling_risk_caveat` without penalizing low-N studies. When
  `conclusive_threshold > 0.0` is explicitly supplied, legacy bootstrap-ceiling
  gating is used.

  Args:
    point_pass: Whether the full-sample twin conclusion matches the human's.
    human_ceiling: Bootstrap stability of the human conclusion in [0, 1].
    twin_self_stability: Bootstrap stability of the twin conclusion in [0, 1].
    conclusive_threshold: Minimum bootstrap stability for legacy gating (default
      0.0 = direct point-estimate grading).
    separability: Spec separability tag ('high' or 'low').
    human_grade: Direct point-estimate grade on human panel ('TRUE', 'FALSE', or
      'INCONCLUSIVE').
    twin_grade: Direct point-estimate grade on twin panel ('TRUE', 'FALSE', or
      'INCONCLUSIVE').
    sampling_risk_ceiling_threshold: Threshold below which `human_ceiling`
      triggers a `LOW_SAMPLE_STABILITY` caveat (default 0.80).
    failing_checks: Optional `(check_type, sign_flip)` of the failing checks.
      When given, a conclusive FAIL is sub-typed (see `subtype_conclusive_fail`)
      instead of always being labelled `DIRECTIONAL_REVERSAL`.

  Returns:
    Dict with `human_state`, `twin_state`, `human_verdict`, `twin_verdict`,
    `decision_parity`, `sampling_risk_caveat`, `three_state_pass`,
    `parity_outcome`, and `error_type`.
  """
  low_stability = (
      not np.isnan(human_ceiling)
      and human_ceiling < sampling_risk_ceiling_threshold
  ) or (np.isnan(human_ceiling) and separability != "high")
  sampling_risk_caveat = (
      SAMPLING_RISK_LOW_STABILITY if low_stability else SAMPLING_RISK_NONE
  )

  if conclusive_threshold > 0.0:
    if np.isnan(human_ceiling):
      human_conclusive = separability == "high"
    else:
      human_conclusive = bool(human_ceiling >= conclusive_threshold)

    if np.isnan(twin_self_stability):
      twin_conclusive = True
    else:
      twin_conclusive = bool(twin_self_stability >= conclusive_threshold)

    human_verdict = (
        (human_grade if human_grade in ("TRUE", "FALSE") else "TRUE")
        if human_conclusive
        else "INCONCLUSIVE"
    )
    if not twin_conclusive:
      twin_verdict = "INCONCLUSIVE"
    elif twin_grade in ("TRUE", "FALSE"):
      twin_verdict = twin_grade
    else:
      twin_verdict = "TRUE" if point_pass else "FALSE"
  else:
    human_conclusive = human_grade != "INCONCLUSIVE"
    twin_conclusive = twin_grade != "INCONCLUSIVE"
    human_verdict = (
        human_grade
        if human_grade in ("TRUE", "FALSE", "INCONCLUSIVE")
        else ("TRUE" if human_conclusive else "INCONCLUSIVE")
    )
    if not twin_conclusive:
      twin_verdict = "INCONCLUSIVE"
    elif twin_grade in ("TRUE", "FALSE"):
      twin_verdict = twin_grade
    else:
      twin_verdict = "TRUE" if point_pass else "FALSE"

  human_state = "CONCLUSIVE" if human_conclusive else "INCONCLUSIVE"
  twin_state = "CONCLUSIVE" if twin_conclusive else "INCONCLUSIVE"

  if human_conclusive and twin_conclusive and point_pass:
    three_state_pass = True
    parity_outcome = "PASS"
    decision_parity = "PASS"
    error_type = "NONE"
  elif human_conclusive and twin_conclusive and not point_pass:
    three_state_pass = False
    parity_outcome = "FAIL"
    decision_parity = "FAIL"
    error_type = (
        subtype_conclusive_fail(human_verdict, twin_verdict, failing_checks)
        if failing_checks is not None
        else ERROR_DIRECTIONAL_REVERSAL
    )
  elif human_conclusive and not twin_conclusive:
    three_state_pass = False
    parity_outcome = "FAIL"
    decision_parity = "FAIL"
    error_type = "MISSED_SIGNAL"
  elif not human_conclusive and not twin_conclusive:
    three_state_pass = True
    parity_outcome = "DIAGNOSTIC_INCONCLUSIVE_HUMAN"
    decision_parity = "INCONCLUSIVE"
    error_type = "MATCHED_INCONCLUSIVE"
  else:
    three_state_pass = False
    parity_outcome = "DIAGNOSTIC_INCONCLUSIVE_HUMAN"
    decision_parity = "INCONCLUSIVE"
    error_type = "FALSE_CERTAINTY"

  return {
      "human_state": human_state,
      "twin_state": twin_state,
      "human_verdict": human_verdict,
      "twin_verdict": twin_verdict,
      "decision_parity": decision_parity,
      "sampling_risk_caveat": sampling_risk_caveat,
      "three_state_pass": three_state_pass,
      "parity_outcome": parity_outcome,
      "error_type": error_type,
  }


def _norm(text: str) -> str:
  text = str(text).lower().replace("\u2019", "'").replace("\u2018", "'")
  text = re.sub(r"[^\w%+<>/']+", " ", text)
  return re.sub(r"\s+", " ", text).strip()


def item_options(data_description: str) -> list[str]:
  """Returns the discrete options listed in an item description."""
  return [
      discrete_option_matcher.strip_option_prefix(o).strip()
      for o in discrete_option_matcher.extract_discrete_options(
          data_description
      )
  ]


def parse_selection(
    text: Any, options: Sequence[str], question_type: str
) -> Optional[frozenset[int]]:
  """Maps a response to the set of selected option indices, or None.

  Multi-select responses are matched by option-text containment (longest option
  first, matched spans masked) so that both "; " and ", " delimited answers work
  even when option labels themselves contain commas.

  Args:
    text: The raw response text.
    options: Canonical option labels of the item.
    question_type: One of CLOSED_TYPES.

  Returns:
    Frozen set of 0-based option indices, or None when nothing could be matched.
  """
  if text is None or not options:
    return None
  if isinstance(text, float) and np.isnan(text):
    return None
  if isinstance(text, (list, tuple, np.ndarray)):
    text = "; ".join(str(t) for t in text)
  text = str(text).strip()
  if not text:
    return None
  if question_type != MULTI_SELECT:
    idx = discrete_option_matcher.match_option_raw_index(text, options)
    if idx is None:
      norm_text = _norm(text)
      hits = [i for i, o in enumerate(options) if _norm(o) == norm_text]
      idx = hits[0] if hits else None
    return None if idx is None else frozenset([idx])

  padded = f" {_norm(text)} "
  selected = set()
  order = sorted(range(len(options)), key=lambda i: -len(_norm(options[i])))
  for i in order:
    needle = _norm(options[i])
    if not needle:
      continue
    token = f" {needle} "
    if token in padded:
      selected.add(i)
      padded = padded.replace(token, " | ")
  if not selected:
    for part in re.split(r"[;\n]+", text):
      idx = discrete_option_matcher.match_option_raw_index(part, options)
      if idx is not None:
        selected.add(idx)
  return frozenset(selected) if selected else None


def prepare_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
  """Keeps closed-ended rows, one prediction per (persona, item).

  Monte Carlo iterations re-split the same items, so a (persona, item) pair can
  be held out more than once; the earliest non-dropped iteration is kept so
  that every persona contributes once per item.

  A (persona, item) pair whose twin prediction is dropped in every iteration
  is kept with an empty `predicted_response_text`: its human answer still
  belongs to the human panel (conclusion and ceiling), only the twin side
  treats it as missing. Dropping the whole row made the human panel, and
  hence the human ceiling, depend on the arm's twin failures (F8).

  Args:
    predictions: The pipeline's all_predictions frame.

  Returns:
    Deduplicated closed-ended predictions.
  """
  missing = [c for c in _REQUIRED_COLUMNS if c not in predictions.columns]
  if missing:
    raise ValueError(f"Predictions frame is missing columns: {missing}")
  df = predictions[predictions["question_type"].isin(CLOSED_TYPES)].reset_index(
      drop=True
  )
  if "is_dropped" in df.columns:
    dropped = df["is_dropped"].fillna(False).astype(bool)
  else:
    dropped = pd.Series(False, index=df.index)
  df = df.assign(_twin_dropped=dropped.to_numpy())
  # Prefer a non-dropped iteration, then the earliest one.
  df = df.sort_values(["_twin_dropped", "iteration_id"], kind="stable")
  df = df.drop_duplicates(
      ["user_id", "study_id", "data_description"], keep="first"
  )
  df = df.sort_index(kind="stable").sort_values("iteration_id", kind="stable")
  df["predicted_response_text"] = df["predicted_response_text"].astype(object)
  df.loc[df["_twin_dropped"], "predicted_response_text"] = None
  return df.drop(columns="_twin_dropped").reset_index(drop=True)


def resolve_item(descriptions: Sequence[str], ref: str) -> str:
  """Resolves an item reference (exact text, coded:s:rq:var, or unique prefix)."""
  if ref in descriptions:
    return ref
  if ref.startswith("coded:") or ref.startswith("coded/"):
    parts = re.split(r"[:/]", ref[6:])
    if len(parts) >= 3:
      needle = f"Coded label {parts[0]}/{parts[1]}/{parts[2]}."
      coded_hits = sorted({d for d in descriptions if needle in d})
      if len(coded_hits) == 1:
        return coded_hits[0]
  hits = sorted({d for d in descriptions if d.startswith(ref)})
  if len(hits) == 1:
    return hits[0]
  if not hits:
    norm_ref = _norm(ref)
    hits = sorted({d for d in descriptions if _norm(d).startswith(norm_ref)})
    if len(hits) == 1:
      return hits[0]
  if not hits:
    norm_ref = _norm(ref)
    hits = sorted({
        d
        for d in descriptions
        if _norm(re.sub(r"^\[(?:single|multiple)\]\s*", "", d)).startswith(
            norm_ref
        )
    })
    if len(hits) == 1:
      return hits[0]
  raise SpecError(
      f"Item reference matched {len(hits)} items (need exactly 1):"
      f" {ref[:120]!r}"
  )


def resolve_options(options: Sequence[str], labels: Sequence[str]) -> list[int]:
  """Maps option labels from a spec to option indices of an item."""
  out = []
  for label in labels:
    idx = discrete_option_matcher.match_option_raw_index(label, options)
    if idx is None:
      norm_label = _norm(label)
      hits = [i for i, o in enumerate(options) if _norm(o) == norm_label]
      if not hits:
        hits = [
            i for i, o in enumerate(options) if _norm(o).startswith(norm_label)
        ]
      if len(hits) != 1:
        raise SpecError(
            f"Option {label!r} not found (or ambiguous) among {list(options)}"
        )
      idx = hits[0]
    out.append(idx)
  return out


@dataclasses.dataclass
class _Item:
  """Parsed human/twin selections for one item on its held-out personas."""

  description: str
  question_type: str
  options: list[str]
  user_ids: np.ndarray  # str, length n
  human: np.ndarray  # bool (n, K)
  twin: np.ndarray  # bool (n, K)
  polarity: np.ndarray  # float (K,), Likert polarity rank, nan if n/a
  # Per-respondent mean polarity rank (nan when no ranked option selected).
  # Precomputed once so bootstrap resamples never recompute it.
  human_polarity: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0)
  )
  twin_polarity: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0)
  )
  # bool (n,): True where the twin answer parsed. Rows whose twin answer is
  # missing (dropped / unparseable) stay in the human panel (all-False twin
  # row) and get zero weight on the twin side only.
  twin_valid: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0, dtype=bool)
  )

  def __post_init__(self):
    if len(self.twin_valid) != len(self.user_ids):
      self.twin_valid = np.ones(len(self.user_ids), dtype=bool)

  @property
  def n_paired(self) -> int:
    """Personas whose human and twin answers both parse."""
    return int(np.asarray(self.twin_valid, dtype=bool).sum())

  def set_twin(self, twin: np.ndarray) -> None:
    """Replaces the twin matrix (all rows valid) and its polarity cache."""
    self.twin = twin
    self.twin_valid = np.ones(twin.shape[0], dtype=bool)
    self.twin_polarity = respondent_polarity(twin, self.polarity)


def respondent_polarity(
    matrix: np.ndarray,
    polarity: np.ndarray,
    excluded: Sequence[int] = (),
) -> np.ndarray:
  """Mean polarity rank per respondent row (nan if no ranked option selected).

  Vectorized and warning-free: rows that only select unranked options (e.g.
  "Not expressed", "Other") or excluded options yield nan instead of raising
  `RuntimeWarning: Mean of empty slice`.

  Args:
    matrix: bool (n, K) selection matrix.
    polarity: float (K,) polarity rank per option (nan if unranked).
    excluded: Option indices to ignore.

  Returns:
    float (n,) per-respondent mean polarity.
  """
  if matrix.size == 0:
    return np.zeros(matrix.shape[0], dtype=float)
  pol = np.array(polarity, dtype=float)
  if excluded:
    pol = pol.copy()
    pol[list(excluded)] = np.nan
  ranked = matrix & ~np.isnan(pol)[None, :]
  counts = ranked.sum(axis=1)
  sums = (ranked * np.nan_to_num(pol)[None, :]).sum(axis=1)
  out = np.full(matrix.shape[0], np.nan, dtype=float)
  nz = counts > 0
  out[nz] = sums[nz] / counts[nz]
  return out


def _polarity(options: Sequence[str]) -> np.ndarray:
  out = np.full(len(options), np.nan)
  for i, o in enumerate(options):
    rank = discrete_option_matcher.match_option_index(o, options)
    if rank is not None:
      out[i] = float(rank)
  return out


def option_polarity(options: Sequence[str]) -> np.ndarray:
  """Likert polarity rank per option (nan where not applicable)."""
  return _polarity(options)


def build_item(rows: pd.DataFrame, description: str) -> _Item:
  """Parses all rows of one item; keeps every row whose human answer parses.

  The human panel never depends on the twin: a row whose twin answer is
  missing or unparseable is kept with an all-False twin row and
  `twin_valid=False` (the twin side gives it zero weight).

  Args:
    rows: Prepared prediction rows of one item.
    description: The item's data_description.

  Returns:
    The parsed item.
  """
  qtype = str(rows["question_type"].iloc[0])
  options = item_options(description)
  if not options:
    for opt_col in ("options", "Options"):
      if opt_col in rows.columns:
        for cell in rows[opt_col]:
          parsed = discrete_option_matcher.parse_options_value(cell)
          if parsed:
            options = [
                discrete_option_matcher.strip_option_prefix(o).strip()
                for o in parsed
            ]
            break
      if options:
        break
  if not options:
    raise SpecError(
        f"No options could be extracted from: {description[:120]!r}"
    )
  users, human, twin, twin_valid = [], [], [], []
  for uid, gt, pred in zip(
      rows["user_id"],
      rows["ground_truth_point"],
      rows["predicted_response_text"],
  ):
    h = parse_selection(gt, options, qtype)
    if h is None:
      continue
    t = parse_selection(pred, options, qtype)
    users.append(str(uid))
    human.append([i in h for i in range(len(options))])
    twin.append([t is not None and i in t for i in range(len(options))])
    twin_valid.append(t is not None)
  k = len(options)
  pol = _polarity(options)
  human_m = np.array(human, dtype=bool).reshape(-1, k)
  twin_m = np.array(twin, dtype=bool).reshape(-1, k)
  return _Item(
      description=description,
      question_type=qtype,
      options=options,
      user_ids=np.array(users, dtype=object),
      human=human_m,
      twin=twin_m,
      polarity=pol,
      human_polarity=respondent_polarity(human_m, pol),
      twin_polarity=respondent_polarity(twin_m, pol),
      twin_valid=np.array(twin_valid, dtype=bool),
  )


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
  total = float(weights.sum())
  if total <= 0:
    return float("nan")
  return float((values * weights).sum() / total)


_kendall_tau = rank_stats.kendall_tau


# ---- check logic on option-share distributions --------------------------------
#
# Every check is decided from option-share distributions only, so the same code
# scores (a) human or twin answer rows (StudyEvaluator) and (b) forecast
# distributions emitted directly by a model (direct_decision_forecaster).

SEGMENT_A = "a"
SEGMENT_B = "b"


@dataclasses.dataclass(frozen=True)
class ShareDistribution:
  """Option-share view of one item for one side (and optional segment group).

  Attributes:
    options: Canonical option labels of the item.
    question_type: One of CLOSED_TYPES.
    shares: (K,) share of respondents selecting each option. For single-select
      items the shares sum to 1; for multi-select items each is in [0, 1].
    polarity: (K,) Likert polarity rank per option (nan if not applicable).
    union_share_fn: Optional exact share selecting any of several options
      (needed for multi-select unions, which marginals cannot determine). Takes
      `(option_indices, excluded_indices)`; respondents who selected only
      excluded options are dropped from the denominator.
    mean_polarity_fn: Optional exact mean polarity rank (row-level answers).
      Takes `excluded_indices`.
  """

  options: Sequence[str]
  question_type: str
  shares: np.ndarray
  polarity: np.ndarray
  union_share_fn: Optional[Callable[[Sequence[int], Sequence[int]], float]] = (
      None
  )
  mean_polarity_fn: Optional[Callable[[Sequence[int]], float]] = None


# (item reference, segment group or None) -> distribution.
DistributionFn = Callable[[str, Optional[str]], ShareDistribution]


def _excluded_indices(
    spec: Mapping[str, Any], options: Sequence[str]
) -> list[int]:
  """Option indices named by `exclude_options` (empty when absent)."""
  labels = spec.get("exclude_options") or ()
  return sorted(set(resolve_options(options, labels))) if labels else []


def stat_from_distribution(
    stat: Mapping[str, Any], dist: ShareDistribution
) -> float:
  """Computes a <stat> (see module docstring) from an option distribution.

  `exclude_options` inside the stat removes those options (and, for the
  denominator, respondents who selected nothing else) before computing the
  share or mean, mirroring `exclude_options` on `top_k` checks.
  """
  excluded = _excluded_indices(stat, dist.options)
  keep = [i for i in range(len(dist.options)) if i not in excluded]
  if stat.get("mean"):
    pol = np.array(dist.polarity, dtype=float)
    if excluded:
      pol = pol.copy()
      pol[excluded] = np.nan
    if np.isnan(pol).all():
      raise SpecError(f"Item has no Likert polarity: {list(dist.options)}")
    if dist.mean_polarity_fn is not None:
      raw_mean = dist.mean_polarity_fn(excluded)
    elif dist.question_type == MULTI_SELECT:
      raise SpecError("Mean polarity of a multi-select item needs row data.")
    else:
      ok = ~np.isnan(pol)
      raw_mean = _weighted_mean(pol[ok], dist.shares[ok])
    if stat.get("normalized") or stat.get("scale") == "unit":
      ok = ~np.isnan(pol)
      lo = float(np.min(pol[ok]))
      hi = float(np.max(pol[ok]))
      return (raw_mean - lo) / (hi - lo) if hi > lo else 0.0
    return raw_mean
  idxs = sorted(set(resolve_options(dist.options, stat["options"])))
  bad = [i for i in idxs if i in excluded]
  if bad:
    raise SpecError(
        f"Stat options {[dist.options[i] for i in bad]} are also in"
        " exclude_options."
    )
  if dist.union_share_fn is not None:
    return dist.union_share_fn(idxs, excluded)
  if dist.question_type != MULTI_SELECT:
    num = float(dist.shares[idxs].sum())
    if not excluded:
      return num
    denom = float(dist.shares[keep].sum())
    return num / denom if denom > 0 else float("nan")
  if len(idxs) == 1 and not excluded:
    return float(dist.shares[idxs[0]])
  raise SpecError(
      "Share selecting any of several multi-select options (or a share with"
      " exclude_options) needs the joint distribution, which option marginals"
      " do not determine."
  )


def _sign(x: float) -> Optional[int]:
  """Sign of a difference; None when undefined (e.g.

  an empty resample group).
  """
  return None if np.isnan(x) else int(np.sign(x))


def check_conclusion(
    check: Mapping[str, Any],
    dist_fn: DistributionFn,
    corr_fn: Optional[Callable[[Mapping[str, Any]], float]] = None,
) -> tuple[Any, float]:
  """Returns (conclusion, headline value) of a check from distributions."""
  ctype = check["type"]
  if ctype in ("top_k", "top_k_overlap", "rank_corr"):
    dist = dist_fn(check["item"], None)
    excluded = set(
        resolve_options(dist.options, check.get("exclude_options", ()))
    )
    keep = [i for i in range(len(dist.options)) if i not in excluded]
    shares = np.array([float(dist.shares[i]) for i in keep])
    if ctype == "rank_corr":
      return shares, float("nan")
    k = int(check.get("k", 1))
    if "target_option" in check:
      target_idx = resolve_options(dist.options, [check["target_option"]])[0]
      if target_idx in excluded:
        raise SpecError(
            f"target_option {check['target_option']!r} is in exclude_options."
        )
      if not keep or np.isnan(shares).all():
        return None, float("nan")
      t_share = float(dist.shares[target_idx])
      if np.isnan(t_share):
        return None, float("nan")
      n_gt = sum(1 for s in shares if s > t_share + 1e-12)
      n_ge = sum(1 for s in shares if s >= t_share - 1e-12)
      if n_ge <= k:
        return True, t_share
      if n_gt >= k:
        return False, t_share
      return None, t_share
    order = sorted(range(len(keep)), key=lambda j: (-shares[j], j))[:k]
    top = frozenset(keep[j] for j in order)
    return top, float(shares[order[0]]) if order else float("nan")
  if ctype == "threshold":
    if "segment" in check:
      v = _stat_value(
          check["stat"], dist_fn, SEGMENT_A, corr_fn=corr_fn
      ) - _stat_value(check["stat"], dist_fn, SEGMENT_B, corr_fn=corr_fn)
    elif "stat_a" in check and "stat_b" in check:
      v = _stat_value(check["stat_a"], dist_fn, corr_fn=corr_fn) - _stat_value(
          check["stat_b"], dist_fn, corr_fn=corr_fn
      )
    else:
      v = _stat_value(check["stat"], dist_fn, corr_fn=corr_fn)
    if np.isnan(v):
      return None, float("nan")
    thr = float(check["threshold"])
    op = str(check.get("operator", ">=")).strip()
    if op == ">":
      return bool(v > thr), v
    if op == "<=":
      return bool(v <= thr), v
    if op == "<":
      return bool(v < thr), v
    return bool(v >= thr), v
  if ctype == "order":
    a = _stat_value(check["stat_a"], dist_fn, corr_fn=corr_fn)
    b = _stat_value(check["stat_b"], dist_fn, corr_fn=corr_fn)
    return _sign(a - b), a - b
  if ctype == "segment_order":
    a = _stat_value(check["stat"], dist_fn, SEGMENT_A, corr_fn=corr_fn)
    b = _stat_value(check["stat"], dist_fn, SEGMENT_B, corr_fn=corr_fn)
    return _sign(a - b), a - b
  if ctype == "diff_threshold":
    if "segment" in check:
      a = _stat_value(check["stat"], dist_fn, SEGMENT_A, corr_fn=corr_fn)
      b = _stat_value(check["stat"], dist_fn, SEGMENT_B, corr_fn=corr_fn)
    else:
      a = _stat_value(check["stat_a"], dist_fn, corr_fn=corr_fn)
      b = _stat_value(check["stat_b"], dist_fn, corr_fn=corr_fn)
    d = a - b
    return (None if np.isnan(d) else bool(d >= float(check["threshold"]))), d
  if ctype == "in_band":
    v = _stat_value(check["stat"], dist_fn, corr_fn=corr_fn)
    if "band" in check:
      lo, hi = (float(x) for x in check["band"])
      return (None if np.isnan(v) else bool(lo <= v <= hi)), v
    return v, v
  if ctype == "cross_item_rank_corr":
    vals = np.array(
        [_stat_value(s, dist_fn, corr_fn=corr_fn) for s in check["stats"]]
    )
    return vals, float("nan")
  if ctype == "diff_of_diffs":
    if "segment" in check:
      d1 = _stat_value(
          check["stat_a"], dist_fn, SEGMENT_A, corr_fn=corr_fn
      ) - _stat_value(check["stat_b"], dist_fn, SEGMENT_A, corr_fn=corr_fn)
      d2 = _stat_value(
          check["stat_a"], dist_fn, SEGMENT_B, corr_fn=corr_fn
      ) - _stat_value(check["stat_b"], dist_fn, SEGMENT_B, corr_fn=corr_fn)
    else:
      d1 = _stat_value(check["stat_a"], dist_fn, corr_fn=corr_fn) - _stat_value(
          check["stat_b"], dist_fn, corr_fn=corr_fn
      )
      d2 = _stat_value(check["stat_c"], dist_fn, corr_fn=corr_fn) - _stat_value(
          check["stat_d"], dist_fn, corr_fn=corr_fn
      )
    did = d1 - d2
    if check.get("threshold") is None:
      return _sign(did), did
    return (
        None if np.isnan(did) else bool(did >= float(check["threshold"]))
    ), did
  raise SpecError(f"Unknown check type: {ctype!r}")


def _is_corr_stat(stat: Mapping[str, Any]) -> bool:
  return bool("corr" in stat or ("item_x" in stat and "item_y" in stat))


def _stat_value(
    stat: Mapping[str, Any],
    dist_fn: DistributionFn,
    group: Optional[str] = None,
    *,
    corr_fn: Optional[Callable[[Mapping[str, Any]], float]] = None,
) -> float:
  if _is_corr_stat(stat):
    if corr_fn is None:
      raise SpecError("Inter-item correlation stat requires respondent rows.")
    return corr_fn(stat)
  return stat_from_distribution(stat, dist_fn(stat["item"], group))


def check_passes(
    check: Mapping[str, Any], ref_concl: Any, cand_concl: Any
) -> bool:
  """Whether a candidate conclusion matches the reference conclusion."""
  ctype = check["type"]
  if ctype in ("top_k", "top_k_overlap"):
    if "target_option" in check:
      if ref_concl is None or cand_concl is None:
        return False
      return bool(ref_concl) == bool(cand_concl)
    need = int(check.get("min_overlap", check.get("k", 1)))
    return len(ref_concl & cand_concl) >= need
  if ctype in _RANK_TYPES:
    if ctype == "rank_corr":
      ref_arr = np.asarray(ref_concl, dtype=float)
      cand_arr = np.asarray(cand_concl, dtype=float)
      if (
          np.count_nonzero(ref_arr > 1e-12) >= 2
          and np.count_nonzero(cand_arr > 1e-12) <= 1
      ):
        return False
    tau = _kendall_tau(ref_concl, cand_concl)
    return bool(not np.isnan(tau) and tau >= float(check.get("min_tau", 0.6)))
  if ctype == "in_band" and "band" not in check:
    if ref_concl is None or cand_concl is None:
      return False
    diff = abs(float(cand_concl) - float(ref_concl))
    return bool(not np.isnan(diff) and diff <= float(check["tolerance"]))
  if ctype in ("order", "segment_order") or (
      ctype == "diff_of_diffs" and check.get("threshold") is None
  ):
    if ref_concl in (None, 0) or cand_concl in (None, 0):
      return False
  if ref_concl is None or cand_concl is None:
    return False
  return ref_concl == cand_concl


def describe_conclusion(
    check: Mapping[str, Any], concl: Any, options: Sequence[str] = ()
) -> str:
  """Human-readable conclusion (`options` are the top_k item's options)."""
  ctype = check["type"]
  if ctype in ("top_k", "top_k_overlap"):
    if "target_option" in check:
      if concl is None:
        return "INCONCLUSIVE"
      return (
          f"{check['target_option']} in top-{check.get('k', 1)}"
          if concl
          else f"{check['target_option']} not in top-{check.get('k', 1)}"
      )
    return " | ".join(options[i] for i in sorted(concl))
  if ctype in _RANK_TYPES:
    return "shares=" + ",".join(f"{x:.2f}" for x in concl)
  if ctype == "threshold":
    if concl is None:
      return "undefined"
    return f">= {check['threshold']}" if concl else f"< {check['threshold']}"
  if ctype == "in_band":
    if "band" in check:
      return f"in {check['band']}" if concl else f"outside {check['band']}"
    return "nan" if concl is None else f"{float(concl):.3f}"
  if ctype in ("diff_threshold", "diff_of_diffs") and (
      ctype == "diff_threshold" or check.get("threshold") is not None
  ):
    if concl is None:
      return "undefined"
    return (
        f"diff >= {check['threshold']}"
        if concl
        else f"diff < {check['threshold']}"
    )
  return {1: "A > B", -1: "A < B", 0: "A = B"}.get(concl, str(concl))


def _stat_refs(check: Mapping[str, Any]) -> list[Mapping[str, Any]]:
  stats = [
      check[k]
      for k in ("stat", "stat_a", "stat_b", "stat_c", "stat_d")
      if k in check
  ]
  return stats + list(check.get("stats", ()))


def _stat_item_refs(stat: Mapping[str, Any]) -> list[str]:
  if _is_corr_stat(stat):
    corr_val = stat.get("corr")
    inner: Mapping[str, Any] = (
        corr_val if isinstance(corr_val, Mapping) else stat
    )
    item_x = inner.get("item_x") or inner.get("item_a")
    item_y = inner.get("item_y") or inner.get("item_b")
    return [str(item_x), str(item_y)]
  return [str(stat["item"])]


def check_item_refs(check: Mapping[str, Any]) -> list[str]:
  """Item references a check reads (excluding the segment-defining item)."""
  if "item" in check:
    return [check["item"]]
  refs: list[str] = []
  for s in _stat_refs(check):
    for item_ref in _stat_item_refs(s):
      if item_ref not in refs:
        refs.append(item_ref)
  return refs


def check_segment(check: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
  """The segment spec of a segmented check, else None."""
  if check["type"] in _SEGMENTED_TYPES and "segment" in check:
    return check["segment"]
  return None


def check_targets(check: Mapping[str, Any]) -> list[tuple[str, Optional[str]]]:
  """(item reference, segment group or None) distributions a check reads."""
  groups: tuple[Optional[str], ...] = (
      (SEGMENT_A, SEGMENT_B) if check_segment(check) is not None else (None,)
  )
  return [(ref, g) for ref in check_item_refs(check) for g in groups]


UserWeights = Mapping[str, float] | np.ndarray


def bootstrap_weight_matrix(n_users: int, cfg: BootstrapConfig) -> np.ndarray:
  """(B, n_users) persona multiplicities of every bootstrap resample.

  Drawn as one `rng.integers(0, n, n)` call per resample (same RNG stream as
  the historical per-draw loop) so pass rates are bit-identical for a seed.

  Args:
    n_users: Number of personas in the study panel.
    cfg: Bootstrap configuration (`num_resamples`, `seed`).

  Returns:
    Float matrix; row b holds how often each persona was drawn in resample b.
  """
  rng = np.random.default_rng(cfg.seed)
  weights = np.zeros((cfg.num_resamples, n_users), dtype=float)
  for b in range(cfg.num_resamples):
    weights[b] = np.bincount(
        rng.integers(0, n_users, n_users), minlength=n_users
    )
  return weights


class StudyEvaluator:
  """Evaluates RQ specs of one study on held-out predictions."""

  def __init__(
      self,
      study_predictions: pd.DataFrame,
      segment_answers: Optional[Mapping[tuple[str, str], pd.DataFrame]] = None,
      self_check: bool = False,
  ):
    """Initializes the evaluator.

    Args:
      study_predictions: Prepared predictions of one study.
      segment_answers: Optional {(study_id, description): frame[user_id,
        answer]} of human answers used for segment membership. Falls back to the
        prediction ground truth of the same study.
      self_check: If True, the twin side is replaced by the human ground truth;
        every check must then pass (spec sanity test).
    """
    self._df = study_predictions
    self._descriptions = sorted(self._df["data_description"].unique())
    self._items: dict[str, _Item] = {}
    self._segment_answers = segment_answers or {}
    self._self_check = self_check
    self._segment_cache: dict[str, tuple[set[str], set[str]]] = {}
    self.user_ids = np.array(
        sorted(self._df["user_id"].astype(str).unique()), dtype=object
    )
    self._user_pos: dict[str, int] = {
        str(u): i for i, u in enumerate(self.user_ids)
    }
    # Per item: positions of its respondents in `self.user_ids` (cached so a
    # bootstrap draw is a single fancy-index into the weight vector).
    self._item_pos: dict[str, np.ndarray] = {}

  # ---- item / stat plumbing -------------------------------------------------

  def item(self, ref: str) -> _Item:
    desc = resolve_item(self._descriptions, ref)
    if desc not in self._items:
      it = build_item(self._df[self._df["data_description"] == desc], desc)
      if self._self_check:
        it.set_twin(it.human.copy())
      if len(it.user_ids) == 0:
        raise SpecError(f"No parseable rows for item: {desc[:120]!r}")
      self._items[desc] = it
    return self._items[desc]

  def weight_vector(self, user_weights: UserWeights) -> np.ndarray:
    """Weights as a float vector aligned to `self.user_ids`.

    Args:
      user_weights: Either a {user_id: weight} mapping (missing users get 0) or
        an array already aligned to `self.user_ids` (returned as is).

    Returns:
      Float array of length `len(self.user_ids)`.
    """
    if isinstance(user_weights, np.ndarray):
      return user_weights
    return np.array(
        [float(user_weights.get(str(u), 0.0)) for u in self.user_ids],
        dtype=float,
    )

  def _item_positions(self, it: _Item) -> np.ndarray:
    pos = self._item_pos.get(it.description)
    if pos is None:
      pos = np.array(
          [self._user_pos.get(str(u), -1) for u in it.user_ids], dtype=int
      )
      self._item_pos[it.description] = pos
    return pos

  def _weights(self, it: _Item, user_weights: UserWeights) -> np.ndarray:
    """Per-respondent weights of one item (0 for users outside the panel)."""
    wv = self.weight_vector(user_weights)
    pos = self._item_positions(it)
    w = wv[pos]
    if (pos < 0).any():
      w = np.where(pos < 0, 0.0, w)
    return w

  def _matrix(self, it: _Item, side: str) -> np.ndarray:
    return it.human if side == HUMAN else it.twin

  def _polarity_vec(self, it: _Item, side: str) -> np.ndarray:
    return it.human_polarity if side == HUMAN else it.twin_polarity

  def distribution(
      self,
      ref: str,
      side: str,
      user_weights: UserWeights,
      mask_users: Optional[set[str]] = None,
  ) -> ShareDistribution:
    """Weighted option-share distribution of one item for one side."""
    it = self.item(ref)
    w = self._weights(it, user_weights)
    if side != HUMAN:
      w = w * it.twin_valid.astype(float)
    if mask_users is not None:
      w = w * np.array([u in mask_users for u in it.user_ids], dtype=float)
    m = self._matrix(it, side)
    cached_pol = self._polarity_vec(it, side)

    def _active_weights(excluded: Sequence[int]) -> np.ndarray:
      """Drops respondents who selected only excluded options."""
      if not excluded:
        return w
      keep = [i for i in range(len(it.options)) if i not in set(excluded)]
      if not keep:
        return np.zeros_like(w)
      return w * m[:, keep].any(axis=1).astype(float)

    def union_share(idxs: Sequence[int], excluded: Sequence[int] = ()) -> float:
      return _weighted_mean(
          m[:, list(idxs)].any(axis=1).astype(float), _active_weights(excluded)
      )

    def mean_polarity(excluded: Sequence[int] = ()) -> float:
      vals = (
          respondent_polarity(m, it.polarity, excluded)
          if excluded
          else cached_pol
      )
      ok = ~np.isnan(vals)
      return _weighted_mean(vals[ok], w[ok])

    shares = np.array([
        _weighted_mean(m[:, i].astype(float), w) for i in range(len(it.options))
    ])
    return ShareDistribution(
        options=it.options,
        question_type=it.question_type,
        shares=shares,
        polarity=it.polarity,
        union_share_fn=union_share,
        mean_polarity_fn=mean_polarity,
    )

  def _respondent_scalar(
      self, it: _Item, side: str, spec: Optional[Mapping[str, Any]] = None
  ) -> dict[str, float]:
    """Maps respondent user_id -> scalar value (polarity rank or option indicator)."""
    m = self._matrix(it, side)
    # Twin rows without a parsed answer carry no value (human rows always do).
    valid = (
        np.ones(len(it.user_ids), dtype=bool)
        if side == HUMAN
        else np.asarray(it.twin_valid, dtype=bool)
    )
    out: dict[str, float] = {}
    if spec and "options" in spec:
      idxs = resolve_options(it.options, spec["options"])
      vals = m[:, idxs].any(axis=1).astype(float)
      for uid, v, ok in zip(it.user_ids, vals, valid):
        if ok:
          out[str(uid)] = float(v)
      return out
    if not np.isnan(it.polarity).all():
      for uid, v in zip(it.user_ids, self._polarity_vec(it, side)):
        if not np.isnan(v):
          out[str(uid)] = float(v)
      return out
    for uid, row in zip(it.user_ids, m):
      if row.any():
        out[str(uid)] = float(np.argmax(row))
    return out

  def corr_stat(
      self,
      stat: Mapping[str, Any],
      side: str,
      user_weights: UserWeights,
      mask_users: Optional[set[str]] = None,
  ) -> float:
    """Computes weighted respondent-level correlation corr(X, Y) on one side."""
    corr_val = stat.get("corr")
    inner: Mapping[str, Any] = (
        corr_val if isinstance(corr_val, Mapping) else stat
    )
    item_x = inner.get("item_x") or inner.get("item_a")
    item_y = inner.get("item_y") or inner.get("item_b")
    it_x = self.item(str(item_x))
    it_y = self.item(str(item_y))
    vx = self._respondent_scalar(
        it_x, side, inner.get("stat_x") or inner.get("stat_a")
    )
    vy = self._respondent_scalar(
        it_y, side, inner.get("stat_y") or inner.get("stat_b")
    )
    wv = self.weight_vector(user_weights)
    common = [
        (str(u), i)
        for i, u in enumerate(self.user_ids)
        if str(u) in vx
        and str(u) in vy
        and wv[i] > 0
        and (mask_users is None or str(u) in mask_users)
    ]
    if len(common) < 2:
      return float("nan")
    x = np.array([vx[u] for u, _ in common], dtype=float)
    y = np.array([vy[u] for u, _ in common], dtype=float)
    w = np.array([wv[i] for _, i in common], dtype=float)
    method = str(inner.get("method", "pearson")).strip().lower()
    if method == "spearman":
      x = pd.Series(x).rank(method="average").to_numpy(dtype=float)
      y = pd.Series(y).rank(method="average").to_numpy(dtype=float)
    w_sum = float(w.sum())
    if w_sum <= 0:
      return float("nan")
    mx = float((w * x).sum() / w_sum)
    my = float((w * y).sum() / w_sum)
    dx = x - mx
    dy = y - my
    cov = float((w * dx * dy).sum())
    sx = float(np.sqrt((w * dx * dx).sum()))
    sy = float(np.sqrt((w * dy * dy).sum()))
    if sx <= 1e-12 or sy <= 1e-12:
      return float("nan")
    return cov / (sx * sy)

  def stat(
      self,
      stat: Mapping[str, Any],
      side: str,
      user_weights: UserWeights,
      mask_users: Optional[set[str]] = None,
  ) -> float:
    if _is_corr_stat(stat):
      return self.corr_stat(stat, side, user_weights, mask_users)
    return stat_from_distribution(
        stat, self.distribution(stat["item"], side, user_weights, mask_users)
    )

  def segment_users(self, seg: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """Human segment membership (group_a, group_b) for a segment spec."""
    cache_key = json.dumps(seg, sort_keys=True)
    if cache_key not in self._segment_cache:
      self._segment_cache[cache_key] = self._segment_users(seg)
    return self._segment_cache[cache_key]

  def _segment_users(self, seg: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    study = seg.get("study_id")
    key = None
    for (s, d), frame in self._segment_answers.items():
      if (study is None or s == study) and (
          d == seg["item"] or d.startswith(seg["item"])
      ):
        if key is not None and key != (s, d):
          raise SpecError(f"Segment item ambiguous: {seg['item'][:120]!r}")
        key = (s, d)
    if key is not None:
      frame = self._segment_answers[key]
      desc = key[1]
      answers = dict(zip(frame["user_id"].astype(str), frame["answer"]))
      qtype = MULTI_SELECT if desc.startswith("[multiple]") else CATEGORICAL
      source_frame = frame
    else:
      it = self.item(seg["item"])
      desc, qtype = it.description, it.question_type
      sub = self._df[self._df["data_description"] == desc]
      answers = dict(zip(sub["user_id"].astype(str), sub["ground_truth_point"]))
      source_frame = sub
    options = item_options(desc)
    if not options:
      for col in ("options", "Options"):
        if col in source_frame.columns:
          vals = source_frame[col].dropna()
          if not vals.empty:
            options = discrete_option_matcher.parse_options_value(vals.iloc[0])
            if options:
              break
    if not options:
      options = sorted({
          str(x).strip()
          for x in answers.values()
          if pd.notna(x) and str(x).strip()
      })
    ia = set(resolve_options(options, seg["group_a"]))
    ib = set(resolve_options(options, seg["group_b"]))
    group_a, group_b = set(), set()
    for uid, ans in answers.items():
      sel = parse_selection(ans, options, qtype)
      if not sel:
        continue
      if sel & ia:
        group_a.add(uid)
      if sel & ib:
        group_b.add(uid)
    if not group_a or not group_b:
      raise SpecError(f"Empty segment group for: {seg['item'][:120]!r}")
    return group_a, group_b

  # ---- checks ---------------------------------------------------------------

  def conclusion(
      self,
      check: Mapping[str, Any],
      side: str,
      user_weights: UserWeights,
  ) -> tuple[Any, float]:
    """Returns (conclusion, headline value) of a check for one side."""
    groups: dict[str, set[str]] = {}
    seg = check_segment(check)
    if seg is not None:
      ga, gb = self.segment_users(seg)
      groups = {SEGMENT_A: ga, SEGMENT_B: gb}

    def dist_fn(ref: str, group: Optional[str]) -> ShareDistribution:
      mask = None if group is None else groups[group]
      return self.distribution(ref, side, user_weights, mask)

    def corr_fn(stat: Mapping[str, Any]) -> float:
      return self.corr_stat(stat, side, user_weights)

    return check_conclusion(check, dist_fn, corr_fn=corr_fn)

  def passes(
      self, check: Mapping[str, Any], ref_concl: Any, cand_concl: Any
  ) -> bool:
    return check_passes(check, ref_concl, cand_concl)

  def evaluate_check(
      self, check: Mapping[str, Any], cfg: BootstrapConfig
  ) -> dict[str, Any]:
    """Point estimate plus bootstrap pass rates for one check."""
    full = np.ones(len(self.user_ids))
    h_concl, h_val = self.conclusion(check, HUMAN, full)
    t_concl, t_val = self.conclusion(check, TWIN, full)
    passed = self.passes(check, h_concl, t_concl)
    h_grade = grade_check_conclusion(check, h_concl, h_val, is_candidate=False)
    t_grade = grade_check_conclusion(
        check, t_concl, t_val, is_candidate=True, passed=passed
    )
    out = {
        "check_type": check["type"],
        "human_value": h_val,
        "twin_value": t_val,
        "human_conclusion": _describe(check, h_concl, self),
        "twin_conclusion": _describe(check, t_concl, self),
        "human_grade": h_grade,
        "twin_grade": t_grade,
        "pass": passed,
    }
    if check["type"] in _RANK_TYPES:
      out["human_value"] = 1.0
      out["twin_value"] = _kendall_tau(h_concl, t_concl)
    return out

  def bootstrap_passes_with_twin_stability(
      self, checks: Sequence[Mapping[str, Any]], cfg: BootstrapConfig
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bool arrays (B, n_checks): twin pass, human ceiling, fixed ref, twin stability."""
    full = np.ones(len(self.user_ids))
    ref = [self.conclusion(c, HUMAN, full)[0] for c in checks]
    ref_twin = [self.conclusion(c, TWIN, full)[0] for c in checks]
    weights = bootstrap_weight_matrix(len(self.user_ids), cfg)
    shape = (cfg.num_resamples, len(checks))
    twin_pass = np.zeros(shape, dtype=bool)
    ceil_pass = np.zeros(shape, dtype=bool)
    fixed_pass = np.zeros(shape, dtype=bool)
    twin_self_pass = np.zeros(shape, dtype=bool)
    for b in range(cfg.num_resamples):
      w = weights[b]
      for j, c in enumerate(checks):
        h_b = self.conclusion(c, HUMAN, w)[0]
        t_b = self.conclusion(c, TWIN, w)[0]
        twin_pass[b, j] = self.passes(c, h_b, t_b)
        ceil_pass[b, j] = self.passes(c, ref[j], h_b)
        fixed_pass[b, j] = self.passes(c, ref[j], t_b)
        twin_self_pass[b, j] = self.passes(c, ref_twin[j], t_b)
    return twin_pass, ceil_pass, fixed_pass, twin_self_pass

  def bootstrap_passes(
      self, checks: Sequence[Mapping[str, Any]], cfg: BootstrapConfig
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bool arrays (B, n_checks): twin pass, human ceiling, twin vs full ref.

    Args:
      checks: Checks of one RQ.
      cfg: Bootstrap config.

    Returns:
      (twin_pass, ceil_pass, twin_fixed_ref_pass): resampled twin vs the
      resampled human panel (paired), resampled human vs the full human panel,
      and resampled twin vs the full human panel.
    """
    twin_pass, ceil_pass, fixed_pass, _ = (
        self.bootstrap_passes_with_twin_stability(checks, cfg)
    )
    return twin_pass, ceil_pass, fixed_pass


def _describe(check: Mapping[str, Any], concl: Any, ev: StudyEvaluator) -> str:
  opts = (
      ev.item(check["item"]).options
      if check["type"] in ("top_k", "top_k_overlap")
      else []
  )
  return describe_conclusion(check, concl, opts)


def _normalize_stat(s: Mapping[str, Any]) -> dict[str, Any]:
  """Normalizes shorthand stat keys into canonical stat fields."""
  out = dict(s)
  if "item" not in out and "question_id" in out:
    out["item"] = out["question_id"]
  if "option" in out and "options" not in out:
    out["options"] = [out["option"]]
  if out.get("metric") == "mean":
    out["mean"] = True
  return out


def _normalize_check(c: Mapping[str, Any]) -> dict[str, Any]:
  """Normalizes shorthand check keys into the canonical check schema."""
  out = dict(c)
  ctype = out.get("type")
  if (
      "item" not in out
      and "question_id" in out
      and ctype in ("top_k", "top_k_overlap", "rank_corr")
  ):
    out["item"] = out["question_id"]
  if ctype == "top_k" and "target_option" not in out:
    if "expected_option" in out:
      out["target_option"] = out["expected_option"]
    elif (
        "expected_options" in out
        and isinstance(out["expected_options"], Sequence)
        and not isinstance(out["expected_options"], str)
        and len(out["expected_options"]) == 1
    ):
      out["target_option"] = out["expected_options"][0]
  if ctype == "threshold":
    if "threshold" not in out and "value" in out:
      out["threshold"] = out["value"]
    if "operator" not in out and "op" in out:
      out["operator"] = out["op"]
    if "stat" not in out and "stat_a" not in out:
      item_ref = out.get("item") or out.get("question_id")
      if item_ref:
        stat_dict: dict[str, Any] = {"item": item_ref}
        if out.get("metric") == "mean" or out.get("mean"):
          stat_dict["mean"] = True
        elif "options" in out:
          stat_dict["options"] = list(out["options"])
        elif "option" in out:
          stat_dict["options"] = [out["option"]]
        if "exclude_options" in out:
          stat_dict["exclude_options"] = list(out["exclude_options"])
        out["stat"] = stat_dict
  elif ctype == "order":
    item_ref = out.get("item") or out.get("question_id")
    if "stat_a" not in out and item_ref and "higher_option" in out:
      out["stat_a"] = {"item": item_ref, "options": [out["higher_option"]]}
    if "stat_b" not in out and item_ref and "lower_option" in out:
      out["stat_b"] = {"item": item_ref, "options": [out["lower_option"]]}
  elif ctype == "segment_order":
    item_ref = out.get("item") or out.get("question_id")
    if "stat" not in out and item_ref:
      stat_dict = {"item": item_ref}
      if out.get("metric") == "mean" or out.get("mean"):
        stat_dict["mean"] = True
      elif "options" in out:
        stat_dict["options"] = list(out["options"])
      elif "option" in out:
        stat_dict["options"] = [out["option"]]
      else:
        stat_dict["mean"] = True
      out["stat"] = stat_dict
    if "segment" not in out and "segment_a" in out and "segment_b" in out:
      seg_a = out["segment_a"]
      seg_b = out["segment_b"]
      if isinstance(seg_a, Mapping) and isinstance(seg_b, Mapping):
        seg_col = (
            seg_a.get("item")
            or seg_a.get("column")
            or seg_a.get("question_id")
            or seg_a.get("field")
        )
        val_a = (
            seg_a.get("value") or seg_a.get("values") or seg_a.get("group_a")
        )
        val_b = (
            seg_b.get("value") or seg_b.get("values") or seg_b.get("group_b")
        )
        if seg_col and val_a is not None and val_b is not None:
          seg_dict: dict[str, Any] = {
              "item": seg_col,
              "group_a": [val_a] if isinstance(val_a, str) else list(val_a),
              "group_b": [val_b] if isinstance(val_b, str) else list(val_b),
          }
          if str(seg_a.get("source") or "").strip().lower() == "profile":
            seg_dict["study_id"] = "Profile"
          elif "study_id" in seg_a:
            seg_dict["study_id"] = seg_a["study_id"]
          out["segment"] = seg_dict
  for skey in ("stat", "stat_a", "stat_b", "stat_c", "stat_d"):
    if skey in out and isinstance(out[skey], Mapping):
      out[skey] = _normalize_stat(out[skey])
  if "stats" in out and isinstance(out["stats"], Sequence):
    out["stats"] = [
        _normalize_stat(s) if isinstance(s, Mapping) else s
        for s in out["stats"]
    ]
  if "segment" in out and isinstance(out["segment"], Mapping):
    seg = dict(out["segment"])
    if "item" not in seg:
      for alias in ("question_id", "field", "column"):
        if alias in seg:
          seg["item"] = seg[alias]
          break
    if (
        "study_id" not in seg
        and str(seg.get("source") or "").strip().lower() == "profile"
    ):
      seg["study_id"] = "Profile"
    out["segment"] = seg
  return out


def _normalize_spec(s: Mapping[str, Any]) -> dict[str, Any]:
  """Normalizes shorthand keys in a single RQ spec dictionary."""
  out = dict(s)
  if not out.get("research_question") and out.get("title"):
    out["research_question"] = out["title"]
  if "checks" in out and isinstance(out["checks"], Sequence):
    out["checks"] = [
        _normalize_check(c) if isinstance(c, Mapping) else c
        for c in out["checks"]
    ]
  return out


def _validate_check(where: str, c: Mapping[str, Any]) -> None:
  """Raises SpecError when a check lacks the fields its type needs."""
  c = _normalize_check(c)
  ctype = c.get("type")
  if ctype not in CHECK_TYPES:
    raise SpecError(f"{where}: bad check {c}")
  need: tuple[str, ...] = ()
  if ctype in ("top_k", "top_k_overlap", "rank_corr"):
    need = ("item",)
  elif ctype == "threshold":
    need = ("threshold",)
    if "stat" not in c and not ("stat_a" in c and "stat_b" in c):
      raise SpecError(f"{where}: threshold check missing stat: {c}")
  elif ctype == "order":
    need = ("stat_a", "stat_b")
  elif ctype == "segment_order":
    need = ("stat", "segment")
  elif ctype == "diff_threshold":
    need = (
        ("stat", "segment", "threshold")
        if "segment" in c
        else ("stat_a", "stat_b", "threshold")
    )
  elif ctype == "in_band":
    need = ("stat",)
    if ("band" in c) == ("tolerance" in c):
      raise SpecError(f"{where}: in_band needs exactly one of band/tolerance")
    if "band" in c and (
        len(c["band"]) != 2 or float(c["band"][0]) > float(c["band"][1])
    ):
      raise SpecError(f"{where}: in_band band must be [lo, hi]: {c}")
  elif ctype == "cross_item_rank_corr":
    need = ("stats",)
    if len(c.get("stats", ())) < 3:
      raise SpecError(f"{where}: cross_item_rank_corr needs >= 3 stats")
  elif ctype == "diff_of_diffs":
    need = (
        ("stat_a", "stat_b", "segment")
        if "segment" in c
        else ("stat_a", "stat_b", "stat_c", "stat_d")
    )
  missing = [k for k in need if k not in c]
  if missing:
    raise SpecError(f"{where}: {ctype} check missing {missing}: {c}")


def load_specs(path_or_text: str) -> list[dict[str, Any]]:
  """Parses and validates an RQ spec JSON document (path contents or text)."""
  doc = json.loads(path_or_text)
  if isinstance(doc, dict):
    if "specs" in doc:
      raw_specs = doc["specs"]
    elif "research_questions" in doc:
      raw_specs = doc["research_questions"]
    elif "rq_spec" in doc:
      rq_s = doc["rq_spec"]
      raw_specs = rq_s if isinstance(rq_s, list) else [rq_s]
    else:
      raw_specs = [doc]
  else:
    raw_specs = doc
  specs = [_normalize_spec(s) for s in raw_specs]
  for s in specs:
    for key in ("study_id", "rq_id", "checks"):
      if key not in s:
        raise SpecError(f"Spec missing {key!r}: {s}")
    if not s.get("not_scored_reason") and not s["checks"]:
      raise SpecError(
          f"{s['study_id']}/{s['rq_id']}: no checks and not marked not_scored"
      )
    for c in s["checks"]:
      _validate_check(f"{s['study_id']}/{s['rq_id']}", c)
    if s["checks"]:
      required_passes(s)
  return specs


def required_passes(spec: Mapping[str, Any]) -> int:
  """Number of checks that must pass for the RQ to pass."""
  n = len(spec["checks"])
  k = spec.get("min_checks_pass")
  if k is None:
    return n
  k = int(k)
  if not 1 <= k <= n:
    raise SpecError(
        f"{spec['study_id']}/{spec['rq_id']}: min_checks_pass={k}"
        f" outside [1, {n}]"
    )
  return k


def rq_passes(check_passes_matrix: np.ndarray, k: int) -> np.ndarray:
  """Row-wise RQ pass from a (draws, n_checks) bool matrix."""
  return check_passes_matrix.sum(axis=1) >= k


def segment_answers_from_long(
    human: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
  """Indexes the consolidated long-format human data for segment lookups.

  Args:
    human: Frame with columns User, Study id, Data description, Data point.

  Returns:
    {(study_id, description): frame[user_id, answer]}.
  """
  out = {}
  for key, g in human.groupby(["Study id", "Data description"]):
    study, desc = cast(tuple[str, str], key)
    frame_cols: dict[str, Any] = {
        "user_id": g["User"].astype(str),
        "answer": g["Data point"],
    }
    if "Options" in g.columns:
      frame_cols["options"] = g["Options"]
    elif "options" in g.columns:
      frame_cols["options"] = g["options"]
    out[(str(study), str(desc))] = pd.DataFrame(frame_cols)
  return out


def merge_coded_labels(
    predictions: pd.DataFrame, coded: pd.DataFrame
) -> pd.DataFrame:
  """Appends stance-coder rows (synthetic closed items) to the predictions.

  Open-text RQs (interviews, open survey items) are scored by coding every
  persona's human and twin answers into categories (stance_coder.py). Each
  coded variable becomes a synthetic closed item whose `ground_truth_point` is
  the human code and `predicted_response_text` the twin code, so ordinary
  checks score it.

  Args:
    predictions: The pipeline's all_predictions frame.
    coded: Coded-label rows with at least the columns evaluate_specs needs.

  Returns:
    predictions with the coded rows appended.
  """
  missing = [c for c in _REQUIRED_COLUMNS if c not in coded.columns]
  if missing:
    raise ValueError(f"Coded labels are missing columns: {missing}")
  overlap = set(coded["data_description"]) & set(
      predictions["data_description"]
  )
  if overlap:
    raise ValueError(
        f"Coded items collide with real items: {sorted(overlap)[:3]}"
    )
  bad = ~coded["question_type"].isin(CLOSED_TYPES)
  if bad.any():
    raise ValueError("Coded labels must be closed-ended question types.")
  return pd.concat([predictions, coded], ignore_index=True, sort=False)


def _stakes_lookup_from_df(
    stakes_df: Optional[pd.DataFrame],
) -> dict[tuple[str, str], tuple[str, float]]:
  if stakes_df is None or stakes_df.empty:
    return {}
  out: dict[tuple[str, str], tuple[str, float]] = {}
  for _, row in stakes_df.iterrows():
    sid = str(row.get("study_id", "")).strip()
    rid = str(row.get("rq_id", "")).strip()
    lvl = (
        str(row.get("stakes_level") or row.get("stakes") or "p2_low")
        .strip()
        .lower()
    )
    raw_w = row.get("stakes_weight")
    w = (
        float(raw_w)
        if raw_w is not None and not pd.isna(raw_w)
        else STAKES_WEIGHT_BY_LEVEL.get(lvl, 1.0)
    )
    out[(sid, rid)] = (lvl, w)
  return out


def mark_specs_reading_items(
    specs: Sequence[Mapping[str, Any]],
    predictions: pd.DataFrame,
    items: frozenset[tuple[str, str]] | set[tuple[str, str]],
    reason: str,
) -> list[dict[str, Any]]:
  """Marks specs whose checks read any of `items` as not scored.

  Used to keep RQs built on profile-duplicate items (survey questions that
  repeat a screener field the twin sees in context) out of headline parity.
  Item references are resolved against `predictions` exactly as
  `evaluate_specs` would; segment-defining items are membership only and are
  ignored. Unresolvable references are left for `evaluate_specs` to report.

  Args:
    specs: Parsed RQ specs.
    predictions: Predictions frame that still contains the `items` rows.
    items: `(study_id, data_description)` pairs to screen for.
    reason: `not_scored_reason` to set on matching specs.

  Returns:
    A new list of specs (matching ones copied with `not_scored_reason`).
  """
  if not items:
    return [dict(s) for s in specs]
  descs_by_study: dict[str, list[str]] = {}
  if not predictions.empty and {"study_id", "data_description"}.issubset(
      predictions.columns
  ):
    for sid, g in predictions.groupby("study_id", sort=False):
      descs_by_study[str(sid)] = sorted(set(g["data_description"].astype(str)))
  out: list[dict[str, Any]] = []
  for spec in specs:
    new_spec = dict(spec)
    sid = str(spec.get("study_id", ""))
    if not spec.get("not_scored_reason") and sid in descs_by_study:
      descs = descs_by_study[sid]
      hit = False
      for check in spec.get("checks", ()):
        for ref in check_item_refs(check):
          try:
            desc = resolve_item(descs, ref)
          except SpecError:
            continue
          if (sid, desc.strip()) in items:
            hit = True
            break
        if hit:
          break
      if hit:
        new_spec["not_scored_reason"] = reason
    out.append(new_spec)
  return out


def load_human_ceiling_ref(
    rq_frame: pd.DataFrame,
) -> dict[tuple[str, str], float]:
  """{(study_id, rq_id): human_ceiling} of the scored RQs of a reference run.

  The human ceiling measures how reproducible the *human* conclusion is under
  persona resampling. It belongs to a cohort and RQ set, not to an arm, so
  every arm of one cohort should be normalized by the same reference (e.g.
  the canonical run's `rq_level_rqs.csv`) instead of a per-arm re-bootstrap.

  Args:
    rq_frame: An `evaluate_specs` RQ frame (or its CSV) with `study_id`,
      `rq_id`, `status` and `human_ceiling`.

  Returns:
    Mapping over scored RQs (NaN ceilings, i.e. human-inconclusive RQs, kept).
  """
  missing = {"study_id", "rq_id", "human_ceiling"} - set(rq_frame.columns)
  if missing:
    raise ValueError(f"Ceiling reference is missing columns {sorted(missing)}")
  ref = rq_frame
  if "status" in ref.columns:
    ref = ref[ref["status"] == "scored"]
  return {
      (str(r.study_id), str(r.rq_id)): float(r.human_ceiling)
      for r in ref.itertuples(index=False)
  }


def freeze_human_codes(
    coded: pd.DataFrame, reference: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
  """Replaces the human side of coded labels with a reference coding.

  The stance coder re-codes the human answers in every arm (LLM at T=0, which
  still differs in ~8-10% of units across arms), which made the human verdict
  and ceiling depend on the arm. Copying the human codes of one reference
  coding per cohort keeps the human side fixed; only twin codes vary.

  Args:
    coded: Coded-label rows of this arm.
    reference: Coded-label rows of the reference arm (same cohort).

  Returns:
    (coded rows with frozen human columns, number of rows that had no
    reference code and kept their own human code).
  """
  key = ["user_id", "study_id", "data_description"]
  human_cols = [
      c
      for c in ("ground_truth_point", "human_not_expressed", "human_evidence")
      if c in coded.columns and c in reference.columns
  ]
  if not human_cols:
    return coded.copy(), len(coded)
  ref = (
      reference.sort_values("iteration_id", kind="stable")
      if "iteration_id" in reference.columns
      else reference
  )
  ref = ref.drop_duplicates(key, keep="first")[key + human_cols]
  ref = ref.astype({k: str for k in key})
  out = coded.copy()
  merged = out[key].astype(str).merge(ref, on=key, how="left", indicator=True)
  has_ref = (merged["_merge"] == "both").to_numpy()
  for c in human_cols:
    out[c] = out[c].astype(object)
    out.loc[has_ref, c] = merged.loc[has_ref, c].to_numpy()
  return out, int((~has_ref).sum())


def evaluate_specs(
    predictions: pd.DataFrame,
    specs: Sequence[Mapping[str, Any]],
    *,
    cfg: BootstrapConfig = BootstrapConfig(),
    segment_answers: Optional[Mapping[tuple[str, str], pd.DataFrame]] = None,
    self_check: bool = False,
    stakes_df: Optional[pd.DataFrame] = None,
    human_ceiling_ref: Optional[Mapping[tuple[str, str], float]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Evaluates all RQ specs.

  Args:
    predictions: The pipeline's all_predictions frame (raw; prepared here).
    specs: Parsed RQ specs (see module docstring).
    cfg: Bootstrap configuration; num_resamples=0 skips the bootstrap.
    segment_answers: Optional human answers for segment membership.
    self_check: Replace twin answers with human answers (all checks must pass).
    stakes_df: Optional stakes DataFrame (`study_id, rq_id, stakes_level,
      stakes_weight`).
    human_ceiling_ref: Optional {(study_id, rq_id): ceiling} computed once per
      cohort and RQ set (`load_human_ceiling_ref` of a reference run). When
      given it replaces the per-arm bootstrap as the RQ `human_ceiling` (the
      arm's own value stays in `human_ceiling_arm`), so normalized parity of
      every arm shares one denominator. RQs missing from the reference keep the
      arm value (`human_ceiling_source == "arm_no_reference"`).

  Returns:
    (rq_frame, check_frame). rq_frame has one row per RQ with `status` in
    {"scored", "not_scored", "error"}, `pass`, `twin_boot_pass_rate` and
    `human_ceiling`. The human panel of an item is every held-out persona
    whose human answer parses, whatever the twin answered; `min_personas`
    counts paired personas (both answers parse).
  """
  prepared = prepare_predictions(predictions)
  stakes_lookup = _stakes_lookup_from_df(stakes_df)
  evaluators: dict[str, StudyEvaluator] = {}
  rq_rows, check_rows = [], []
  for raw_spec in specs:
    spec = _normalize_spec(raw_spec)
    sid, rid = spec["study_id"], spec["rq_id"]
    stakes_level, stakes_weight = resolve_stakes(spec, stakes_lookup)
    base = {
        "study_id": sid,
        "rq_id": rid,
        "research_question": spec.get("research_question", ""),
        "separability": spec.get("separability", "high"),
        "stakes_level": stakes_level,
        "stakes_weight": stakes_weight,
        "n_checks": len(spec["checks"]),
    }
    if spec.get("not_scored_reason"):
      rq_rows.append(
          {**base, "status": "not_scored", "detail": spec["not_scored_reason"]}
      )
      continue
    if sid not in evaluators:
      evaluators[sid] = StudyEvaluator(
          prepared[prepared["study_id"] == sid],
          segment_answers=segment_answers,
          self_check=self_check,
      )
    ev = evaluators[sid]
    try:
      results = [ev.evaluate_check(c, cfg) for c in spec["checks"]]
      n_rows = [
          min(ev.item(ref).n_paired for ref in check_item_refs(c))
          for c in spec["checks"]
      ]
      if cfg.min_personas > 0 and min(n_rows) < cfg.min_personas:
        rq_rows.append({
            **base,
            "status": "not_scored",
            "detail": (
                f"insufficient_personas ({min(n_rows)} < {cfg.min_personas})"
            ),
            "min_personas": min(n_rows),
        })
        continue
      if cfg.num_resamples > 0:
        twin_b, ceil_b, fixed_b, twin_self_b = (
            ev.bootstrap_passes_with_twin_stability(spec["checks"], cfg)
        )
      else:
        twin_b = ceil_b = fixed_b = twin_self_b = np.zeros(
            (0, len(spec["checks"])), dtype=bool
        )
    except SpecError as e:
      rq_rows.append({**base, "status": "error", "detail": str(e)})
      continue
    sep = str(spec.get("separability", "high"))
    for j, (c, r) in enumerate(zip(spec["checks"], results)):
      c_ceil = float(ceil_b[:, j].mean()) if len(ceil_b) else np.nan
      c_twin_stab = (
          float(twin_self_b[:, j].mean()) if len(twin_self_b) else np.nan
      )
      c_three = classify_three_state_outcome(
          bool(r["pass"]),
          c_ceil,
          c_twin_stab,
          conclusive_threshold=cfg.conclusive_threshold,
          separability=sep,
          human_grade=r.get("human_grade"),
          twin_grade=r.get("twin_grade"),
          sampling_risk_ceiling_threshold=cfg.sampling_risk_ceiling_threshold,
          failing_checks=[] if r["pass"] else [_check_failure(c, r)],
      )
      check_rows.append({
          "study_id": sid,
          "rq_id": rid,
          "check_index": j,
          **r,
          "n_personas": n_rows[j],
          "twin_boot_pass_rate": (
              float(twin_b[:, j].mean()) if len(twin_b) else np.nan
          ),
          "human_ceiling": c_ceil,
          "twin_self_stability": c_twin_stab,
          **c_three,
          "spec": json.dumps(c),
      })
    k = required_passes(spec)
    rq_point_pass = sum(r["pass"] for r in results) >= k
    rq_human_grade = grade_rq_conclusion(
        [str(r.get("human_grade", "TRUE")) for r in results], k
    )
    rq_twin_grade = grade_rq_conclusion(
        [str(r.get("twin_grade", "TRUE")) for r in results], k
    )
    if (
        rq_point_pass
        and rq_human_grade in ("TRUE", "FALSE")
        and rq_twin_grade in ("TRUE", "FALSE")
        and rq_human_grade != rq_twin_grade
    ):
      rq_point_pass = False
    # A human-INCONCLUSIVE RQ (tie / missing data on the full panel) has no
    # decision to reproduce: its ceiling is undefined, not 0, and `summarize`
    # keeps it out of parity, the ceiling and normalized parity.
    rq_ceil = (
        float(rq_passes(ceil_b, k).mean())
        if len(ceil_b) and rq_human_grade != "INCONCLUSIVE"
        else np.nan
    )
    rq_ceil_arm = rq_ceil
    ceil_source = "arm"
    if human_ceiling_ref is not None:
      ref_key = (str(sid), str(rid))
      if ref_key in human_ceiling_ref:
        ceil_source = "reference"
        if rq_human_grade != "INCONCLUSIVE":
          rq_ceil = float(human_ceiling_ref[ref_key])
      else:
        ceil_source = "arm_no_reference"
    failing = [
        _check_failure(c, r)
        for c, r in zip(spec["checks"], results)
        if not r["pass"]
    ]
    rq_twin_stab = (
        float(rq_passes(twin_self_b, k).mean()) if len(twin_self_b) else np.nan
    )
    rq_three = classify_three_state_outcome(
        rq_point_pass,
        rq_ceil,
        rq_twin_stab,
        conclusive_threshold=cfg.conclusive_threshold,
        separability=sep,
        human_grade=rq_human_grade,
        twin_grade=rq_twin_grade,
        sampling_risk_ceiling_threshold=cfg.sampling_risk_ceiling_threshold,
        failing_checks=failing,
    )
    rq_rows.append({
        **base,
        "status": "scored",
        "pass": rq_point_pass,
        "checks_passed": sum(r["pass"] for r in results),
        "min_checks_pass": k,
        # FAIL one check short of the k-of-m rule.
        "near_miss": (
            (not rq_point_pass) and sum(r["pass"] for r in results) == k - 1
        ),
        "failing_check_types": ",".join(t for t, _ in failing),
        "min_personas": min(n_rows),
        "twin_boot_pass_rate": (
            float(rq_passes(twin_b, k).mean()) if len(twin_b) else np.nan
        ),
        "human_ceiling": rq_ceil,
        "human_ceiling_arm": rq_ceil_arm,
        "human_ceiling_source": ceil_source,
        "twin_self_stability": rq_twin_stab,
        "twin_boot_pass_rate_fixed_ref": (
            float(rq_passes(fixed_b, k).mean()) if len(fixed_b) else np.nan
        ),
        "num_resamples": len(twin_b),
        **rq_three,
    })
  return pd.DataFrame(rq_rows), pd.DataFrame(check_rows)


def _match_stats(g: pd.DataFrame, prefix: str) -> dict[str, float]:
  """Parity, mean ceiling and ceiling-normalized parity of a group of RQs."""
  if g.empty:
    return {
        f"n{prefix}": 0,
        f"rq_match_rate{prefix}": np.nan,
        f"mean_human_ceiling{prefix}": np.nan,
        f"normalized_parity{prefix}": np.nan,
        f"normalized_boot_pass{prefix}": np.nan,
    }
  parity = float(g["pass"].mean())
  ceiling = float(g["human_ceiling"].mean())
  boot = float(g["twin_boot_pass_rate"].mean())
  ok = ceiling > 0 and not np.isnan(ceiling)
  return {
      f"n{prefix}": len(g),
      f"rq_match_rate{prefix}": parity,
      f"mean_human_ceiling{prefix}": ceiling,
      f"normalized_parity{prefix}": parity / ceiling if ok else np.nan,
      f"normalized_boot_pass{prefix}": boot / ceiling if ok else np.nan,
  }


def _weighted_parity(g: pd.DataFrame) -> float:
  if g.empty:
    return float("nan")
  if "stakes_weight" not in g.columns:
    return float(g["pass"].astype(float).mean())
  w = pd.to_numeric(g["stakes_weight"], errors="coerce").fillna(1.0).to_numpy()
  sw = float(w.sum())
  if sw <= 0:
    return float("nan")
  return float((w * g["pass"].astype(float).to_numpy()).sum() / sw)


def summarize(
    rq_frame: pd.DataFrame,
    *,
    stakes_df: Optional[pd.DataFrame] = None,
    zero_shot_rq_frame: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
  """Per-study and pooled RQ match rates, stakes-weighted parity, and ZS lift.

  Parity, the human ceiling and normalized parity are computed over
  *decidable* RQs only (`human_state == CONCLUSIVE`): a human tie or missing
  data leaves nothing for a twin to match, so such RQs are counted in
  `n_human_inconclusive` (with `n_matched_inconclusive` / `n_false_certainty`)
  instead of as failures. `rq_match_rate_all_scored` keeps the old pooled rate.

  `normalized_parity*` divides the match rate by the mean human ceiling of the
  same RQs (Park et al. 2024-style normalization). Its numerator is a point
  estimate and its denominator a bootstrap reproducibility rate, so it can
  exceed 1 on small panels; `normalized_boot_pass*` (mean paired-bootstrap twin
  pass rate / mean ceiling) is commensurate. Low-separability RQs, whose
  human answer is itself fragile, are reported separately (`*_low_sep`) so
  they neither inflate nor deflate the high-separability headline. Also reports
  point-estimate hypothesis grading (`conclusive_human_pass_rate`,
  `stakes_weighted_parity`, and Zero-Shot LLM baseline lift).

  Args:
    rq_frame: evaluate_specs RQ frame.
    stakes_df: Optional stakes DataFrame overriding `stakes_weight`.
    zero_shot_rq_frame: Optional evaluate_specs RQ frame for the Zero-Shot LLM
      baseline.

  Returns:
    One row per study plus an "ALL" row.
  """
  scored = rq_frame[rq_frame["status"] == "scored"].copy()
  if scored.empty:
    return pd.DataFrame()
  scored["pass"] = scored["pass"].astype(float)
  stakes_lookup = _stakes_lookup_from_df(stakes_df)
  if stakes_lookup:
    scored["stakes_weight"] = [
        stakes_lookup.get((str(r["study_id"]), str(r["rq_id"])), ("", 1.0))[1]
        for _, r in scored.iterrows()
    ]
  elif "stakes_weight" not in scored.columns:
    scored["stakes_weight"] = 1.0

  zs_by_key: dict[tuple[str, str], float] = {}
  if zero_shot_rq_frame is not None and not zero_shot_rq_frame.empty:
    zs_scored = zero_shot_rq_frame[zero_shot_rq_frame["status"] == "scored"]
    for _, zr in zs_scored.iterrows():
      zs_by_key[(str(zr["study_id"]), str(zr["rq_id"]))] = float(
          bool(zr["pass"])
      )

  rows = []
  groups = [(s, g) for s, g in scored.groupby("study_id")] + [("ALL", scored)]
  for study, all_scored in groups:
    concl_h = (
        all_scored[all_scored["human_state"] == "CONCLUSIVE"]
        if "human_state" in all_scored.columns
        else all_scored
    )
    g = concl_h  # decidable RQs drive every headline rate below
    hi = g[g["separability"] == "high"]
    lo = g[g["separability"] != "high"]
    err_col = (
        all_scored["error_type"]
        if "error_type" in all_scored.columns
        else pd.Series(dtype=str)
    )
    three_state_rate = (
        float(all_scored["three_state_pass"].astype(float).mean())
        if "three_state_pass" in all_scored.columns
        else np.nan
    )
    sw_parity = _weighted_parity(concl_h)
    unw_parity = float(concl_h["pass"].mean()) if len(concl_h) else np.nan

    zs_unw = np.nan
    zs_sw = np.nan
    lift_unw = np.nan
    lift_sw = np.nan
    if zs_by_key and not concl_h.empty:
      matched = [
          (
              float(r["pass"]),
              zs_by_key[(str(r["study_id"]), str(r["rq_id"]))],
              float(r["stakes_weight"]),
          )
          for _, r in concl_h.iterrows()
          if (str(r["study_id"]), str(r["rq_id"])) in zs_by_key
      ]
      if matched:
        t_p = np.array([m[0] for m in matched], dtype=float)
        z_p = np.array([m[1] for m in matched], dtype=float)
        w_m = np.array([m[2] for m in matched], dtype=float)
        zs_unw = float(z_p.mean())
        lift_unw = float(t_p.mean() - zs_unw)
        if w_m.sum() > 0:
          zs_sw = float((w_m * z_p).sum() / w_m.sum())
          lift_sw = float((w_m * t_p).sum() / w_m.sum() - zs_sw)

    rows.append({
        "study_id": study,
        "n_rqs_scored": len(all_scored),
        "n_rqs_decidable": len(g),
        "n_human_inconclusive": len(all_scored) - len(g),
        "rq_match_rate": g["pass"].mean() if len(g) else np.nan,
        "rq_match_rate_all_scored": all_scored["pass"].mean(),
        "stakes_weighted_parity": sw_parity,
        "zero_shot_rq_match_rate": zs_unw,
        "zero_shot_stakes_weighted_parity": zs_sw,
        "parity_lift_over_zero_shot": lift_unw,
        "stakes_weighted_lift_over_zero_shot": lift_sw,
        "n_high_sep": len(hi),
        "rq_match_rate_high_sep": hi["pass"].mean() if len(hi) else np.nan,
        "n_conclusive_human": len(concl_h),
        "conclusive_human_pass_rate": unw_parity,
        "three_state_match_rate": three_state_rate,
        "n_sampling_risk_caveat": (
            int(
                (g["sampling_risk_caveat"] == SAMPLING_RISK_LOW_STABILITY).sum()
            )
            if "sampling_risk_caveat" in g.columns
            else 0
        ),
        "n_directional_reversal": int(
            (err_col == ERROR_DIRECTIONAL_REVERSAL).sum()
        ),
        "n_mode_mismatch": int((err_col == ERROR_MODE_MISMATCH).sum()),
        "n_threshold_miss": int((err_col == ERROR_THRESHOLD_MISS).sum()),
        "n_check_miss_same_verdict": int(
            (err_col == ERROR_CHECK_MISS_SAME_VERDICT).sum()
        ),
        "n_near_miss": (
            int(g["near_miss"].fillna(False).astype(bool).sum())
            if "near_miss" in g.columns
            else 0
        ),
        "n_missed_signal": int((err_col == "MISSED_SIGNAL").sum()),
        "n_false_certainty": int((err_col == "FALSE_CERTAINTY").sum()),
        "n_matched_inconclusive": int(
            (err_col == "MATCHED_INCONCLUSIVE").sum()
        ),
        "mean_twin_boot_pass_rate": g["twin_boot_pass_rate"].mean(),
        "mean_human_ceiling": g["human_ceiling"].mean(),
        "n_ceiling_from_reference": (
            int((g["human_ceiling_source"] == "reference").sum())
            if "human_ceiling_source" in g.columns
            else 0
        ),
        "normalized_parity": _match_stats(g, "")["normalized_parity"],
        "normalized_boot_pass": _match_stats(g, "")["normalized_boot_pass"],
        **{
            k: v
            for k, v in _match_stats(hi, "_high_sep").items()
            if k not in ("n_high_sep", "rq_match_rate_high_sep")
        },
        **_match_stats(lo, "_low_sep"),
        "n_not_scored": int(
            (
                (rq_frame["status"] != "scored")
                & ((rq_frame["study_id"] == study) | (study == "ALL"))
            ).sum()
        ),
    })
  return pd.DataFrame(rows)


def format_report(rq_frame: pd.DataFrame, summary: pd.DataFrame) -> str:
  lines = ["RQ-level twin/human agreement", "=" * 30]
  with pd.option_context("display.width", 250, "display.max_columns", 40):
    lines.append(summary.round(3).to_string(index=False))
    cols = [
        c
        for c in (
            "study_id",
            "rq_id",
            "status",
            "separability",
            "pass",
            "checks_passed",
            "n_checks",
            "twin_boot_pass_rate",
            "human_ceiling",
            "min_personas",
        )
        if c in rq_frame.columns
    ]
    lines.append("")
    lines.append(rq_frame[cols].round(3).to_string(index=False))
  errs = rq_frame[rq_frame["status"] == "error"]
  for _, r in errs.iterrows():
    lines.append(f"ERROR {r['study_id']}/{r['rq_id']}: {r['detail']}")
  return "\n".join(lines)
