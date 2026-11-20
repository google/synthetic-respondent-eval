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

"""Direct decision forecaster: an LLM baseline for research-question parity.

Digital twins simulate individual respondents; research_question_metrics then
asks whether the simulated panel reaches the human panel's conclusion on each
research question (RQ). This module is the obvious cheaper competitor: ask the
model to forecast the panel's answer *distribution* for every closed item an
RQ's checks read (overall option shares, plus shares within each segment group
for segmented checks), without simulating anybody. Each sampled forecast
is converted to option-share distributions and scored with exactly the same
check logic (`research_question_metrics.check_conclusion` / `check_passes`)
against the human conclusion recomputed from data as in evaluate_predictions.

Two information conditions (`PriorData`):

  * `none`: the model sees only who the panel is (no data), the target study's
    design description (never its findings), and the item wording / options.
  * `prior_studies`: additionally, for every study whose fielding *ended
    strictly before* the target study's fielding start (per the study
    timeline), the researchers' insights and recommendations text and the full
    panel's aggregate option shares on its closed items, plus Profile
    marginals. Undated studies, the target study and later studies never
    appear; an undated target is refused (`UndatedStudyError`), not guessed.
    `assert_no_leakage` enforces this on the included set and on prompt text.

K independent forecasts per RQ give the forecast pass rate
(emitted once, in the harmonized `twin_boot_pass_rate` column), the share of
samples whose conclusion equals the human conclusion on every check; the modal
sample conclusion gives a single point `pass`.

Semantics of the arm probability `p_arm` (column `twin_boot_pass_rate` in every
rq_level_rqs.csv, used by decision_information_gain / decision_value_evoi):
  * forecaster: share of K *model samples* reaching the fixed full-panel human
    conclusion; it measures the model's own uncertainty about the population
    result (and is overconfident: with K=20 most RQs get 0 or 1).
  * twins: share of *persona-bootstrap resamples* in which the twin panel
    reaches the human conclusion of the same resampled personas (paired). It
    measures panel-composition uncertainty, not generation noise. Its harmonized
    variant `twin_boot_pass_rate_fixed_ref` compares every resampled twin
    panel with the fixed full-panel human conclusion, like the forecaster.
Both are probabilities of reaching the human conclusion, but they are not the
same random experiment; decision_information_gain therefore offers Jeffreys
smoothing ((k + 0.5) / (n + 1)) instead of hard eps clipping and an eps grid.

Option lists: generic write-in catch-alls ("Others - Please specify", "Other
specified option") are not shown to the model (`strip_write_in_options`); they
are re-inserted with share 0 so distributions align with the human items.

`num_samples` controls K; `SYSTEM_INSTRUCTION_VARIANTS` (opt-in via
`diversify_prior`) rotates the forecaster persona across samples to widen an
overconfident prior without changing the information given. Output frames have
the
shape of evaluate_predictions's rq_level_rqs.csv / rq_level_checks.csv
(`twin_boot_pass_rate` holds the forecast pass rate; the former duplicate
`forecast_pass_rate` column is no longer written, readers accept either) so
arms join on (study_id, rq_id).

Failures: a `PermanentRPCError` propagates immediately. Other per-call RPC or
parse failures are recorded and excluded; above `max_failure_frac` of calls the
run raises `ForecastFailureBudgetExceeded`. Nothing is ever fabricated.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import re
import types
from typing import Any, Optional, cast

import numpy as np
import pandas as pd

from synthetic_respondent_eval import exponential_backoff_retry
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import research_question_metrics as rqm
from synthetic_respondent_eval import study_timeline

PRIOR_NONE = "none"
PRIOR_STUDIES = "prior_studies"
PRIOR_VARIANTS: tuple[str, ...] = (PRIOR_NONE, PRIOR_STUDIES)

PROFILE_STUDY_ID = study_timeline.PROFILE_STUDY_ID
INSIGHTS_COLUMN = "Study inisghts and recommendations"  # sic (source column).
DESCRIPTION_COLUMN = "Description"
NAME_COLUMN = "Study Name"
STUDY_ID_COLUMN = "Study ID"

PANEL_DESCRIPTION = (
    "A longitudinal survey panel of respondents who answer a series of"
    " studies over several months. Override PANEL_DESCRIPTION or pass"
    " panel_description with your target population details."
)

SYSTEM_INSTRUCTION = (
    "You are an expert survey researcher who forecasts the aggregate results of"
    " surveys before they are fielded. Give calibrated, realistic forecasts of"
    " how this specific panel answers; do not assume every respondent answers"
    " the same way."
)

SYSTEM_INSTRUCTION_VARIANTS: tuple[str, ...] = (
    SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION
    + " Think like a skeptical market researcher who has"
    " often seen panels contradict the conventional wisdom.",
    SYSTEM_INSTRUCTION
    + " Think like a creator-economy practitioner who"
    " knows how professional creators actually run brand deals.",
    SYSTEM_INSTRUCTION
    + " Think like a statistician: spread probability"
    " where the evidence is thin and avoid extreme percentages.",
)

_WRITE_IN_PATTERN = re.compile(
    r"^(others?|others? - please specify|other \(please specify\)"
    r"|other specified option|other - specify)$",
    re.IGNORECASE,
)
_PROFILE_SKIP_PATTERN = re.compile(r"\b(id|url|name|count)\b", re.IGNORECASE)


class LeakageError(AssertionError):
  """Raised when forecast context would include the target or later studies."""


class UndatedStudyError(ValueError):
  """Raised when a chronological context is requested for an undated target."""


class ForecastParseError(ValueError):
  """Raised when a model response is not a valid forecast."""


class ForecastFailureBudgetExceeded(RuntimeError):
  """Raised when too many forecast calls fail."""


# ---- study timeline -----------------------------------------------------------


def parse_study_timeline(csv_text: str) -> study_timeline.StudyTimeline:
  """Parses study_timeline.csv text (see study_timeline.py)."""
  return study_timeline.parse_study_timeline_text(csv_text)


def prior_study_ids(
    target: str, timeline: study_timeline.StudyTimeline
) -> list[str]:
  """Studies that ended strictly before the target study started."""
  window = timeline.windows.get(target)
  if window is None or not window.is_dated:
    raise UndatedStudyError(
        f"{target} has no fielding dates in the study timeline, so no"
        " chronological prior context can be built for it."
    )
  ids = [
      sid
      for sid in timeline.dated_study_ids
      if sid != target and timeline.ends_strictly_before_start_of(sid, target)
  ]
  assert_no_leakage(target, ids, timeline)
  return ids


def assert_no_leakage(
    target: str,
    included: Sequence[str],
    timeline: study_timeline.StudyTimeline,
    prompt: Optional[str] = None,
    forbidden_texts: Sequence[str] = (),
) -> None:
  """Fails unless every included study ended before the target started.

  Args:
    target: Target study id.
    included: Study ids whose data or findings enter the prompt.
    timeline: Parsed study timeline.
    prompt: Optional final prompt text to scan.
    forbidden_texts: Texts (e.g. findings of the target / later / undated
      studies) that must not occur in `prompt`.

  Raises:
    LeakageError: On any violation.
  """
  window = timeline.windows.get(target)
  if included and (window is None or not window.is_dated):
    raise LeakageError(f"Prior context for undated target {target}.")
  for sid in included:
    w = timeline.windows.get(sid)
    if sid == target:
      raise LeakageError(f"Target study {target} included in its own context.")
    if w is None or not w.is_dated:
      raise LeakageError(f"Undated study {sid} included for {target}.")
    if (
        window is None
        or window.fielding_start is None
        or w.fielding_end is None
    ):
      raise LeakageError(f"Cannot order {sid} against {target}.")
    if not w.fielding_end < window.fielding_start:
      raise LeakageError(
          f"{sid} (ends {w.fielding_end}) does not end before {target} starts"
          f" ({window.fielding_start})."
      )
  if prompt is not None:
    for text in forbidden_texts:
      snippet = str(text).strip()[:200]
      if len(snippet) >= 40 and snippet in prompt:
        raise LeakageError(
            f"Forbidden study findings text found in the prompt for {target}:"
            f" {snippet[:80]!r}"
        )


# ---- human data -------------------------------------------------------------


def _group_options(g: pd.DataFrame) -> list[str]:
  for col in ("Options", "options"):
    if col in g.columns:
      for val in g[col].dropna():
        parsed = rqm.discrete_option_matcher.parse_options_value(val)
        if parsed:
          return parsed
  return []


def item_options_map(
    human_long: pd.DataFrame,
) -> dict[tuple[str, str], list[str]]:
  """Options per (study, item) from description, Options column, or unique points."""
  out: dict[tuple[str, str], list[str]] = {}
  for key, g in human_long.groupby(["Study id", "Data description"]):
    study, desc = (str(k) for k in cast(tuple[Any, Any], key))
    opts = rqm.item_options(desc) or _group_options(g)
    if not opts and "Data point" in g.columns:
      opts = sorted(
          {str(x).strip() for x in g["Data point"].dropna() if str(x).strip()}
      )
    if opts:
      out[(study, desc)] = opts
  return out


def item_question_types(human_long: pd.DataFrame) -> dict[tuple[str, str], str]:
  """Majority question type per (study, item) via question_type_classifier."""
  out = {}
  for key, g in human_long.groupby(["Study id", "Data description"]):
    study, desc = (str(k) for k in cast(tuple[Any, Any], key))
    effective_desc = desc
    if not rqm.item_options(desc):
      fallback_opts = _group_options(g)
      if fallback_opts:
        effective_desc = f"{desc} - Options: {', '.join(fallback_opts)}"
    votes = collections.Counter(
        question_type_classifier.infer_question_type(
            types.SimpleNamespace(
                data_type=dtype,
                data_description=effective_desc,
                data_point=point,
            )
        ).value
        for dtype, point in zip(g["Data type"], g["Data point"])
    )
    out[(study, desc)] = votes.most_common(1)[0][0]
  return out


def human_long_to_predictions(
    human_long: pd.DataFrame, qtypes: Mapping[tuple[str, str], str]
) -> pd.DataFrame:
  """Full-panel human answers in the predictions-frame layout (twin = human)."""
  qt = [
      qtypes[(str(s), str(d))]
      for s, d in zip(human_long["Study id"], human_long["Data description"])
  ]
  frame = pd.DataFrame({
      "iteration_id": 0,
      "user_id": human_long["User"].astype(str),
      "study_id": human_long["Study id"].astype(str),
      "data_description": human_long["Data description"].astype(str),
      "question_type": qt,
      "ground_truth_point": human_long["Data point"],
      "predicted_response_text": human_long["Data point"],
  })
  if "Options" in human_long.columns:
    frame["options"] = human_long["Options"]
  elif "options" in human_long.columns:
    frame["options"] = human_long["options"]
  return frame[frame["question_type"].isin(rqm.CLOSED_TYPES)].reset_index(
      drop=True
  )


def merge_coded_labels_into_human_long(
    human_long: pd.DataFrame,
    coded_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str], str]]:
  """Appends synthetic closed rows from stance_coder to human_long.

  Args:
    human_long: Consolidated human long-format data frame.
    coded_labels: Output frame from stance_coder (`coded_labels.csv`).

  Returns:
    Tuple of (augmented human_long frame, coded item question types map).
  """
  required = (
      "user_id",
      "study_id",
      "data_description",
      "question_type",
      "ground_truth_point",
  )
  missing = [col for col in required if col not in coded_labels.columns]
  if missing:
    raise ValueError(f"Coded labels missing required columns: {missing}")
  bad_types = ~coded_labels["question_type"].isin(rqm.CLOSED_TYPES)
  if bad_types.any():
    raise ValueError("Coded labels must use closed-ended question types.")
  existing_descriptions = set(human_long["Data description"].astype(str))
  overlapping = sorted(
      set(coded_labels["data_description"].astype(str)) & existing_descriptions
  )
  if overlapping:
    raise ValueError(
        f"Coded items collide with existing items: {overlapping[:3]}"
    )
  coded_qtypes = {
      (str(study), str(desc)): str(qtype)
      for study, desc, qtype in zip(
          coded_labels["study_id"],
          coded_labels["data_description"],
          coded_labels["question_type"],
      )
  }
  data_ids = (
      coded_labels["data_id"].astype(str)
      if "data_id" in coded_labels.columns
      else ""
  )
  synthetic_long = pd.DataFrame({
      "User": coded_labels["user_id"].astype(str),
      "Study id": coded_labels["study_id"].astype(str),
      "Data id": data_ids,
      "Data type": "SURVEY",
      "Data description": coded_labels["data_description"].astype(str),
      "Data point": coded_labels["ground_truth_point"],
  })
  combined_long = pd.concat(
      [human_long, synthetic_long], ignore_index=True, sort=False
  )
  return combined_long, coded_qtypes


def study_descriptions(human_long: pd.DataFrame) -> dict[str, list[str]]:
  """Sorted item descriptions per study (used to resolve item references)."""
  return {
      str(s): sorted(str(d) for d in g["Data description"].unique())
      for s, g in human_long.groupby("Study id")
  }


@dataclasses.dataclass(frozen=True)
class ItemShares:
  description: str
  question_type: str
  options: list[str]
  shares: list[float]
  n: int


def closed_item_shares(
    study_long: pd.DataFrame, qtypes: Mapping[tuple[str, str], str]
) -> list[ItemShares]:
  """Full-panel option shares of every parseable closed item of one study."""
  out = []
  for key, g in study_long.groupby(["Study id", "Data description"]):
    study, desc = (str(k) for k in cast(tuple[Any, Any], key))
    qtype = qtypes[(study, desc)]
    if qtype not in rqm.CLOSED_TYPES:
      continue
    options = rqm.item_options(desc) or _group_options(g)
    if not options:
      continue
    sels = [rqm.parse_selection(p, options, qtype) for p in g["Data point"]]
    sels = [s for s in sels if s]
    if not sels:
      continue
    shares = [
        sum(i in s for s in sels) / len(sels) for i in range(len(options))
    ]
    out.append(ItemShares(desc, qtype, options, shares, len(sels)))
  return out


def profile_marginals(
    profile_long: pd.DataFrame, max_levels: int = 15
) -> list[tuple[str, list[tuple[str, float]], int]]:
  """Low-cardinality Profile attributes as (attribute, [(value, share)], n)."""
  out = []
  for desc, g in profile_long.groupby("Data description"):
    desc = str(desc)
    if _PROFILE_SKIP_PATTERN.search(desc):
      continue
    answers = [str(p) for p in g["Data point"].dropna()]
    if not answers:
      continue
    counts = collections.Counter(
        v.strip() for a in answers for v in a.split(";") if v.strip()
    )
    if len(counts) > max_levels:
      continue
    n = len(answers)
    out.append((desc, [(v, c / n) for v, c in counts.most_common()], n))
  return out


# ---- prompt construction ----------------------------------------------------


def question_text(description: str) -> str:
  m = re.search(r'The question was: "(.*?)"\.', description, re.DOTALL)
  return (
      m.group(1).strip() if m else re.sub(r"^\[\w+\]\s*", "", description)[:300]
  )


def _strip_tag(description: str) -> str:
  return re.sub(r"^\[(single|multiple)\]\s*", "", description)


@dataclasses.dataclass(frozen=True)
class ForecastTarget:
  """One distribution the model must forecast."""

  key: str
  description: str
  question_type: str
  options: tuple[str, ...]
  segment_group: Optional[str] = None
  segment_description: str = ""
  segment_options: tuple[str, ...] = ()
  # Options shown to the model (write-in catch-alls removed); empty = options.
  forecast_options: tuple[str, ...] = ()

  @property
  def prompted_options(self) -> tuple[str, ...]:
    return self.forecast_options or self.options


def is_write_in_option(label: str) -> bool:
  """Whether an option is a generic free-text write-in catch-all."""
  return bool(_WRITE_IN_PATTERN.match(str(label).strip()))


def forecast_targets(
    spec: Mapping[str, Any],
    descriptions_by_study: Mapping[str, Sequence[str]],
    qtypes: Mapping[tuple[str, str], str],
    strip_write_in_options: bool = True,
    options_by_item: Optional[Mapping[tuple[str, str], Sequence[str]]] = None,
) -> list[ForecastTarget]:
  """Distributions needed to evaluate every check of an RQ spec."""
  sid = spec["study_id"]
  descs = descriptions_by_study[sid]
  needed: list[tuple[str, Optional[str], Optional[Mapping[str, Any]]]] = []
  for check in spec["checks"]:
    seg_spec = rqm.check_segment(check)
    for ref, g in rqm.check_targets(check):
      needed.append(
          (rqm.resolve_item(descs, ref), g, seg_spec if g is not None else None)
      )
  item_keys: dict[str, str] = {}
  targets: dict[tuple[str, Optional[str]], ForecastTarget] = {}
  for desc, group, seg in needed:
    if (desc, group) in targets:
      continue
    item_key = item_keys.setdefault(desc, f"item_{len(item_keys) + 1}")
    qtype = qtypes[(sid, desc)]
    options = list(
        (options_by_item or {}).get((sid, desc)) or rqm.item_options(desc)
    )
    if qtype not in rqm.CLOSED_TYPES or not options:
      raise rqm.SpecError(f"Not a closed item with options: {desc[:120]!r}")
    seg_desc, seg_opts = "", ()
    if seg is not None and group is not None:
      explicit_study = seg.get("study_id")
      if explicit_study:
        seg_study = str(explicit_study)
        seg_desc = rqm.resolve_item(
            descriptions_by_study.get(seg_study, ()), seg["item"]
        )
      else:
        try:
          seg_study = sid
          seg_desc = rqm.resolve_item(
              descriptions_by_study.get(sid, ()), seg["item"]
          )
        except rqm.SpecError:
          matches: list[tuple[str, str]] = []
          for cand_sid, cand_descs in descriptions_by_study.items():
            if cand_sid == sid:
              continue
            try:
              matches.append(
                  (cand_sid, rqm.resolve_item(cand_descs, seg["item"]))
              )
            except rqm.SpecError:
              continue
          if len(matches) != 1:
            raise
          seg_study, seg_desc = matches[0]
      seg_all = list(
          (options_by_item or {}).get((seg_study, seg_desc))
          or rqm.item_options(seg_desc)
      )
      if not seg_all:
        seg_all = list(
            dict.fromkeys([*seg.get("group_a", ()), *seg.get("group_b", ())])
        )
      labels = seg["group_a"] if group == rqm.SEGMENT_A else seg["group_b"]
      seg_opts = tuple(seg_all[i] for i in rqm.resolve_options(seg_all, labels))
    prompted: tuple[str, ...] = ()
    if strip_write_in_options:
      kept = tuple(o for o in options if not is_write_in_option(o))
      if kept and len(kept) < len(options):
        prompted = kept
    targets[(desc, group)] = ForecastTarget(
        key=item_key if group is None else f"{item_key}__segment_{group}",
        description=desc,
        question_type=qtype,
        options=tuple(options),
        segment_group=group,
        segment_description=seg_desc,
        segment_options=seg_opts,
        forecast_options=prompted,
    )
  return list(targets.values())


def _format_targets(targets: Sequence[ForecastTarget]) -> str:
  lines = []
  for t in targets:
    kind = (
        "multi-select: each percent is the share of respondents selecting"
        " that option; percents need not sum to 100"
        if t.question_type == rqm.MULTI_SELECT
        else "single-select: percents across options sum to 100"
    )
    lines.append(f"[{t.key}] ({kind})")
    if t.segment_group is not None:
      lines.append(
          '  Population: ONLY respondents who answered the question "'
          f'{question_text(t.segment_description)}" with any of: '
          + "; ".join(f'"{o}"' for o in t.segment_options)
      )
    else:
      lines.append("  Population: all respondents of this survey.")
    lines.append(f"  Item: {_strip_tag(t.description)}")
    lines.append("  Options to forecast: " + " | ".join(t.prompted_options))
    lines.append("")
  return "\n".join(lines)


def format_prior_context(
    prior_ids: Sequence[str],
    timeline: study_timeline.StudyTimeline,
    directory: pd.DataFrame,
    human_long: pd.DataFrame,
    qtypes: Mapping[tuple[str, str], str],
) -> str:
  """Insights + aggregate full-panel answers of earlier studies."""
  blocks = []
  by_id = {str(r[STUDY_ID_COLUMN]): r for _, r in directory.iterrows()}
  for sid in prior_ids:
    w = timeline.window(sid)
    study_long = human_long[human_long["Study id"] == sid]
    head = f"=== {sid}"
    if sid in by_id:
      head += f": {by_id[sid][NAME_COLUMN]}"
    head += f" (fielded {w.fielding_start} to {w.fielding_end}) ==="
    lines = [head]
    if sid == PROFILE_STUDY_ID:
      lines.append("Panel profile marginals (share of panel members):")
      for desc, values, n in profile_marginals(study_long):
        vals = "; ".join(f"{v} {s:.0%}" for v, s in values)
        lines.append(f"- {desc} (n={n}): {vals}")
    else:
      if sid in by_id:
        insights = str(by_id[sid].get(INSIGHTS_COLUMN, "") or "").strip()
        if insights and insights.lower() != "nan":
          lines.append("Researchers' insights and recommendations:")
          lines.append(insights)
      lines.append("Aggregate answers (full panel, % of respondents):")
      for it in closed_item_shares(study_long, qtypes):
        kind = "multi" if it.question_type == rqm.MULTI_SELECT else "single"
        vals = "; ".join(f"{o} {s:.0%}" for o, s in zip(it.options, it.shares))
        lines.append(
            f'- "{question_text(it.description)}" ({kind}-select,'
            f" n={it.n}): {vals}"
        )
    blocks.append("\n".join(lines))
  return "\n\n".join(blocks)


def build_prompt(
    *,
    panel_description: str,
    study_name: str,
    study_description: str,
    targets: Sequence[ForecastTarget],
    prior_context: str = "",
) -> str:
  """User prompt asking for a JSON forecast of every target distribution."""
  parts = [
      "PANEL\n" + panel_description,
      f"TARGET SURVEY (not yet fielded)\n{study_name}\n{study_description}",
  ]
  if prior_context:
    parts.append(
        "EVIDENCE FROM EARLIER SURVEYS OF THE SAME PANEL (all fielded before"
        " the target survey)\n"
        + prior_context
    )
  parts.append(
      "TASK\nForecast, for each item below, the percentage of respondents in"
      " the stated population who choose each answer option. Return one entry"
      " per option, using the option labels exactly as given.\n\n"
      + _format_targets(targets)
  )
  return "\n\n".join(parts)


def build_response_schema(targets: Sequence[ForecastTarget]) -> dict[str, Any]:
  """JSON response schema with option labels enforced as enums."""
  props = {}
  for t in targets:
    props[t.key] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "option": {"type": "string", "enum": list(t.prompted_options)},
                "percent": {"type": "number"},
            },
            "required": ["option", "percent"],
        },
    }
  return {
      "type": "object",
      "properties": props,
      "required": [t.key for t in targets],
  }


# ---- parsing and scoring ----------------------------------------------------


def parse_forecast(
    text: str,
    targets: Sequence[ForecastTarget],
    single_sum_tolerance: float = 0.5,
) -> dict[str, list[float]]:
  """Parses a model response into option shares (fractions) per target key.

  Single-select shares are renormalized to sum to 1 when their raw sum lies in
  [100 * (1 - tol), 100 * (1 + tol)]; outside that range the response is
  rejected. Options not shown to the model (write-ins) get share 0.

  Args:
    text: Raw model text (JSON).
    targets: Forecast targets the response must cover.
    single_sum_tolerance: Relative tolerance on single-select percent sums.

  Returns:
    {target key: [share per option, in target option order]}.

  Raises:
    ForecastParseError: When the response is not a complete valid forecast.
  """
  try:
    doc = json.loads(text)
  except (TypeError, ValueError) as e:
    raise ForecastParseError(
        f"Response is not JSON: {str(text)[:200]!r}"
    ) from e
  if not isinstance(doc, dict):
    raise ForecastParseError("Response JSON is not an object.")
  out = {}
  for t in targets:
    entries = doc.get(t.key)
    if not isinstance(entries, list):
      raise ForecastParseError(f"Missing forecast for {t.key}.")
    values: dict[str, float] = {}
    prompted = t.prompted_options
    for e in entries:
      if not isinstance(e, dict) or "option" not in e or "percent" not in e:
        raise ForecastParseError(f"Malformed entry in {t.key}: {e!r}")
      label = str(e["option"])
      if label not in prompted:
        raise ForecastParseError(f"Unknown option {label!r} in {t.key}.")
      if label in values:
        raise ForecastParseError(f"Duplicate option {label!r} in {t.key}.")
      pct = float(e["percent"])
      if not np.isfinite(pct) or pct < 0 or pct > 100:
        raise ForecastParseError(f"Percent out of range in {t.key}: {pct}")
      values[label] = pct
    missing = [o for o in prompted if o not in values]
    if missing:
      raise ForecastParseError(f"{t.key} misses options {missing}.")
    pcts = np.array([values.get(o, 0.0) for o in t.options])
    if t.question_type == rqm.MULTI_SELECT:
      shares = pcts / 100.0
    else:
      total = float(pcts.sum())
      lo, hi = 100 * (1 - single_sum_tolerance), 100 * (
          1 + single_sum_tolerance
      )
      if not lo <= total <= hi:
        raise ForecastParseError(f"{t.key} percents sum to {total:.1f}.")
      shares = pcts / total
    out[t.key] = [float(x) for x in shares]
  return out


def forecast_distribution_fn(
    targets: Sequence[ForecastTarget],
    shares: Mapping[str, Sequence[float]],
    descriptions: Sequence[str],
) -> rqm.DistributionFn:
  """DistributionFn over one forecast sample, for rqm.check_conclusion."""
  by_desc = {(t.description, t.segment_group): t for t in targets}

  def dist_fn(ref: str, group: Optional[str]) -> rqm.ShareDistribution:
    desc = rqm.resolve_item(descriptions, ref)
    t = by_desc.get((desc, group))
    if t is None or t.key not in shares:
      raise rqm.SpecError(f"No forecast target for {desc[:80]!r} / {group}")
    vals = np.asarray(shares[t.key], dtype=float)
    if len(vals) != len(t.options):
      if len(vals) != len(t.prompted_options):
        raise rqm.SpecError(
            f"Forecast {t.key} has {len(vals)} shares for"
            f" {len(t.options)} options."
        )
      by_label = dict(zip(t.prompted_options, vals))
      vals = np.array([by_label.get(o, 0.0) for o in t.options])
    return rqm.ShareDistribution(
        options=list(t.options),
        question_type=t.question_type,
        shares=vals,
        polarity=rqm.option_polarity(t.options),
    )

  return dist_fn


def _hashable(concl: Any) -> Any:
  if isinstance(concl, np.ndarray):
    return tuple(int(i) for i in np.argsort(-concl, kind="stable"))
  return concl


# ---- running ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RQRequest:
  """Prompt and targets of one RQ (sampled `num_samples` times)."""

  study_id: str
  rq_id: str
  prompt: str
  schema: dict[str, Any]
  targets: tuple[ForecastTarget, ...]
  included_studies: tuple[str, ...]


@dataclasses.dataclass
class ForecastSample:
  study_id: str
  rq_id: str
  sample_index: int
  raw_text: str = ""
  shares: Optional[dict[str, list[float]]] = None
  error: str = ""
  prompt_sha: str = ""


def system_instruction_for(sample_index: int, diversify_prior: bool) -> str:
  """System instruction of one sample (rotated when diversifying the prior)."""
  if not diversify_prior:
    return SYSTEM_INSTRUCTION
  return SYSTEM_INSTRUCTION_VARIANTS[
      sample_index % len(SYSTEM_INSTRUCTION_VARIANTS)
  ]


def prompt_sha(
    req: RQRequest,
    model: str = "",
    diversify_prior: bool = False,
) -> str:
  """Fingerprint of everything that determines a forecast sample."""
  system: Any = (
      list(SYSTEM_INSTRUCTION_VARIANTS)
      if diversify_prior
      else SYSTEM_INSTRUCTION
  )
  payload = json.dumps([req.prompt, req.schema, system, model], sort_keys=True)
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_requests(
    specs: Sequence[Mapping[str, Any]],
    *,
    prior_data: str,
    human_long: pd.DataFrame,
    directory: pd.DataFrame,
    timeline: study_timeline.StudyTimeline,
    qtypes: Mapping[tuple[str, str], str],
    panel_description: str = PANEL_DESCRIPTION,
    strip_write_in_options: bool = True,
) -> tuple[list[RQRequest], list[dict[str, Any]]]:
  """Builds one request per scorable RQ and a per-RQ context manifest.

  Args:
    specs: Parsed RQ specs.
    prior_data: One of PRIOR_VARIANTS.
    human_long: Consolidated long-format human data.
    directory: Study directory (Study ID, Study Name, Description, insights).
    timeline: Parsed study timeline.
    qtypes: (study, item) -> question type.
    panel_description: Data-free description of the panel.
    strip_write_in_options: Hide generic write-in options from the model.

  Returns:
    (requests, manifest rows). Skipped RQs appear only in the manifest, with
    a `skip_reason`.
  """
  if prior_data not in PRIOR_VARIANTS:
    raise ValueError(f"prior_data must be one of {PRIOR_VARIANTS}")
  descriptions_by_study = study_descriptions(human_long)
  options_by_item = item_options_map(human_long)
  by_id = {str(r[STUDY_ID_COLUMN]): r for _, r in directory.iterrows()}
  all_insights = {
      sid: str(r.get(INSIGHTS_COLUMN, "") or "") for sid, r in by_id.items()
  }
  requests, manifest = [], []
  context_cache: dict[str, tuple[list[str], str]] = {}
  for spec in specs:
    sid, rid = spec["study_id"], spec["rq_id"]
    row = {
        "study_id": sid,
        "rq_id": rid,
        "prior_data": prior_data,
        "included_studies": "",
        "skip_reason": "",
    }
    if spec.get("not_scored_reason"):
      row["skip_reason"] = "not_scored: " + str(spec["not_scored_reason"])
      manifest.append(row)
      continue
    included: list[str] = []
    prior_context = ""
    if prior_data == PRIOR_STUDIES:
      if sid not in context_cache:
        try:
          ids = prior_study_ids(sid, timeline)
        except UndatedStudyError as e:
          logging.warning("SKIPPING %s/%s for prior_studies: %s", sid, rid, e)
          print(f"⚠️ SKIP {sid}/{rid} (prior_studies): {e}")
          row["skip_reason"] = f"undated_target: {e}"
          manifest.append(row)
          continue
        context_cache[sid] = (
            ids,
            format_prior_context(ids, timeline, directory, human_long, qtypes),
        )
      included, prior_context = context_cache[sid]
    targets = forecast_targets(
        spec,
        descriptions_by_study,
        qtypes,
        strip_write_in_options=strip_write_in_options,
        options_by_item=options_by_item,
    )
    info = by_id.get(sid)
    if info is None:
      info = {
          STUDY_ID_COLUMN: sid,
          NAME_COLUMN: sid,
          DESCRIPTION_COLUMN: f"Survey study {sid}.",
          INSIGHTS_COLUMN: "",
      }
    prompt = build_prompt(
        panel_description=panel_description,
        study_name=str(info[NAME_COLUMN]),
        study_description=str(info[DESCRIPTION_COLUMN]),
        targets=targets,
        prior_context=prior_context,
    )
    forbidden = [txt for s, txt in all_insights.items() if s not in included]
    assert_no_leakage(
        sid, included, timeline, prompt=prompt, forbidden_texts=forbidden
    )
    requests.append(
        RQRequest(
            sid,
            rid,
            prompt,
            build_response_schema(targets),
            tuple(targets),
            tuple(included),
        )
    )
    row["included_studies"] = ";".join(included)
    row["n_targets"] = len(targets)
    row["prompt_chars"] = len(prompt)
    manifest.append(row)
  return requests, manifest


GenerateFn = Callable[[str, str, dict[str, Any]], str]


def run_forecasts(
    requests: Sequence[RQRequest],
    generate_fn: GenerateFn,
    *,
    num_samples: int,
    max_workers: int = 8,
    max_failure_frac: float = 0.05,
    fingerprint: Callable[[RQRequest], str] = prompt_sha,
    completed: Sequence[ForecastSample] = (),
    on_sample: Optional[Callable[[ForecastSample], None]] = None,
    diversify_prior: bool = False,
) -> list[ForecastSample]:
  """Draws `num_samples` forecasts per request.

  Args:
    requests: RQ requests from build_requests.
    generate_fn: (system_instruction, prompt, response_schema) -> response text.
      Must raise on RPC errors (never fabricate).
    num_samples: Independent samples per RQ.
    max_workers: Concurrent calls.
    max_failure_frac: Tolerated share of failed calls (RPC or parse).
    fingerprint: Request -> fingerprint stored in `prompt_sha`.
    completed: Successful samples of an earlier, interrupted run; reused only
      when their (study, rq, sample index, fingerprint) match exactly.
    on_sample: Called with every new sample as it completes (checkpointing).
    diversify_prior: Rotate SYSTEM_INSTRUCTION_VARIANTS across samples (the
      fingerprint must then be computed with diversify_prior=True too).

  Returns:
    All samples (failed ones carry `error`).

  Raises:
    PermanentRPCError: Propagated immediately.
    ForecastFailureBudgetExceeded: When failures exceed the budget.
  """
  shas = {(r.study_id, r.rq_id): fingerprint(r) for r in requests}
  reused = {}
  for c in completed:
    key = (c.study_id, c.rq_id)
    if (
        c.shares is not None
        and not c.error
        and key in shas
        and c.prompt_sha == shas[key]
        and c.sample_index < num_samples
    ):
      reused[(c.study_id, c.rq_id, c.sample_index)] = c
  jobs = [
      (r, k)
      for r in requests
      for k in range(num_samples)
      if (r.study_id, r.rq_id, k) not in reused
  ]
  budget = int(np.floor(max_failure_frac * len(requests) * num_samples))
  if reused:
    print(f"Reusing {len(reused)} checkpointed samples; {len(jobs)} to go.")

  def one(req: RQRequest, k: int) -> ForecastSample:
    sample = ForecastSample(
        req.study_id, req.rq_id, k, prompt_sha=shas[(req.study_id, req.rq_id)]
    )
    try:
      sample.raw_text = generate_fn(
          system_instruction_for(k, diversify_prior), req.prompt, req.schema
      )
      sample.shares = parse_forecast(sample.raw_text, req.targets)
    except exponential_backoff_retry.PermanentRPCError:
      raise
    except exponential_backoff_retry.PROGRAMMING_ERRORS:
      raise  # A code bug must crash, not become an RPC/parse drop.
    except Exception as e:  # pylint: disable=broad-exception-caught
      sample.error = f"{type(e).__name__}: {e}"[:500]
    return sample

  out: list[ForecastSample] = list(reused.values())
  failures = 0
  with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    futures = [pool.submit(one, r, k) for r, k in jobs]
    try:
      for fut in concurrent.futures.as_completed(futures):
        s = fut.result()
        out.append(s)
        if on_sample is not None:
          on_sample(s)
        if len(out) % 50 == 0:
          print(
              f"{len(out)}/{len(requests) * num_samples} samples done"
              f" ({failures} failed).",
              flush=True,
          )
        if s.error:
          failures += 1
          logging.warning(
              "Forecast failed %s/%s#%d: %s",
              s.study_id,
              s.rq_id,
              s.sample_index,
              s.error,
          )
          if failures > budget:
            raise ForecastFailureBudgetExceeded(
                f"{failures} of {len(jobs)} forecast calls failed (budget"
                f" {budget}); last error: {s.error}"
            )
    except BaseException:
      for f in futures:
        f.cancel()
      raise
  out.sort(key=lambda s: (s.study_id, s.rq_id, s.sample_index))
  return out


def sample_key(study_id: str, rq_id: str, sample_index: int) -> str:
  """Stable batch item key of one forecast sample."""
  return f"{study_id}__{rq_id}__{sample_index:03d}"


def assemble_samples(
    requests: Sequence[RQRequest],
    outputs: Mapping[str, tuple[str, str]],
    *,
    num_samples: int,
    fingerprint: Callable[[RQRequest], str] = prompt_sha,
    max_failure_frac: float = 0.05,
) -> list[ForecastSample]:
  """Builds samples from batch outputs {sample_key: (text, error)}.

  Missing keys count as failures. Raises ForecastFailureBudgetExceeded when
  failures (RPC or parse) exceed `max_failure_frac` of all samples.

  Args:
    requests: RQ requests that were submitted.
    outputs: sample_key -> (response text, error message or "").
    num_samples: Samples submitted per request.
    fingerprint: Request -> fingerprint stored in `prompt_sha`.
    max_failure_frac: Tolerated share of failed samples.

  Returns:
    All samples, failed ones carrying `error`.
  """
  out = []
  for req in requests:
    sha = fingerprint(req)
    for k in range(num_samples):
      sample = ForecastSample(req.study_id, req.rq_id, k, prompt_sha=sha)
      text, error = outputs.get(
          sample_key(req.study_id, req.rq_id, k), ("", "missing batch output")
      )
      sample.raw_text = text
      if error:
        sample.error = error[:500]
      else:
        try:
          sample.shares = parse_forecast(text, req.targets)
        except ForecastParseError as e:
          sample.error = f"ForecastParseError: {e}"[:500]
      out.append(sample)
  failures = [s for s in out if s.error]
  if len(failures) > int(np.floor(max_failure_frac * len(out))):
    raise ForecastFailureBudgetExceeded(
        f"{len(failures)} of {len(out)} batch forecasts failed; first error:"
        f" {failures[0].error}"
    )
  return out


def samples_to_jsonl(samples: Sequence[ForecastSample]) -> str:
  return "".join(json.dumps(dataclasses.asdict(s)) + "\n" for s in samples)


def samples_from_jsonl(text: str) -> list[ForecastSample]:
  return [
      ForecastSample(**json.loads(line))
      for line in text.splitlines()
      if line.strip()
  ]


def evaluate_forecasts(
    specs: Sequence[Mapping[str, Any]],
    requests: Sequence[RQRequest],
    samples: Sequence[ForecastSample],
    reference_predictions: pd.DataFrame,
    *,
    descriptions_by_study: Mapping[str, Sequence[str]],
    manifest: Sequence[Mapping[str, Any]] = (),
    segment_answers: Optional[Mapping[tuple[str, str], pd.DataFrame]] = None,
    cfg: rqm.BootstrapConfig = rqm.BootstrapConfig(),
    extra_columns: Optional[Mapping[str, Any]] = None,
    fingerprint: Optional[Callable[[RQRequest], str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Scores forecast samples against the human conclusion of every check.

  The requests may come from older specs than `specs` (rescoring saved
  samples): checks whose distributions were never forecast are skipped, and
  the RQ is scored on the remaining checks with `forecast_partial=True` (its
  pass rate is then an upper bound relative to the full conjunction).

  Args:
    specs: Parsed RQ specs.
    requests: The requests the samples answer (for targets).
    samples: Forecast samples (failed ones are excluded).
    reference_predictions: Frame whose ground truth defines the human conclusion
      (twin run all_predictions, or human_long_to_predictions).
    descriptions_by_study: Item descriptions used to resolve references.
    manifest: build_requests manifest (skip reasons).
    segment_answers: Human answers for segment membership.
    cfg: Bootstrap config for the human ceiling.
    extra_columns: Constant columns added to every RQ row.
    fingerprint: Optional request fingerprint; when given, `stale_sample_share`
      reports the share of samples drawn with a different prompt than the one
      the current inputs (specs, timeline, directory) would produce.

  Returns:
    (rq_frame, check_frame) shaped like evaluate_predictions --analyses=rq
    outputs.
  """
  ref_rqs, _ = rqm.evaluate_specs(
      reference_predictions,
      specs,
      cfg=cfg,
      segment_answers=segment_answers,
      self_check=True,
  )
  ref_by_key = {(r["study_id"], r["rq_id"]): r for _, r in ref_rqs.iterrows()}
  prepared = rqm.prepare_predictions(reference_predictions)
  evaluators: dict[str, rqm.StudyEvaluator] = {}
  req_by_key = {(r.study_id, r.rq_id): r for r in requests}
  skip_by_key = {
      (m["study_id"], m["rq_id"]): m.get("skip_reason", "") for m in manifest
  }
  samples_by_key: dict[tuple[str, str], list[ForecastSample]] = (
      collections.defaultdict(list)
  )
  for s in samples:
    samples_by_key[(s.study_id, s.rq_id)].append(s)
  extra = dict(extra_columns or {})
  rq_rows, check_rows = [], []
  for spec in specs:
    sid, rid = spec["study_id"], spec["rq_id"]
    key = (sid, rid)
    ref = ref_by_key[key]
    base = {
        "study_id": sid,
        "rq_id": rid,
        "research_question": spec.get("research_question", ""),
        "separability": spec.get("separability", "high"),
        "stakes_level": ref.get(
            "stakes_level", spec.get("stakes_level", "medium")
        ),
        "stakes_weight": ref.get("stakes_weight", 1.0),
        "human_state": ref.get("human_state", None),
        "n_checks": len(spec["checks"]),
        **extra,
    }
    if ref["status"] != "scored":
      rq_rows.append(
          {**base, "status": ref["status"], "detail": ref.get("detail", "")}
      )
      continue
    req = req_by_key.get(key)
    if req is None:
      rq_rows.append({
          **base,
          "status": "not_scored",
          "detail": skip_by_key.get(key) or "no forecast request",
      })
      continue
    valid = [s for s in samples_by_key.get(key, []) if s.shares is not None]
    n_total = len(samples_by_key.get(key, []))
    if n_total == 0:
      # E.g. saved samples drawn when this target was undated / not scored.
      rq_rows.append({
          **base,
          "status": "not_scored",
          "detail": "no forecast samples for this RQ",
      })
      continue
    if not valid:
      raise ForecastFailureBudgetExceeded(f"No valid forecast for {sid}/{rid}.")
    if sid not in evaluators:
      evaluators[sid] = rqm.StudyEvaluator(
          prepared[prepared["study_id"] == sid], segment_answers=segment_answers
      )
    ev = evaluators[sid]
    full = {u: 1.0 for u in ev.user_ids}
    descs = descriptions_by_study[sid]
    have = {
        (t.description, t.segment_group)
        for t in req.targets
        if all(t.key in (s.shares or {}) for s in valid)
    }
    check_idx = [
        j
        for j, c in enumerate(spec["checks"])
        if all(
            (rqm.resolve_item(descs, r), g) in have
            for r, g in rqm.check_targets(c)
        )
    ]
    checks = [spec["checks"][j] for j in check_idx]
    n_skipped = len(spec["checks"]) - len(checks)
    if not checks:
      rq_rows.append({
          **base,
          "status": "not_scored",
          "detail": "no forecast for any check of these specs",
      })
      continue
    for c in checks:
      for ref_item in rqm.check_item_refs(c):
        if ev.item(ref_item).description != rqm.resolve_item(descs, ref_item):
          raise rqm.SpecError(
              f"Item reference resolves differently: {ref_item}"
          )
    human = [ev.conclusion(c, rqm.HUMAN, full) for c in checks]
    concls, values = [], []
    for s in valid:
      assert s.shares is not None
      fn = forecast_distribution_fn(req.targets, s.shares, descs)
      res = [rqm.check_conclusion(c, fn) for c in checks]
      concls.append([r[0] for r in res])
      values.append([r[1] for r in res])
    passes = np.array(
        [
            [
                rqm.check_passes(c, h[0], cc)
                for c, h, cc in zip(checks, human, sample)
            ]
            for sample in concls
        ],
        dtype=bool,
    )
    k_req = (
        len(checks)
        if n_skipped or spec.get("min_checks_pass") is None
        else rqm.required_passes(spec)
    )
    rq_pass = rqm.rq_passes(passes, k_req)
    keys = [tuple(_hashable(x) for x in sample) for sample in concls]
    counts = collections.Counter(keys)
    modal_key = max(counts, key=lambda k: (counts[k], -keys.index(k)))
    modal_idx = keys.index(modal_key)
    mean_shares = {
        t.key: list(
            np.mean([s.shares[t.key] for s in valid if s.shares], axis=0)
        )
        for t in req.targets
    }
    mean_fn = forecast_distribution_fn(req.targets, mean_shares, descs)
    mean_pass = (
        sum(
            rqm.check_passes(c, h[0], rqm.check_conclusion(c, mean_fn)[0])
            for c, h in zip(checks, human)
        )
        >= k_req
    )
    for jj, (j, c) in enumerate(zip(check_idx, checks)):
      opts = (
          list(ev.item(c["item"]).options)
          if c["type"] == "top_k_overlap"
          else []
      )
      check_rows.append({
          "study_id": sid,
          "rq_id": rid,
          "check_index": j,
          "check_type": c["type"],
          "human_value": human[jj][1],
          "forecast_value": float(np.nanmean([v[jj] for v in values])),
          "human_conclusion": rqm.describe_conclusion(c, human[jj][0], opts),
          "modal_conclusion": rqm.describe_conclusion(
              c, concls[modal_idx][jj], opts
          ),
          "pass": bool(passes[modal_idx, jj]),
          "check_pass_rate": float(passes[:, jj].mean()),
          "spec": json.dumps(c),
      })
    rq_rows.append({
        **base,
        "status": "scored",
        "pass": bool(rq_pass[modal_idx]),
        "checks_passed": int(passes[modal_idx].sum()),
        "min_personas": ref["min_personas"],
        "twin_boot_pass_rate": float(rq_pass.mean()),
        "human_ceiling": ref["human_ceiling"],
        "modal_share": counts[modal_key] / len(valid),
        "mean_forecast_pass": bool(mean_pass),
        "num_samples": n_total,
        "num_valid_samples": len(valid),
        "included_studies": ";".join(req.included_studies),
        "stale_sample_share": (
            float(np.mean([s.prompt_sha != fingerprint(req) for s in valid]))
            if fingerprint is not None
            else np.nan
        ),
        "forecast_partial": bool(n_skipped),
        "n_checks_forecast": len(checks),
    })
  return pd.DataFrame(rq_rows), pd.DataFrame(check_rows)
