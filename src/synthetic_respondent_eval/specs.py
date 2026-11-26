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
"""Declarative schemas and normalizers for synthetic respondent evaluation."""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any


class QuestionType(str, enum.Enum):
  """Closed and open survey item taxonomy."""

  LIKERT = "likert_ordinal"
  CATEGORICAL = "categorical_nominal"
  MULTI_SELECT = "multi_select"
  NUMERIC = "numeric_continuous"
  OPEN_ENDED = "open_ended_text"


CLOSED_TYPES = frozenset({
    QuestionType.LIKERT.value,
    QuestionType.CATEGORICAL.value,
    QuestionType.MULTI_SELECT.value,
})


class QuestionRole(str, enum.Enum):
  """Five-role question catalog taxonomy."""

  STANDARD = "standard_target"
  CONCEPT_AB = "concept_or_ab_stimulus"
  PROFILE_DUP = "profile_duplicate_target"
  SLICING_ATTR = "grounding_or_slicing_attribute"
  EXCLUDE = "exclude"


VALID_ROLES = frozenset(r.value for r in QuestionRole)
STAKES_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("p0_high", 9.0),
    ("p1_medium", 3.0),
    ("p2_low", 1.0),
)
CHECK_TYPES = frozenset({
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
})
VALID_OPERATORS = frozenset({">=", ">", "<=", "<"})

BYOP_COLUMN_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("user_id", ("user_id", "User", "respondent", "respondent_id", "persona_id", "participant_id")),
    ("study_id", ("study_id", "Study id", "survey", "survey_id", "study", "wave")),
    ("data_description", ("data_description", "Data description", "question_text", "q_text", "question", "question_id")),
    ("ground_truth_point", ("ground_truth_point", "ground_truth", "Data point", "truth", "real_answer", "human_answer")),
    ("predicted_response_text", ("predicted_response_text", "prediction", "response", "twin_answer", "synthetic_answer", "llm_response", "predicted_answer")),
    ("options", ("options", "Options", "choices", "answer_options", "scale_options")),
)

def map_column_aliases(
    columns: Sequence[str] | Any,
    aliases: Sequence[tuple[str, Sequence[str]]] = BYOP_COLUMN_ALIASES,
) -> dict[str, str]:
  """Maps canonical column names to existing columns, matching aliases case-insensitively."""
  cols = [str(c) for c in columns]
  col_set = set(cols)
  lower_map: dict[str, str] = {}
  for col in cols:
    lower_map.setdefault(col.lower(), col)
  mapping: dict[str, str] = {}
  for canonical, candidates in aliases:
    if canonical in col_set:
      continue
    src = next((cand for cand in candidates if cand in col_set), None)
    if src is None:
      src = next((lower_map[cand.lower()] for cand in candidates if cand.lower() in lower_map), None)
    if src is not None:
      mapping[canonical] = src
  return mapping


_VAR_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_CODED_REF_RE = re.compile(r"^coded:([^:]+):([^:]+):([a-z0-9_]+)$")


@dataclasses.dataclass(frozen=True)
class StatSpec:
  """Item statistic evaluated on human and synthetic panels."""

  item: str
  options: tuple[str, ...] = ()
  mean: bool = False
  corr_item_y: str = ""
  corr_method: str = "pearson"


@dataclasses.dataclass(frozen=True)
class SegmentSpec:
  """Two-group respondent segmentation filter."""

  item: str
  group_a: tuple[str, ...]
  group_b: tuple[str, ...]
  study_id: str | None = None


@dataclasses.dataclass(frozen=True)
class CheckSpec:
  """Normalized declarative research-question check specification."""

  check_id: str
  check_type: str
  item: str = ""
  k: int = 1
  min_overlap: int | None = None
  target_option: str | None = None
  exclude_options: tuple[str, ...] = ()
  stat: StatSpec | None = None
  stat_a: StatSpec | None = None
  stat_b: StatSpec | None = None
  stat_c: StatSpec | None = None
  stat_d: StatSpec | None = None
  stats: tuple[StatSpec, ...] = ()
  segment: SegmentSpec | None = None
  threshold: float | None = None
  operator: str = ">="
  band: tuple[float, float] | None = None
  tolerance: float | None = None
  min_tau: float = 0.6


@dataclasses.dataclass(frozen=True)
class RQSpec:
  """Normalized research question specification."""

  study_id: str
  rq_id: str
  research_question: str
  stakes: str
  stakes_weight: float
  min_checks_pass: int
  separability: str
  not_scored_reason: str | None
  checks: tuple[CheckSpec, ...]


@dataclasses.dataclass(frozen=True)
class CodingVariable:
  """Open-ended coding variable specification."""

  name: str
  coding_question: str
  categories: tuple[str, ...]
  ordered: bool = False
  multi: bool = False
  items: tuple[int, ...] | None = None
  max_selected: int | None = None


@dataclasses.dataclass(frozen=True)
class RQCodingSpec:
  """Open-ended coding specification for one study RQ."""

  study_id: str
  rq_id: str
  research_question: str
  linked_items: tuple[str, ...]
  variables: tuple[CodingVariable, ...]


def _as_bool(value: object) -> bool:
  from synthetic_respondent_eval import data as data_lib
  return data_lib._as_bool(value)


def _parse_int(value: Any, field: str, ctx: str) -> int:
  if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
    raise ValueError(f"{ctx}: invalid integer for {field!r}: {value!r}.")
  try:
    return int(value)
  except (ValueError, TypeError) as exc:
    raise ValueError(f"{ctx}: invalid integer for {field!r}: {value!r}.") from exc


def _parse_float(value: Any, field: str, ctx: str) -> float:
  if isinstance(value, bool):
    raise ValueError(f"{ctx}: invalid number for {field!r}: {value!r}.")
  try:
    out = float(value)
  except (ValueError, TypeError) as exc:
    raise ValueError(f"{ctx}: invalid number for {field!r}: {value!r}.") from exc
  if not math.isfinite(out):
    raise ValueError(f"{ctx}: non-finite number for {field!r}: {value!r}.")
  return out


def _require_seq(value: Any, field: str, ctx: str) -> Sequence[Any]:
  if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
    raise ValueError(f"{ctx}: {field!r} must be a list.")
  return value


def _require_mapping(value: Any, field: str, ctx: str) -> Mapping[str, Any]:
  if not isinstance(value, Mapping):
    raise ValueError(f"{ctx}: {field!r} must be a JSON object.")
  return value


def _parse_stat(raw: Mapping[str, Any], ctx: str = "rq_specs") -> StatSpec:
  """Normalizes canonical or correlation stat dictionaries into StatSpec."""
  raw = _require_mapping(raw, "stat", ctx)
  if "corr" in raw and raw["corr"] is not None:
    inner = _require_mapping(raw["corr"], "corr", ctx)
    if "item_x" not in inner or "item_y" not in inner:
      raise ValueError(f"{ctx}: correlation stat requires 'item_x' and 'item_y'.")
    method = str(inner.get("method", "pearson")).strip().lower()
    if method not in ("pearson", "spearman"):
      raise ValueError(f"{ctx}: unsupported correlation method {method!r}")
    return StatSpec(item=str(inner["item_x"]), corr_item_y=str(inner["item_y"]), corr_method=method)
  if "item_x" in raw and "item_y" in raw:
    method = str(raw.get("method", "pearson")).strip().lower()
    if method not in ("pearson", "spearman"):
      raise ValueError(f"{ctx}: unsupported correlation method {method!r}")
    return StatSpec(item=str(raw["item_x"]), corr_item_y=str(raw["item_y"]), corr_method=method)
  opts = _require_seq(raw["options"], "options", ctx) if "options" in raw and raw["options"] is not None else None
  if not opts and raw.get("option") is not None:
    opts = [raw["option"]]
  item = str(raw.get("item") or raw.get("question_id") or "").strip()
  if not item:
    raise ValueError(f"{ctx}: StatSpec requires a non-empty 'item'.")
  return StatSpec(item=item, options=tuple(str(x) for x in opts or ()), mean=_as_bool(raw.get("mean", False)))


def _parse_segment(raw: Mapping[str, Any], ctx: str = "rq_specs") -> SegmentSpec:
  raw = _require_mapping(raw, "segment", ctx)
  study_id = str(raw["study_id"]) if raw.get("study_id") else None
  item = str(raw.get("item") or raw.get("field") or "").strip()
  group_a = tuple(str(x) for x in _require_seq(raw.get("group_a", ()), "group_a", ctx))
  group_b = tuple(str(x) for x in _require_seq(raw.get("group_b", ()), "group_b", ctx))
  if not item or not group_a or not group_b:
    raise ValueError(f"{ctx}: SegmentSpec requires non-empty item, group_a, and group_b.")
  return SegmentSpec(item=item, group_a=group_a, group_b=group_b, study_id=study_id)


def _parse_shorthand_segment(seg_a: Mapping[str, Any], seg_b: Mapping[str, Any], ctx: str = "rq_specs") -> SegmentSpec:
  seg_a = _require_mapping(seg_a, "segment_a", ctx)
  seg_b = _require_mapping(seg_b, "segment_b", ctx)
  src = str(seg_a.get("source", "")).strip().lower()
  study_id = "Profile" if src == "profile" else None
  item = str(seg_a.get("field") or seg_a.get("item") or "").strip()
  group_a = tuple(str(x) for x in _require_seq(seg_a.get("values", ()), "segment_a.values", ctx))
  group_b = tuple(str(x) for x in _require_seq(seg_b.get("values", ()), "segment_b.values", ctx))
  if not item or not group_a or not group_b:
    raise ValueError(f"{ctx}: SegmentSpec requires non-empty item, group_a, and group_b.")
  return SegmentSpec(item=item, group_a=group_a, group_b=group_b, study_id=study_id)


def _validate_check(c: CheckSpec, rq_id: str = "") -> None:
  ctx = f"RQ {rq_id!r}, Check {c.check_id}" if rq_id else f"Check {c.check_id}"
  if c.operator not in VALID_OPERATORS:
    raise ValueError(f"{ctx}: invalid operator {c.operator!r}")
  if c.check_type == "threshold" and (c.stat is None or c.threshold is None):
    raise ValueError(f"{ctx}: 'threshold' requires 'stat' and 'threshold'.")
  if c.check_type == "order" and (c.stat_a is None or c.stat_b is None):
    raise ValueError(f"{ctx}: 'order' requires 'stat_a' and 'stat_b'.")
  if c.check_type in ("top_k", "top_k_overlap") and (not c.item or c.k < 1):
    raise ValueError(f"{ctx}: {c.check_type!r} requires 'item' and k >= 1.")
  if c.check_type == "rank_corr" and not c.item:
    raise ValueError(f"{ctx}: 'rank_corr' requires 'item'.")
  if c.check_type == "segment_order" and (c.stat is None or c.segment is None):
    raise ValueError(f"{ctx}: 'segment_order' requires 'stat' and 'segment'.")
  if c.check_type == "diff_threshold":
    has_pair = c.stat_a is not None and c.stat_b is not None
    has_seg = c.stat is not None and c.segment is not None
    if c.threshold is None or not (has_pair or has_seg):
      raise ValueError(f"{ctx}: 'diff_threshold' requires 'threshold' and (stat_a, stat_b) or (stat, segment).")
  if c.check_type == "in_band":
    if c.stat is None or (c.band is None and c.tolerance is None):
      raise ValueError(f"{ctx}: 'in_band' requires 'stat' and 'band' or 'tolerance'.")
    if c.band is not None and c.band[0] > c.band[1]:
      raise ValueError(f"{ctx}: 'band' low must be <= high.")
  if c.check_type == "cross_item_rank_corr" and len(c.stats) < 3:
    raise ValueError(f"{ctx}: 'cross_item_rank_corr' requires >= 3 stats.")
  if c.check_type == "diff_of_diffs":
    has_seg = c.segment is not None
    has_4 = c.stat_c is not None and c.stat_d is not None
    if c.stat_a is None or c.stat_b is None or not (has_seg or has_4):
      raise ValueError(f"{ctx}: 'diff_of_diffs' requires stat_a, stat_b, and segment or (stat_c, stat_d).")


def _normalize_check(raw: Mapping[str, Any], idx: int, rq_id: str = "") -> CheckSpec:
  """Parses either canonical or shorthand check dicts into CheckSpec."""
  prefix = f"rq_specs, RQ {rq_id!r}, " if rq_id else "rq_specs, "
  if not isinstance(raw, Mapping) or not raw.get("type"):
    raise ValueError(f"{prefix}Check {idx + 1} is missing required 'type'.")
  cid = str(raw.get("check_id") or f"c{idx + 1}")
  ctx = f"{prefix}Check {cid!r}"
  ctype = str(raw["type"]).strip()
  if ctype not in CHECK_TYPES:
    raise ValueError(f"{ctx}: unknown check type: {ctype!r}")
  item = str(raw.get("item") or raw.get("question_id") or "").strip()
  segment: SegmentSpec | None = None
  if "segment" in raw:
    segment = _parse_segment(raw["segment"], ctx)
  elif "segment_a" in raw or "segment_b" in raw:
    segment = _parse_shorthand_segment(raw.get("segment_a"), raw.get("segment_b"), ctx)

  target_opt = raw.get("target_option") or raw.get("expected_option")
  if target_opt is None and "expected_options" in raw and raw["expected_options"] is not None:
    exp_list = list(_require_seq(raw["expected_options"], "expected_options", ctx))
    if len(exp_list) == 1:
      target_opt = exp_list[0]

  stat: StatSpec | None = None
  if "stat" in raw:
    stat = _parse_stat(raw["stat"], ctx)
  elif item and ctype in ("threshold", "segment_order", "in_band"):
    metric = str(raw.get("metric", "")).lower()
    raw_opts = _require_seq(raw["options"], "options", ctx) if "options" in raw and raw["options"] is not None else None
    opts = raw_opts or ([raw["option"]] if raw.get("option") is not None else None)
    stat = StatSpec(item=item, options=tuple(str(x) for x in opts or ()), mean=metric in ("mean", "scale_mean"))

  stat_a = _parse_stat(raw["stat_a"], ctx) if "stat_a" in raw else None
  stat_b = _parse_stat(raw["stat_b"], ctx) if "stat_b" in raw else None
  if ctype == "order" and stat_a is None and ("higher_option" in raw or "lower_option" in raw):
    if raw.get("higher_option") is None or raw.get("lower_option") is None:
      raise ValueError(f"{ctx}: 'order' requires both 'higher_option' and 'lower_option'.")
    stat_a = StatSpec(item=item, options=(str(raw["higher_option"]),))
    stat_b = StatSpec(item=item, options=(str(raw["lower_option"]),))

  thr_raw = raw.get("threshold", raw.get("value"))
  thr = _parse_float(thr_raw, "threshold", ctx) if thr_raw is not None else None
  op = str(raw.get("operator") or raw.get("op") or ">=").strip()
  band = None
  if raw.get("band") is not None:
    raw_band = _require_seq(raw["band"], "band", ctx)
    if len(raw_band) != 2:
      raise ValueError(f"{ctx}: 'band' must have 2 elements.")
    band = (_parse_float(raw_band[0], "band", ctx), _parse_float(raw_band[1], "band", ctx))
  tol = _parse_float(raw["tolerance"], "tolerance", ctx) if raw.get("tolerance") is not None else None
  min_ov = _parse_int(raw["min_overlap"], "min_overlap", ctx) if raw.get("min_overlap") is not None else None
  k_val = _parse_int(raw["k"], "k", ctx) if "k" in raw else 1
  min_tau_val = _parse_float(raw["min_tau"], "min_tau", ctx) if "min_tau" in raw else 0.6
  excl_raw = _require_seq(raw["exclude_options"], "exclude_options", ctx) if "exclude_options" in raw else ()
  stats_raw = _require_seq(raw["stats"], "stats", ctx) if "stats" in raw else ()
  check = CheckSpec(
      check_id=cid,
      check_type=ctype,
      item=item,
      k=k_val,
      min_overlap=min_ov,
      target_option=str(target_opt) if target_opt is not None else None,
      exclude_options=tuple(str(x) for x in excl_raw),
      stat=stat,
      stat_a=stat_a,
      stat_b=stat_b,
      stat_c=_parse_stat(raw["stat_c"], ctx) if "stat_c" in raw else None,
      stat_d=_parse_stat(raw["stat_d"], ctx) if "stat_d" in raw else None,
      stats=tuple(_parse_stat(s, ctx) for s in stats_raw),
      segment=segment,
      threshold=thr,
      operator=op,
      band=band,
      tolerance=tol,
      min_tau=min_tau_val,
  )
  _validate_check(check, rq_id=rq_id)
  return check


RQ_ROOT_KEYS = frozenset({"specs", "research_questions"})
RQ_METADATA_KEYS = frozenset({
    "version", "description", "title", "notes", "metadata", "schema_version", "author", "date",
})


def load_rq_specs(text_or_obj: str | Mapping[str, Any] | Sequence[Any]) -> list[RQSpec]:
  """Parses canonical ('specs') or shorthand ('research_questions') JSON."""
  data = json.loads(text_or_obj.lstrip("\ufeff")) if isinstance(text_or_obj, str) else text_or_obj
  if isinstance(data, Mapping):
    if "specs" in data:
      if "research_questions" in data:
        warnings.warn(
            "RQ specs root contains both 'specs' and 'research_questions'; using 'specs'.",
            UserWarning,
            stacklevel=2,
        )
      raw_list = data["specs"]
    elif "research_questions" in data:
      raw_list = data["research_questions"]
    else:
      unknown_non_meta = [k for k in data if k not in RQ_METADATA_KEYS]
      if unknown_non_meta:
        raise ValueError(
            f"RQ specs root has unknown key {unknown_non_meta[0]!r} (expected: 'specs' or 'research_questions')."
        )
      raise ValueError("RQ specs object must contain 'specs' or 'research_questions'.")
    unknown = [k for k in data if k not in RQ_ROOT_KEYS and k not in RQ_METADATA_KEYS]
    if unknown:
      warnings.warn(
          f"RQ specs root has unknown key(s) {unknown} (ignored).",
          UserWarning,
          stacklevel=2,
      )
  elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
    raw_list = data
  else:
    raise ValueError("RQ specs root must be a JSON object or list.")
  if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
    raise ValueError("RQ specs list must be a JSON array.")

  stakes_map = dict(STAKES_WEIGHTS)
  out: list[RQSpec] = []
  seen_rqs: set[tuple[str, str]] = set()
  for i, entry in enumerate(raw_list):
    if not isinstance(entry, Mapping):
      raise ValueError(f"RQ entry {i + 1} must be a JSON object.")
    study_id = str(entry.get("study_id") or "").strip()
    rq_id = str(entry.get("rq_id") or "").strip()
    if not study_id or not rq_id:
      raise ValueError(f"RQ entry {i + 1} is missing required 'study_id' or 'rq_id'.")
    if (study_id, rq_id) in seen_rqs:
      raise ValueError(f"Duplicate rq_id {rq_id!r} in study {study_id!r}.")
    seen_rqs.add((study_id, rq_id))
    checks_raw = _require_seq(entry.get("checks"), "checks", f"rq_specs, RQ {rq_id!r}")
    checks = tuple(_normalize_check(c, j, rq_id=rq_id) for j, c in enumerate(checks_raw))
    if not checks:
      raise ValueError(f"RQ {rq_id!r} must define at least one check.")
    seen_cids: set[str] = set()
    for chk in checks:
      if chk.check_id in seen_cids:
        raise ValueError(f"RQ {rq_id!r}: duplicate check_id {chk.check_id!r}.")
      seen_cids.add(chk.check_id)
    stakes = str(entry.get("stakes") or entry.get("stakes_level") or "p2_low").strip().lower()
    if stakes not in stakes_map:
      raise ValueError(f"Unknown stakes tier {stakes!r}; expected one of {tuple(stakes_map)}.")
    weight = stakes_map[stakes]
    min_raw = entry.get("min_checks_pass")
    min_pass = _parse_int(min_raw, "min_checks_pass", f"RQ {rq_id!r}") if min_raw is not None else len(checks)
    if min_pass < 1 or min_pass > len(checks):
      raise ValueError(f"RQ {rq_id!r}: min_checks_pass={min_pass} out of range 1..{len(checks)}.")
    ns_reason = str(entry["not_scored_reason"]) if entry.get("not_scored_reason") else None
    rq_title = str(entry.get("research_question") or entry.get("title") or "").strip()
    out.append(RQSpec(
        study_id=study_id,
        rq_id=rq_id,
        research_question=rq_title,
        stakes=stakes,
        stakes_weight=weight,
        min_checks_pass=min_pass,
        separability=str(entry.get("separability") or "high").strip(),
        not_scored_reason=ns_reason,
        checks=checks,
    ))
  return out


def load_coding_specs(text_or_obj: str | Mapping[str, Any]) -> list[RQCodingSpec]:
  """Parses canonical ('rqs') or draft ('variables') stance_coding.json."""
  data = json.loads(text_or_obj.lstrip("\ufeff")) if isinstance(text_or_obj, str) else text_or_obj
  if isinstance(data, Mapping) and "coding_spec" in data:
    data = data["coding_spec"]
  if not isinstance(data, Mapping):
    raise ValueError("stance_coding.json root must be a JSON object.")

  if "rqs" in data:
    raw_rqs = _require_seq(data["rqs"], "rqs", "stance_coding.json")
  elif "variables" in data:
    vars_top = _require_seq(data["variables"], "variables", "stance_coding.json")
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for j, v in enumerate(vars_top):
      if not isinstance(v, Mapping):
        raise ValueError(f"stance_coding.json: 'variables[{j}]' must be a JSON object.")
      sid = str(v.get("study_id") or "").strip()
      rid = str(v.get("rq_id") or "").strip()
      if not sid or not rid:
        raise ValueError(f"stance_coding.json: coding variable {j + 1} is missing required 'study_id' or 'rq_id'.")
      grouped.setdefault((sid, rid), []).append(v)
    raw_rqs = []
    for (sid, rid), vs in grouped.items():
      if "question_ids" in vs[0] and vs[0]["question_ids"] is not None:
        linked_0 = _require_seq(vs[0]["question_ids"], "question_ids", f"stance_coding.json, RQ {rid!r}")
      elif "linked_items" in vs[0] and vs[0]["linked_items"] is not None:
        linked_0 = _require_seq(vs[0]["linked_items"], "linked_items", f"stance_coding.json, RQ {rid!r}")
      else:
        linked_0 = ()
      raw_rqs.append({"study_id": sid, "rq_id": rid, "research_question": "",
                      "linked_items": linked_0, "variables": vs})
  else:
    raise ValueError("stance_coding.json must contain 'rqs' or 'variables'.")

  out: list[RQCodingSpec] = []
  seen_rqs: set[tuple[str, str]] = set()
  for i, r in enumerate(raw_rqs):
    if not isinstance(r, Mapping):
      raise ValueError(f"stance_coding.json: Coding RQ entry {i + 1} must be a JSON object.")
    study_id = str(r.get("study_id") or "").strip()
    rq_id = str(r.get("rq_id") or "").strip()
    if not study_id or not rq_id:
      raise ValueError(f"stance_coding.json: Coding RQ entry {i + 1} is missing required 'study_id' or 'rq_id'.")
    if (study_id, rq_id) in seen_rqs:
      raise ValueError(f"stance_coding.json: Duplicate coding rq_id {rq_id!r} in study {study_id!r}.")
    seen_rqs.add((study_id, rq_id))
    rq_ctx = f"stance_coding.json, RQ {rq_id!r}"
    vars_raw = _require_seq(r["variables"], "variables", rq_ctx) if "variables" in r else ()
    vars_parsed: list[CodingVariable] = []
    seen_vars: set[str] = set()
    for j, v in enumerate(vars_raw):
      if not isinstance(v, Mapping):
        raise ValueError(f"{rq_ctx}: 'variables[{j}]' must be a JSON object.")
      name = str(v.get("name") or v.get("var_name") or "").strip()
      if not _VAR_NAME_RE.match(name) or name.endswith("_evidence"):
        raise ValueError(f"{rq_ctx}: Invalid CodingVariable name: {name!r}")
      if name in seen_vars:
        raise ValueError(f"{rq_ctx}: duplicate coding variable {name!r}.")
      seen_vars.add(name)
      var_ctx = f"{rq_ctx}, variable {name!r}"
      cats_raw = _require_seq(v["categories"], "categories", var_ctx) if "categories" in v else ()
      cats = tuple(str(c).strip() for c in cats_raw)
      if len(set(cats)) != len(cats):
        raise ValueError(f"{var_ctx}: duplicate categories.")
      if len(cats) < 2 or "Not expressed" not in cats:
        raise ValueError(f"{var_ctx}: needs >=2 categories with 'Not expressed'.")
      ordered, multi = _as_bool(v.get("ordered", False)), _as_bool(v.get("multi", False))
      if ordered and multi:
        raise ValueError(f"{var_ctx}: cannot set both ordered and multi.")
      items_raw = _require_seq(v["items"], "items", var_ctx) if v.get("items") is not None else None
      items_tup = tuple(_parse_int(k, "items", var_ctx) for k in items_raw) if items_raw else None
      max_sel = _parse_int(v["max_selected"], "max_selected", var_ctx) if v.get("max_selected") is not None else None
      c_prompt = str(v.get("coding_question") or v.get("coding_prompt") or "").strip()
      vars_parsed.append(CodingVariable(
          name=name, coding_question=c_prompt, categories=cats,
          ordered=ordered, multi=multi, items=items_tup, max_selected=max_sel,
      ))
    if "linked_items" in r and r["linked_items"] is not None:
      linked_raw = _require_seq(r["linked_items"], "linked_items", rq_ctx)
    elif "question_ids" in r and r["question_ids"] is not None:
      linked_raw = _require_seq(r["question_ids"], "question_ids", rq_ctx)
    else:
      linked_raw = ()
    out.append(RQCodingSpec(
        study_id=study_id,
        rq_id=rq_id,
        research_question=str(r.get("research_question", "")).strip(),
        linked_items=tuple(str(x) for x in linked_raw),
        variables=tuple(vars_parsed),
    ))
  return out


def coded_item_description(study_id: str, rq_id: str, var_name: str, *, multi: bool = False) -> str:
  """Returns the canonical item description for a blind-coded open variable."""
  prefix = "[multiple]" if multi else "[single]"
  return f"{prefix} Coded label {study_id}/{rq_id}/{var_name}."


def parse_coded_ref(ref: str) -> tuple[str, str, str] | None:
  """Parses `coded:<study_id>:<rq_id>:<var>` into `(study_id, rq_id, var)` or None."""
  m = _CODED_REF_RE.match(ref.strip())
  return (m.group(1), m.group(2), m.group(3)) if m else None
