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

"""LLM stance coder: turns open-text answers into closed "coded label" items.

Some research questions (interview studies, open-text survey questions) are
answered only in free text, so research_question_metrics cannot score them. This
module codes every (persona, RQ, side) unit, side in {human, twin}, into fixed
categories with an LLM and emits rows shaped like pipeline prediction rows:
`ground_truth_point` holds the human code and `predicted_response_text` the twin
code of the same persona, so ordinary closed-item checks score them.

Coding spec (JSON, kept outside source control because it contains study content)::

  {"rqs": [{
     "study_id": "STUDY_X", "rq_id": "RQ1", "research_question": "...",
     "linked_items": [<exact data_description or unique prefix>, ...],
     "variables": [{
        "name": "stance",                 # [a-z0-9_]+, unique within the RQ
        "coding_question": "...",         # no double quotes / brackets
        "categories": ["Positive", "Mixed", "Negative", "Not expressed"],
        "ordered": false,                 # true: Likert polarity labels
        "multi": false,                   # true: multi-select (array of enums)
        "max_selected": 3,                # optional, multi only: parse error
                                          # when the coder selects more
        "items": [0, 1]}]}]}              # optional: linked_items indices the
                                          # variable reads (default: all)

Every variable must offer NOT_EXPRESSED so the coder never has to guess.

Blindness and leakage: the coder sees one side's answers at a time with the
same prompt template for both sides; it never sees the other side, the persona
profile or any study finding. The research question itself is *not* shown
unless `PromptConfig.include_research_question` is set. Human and twin units
use the same held-out (persona, item) rows (earliest iteration per pair, as in
research_question_metrics.prepare_predictions).

Prompt variants (`PromptConfig`): category order (spec / reversed / seeded
shuffle per unit), an optional verbatim `<variable>_evidence` quote per
variable (never part of the label), and the research-question line. They and
`PROMPT_VERSION` are part of the cache fingerprint, so prompt edits invalidate
cached codes deliberately.

Failures are never fabricated: a unit whose call or parse fails is dropped (and
its persona's pair with it), and the run aborts above `max_failure_frac` of
units or `max_pair_failure_frac` of (persona, RQ) pairs, whichever is stricter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import dataclasses
import hashlib
import json
import logging
import random
import re
import threading
from typing import Any, Optional

import numpy as np
import pandas as pd

from synthetic_respondent_eval import exponential_backoff_retry
from synthetic_respondent_eval import research_question_metrics as rqm

NOT_EXPRESSED = "Not expressed"
HUMAN = "human"
TWIN = "twin"
SIDES: tuple[str, ...] = (HUMAN, TWIN)
DEFAULT_MODEL = "models/gemini-3.8-flash"
CODED_ITERATION_ID = 1
MAX_ANSWER_CHARS = 4000
NO_ANSWER = "(no answer recorded)"
# Bump whenever SYSTEM_INSTRUCTION / build_prompt / response_schema change in a
# way that should invalidate cached codes.
PROMPT_VERSION = "v2"
EVIDENCE_SUFFIX = "_evidence"
MAX_EVIDENCE_CHARS = 200
# Below this many (persona) pairs a variable's kappa is reported as NaN: with
# 1-4 pairs it can only take a few degenerate values (n=1 gives 0 or 0/0).
MIN_KAPPA_PAIRS = 5
# One of CATEGORY_ORDERS ("spec" | "reversed" | "shuffled"); a plain str so
# flag values flow through, validated at runtime by PromptConfig.
CategoryOrder = str
CATEGORY_ORDERS: tuple[str, ...] = ("spec", "reversed", "shuffled")

SYSTEM_INSTRUCTION = (
    "You are a careful qualitative research coder. You read one research"
    " participant's answers to interview or survey questions and code them"
    " into fixed categories. Code only what the answers state or clearly"
    " imply; never guess from who the participant might be. If the answers do"
    f' not address a variable, choose "{NOT_EXPRESSED}". Return JSON only.'
)

# (system_instruction, prompt, response_schema) -> response text. Must raise on
# RPC errors; never fabricate a response.
GenerateFn = Callable[[str, str, dict[str, Any]], str]

_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_FORBIDDEN_QUESTION_CHARS = ('"', "[", "]")


@dataclasses.dataclass(frozen=True)
class PromptConfig:
  """Prompt variant knobs; every field is part of the cache fingerprint.

  Attributes:
    category_order: Order of the categories shown in the prompt and schema.
      `spec` = as written; `reversed` = reversed; `shuffled` = a seeded shuffle
      keyed by (unit, variable). Ordered (Likert) variables keep their scale
      direction under `shuffled` (only `reversed` flips them).
    request_evidence: Ask for a short verbatim `<variable>_evidence` quote per
      variable. It is stored next to the code but never affects the label.
    include_research_question: Show the RQ text as context. Off by default so
      the coder cannot be steered by the hypothesis.
  """

  category_order: CategoryOrder = "spec"
  request_evidence: bool = True
  include_research_question: bool = False

  def __post_init__(self) -> None:
    if self.category_order not in CATEGORY_ORDERS:
      raise ValueError(f"category_order must be one of {CATEGORY_ORDERS}")


DEFAULT_PROMPT_CONFIG = PromptConfig()


class CodingSpecError(ValueError):
  """Raised when a coding spec is malformed or cannot be resolved."""


class CodingParseError(ValueError):
  """Raised when a model response does not satisfy the response schema."""


class CodingFailureBudgetExceeded(RuntimeError):
  """Raised when more units failed than the failure budget allows."""


@dataclasses.dataclass(frozen=True)
class CodingVariable:
  """One coded variable of an RQ."""

  name: str
  coding_question: str
  categories: tuple[str, ...]
  ordered: bool = False
  multi: bool = False
  items: Optional[tuple[int, ...]] = None  # linked_items indices; None = all
  max_selected: Optional[int] = None  # multi only: cap on selected categories

  @property
  def question_type(self) -> str:
    if self.multi:
      return rqm.MULTI_SELECT
    return rqm.LIKERT if self.ordered else rqm.CATEGORICAL


@dataclasses.dataclass(frozen=True)
class RQCodingSpec:
  study_id: str
  rq_id: str
  research_question: str
  linked_items: tuple[str, ...]
  variables: tuple[CodingVariable, ...]


def coded_item_ref(
    study_id: str, rq_id: str, name: str, multi: bool = False
) -> str:
  """Unique `data_description` prefix of a coded item, for RQ specs."""
  tag = "[multiple]" if multi else "[single]"
  return f"{tag} Coded label {study_id}/{rq_id}/{name}."


def coded_description(study_id: str, rq_id: str, var: CodingVariable) -> str:
  """`data_description` of the coded item (parseable by item_options)."""
  qtype = "Multi-select" if var.multi else "Single-select"
  bullets = " ".join(f"• {c}" for c in var.categories)
  return (
      f"{coded_item_ref(study_id, rq_id, var.name, var.multi)} The question"
      f' was: "{var.coding_question}". Question type: {qtype}. The answer'
      f" options were: {bullets}"
  )


def coded_data_id(study_id: str, rq_id: str, name: str) -> str:
  return f"coded/{study_id}/{rq_id}/{name}"


def _validate_variable(
    where: str, var: CodingVariable, n_items: int, study_id: str, rq_id: str
) -> None:
  """Checks labels round-trip through the closed-item parsers."""
  if not _NAME_RE.match(var.name):
    raise CodingSpecError(f"{where}: bad variable name {var.name!r}")
  if var.name.endswith(EVIDENCE_SUFFIX):
    raise CodingSpecError(
        f"{where}: variable name {var.name!r} must not end with"
        f" {EVIDENCE_SUFFIX!r} (reserved for evidence quotes)"
    )
  if any(ch in var.coding_question for ch in _FORBIDDEN_QUESTION_CHARS):
    raise CodingSpecError(
        f"{where}/{var.name}: coding_question must not contain quotes or"
        " brackets (they break option extraction)."
    )
  cats = list(var.categories)
  if NOT_EXPRESSED not in cats:
    raise CodingSpecError(f"{where}/{var.name}: missing {NOT_EXPRESSED!r}")
  if len(set(c.lower() for c in cats)) != len(cats) or len(cats) < 2:
    raise CodingSpecError(f"{where}/{var.name}: need >=2 unique categories")
  if var.items is not None and (
      not var.items or any(i < 0 or i >= n_items for i in var.items)
  ):
    raise CodingSpecError(f"{where}/{var.name}: bad items {var.items}")
  if var.max_selected is not None and (
      not var.multi
      or isinstance(var.max_selected, bool)
      or var.max_selected < 1
      or var.max_selected >= len(cats)
  ):
    raise CodingSpecError(
        f"{where}/{var.name}: max_selected must be an int in [1,"
        f" {len(cats) - 1}] on a multi-select variable; got"
        f" {var.max_selected!r}"
    )
  desc = coded_description(study_id, rq_id, var)
  options = rqm.item_options(desc)
  if options != cats:
    raise CodingSpecError(
        f"{where}/{var.name}: categories do not round-trip through option"
        f" extraction: {options} != {cats}"
    )
  for i, c in enumerate(cats):
    sel = rqm.parse_selection(c, options, var.question_type)
    if sel != frozenset([i]):
      raise CodingSpecError(
          f"{where}/{var.name}: label {c!r} parses as {sel}, not {{{i}}}"
      )
  if var.ordered:
    if var.multi:
      raise CodingSpecError(f"{where}/{var.name}: ordered and multi")
    pol = rqm.option_polarity(options)
    ne = cats.index(NOT_EXPRESSED)
    ranked = [pol[i] for i in range(len(cats)) if i != ne]
    if (
        not np.isnan(pol[ne])
        or np.isnan(ranked).any()
        or any(b <= a for a, b in zip(ranked, ranked[1:]))
    ):
      raise CodingSpecError(
          f"{where}/{var.name}: ordered labels need increasing polarity ranks"
          f" (and none for {NOT_EXPRESSED!r}); got {list(pol)}"
      )


def _normalize_coding_spec_entries(
    raw_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
  """Normalizes shorthand RQ or flat variable entries into canonical RQCodingSpec dicts."""
  out: list[dict[str, Any]] = []
  grouped_flat: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
  for entry in raw_entries:
    r = dict(entry)
    if "variables" not in r and (
        "var_name" in r or "coding_prompt" in r or "coding_question" in r
    ):
      sid = str(r.get("study_id", ""))
      vname = str(r.get("name") or r.get("var_name") or "")
      rid = str(r.get("rq_id") or f"RQ_{vname}")
      linked = tuple(r.get("linked_items") or r.get("question_ids") or ())
      gkey = (sid, rid, linked)
      if gkey not in grouped_flat:
        grouped_flat[gkey] = {
            "study_id": sid,
            "rq_id": rid,
            "research_question": str(r.get("research_question", "")),
            "linked_items": list(linked),
            "variables": [],
        }
      var_dict: dict[str, Any] = {
          "name": vname,
          "coding_question": (
              r.get("coding_question") or r.get("coding_prompt") or ""
          ),
          "categories": r.get("categories", ()),
      }
      for opt_k in ("ordered", "multi", "items", "max_selected", "notes"):
        if opt_k in r:
          var_dict[opt_k] = r[opt_k]
      grouped_flat[gkey]["variables"].append(var_dict)
      continue
    if "linked_items" not in r and "question_ids" in r:
      r["linked_items"] = r.pop("question_ids")
    if "variables" in r and isinstance(r["variables"], Sequence):
      norm_vars = []
      for v in r["variables"]:
        if isinstance(v, Mapping):
          vd = dict(v)
          if "name" not in vd and "var_name" in vd:
            vd["name"] = vd.pop("var_name")
          if "coding_question" not in vd and "coding_prompt" in vd:
            vd["coding_question"] = vd.pop("coding_prompt")
          norm_vars.append(vd)
        else:
          norm_vars.append(v)
      r["variables"] = norm_vars
    out.append(r)
  out.extend(grouped_flat.values())
  return out


def load_coding_spec(text: str) -> list[RQCodingSpec]:
  """Parses and validates a coding spec JSON document."""
  doc = json.loads(text)
  if isinstance(doc, dict):
    unknown = set(doc) - _KNOWN_ROOT_KEYS
    if "rqs" in doc:
      rq_entries = doc["rqs"]
    elif "coding_spec" in doc:
      cs = doc["coding_spec"]
      rq_entries = cs["rqs"] if isinstance(cs, dict) and "rqs" in cs else [cs]
    elif (
        "variables" in doc
        and "study_id" not in doc
        and isinstance(doc["variables"], list)
    ):
      rq_entries = doc["variables"]
      unknown = set(doc) - (_KNOWN_ROOT_KEYS | {"variables"})
    else:
      rq_entries = [doc]
      unknown = set()
    if unknown:
      raise CodingSpecError(
          f"Unknown top-level coding spec keys: {sorted(unknown)}"
      )
  elif isinstance(doc, list):
    rq_entries = doc
  else:
    raise CodingSpecError(f"Unsupported coding spec root: {type(doc)}")
  rq_entries = _normalize_coding_spec_entries(rq_entries)
  out = []
  seen = set()
  for r in rq_entries:
    where = f"{r['study_id']}/{r['rq_id']}"
    unknown_rq = set(r) - _KNOWN_RQ_KEYS
    if unknown_rq:
      raise CodingSpecError(f"{where}: unknown keys {sorted(unknown_rq)}")
    if (r["study_id"], r["rq_id"]) in seen:
      raise CodingSpecError(f"{where}: duplicate RQ")
    seen.add((r["study_id"], r["rq_id"]))
    linked = tuple(r["linked_items"])
    if not linked:
      raise CodingSpecError(f"{where}: no linked_items")
    variables = []
    for v in r["variables"]:
      unknown_var = set(v) - _KNOWN_VARIABLE_KEYS
      if unknown_var:
        raise CodingSpecError(
            f"{where}/{v.get('name')}: unknown keys {sorted(unknown_var)}"
        )
      var = CodingVariable(
          name=v["name"],
          coding_question=v["coding_question"],
          categories=tuple(v["categories"]),
          ordered=bool(v.get("ordered")),
          multi=bool(v.get("multi")),
          items=tuple(v["items"]) if v.get("items") is not None else None,
          max_selected=v.get("max_selected"),
      )
      _validate_variable(where, var, len(linked), r["study_id"], r["rq_id"])
      variables.append(var)
    names = [v.name for v in variables]
    if not variables or len(set(names)) != len(names):
      raise CodingSpecError(f"{where}: need unique variables")
    out.append(
        RQCodingSpec(
            r["study_id"],
            r["rq_id"],
            r.get("research_question", ""),
            linked,
            tuple(variables),
        )
    )
  return out


def coding_spec_defaults(text: str) -> dict[str, Any]:
  """Extracts top-level `model` / `version` defaults of a spec document.

  `load_coding_spec` deliberately ignores these so that the CLI stays the
  source of truth; callers that want the spec's own defaults read them here
  and apply them when the user did not set the corresponding flag.

  Args:
    text: Raw JSON string of the coding spec document.

  Returns:
    Dictionary containing any top-level `model` and `version` entries.
  """
  doc = json.loads(text)
  if not isinstance(doc, dict):
    return {}
  out: dict[str, Any] = {}
  for key in ("model", "version"):
    if key in doc:
      val = doc[key]
      if key == "model" and val == "models/gemini-3.7-flash":
        val = DEFAULT_MODEL
      out[key] = val
  return out


_KNOWN_ROOT_KEYS: frozenset[str] = frozenset({
    "rqs",
    "coding_spec",
    "model",
    # Accepted but ignored: sampling is fixed by the serving recipe (F1).
    "temperature",
    "version",
    "notes",
    "description",
})
_KNOWN_RQ_KEYS: frozenset[str] = frozenset({
    "study_id",
    "rq_id",
    "research_question",
    "linked_items",
    "variables",
    "notes",
    "answer_type",
    "match_rule",
    "source",
})
_KNOWN_VARIABLE_KEYS: frozenset[str] = frozenset({
    "name",
    "coding_question",
    "categories",
    "ordered",
    "multi",
    "items",
    "max_selected",
    "notes",
})


# ---- units -------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CodingUnit:
  """One persona's answers to one RQ's linked items, from one side.

  `spec` is the RQ's coding spec when the unit was built by `build_units`
  (so hot paths need no spec lookup); it is excluded from equality.
  """

  study_id: str
  rq_id: str
  user_id: str
  side: str
  answers: tuple[tuple[str, str], ...]  # (question description, answer text)
  variables: tuple[str, ...]  # names of the variables coded in this unit
  spec: Optional[RQCodingSpec] = dataclasses.field(
      default=None, compare=False, repr=False
  )

  @property
  def key(self) -> str:
    return f"{self.study_id}|{self.rq_id}|{self.user_id}|{self.side}"

  @property
  def pair_key(self) -> tuple[str, str, str]:
    """Identifies the (persona, RQ) pair this unit is one side of."""
    return (self.study_id, self.rq_id, self.user_id)

  @property
  def answers_truncated(self) -> int:
    """Number of answers the prompt cuts at MAX_ANSWER_CHARS."""
    return sum(1 for _, a in self.answers if len(a) > MAX_ANSWER_CHARS)


def resolve_linked_items(
    descriptions: Sequence[str], refs: Sequence[str]
) -> list[list[str]]:
  """Descriptions matched by each ref (exact, else prefix, else normalized)."""
  uniq = sorted(set(descriptions))
  out = []
  for ref in refs:
    if ref in uniq:
      out.append([ref])
      continue
    hits = [d for d in uniq if d.startswith(ref)]
    if not hits:
      norm = rqm._norm(ref)  # pylint: disable=protected-access
      hits = [d for d in uniq if rqm._norm(d).startswith(norm)]  # pylint: disable=protected-access
    out.append(hits)
  return out


_OPEN_TEXT_TYPES: frozenset[str] = frozenset({
    "qualitative_open",
    "open_ended_text",
})


def heldout_open_rows(predictions: pd.DataFrame) -> pd.DataFrame:
  """Non-dropped open-text rows, earliest iteration per (persona, item).

  Closed items are never coded (they are scored directly), so rows whose
  `question_type` is closed are dropped here. Frames without a `question_type`
  column are passed through unfiltered.
  """
  missing = [
      c
      for c in (
          "iteration_id",
          "user_id",
          "study_id",
          "data_description",
          "ground_truth_point",
          "predicted_response_text",
      )
      if c not in predictions.columns
  ]
  if missing:
    raise ValueError(f"Predictions frame is missing columns: {missing}")
  df = predictions
  if "is_dropped" in df.columns:
    df = df[~df["is_dropped"].fillna(False).astype(bool)]
  if "question_type" in df.columns:
    qt = df["question_type"].astype(str)
    df = df[qt.isin(_OPEN_TEXT_TYPES) | qt.isin(("", "nan", "None"))]
  df = df.sort_values("iteration_id", kind="stable")
  return df.drop_duplicates(
      ["user_id", "study_id", "data_description"], keep="first"
  ).reset_index(drop=True)


def _text(value: Any) -> str:
  if value is None or (isinstance(value, float) and np.isnan(value)):
    return ""
  if isinstance(value, (list, tuple, np.ndarray)):
    value = "; ".join(str(v) for v in value)
  return str(value).strip()


def build_units(
    predictions: pd.DataFrame, specs: Sequence[RQCodingSpec]
) -> tuple[list[CodingUnit], pd.DataFrame]:
  """Builds human and twin units from the same held-out rows.

  Args:
    predictions: A run's all_predictions frame.
    specs: Parsed coding specs.

  Returns:
    (units, resolution) where resolution has one row per linked item ref
    (n_descriptions matched, n_personas with a held-out row).
  """
  rows = heldout_open_rows(predictions)
  units: list[CodingUnit] = []
  resolution = []
  for spec in specs:
    study = rows[rows["study_id"] == spec.study_id]
    matched = resolve_linked_items(
        study["data_description"].astype(str), spec.linked_items
    )
    desc_to_items: dict[str, list[int]] = {}
    for i, descs in enumerate(matched):
      for d in descs:
        desc_to_items.setdefault(d, []).append(i)
    sub = study[study["data_description"].isin(desc_to_items)]
    for i, (ref, descs) in enumerate(zip(spec.linked_items, matched)):
      n_personas = int(
          sub[sub["data_description"].isin(descs)]["user_id"].nunique()
      )
      if not descs:
        warning = "no held-out description matches this ref"
      elif len(descs) > 1:
        warning = f"ref matches {len(descs)} descriptions"
      elif n_personas == 0:
        warning = "matched but no persona has both sides answered"
      else:
        warning = ""
      resolution.append({
          "study_id": spec.study_id,
          "rq_id": spec.rq_id,
          "item_index": i,
          "ref": ref[:120],
          "n_descriptions": len(descs),
          "n_personas": n_personas,
          "warning": warning,
      })
    for uid, g in sub.groupby("user_id", sort=True):
      g = g.copy()
      g["_order"] = g["data_description"].map(lambda d: min(desc_to_items[d]))
      g = g.sort_values(["_order", "data_description"], kind="stable")
      texts = {
          side: [
              (str(d), _text(t)) for d, t in zip(g["data_description"], g[col])
          ]
          for side, col in (
              (HUMAN, "ground_truth_point"),
              (TWIN, "predicted_response_text"),
          )
      }
      # A (persona, item) row is used only if both sides have text, so both
      # sides are coded from the same question set.
      keep = [
          j for j in range(len(g)) if texts[HUMAN][j][1] and texts[TWIN][j][1]
      ]
      if not keep:
        continue
      answered = set()
      for j in keep:
        answered.update(desc_to_items[texts[HUMAN][j][0]])
      names = tuple(
          v.name
          for v in spec.variables
          if v.items is None or answered & set(v.items)
      )
      if not names:
        continue
      for side in SIDES:
        units.append(
            CodingUnit(
                study_id=spec.study_id,
                rq_id=spec.rq_id,
                user_id=str(uid),
                side=side,
                answers=tuple(texts[side][j] for j in keep),
                variables=names,
                spec=spec,
            )
        )
  return units, pd.DataFrame(resolution)


# ---- prompts, schema, parsing ------------------------------------------------


def _spec_index(
    specs: Sequence[RQCodingSpec],
) -> dict[tuple[str, str], RQCodingSpec]:
  return {(s.study_id, s.rq_id): s for s in specs}


class _SpecResolver:
  """Returns a unit's spec: the one it carries, else a lookup by (study, rq)."""

  def __init__(self, specs: Sequence[RQCodingSpec]):
    self._index = _spec_index(specs)

  def __call__(self, unit: CodingUnit) -> RQCodingSpec:
    if unit.spec is not None:
      return unit.spec
    return self._index[(unit.study_id, unit.rq_id)]


def _clean_question(desc: str) -> str:
  desc = re.sub(r"^\[[a-z]+\]\s*", "", desc)
  return re.sub(r"\s*Question type: Open-text\.?\s*$", "", desc)


def ordered_categories(
    var: CodingVariable,
    unit: CodingUnit,
    category_order: CategoryOrder = "spec",
) -> tuple[str, ...]:
  """Categories of `var` in the order shown to the coder for `unit`."""
  cats = list(var.categories)
  if category_order == "spec":
    return tuple(cats)
  if category_order == "reversed":
    return tuple(reversed(cats))
  if category_order == "shuffled":
    if var.ordered:
      return tuple(cats)  # never scramble a Likert scale
    seed = int(
        hashlib.sha256(f"{unit.key}|{var.name}".encode("utf-8")).hexdigest()[
            :16
        ],
        16,
    )
    random.Random(seed).shuffle(cats)
    return tuple(cats)
  raise ValueError(f"unknown category_order {category_order!r}")


def build_prompt(
    unit: CodingUnit,
    spec: RQCodingSpec,
    *,
    category_order: CategoryOrder = "spec",
    request_evidence: bool = True,
    include_research_question: bool = False,
) -> str:
  """Coding prompt for one unit (identical template for both sides)."""
  variables = [v for v in spec.variables if v.name in unit.variables]
  lines = []
  if include_research_question:
    lines += [f"Research question (context only): {spec.research_question}", ""]
  lines += ["The participant answered these questions:", ""]
  for n, (desc, ans) in enumerate(unit.answers, start=1):
    ans = ans or NO_ANSWER
    if len(ans) > MAX_ANSWER_CHARS:
      ans = ans[:MAX_ANSWER_CHARS] + " [truncated]"
    lines += [f"[Q{n}] {_clean_question(desc)}", f"Answer: {ans}", ""]
  lines.append("Code the answers on these variables:")
  for v in variables:
    if v.multi:
      how = (
          "select only the categories the participant explicitly raises;"
          f' use "{NOT_EXPRESSED}" alone if none apply'
      )
      if v.max_selected is not None:
        how += f"; select at most {v.max_selected}"
    else:
      how = "pick exactly one"
    lines.append(f"- {v.name}: {v.coding_question}")
    lines.append(
        f"  Categories ({how}): "
        + " | ".join(ordered_categories(v, unit, category_order))
    )
  lines += ["", "Return a JSON object with one key per variable."]
  if request_evidence:
    lines.append(
        f"For each variable also fill <variable>{EVIDENCE_SUFFIX} with a short"
        f" verbatim quote (at most {MAX_EVIDENCE_CHARS} characters) from the"
        f' answers that supports the code, or "" when the code is'
        f' "{NOT_EXPRESSED}".'
    )
  return "\n".join(lines)


def response_schema(
    unit: CodingUnit,
    spec: RQCodingSpec,
    *,
    category_order: CategoryOrder = "spec",
    request_evidence: bool = True,
) -> dict[str, Any]:
  props: dict[str, Any] = {}
  for v in spec.variables:
    if v.name not in unit.variables:
      continue
    enum = {
        "type": "string",
        "enum": list(ordered_categories(v, unit, category_order)),
    }
    props[v.name] = {"type": "array", "items": enum} if v.multi else enum
    if request_evidence:
      props[v.name + EVIDENCE_SUFFIX] = {"type": "string"}
  return {
      "type": "object",
      "properties": props,
      "required": list(unit.variables),
  }


def parse_response(
    text: str, unit: CodingUnit, spec: RQCodingSpec
) -> tuple[dict[str, Any], dict[str, str]]:
  """Validates a response; returns (codes, evidence quotes).

  Codes are {variable: category} or {variable: [categories]}. Evidence quotes
  are optional `<variable>_evidence` strings (truncated to MAX_EVIDENCE_CHARS);
  they never affect the codes.

  Raises:
    CodingParseError: Not JSON, missing variable, unknown category, empty
      multi-select, or more than `max_selected` categories.
  """
  try:
    doc = json.loads(text)
  except (TypeError, json.JSONDecodeError) as e:
    raise CodingParseError(f"not JSON: {str(text)[:200]!r}") from e
  if not isinstance(doc, dict):
    raise CodingParseError("response is not a JSON object")
  out: dict[str, Any] = {}
  evidence: dict[str, str] = {}
  for v in spec.variables:
    if v.name not in unit.variables:
      continue
    if v.name not in doc:
      raise CodingParseError(f"missing variable {v.name!r}")
    val = doc[v.name]
    if v.multi:
      if isinstance(val, str):
        val = [val]
      if not isinstance(val, list) or not val:
        raise CodingParseError(f"{v.name}: expected a non-empty list")
      bad = [x for x in val if x not in v.categories]
      if bad:
        raise CodingParseError(f"{v.name}: unknown categories {bad}")
      picked = [c for c in v.categories if c in val and c != NOT_EXPRESSED]
      if v.max_selected is not None and len(picked) > v.max_selected:
        raise CodingParseError(
            f"{v.name}: {len(picked)} categories selected, max_selected is"
            f" {v.max_selected}"
        )
      out[v.name] = picked or [NOT_EXPRESSED]
    else:
      if val not in v.categories:
        raise CodingParseError(f"{v.name}: unknown category {val!r}")
      out[v.name] = val
    quote = doc.get(v.name + EVIDENCE_SUFFIX, "")
    if isinstance(quote, str) and quote.strip():
      evidence[v.name] = quote.strip()[:MAX_EVIDENCE_CHARS]
  return out, evidence


# Historical sampling temperature of the coder. The serving recipe ignores
# request sampling params (T=1.0, top_k=64, top_p=0.95; red-team F1), so this
# is no longer a lever; the constant is retained only so `unit_fingerprint`
# stays byte-identical and cached stance codes on disk remain valid.
_CODER_TEMPERATURE = 0.0


def unit_fingerprint(
    unit: CodingUnit,
    spec: RQCodingSpec,
    model: str,
    *,
    config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> str:
  payload = json.dumps(
      [
          PROMPT_VERSION,
          SYSTEM_INSTRUCTION,
          build_prompt(
              unit,
              spec,
              category_order=config.category_order,
              request_evidence=config.request_evidence,
              include_research_question=config.include_research_question,
          ),
          response_schema(
              unit,
              spec,
              category_order=config.category_order,
              request_evidence=config.request_evidence,
          ),
          model,
          _CODER_TEMPERATURE,  # cache-key stability only, see above
      ],
      sort_keys=True,
  )
  return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---- running -----------------------------------------------------------------


@dataclasses.dataclass
class CodeResult:
  key: str
  study_id: str
  rq_id: str
  user_id: str
  side: str
  fingerprint: str
  codes: Optional[dict[str, Any]] = None
  error: str = ""
  evidence: dict[str, str] = dataclasses.field(default_factory=dict)
  prompt_version: str = PROMPT_VERSION
  answers_truncated: int = 0

  @property
  def ok(self) -> bool:
    return self.codes is not None and not self.error

  @property
  def pair_key(self) -> tuple[str, str, str]:
    return (self.study_id, self.rq_id, self.user_id)


def results_to_jsonl(results: Sequence[CodeResult]) -> str:
  return "".join(
      json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results
  )


def results_from_jsonl(text: str) -> list[CodeResult]:
  return [
      CodeResult(**json.loads(line))
      for line in text.splitlines()
      if line.strip()
  ]


@dataclasses.dataclass(frozen=True)
class UnitPlan:
  """A unit with its resolved spec and cache fingerprint."""

  unit: CodingUnit
  spec: RQCodingSpec
  fingerprint: str


_EQUIVALENT_CACHE_MODELS: frozenset[str] = frozenset({
    "models/gemini-3.8-flash",
    "models/gemini-3.7-flash",
    "models/gemini-v4p1s-rev25-skimaki-fast",
})


def split_cached(
    units: Sequence[CodingUnit],
    specs: Sequence[RQCodingSpec],
    completed: Sequence[CodeResult],
    *,
    model: str = DEFAULT_MODEL,
    config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> tuple[list[CodeResult], list[UnitPlan], dict[str, str]]:
  """Splits units into cached results and pending plans.

  Args:
    units: All units of the run.
    specs: Coding specs (used only for units that carry no `spec`).
    completed: Cached results of earlier runs.
    model: Model name (part of the fingerprint).
    config: Prompt variant (part of the fingerprint).

  Returns:
    (cached_results, pending, fingerprints): cached results whose fingerprint
    matches, plans for every unit still to code (in input order), and the
    fingerprint of every unit by key.
  """
  resolve = _SpecResolver(specs)
  cache = {c.key: c for c in completed if c.ok}
  cached: list[CodeResult] = []
  pending: list[UnitPlan] = []
  prints: dict[str, str] = {}
  equiv_models = (
      _EQUIVALENT_CACHE_MODELS
      if model in _EQUIVALENT_CACHE_MODELS
      else frozenset([model])
  )
  for u in units:
    spec = resolve(u)
    fp = unit_fingerprint(u, spec, model, config=config)
    prints[u.key] = fp
    hit = cache.get(u.key)
    if hit is not None and (
        hit.fingerprint == fp
        or any(
            hit.fingerprint == unit_fingerprint(u, spec, m, config=config)
            for m in equiv_models
        )
    ):
      cached.append(dataclasses.replace(hit, fingerprint=fp))
    else:
      pending.append(UnitPlan(u, spec, fp))
  return cached, pending, prints


class _FailureBudget:
  """Unit- and pair-level failure budgets (whichever is stricter aborts)."""

  def __init__(
      self,
      units: Sequence[CodingUnit],
      max_failure_frac: float,
      max_pair_failure_frac: Optional[float],
  ):
    if max_pair_failure_frac is None:
      max_pair_failure_frac = max_failure_frac
    self.n_units = len(units)
    self.n_pairs = len({u.pair_key for u in units})
    self.unit_budget = int(np.floor(max_failure_frac * self.n_units))
    self.pair_budget = int(np.floor(max_pair_failure_frac * self.n_pairs))
    self.failed_units = 0
    self.failed_pairs: set[tuple[str, str, str]] = set()

  def record(self, r: CodeResult) -> None:
    if r.ok:
      return
    self.failed_units += 1
    self.failed_pairs.add(r.pair_key)

  def exceeded(self) -> str:
    """Empty when within budget, else a description of the breach."""
    if self.failed_units > self.unit_budget:
      return (
          f"{self.failed_units} of {self.n_units} units failed (budget"
          f" {self.unit_budget})"
      )
    if len(self.failed_pairs) > self.pair_budget:
      return (
          f"{len(self.failed_pairs)} of {self.n_pairs} persona/RQ pairs"
          f" lost a side (budget {self.pair_budget})"
      )
    return ""


def run_coding(
    units: Sequence[CodingUnit],
    specs: Sequence[RQCodingSpec],
    generate_fn: GenerateFn,
    *,
    model: str = DEFAULT_MODEL,
    max_workers: int = 8,
    max_failure_frac: float = 0.05,
    max_pair_failure_frac: Optional[float] = None,
    completed: Sequence[CodeResult] = (),
    on_result: Optional[Callable[[CodeResult], None]] = None,
    config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> list[CodeResult]:
  """Codes all units, reusing cached results with identical fingerprints.

  Args:
    units: Units from build_units.
    specs: Coding specs.
    generate_fn: Model call; must raise on errors (never fabricate).
    model: Model name (part of the cache fingerprint).
    max_workers: Concurrent calls.
    max_failure_frac: Tolerated share of failed units (RPC or parse).
    max_pair_failure_frac: Tolerated share of (persona, RQ) pairs with a failed
      side; defaults to `max_failure_frac`. Both budgets apply.
    completed: Cached results of earlier runs.
    on_result: Called with every new result (checkpointing).
    config: Prompt variant (part of the cache fingerprint).

  Returns:
    One result per unit (failed ones carry `error` and no codes).

  Raises:
    PermanentRPCError: Propagated immediately.
    CodingFailureBudgetExceeded: When failures exceed a budget.
  """
  cached, jobs, _ = split_cached(
      units,
      specs,
      completed,
      model=model,
      config=config,
  )
  budget = _FailureBudget(units, max_failure_frac, max_pair_failure_frac)
  if cached:
    print(
        f"Reusing {len(cached)} cached codes; {len(jobs)} units to code.",
        flush=True,
    )

  def one(plan: UnitPlan) -> CodeResult:
    u, spec = plan.unit, plan.spec
    res = CodeResult(
        u.key,
        u.study_id,
        u.rq_id,
        u.user_id,
        u.side,
        plan.fingerprint,
        answers_truncated=u.answers_truncated,
    )
    try:
      text = generate_fn(
          SYSTEM_INSTRUCTION,
          build_prompt(
              u,
              spec,
              category_order=config.category_order,
              request_evidence=config.request_evidence,
              include_research_question=(config.include_research_question),
          ),
          response_schema(
              u,
              spec,
              category_order=config.category_order,
              request_evidence=config.request_evidence,
          ),
      )
      res.codes, res.evidence = parse_response(text, u, spec)
    except exponential_backoff_retry.PermanentRPCError:
      raise
    except exponential_backoff_retry.PROGRAMMING_ERRORS:
      raise  # A code bug must crash, not become an RPC/parse drop.
    except Exception as e:  # pylint: disable=broad-exception-caught
      res.error = f"{type(e).__name__}: {e}"[:500]
    return res

  out: list[CodeResult] = list(cached)
  lock = threading.Lock()
  with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
    futures = [pool.submit(one, p) for p in jobs]
    try:
      for fut in concurrent.futures.as_completed(futures):
        r = fut.result()
        with lock:
          out.append(r)
        if on_result is not None:
          on_result(r)
        if r.error:
          budget.record(r)
          logging.warning("Coding failed %s: %s", r.key, r.error)
          breach = budget.exceeded()
          if breach:
            raise CodingFailureBudgetExceeded(
                f"{breach}; last error: {r.error}"
            )
        if len(out) % 50 == 0:
          print(
              f"{len(out)}/{len(units)} units coded"
              f" ({budget.failed_units} failed).",
              flush=True,
          )
    except BaseException:
      for f in futures:
        f.cancel()
      raise
  return out


def results_from_outputs(
    units: Sequence[CodingUnit],
    specs: Sequence[RQCodingSpec],
    outputs: Mapping[str, tuple[str, str]],
    *,
    model: str = DEFAULT_MODEL,
    max_failure_frac: float = 0.05,
    max_pair_failure_frac: Optional[float] = None,
    completed: Sequence[CodeResult] = (),
    on_result: Optional[Callable[[CodeResult], None]] = None,
    config: PromptConfig = DEFAULT_PROMPT_CONFIG,
) -> list[CodeResult]:
  """Builds results from batch outputs {unit.key: (text, error)}.

  Cached results with identical fingerprints are reused; units that are
  neither cached nor in `outputs` count as failures.

  Args:
    units: All units of the run.
    specs: Coding specs.
    outputs: Batch outputs keyed by unit key.
    model: Model name (cache fingerprint).
    max_failure_frac: Tolerated share of failed units.
    max_pair_failure_frac: Tolerated share of (persona, RQ) pairs with a failed
      side; defaults to `max_failure_frac`. Both budgets apply.
    completed: Cached results.
    on_result: Optional sink for *newly* successful results. It is invoked for
      every new success before `CodingFailureBudgetExceeded` is raised so a
      checkpoint survives an aborted run.
    config: Prompt variant (cache fingerprint).

  Returns:
    One result per unit.

  Raises:
    CodingFailureBudgetExceeded: When failures exceed a budget.
  """
  cached, pending, _ = split_cached(
      units,
      specs,
      completed,
      model=model,
      config=config,
  )
  budget = _FailureBudget(units, max_failure_frac, max_pair_failure_frac)
  by_key: dict[str, CodeResult] = {c.key: c for c in cached}
  new: list[CodeResult] = []
  for plan in pending:
    u = plan.unit
    res = CodeResult(
        u.key,
        u.study_id,
        u.rq_id,
        u.user_id,
        u.side,
        plan.fingerprint,
        answers_truncated=u.answers_truncated,
    )
    text, error = outputs.get(u.key, ("", "missing batch output"))
    if error:
      res.error = error[:500]
    else:
      try:
        res.codes, res.evidence = parse_response(text, u, plan.spec)
      except CodingParseError as e:
        res.error = f"CodingParseError: {e}"[:500]
    budget.record(res)
    by_key[u.key] = res
    new.append(res)
  out = [by_key[u.key] for u in units]
  if on_result is not None:
    # Persist the successful codes before aborting so that a rerun only
    # re-submits the failed units instead of a brand-new batch.
    for r in new:
      if r.ok:
        on_result(r)
  breach = budget.exceeded()
  if breach:
    raise CodingFailureBudgetExceeded(breach + ".")
  return out


# ---- output rows -------------------------------------------------------------


def _answer(value: Any) -> str:
  return "; ".join(value) if isinstance(value, list) else str(value)


def coded_rows(
    results: Sequence[CodeResult], specs: Sequence[RQCodingSpec]
) -> tuple[pd.DataFrame, dict[str, int]]:
  """Pairs human and twin codes into prediction-shaped coded label rows.

  Args:
    results: Coding results (failed ones are skipped).
    specs: Coding specs.

  Returns:
    (rows, counts). A persona's RQ is emitted only when both sides were coded;
    rows where either side is NOT_EXPRESSED are kept (specs may exclude it).
    `human_evidence` / `twin_evidence` carry the coder's verbatim quotes (empty
    when not requested); they are not part of the label.
  """
  index = _spec_index(specs)
  ok: dict[tuple[str, str, str], dict[str, CodeResult]] = {}
  for r in results:
    if r.ok:
      ok.setdefault(r.pair_key, {})[r.side] = r
  rows = []
  unpaired = 0
  for (sid, rid, uid), sides in sorted(ok.items()):
    if set(sides) != set(SIDES):
      unpaired += 1
      continue
    spec = index[(sid, rid)]
    h, t = sides[HUMAN].codes or {}, sides[TWIN].codes or {}
    for v in spec.variables:
      if v.name not in h or v.name not in t:
        continue
      rows.append({
          "iteration_id": CODED_ITERATION_ID,
          "user_id": uid,
          "study_id": sid,
          "target_study_id": sid,
          "data_id": coded_data_id(sid, rid, v.name),
          "data_description": coded_description(sid, rid, v),
          "question_type": v.question_type,
          "ground_truth_point": _answer(h[v.name]),
          "predicted_response_text": _answer(t[v.name]),
          "is_dropped": False,
          "rq_id": rid,
          "coded_variable": v.name,
          "human_not_expressed": _is_not_expressed(h[v.name]),
          "twin_not_expressed": _is_not_expressed(t[v.name]),
          "human_evidence": sides[HUMAN].evidence.get(v.name, ""),
          "twin_evidence": sides[TWIN].evidence.get(v.name, ""),
      })
  cols = [
      "iteration_id",
      "user_id",
      "study_id",
      "target_study_id",
      "data_id",
      "data_description",
      "question_type",
      "ground_truth_point",
      "predicted_response_text",
      "is_dropped",
      "rq_id",
      "coded_variable",
      "human_not_expressed",
      "twin_not_expressed",
      "human_evidence",
      "twin_evidence",
  ]
  failed_pairs = {r.pair_key for r in results if not r.ok}
  counts = {
      "units_ok": sum(len(s) for s in ok.values()),
      "units_failed": sum(1 for r in results if not r.ok),
      "pairs_emitted": len(ok) - unpaired,
      "pairs_unpaired": unpaired,
      "pairs_failed": len(failed_pairs),
      "rows": len(rows),
      "rows_both_not_expressed": sum(
          1
          for r in rows
          if r["human_not_expressed"] and r["twin_not_expressed"]
      ),
      "answers_truncated": sum(r.answers_truncated for r in results),
  }
  return pd.DataFrame(rows, columns=cols), counts


def coder_reliability_rows(
    results_a: Sequence[CodeResult],
    results_b: Sequence[CodeResult],
    specs: Sequence[RQCodingSpec],
    side: str = HUMAN,
) -> pd.DataFrame:
  """Coded rows pairing two coders' codes of the same `side` units.

  Coder A's codes land in `ground_truth_point` and coder B's in
  `predicted_response_text`, so `compute_cohens_kappa` on the result gives the
  inter-coder reliability per variable (its `cohens_kappa` is then coder A vs
  coder B, not human vs twin).
  """
  a = [
      dataclasses.replace(r, side=HUMAN)
      for r in results_a
      if r.ok and r.side == side
  ]
  b = [
      dataclasses.replace(r, side=TWIN)
      for r in results_b
      if r.ok and r.side == side
  ]
  rows, _ = coded_rows(a + b, specs)
  return rows


def _is_not_expressed(value: Any) -> bool:
  """True when a code (single or multi) carries no stance at all."""
  if isinstance(value, list):
    return not value or all(str(v) == NOT_EXPRESSED for v in value)
  return str(value) == NOT_EXPRESSED


def _cohens_kappa_from_matrices(
    human_mat: np.ndarray,
    twin_mat: np.ndarray,
    multi: bool,
    min_pairs: int = 1,
) -> float:
  """Computes Cohen's kappa from (n, K) boolean indicator matrices.

  Kappa is undefined (NaN) when chance agreement p_e is 1, i.e. both sides use
  one identical label for every pair (always the case for a single agreeing
  pair): it is 0/0, not perfect agreement. It is also NaN below `min_pairs`
  pairs, where it can only take a few degenerate values (n=1 gives 0 or
  undefined). Read `raw_agreement` for those variables instead.

  Args:
    human_mat: (n, K) boolean human indicator matrix.
    twin_mat: (n, K) boolean twin indicator matrix.
    multi: Multi-select (per-category binary kappa, averaged).
    min_pairs: Minimum number of pairs for a defined kappa.

  Returns:
    Kappa, or NaN when undefined.
  """
  n, k = human_mat.shape
  if n == 0 or k == 0 or n < min_pairs:
    return float("nan")
  if not multi:
    p_o = float((human_mat & twin_mat).any(axis=1).mean())
    p_h = human_mat.mean(axis=0)
    p_t = twin_mat.mean(axis=0)
    p_e = float(np.sum(p_h * p_t))
    if abs(1.0 - p_e) < 1e-12:
      return float("nan")
    return float((p_o - p_e) / (1.0 - p_e))

  # Multi-select: average binary Cohen's kappa across categories with variance.
  kappas: list[float] = []
  for j in range(k):
    h_j = human_mat[:, j]
    t_j = twin_mat[:, j]
    p_o = float((h_j == t_j).mean())
    p1_h = float(h_j.mean())
    p1_t = float(t_j.mean())
    p_e = p1_h * p1_t + (1.0 - p1_h) * (1.0 - p1_t)
    if abs(1.0 - p_e) < 1e-12:
      continue
    kappas.append((p_o - p_e) / (1.0 - p_e))
  return float(np.mean(kappas)) if kappas else float("nan")


def _jaccard_distance_matrix(sets: np.ndarray) -> np.ndarray:
  """Pairwise Jaccard distances between rows of an (m, K) boolean matrix."""
  s = sets.astype(float)
  inter = s @ s.T
  sizes = s.sum(axis=1)
  union = sizes[:, None] + sizes[None, :] - inter
  with np.errstate(invalid="ignore", divide="ignore"):
    sim = np.where(union > 0, inter / union, 1.0)  # two empty sets agree
  return 1.0 - sim


def set_alpha_jaccard(human_mat: np.ndarray, twin_mat: np.ndarray) -> float:
  """Krippendorff's alpha for set-valued labels with the Jaccard distance.

  Two coders (human, twin) label each of n units with a set of categories;
  `alpha = 1 - D_o / D_e` where `D_o` is the mean Jaccard distance within
  units and `D_e` the mean Jaccard distance over all pairs of the 2n pooled
  labels (the nominal-alpha expectation with a set metric).

  Args:
    human_mat: (n, K) boolean indicator matrix of the first coder.
    twin_mat: (n, K) boolean indicator matrix of the second coder.

  Returns:
    alpha in (-inf, 1]; 1.0 when every label is identical, 0.0 when the pooled
    labels are constant but some unit disagrees, NaN when n < 2.
  """
  n = human_mat.shape[0]
  if n < 2:
    return float("nan")
  pooled = np.vstack([human_mat.astype(bool), twin_mat.astype(bool)])
  dist = _jaccard_distance_matrix(pooled)
  d_o = float(np.mean([dist[i, n + i] for i in range(n)]))
  m = 2 * n
  d_e = float(dist.sum() / (m * (m - 1)))  # diagonal is zero
  if d_e < 1e-12:
    return 1.0 if d_o < 1e-12 else 0.0
  return float(1.0 - d_o / d_e)


def compute_cohens_kappa(
    coded_df: pd.DataFrame, min_pairs: int = MIN_KAPPA_PAIRS
) -> pd.DataFrame:
  """Computes per-variable and overall human-vs-twin agreement on coded stances.

  This is *human-vs-twin* agreement on LLM-coded labels, not the coder's own
  inter-rater reliability. Pairs where both sides are `Not expressed` count as
  agreement in `cohens_kappa`; `cohens_kappa_excl_both_ne` drops them so that
  interview RQs with many silent personas are not credited for shared silence.
  Multi-select variables additionally get `set_alpha_jaccard`
  (chance-corrected set agreement, see `set_alpha_jaccard`); it is NaN for
  single-select variables.

  Kappa is NaN (and left out of the `ALL` row) when it is undefined (chance
  agreement 1, e.g. every pair answers the same single label) or the variable
  has fewer than `min_pairs` pairs; `n_vars_kappa` counts the variables with a
  defined `cohens_kappa`. Use `summarize_kappa_by_study` for per-study numbers.

  Args:
    coded_df: DataFrame of coded label rows from `coded_rows()`.
    min_pairs: Minimum pairs (informative pairs for `cohens_kappa_excl_both_ne`)
      for a defined kappa.

  Returns:
    DataFrame with columns `study_id`, `rq_id`, `coded_variable`,
    `question_type`, `n_pairs`, `n_pairs_informative`,
    `frac_both_not_expressed`, `raw_agreement`, `cohens_kappa`,
    `cohens_kappa_excl_both_ne`, `set_alpha_jaccard`, `n_vars_kappa`, plus a
    pair-weighted `ALL` summary row.
  """
  cols = [
      "study_id",
      "rq_id",
      "coded_variable",
      "question_type",
      "n_pairs",
      "n_pairs_informative",
      "frac_both_not_expressed",
      "raw_agreement",
      "cohens_kappa",
      "cohens_kappa_excl_both_ne",
      "set_alpha_jaccard",
      "n_vars_kappa",
  ]
  if coded_df is None or coded_df.empty:
    return pd.DataFrame(columns=cols)

  rows: list[dict[str, Any]] = []
  group_cols = ["study_id", "data_description"]
  # One row per (persona, item): keep the earliest Monte Carlo draw so that
  # multi-iteration frames do not double count personas.
  deduped = coded_df
  if "iteration_id" in coded_df.columns:
    deduped = coded_df.sort_values(
        "iteration_id", kind="stable"
    ).drop_duplicates(["user_id", "study_id", "data_description"], keep="first")
  for _, g in deduped.groupby(group_cols, sort=True):
    sid = str(g["study_id"].iloc[0])
    desc = str(g["data_description"].iloc[0])
    it = rqm.build_item(g, desc)
    n = len(it.user_ids)
    if n == 0:
      continue
    multi = it.question_type == rqm.MULTI_SELECT
    if not multi:
      raw_acc = float((it.human & it.twin).any(axis=1).mean())
    else:
      inter = (it.human & it.twin).sum(axis=1).astype(float)
      union = (it.human | it.twin).sum(axis=1).astype(float)
      raw_acc = float(np.mean(np.where(union > 0, inter / union, 1.0)))
    kappa = _cohens_kappa_from_matrices(
        it.human, it.twin, multi=multi, min_pairs=min_pairs
    )
    alpha = set_alpha_jaccard(it.human, it.twin) if multi else float("nan")
    # Rows where both sides carry no stance (only NOT_EXPRESSED selected).
    if NOT_EXPRESSED in it.options:
      ne = it.options.index(NOT_EXPRESSED)
      other = [i for i in range(len(it.options)) if i != ne]
      h_silent = it.human[:, ne] & ~it.human[:, other].any(axis=1)
      t_silent = it.twin[:, ne] & ~it.twin[:, other].any(axis=1)
      both_ne = h_silent & t_silent
    else:
      both_ne = np.zeros(n, dtype=bool)
    informative = ~both_ne
    n_inf = int(informative.sum())
    kappa_excl = (
        _cohens_kappa_from_matrices(
            it.human[informative],
            it.twin[informative],
            multi=multi,
            min_pairs=min_pairs,
        )
        if n_inf > 0
        else float("nan")
    )
    rid = str(g["rq_id"].iloc[0]) if "rq_id" in g.columns else ""
    var_name = (
        str(g["coded_variable"].iloc[0])
        if "coded_variable" in g.columns
        else str(desc)[:40]
    )
    rows.append({
        "study_id": str(sid),
        "rq_id": rid,
        "coded_variable": var_name,
        "question_type": it.question_type,
        "n_pairs": n,
        "n_pairs_informative": n_inf,
        "frac_both_not_expressed": float(both_ne.mean()),
        "raw_agreement": raw_acc,
        "cohens_kappa": kappa,
        "cohens_kappa_excl_both_ne": kappa_excl,
        "set_alpha_jaccard": alpha,
        "n_vars_kappa": int(not np.isnan(kappa)),
    })

  if not rows:
    return pd.DataFrame(columns=cols)
  out_df = pd.DataFrame(rows, columns=cols)
  # Pair-weighted pooled summary (a variable with 5 pairs must not count as
  # much as one with 200).
  w = out_df["n_pairs"].astype(float).to_numpy()
  w_inf = out_df["n_pairs_informative"].astype(float).to_numpy()

  def _wavg(col: str, weights: np.ndarray) -> float:
    vals = out_df[col].to_numpy(dtype=float)
    ok = ~np.isnan(vals) & (weights > 0)
    if not ok.any():
      return float("nan")
    return float(np.average(vals[ok], weights=weights[ok]))

  all_row = {
      "study_id": "ALL",
      "rq_id": "ALL",
      "coded_variable": "ALL",
      "question_type": "all",
      "n_pairs": int(w.sum()),
      "n_pairs_informative": int(w_inf.sum()),
      "frac_both_not_expressed": _wavg("frac_both_not_expressed", w),
      "raw_agreement": _wavg("raw_agreement", w),
      "cohens_kappa": _wavg("cohens_kappa", w),
      "cohens_kappa_excl_both_ne": _wavg("cohens_kappa_excl_both_ne", w_inf),
      "set_alpha_jaccard": _wavg("set_alpha_jaccard", w),
      "n_vars_kappa": int(out_df["n_vars_kappa"].sum()),
  }
  return pd.concat([out_df, pd.DataFrame([all_row])], ignore_index=True)


def summarize_kappa_by_study(kappa_df: pd.DataFrame) -> pd.DataFrame:
  """Pair-weighted per-study summary of a `compute_cohens_kappa` table.

  One row per study (plus the existing `ALL` row), aggregating every coded
  variable of the study the same way the `ALL` row does: NaN (undefined or
  too few pairs) kappas are skipped, so a study whose variables are all
  undefined gets NaN rather than the value of whichever variable sorts first.

  Args:
    kappa_df: Output of `compute_cohens_kappa`.

  Returns:
    DataFrame with `study_id`, `n_vars`, `n_vars_kappa`, `n_pairs`,
    `n_pairs_informative`, `raw_agreement`, `cohens_kappa`,
    `cohens_kappa_excl_both_ne`.
  """
  cols = [
      "study_id",
      "n_vars",
      "n_vars_kappa",
      "n_pairs",
      "n_pairs_informative",
      "raw_agreement",
      "cohens_kappa",
      "cohens_kappa_excl_both_ne",
  ]
  if kappa_df is None or kappa_df.empty:
    return pd.DataFrame(columns=cols)
  per_var = kappa_df[kappa_df["study_id"] != "ALL"]

  def _wavg(g: pd.DataFrame, col: str, wcol: str) -> float:
    vals = g[col].to_numpy(dtype=float)
    weights = g[wcol].to_numpy(dtype=float)
    ok = ~np.isnan(vals) & (weights > 0)
    if not ok.any():
      return float("nan")
    return float(np.average(vals[ok], weights=weights[ok]))

  rows = []
  for sid, g in per_var.groupby("study_id", sort=True):
    rows.append({
        "study_id": str(sid),
        "n_vars": int(len(g)),
        "n_vars_kappa": int(g["cohens_kappa"].notna().sum()),
        "n_pairs": int(g["n_pairs"].sum()),
        "n_pairs_informative": int(g["n_pairs_informative"].sum()),
        "raw_agreement": _wavg(g, "raw_agreement", "n_pairs"),
        "cohens_kappa": _wavg(g, "cohens_kappa", "n_pairs"),
        "cohens_kappa_excl_both_ne": _wavg(
            g, "cohens_kappa_excl_both_ne", "n_pairs_informative"
        ),
    })
  all_rows = kappa_df[kappa_df["study_id"] == "ALL"]
  if not all_rows.empty:
    a = all_rows.iloc[0]
    rows.append({
        "study_id": "ALL",
        "n_vars": int(len(per_var)),
        "n_vars_kappa": int(per_var["cohens_kappa"].notna().sum()),
        "n_pairs": int(a["n_pairs"]),
        "n_pairs_informative": int(a["n_pairs_informative"]),
        "raw_agreement": float(a["raw_agreement"]),
        "cohens_kappa": float(a["cohens_kappa"]),
        "cohens_kappa_excl_both_ne": float(a["cohens_kappa_excl_both_ne"]),
    })
  return pd.DataFrame(rows, columns=cols)
