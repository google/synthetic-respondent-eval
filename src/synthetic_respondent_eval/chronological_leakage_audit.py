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

"""Chronological split inputs and fail-fast temporal leakage audit.

Evaluation rule: "predict the next study only from what was known before it was
fielded". For every (persona, target study) prompt this module verifies, before
any inference is staged, that:

1. every context record's study precedes the target under the SAME
   ChronologyRule the split used (study windows by default, or per-persona
   response timestamps), Profile included, and no target-study record is in
   context;
2. every held-out record belongs to its fold's target study and appears in
   exactly one fold;
3. the rendered prompt text never contains the study directory's findings /
   insights column for the target study or any study that is not eligible
   context (overlapping, later, undated).

Any violation raises TemporalLeakageError (a ValueError); nothing is skipped.

The leave-one-study-out (LOSO) split has no timeline; it reuses the fold
flattening (`build_chronological_iteration_inputs`,
`assert_context_map_complete`)
and gets a cheap structural check (`assert_loso_folds_consistent`) plus a
per-target summary (`loso_split_summary`, written as loso_split.json).

V3 sequential mode (`--prediction_mode=v3_sequential`) adds an earlier-answers
block to each prompt; `assert_v3_prompt_free_of_human_answers` checks every
rendered V3 prompt (before inference and before each call) so that block only
ever carries the twin's own drawn answers, never a human target-study answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import json
import re
from typing import Any, Optional, Union

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import persona_cross_validation_splitter
from synthetic_respondent_eval import persona_prompt_formatter
from synthetic_respondent_eval import study_timeline as study_timeline_lib
from synthetic_respondent_eval import viability_taxonomy

ChronologicalFold = persona_cross_validation_splitter.ChronologicalFold
ContextLevel = viability_taxonomy.ContextLevel
DataRecord = data_record.DataRecord
Study = viability_taxonomy.Study
StudyTimeline = study_timeline_lib.StudyTimeline
ChronologyRule = study_timeline_lib.ChronologyRule

LEAKAGE_AUDIT_FILENAME = "leakage_audit.json"
LOSO_SPLIT_FILENAME = "loso_split.json"

# Header substrings that identify the study directory's findings column
# (the creator directory spells it "Study inisghts and recommendations").
_FINDINGS_HEADER_MARKERS: tuple[str, ...] = (
    "insight",
    "inisght",
    "finding",
    "recommendation",
)
_STUDY_ID_HEADERS: tuple[str, ...] = ("study_id", "study id", "study")
# Findings sentences shorter than this are too generic to be evidence of a
# leak (e.g. "Yes."), so only longer fragments are checked.
_MIN_FRAGMENT_CHARS = 30


class TemporalLeakageError(ValueError):
  """Raised when a chronological prompt could see post-target information."""


@dataclasses.dataclass(frozen=True)
class StudyFindings:
  """Findings text per study, as read from the study directory.

  Attributes:
    column: Header of the findings column, or None if the directory has none.
    by_study: study_id -> non-empty findings text.
  """

  column: Optional[str]
  by_study: Mapping[str, str]


def extract_study_findings(
    studies_raw: Sequence[Mapping[str, Any]],
) -> StudyFindings:
  """Reads the findings / insights column from raw study directory rows.

  Args:
    studies_raw: Study directory rows (e.g. `studies_df.to_dict("records")`).

  Returns:
    StudyFindings; `column` is None when no findings-like header exists.

  Raises:
    ValueError: If more than one header looks like a findings column.
  """
  if not studies_raw:
    return StudyFindings(column=None, by_study={})
  headers = [str(h) for h in studies_raw[0].keys()]
  matches = [
      h
      for h in headers
      if any(m in h.strip().lower() for m in _FINDINGS_HEADER_MARKERS)
  ]
  if len(matches) > 1:
    raise ValueError(
        f"Ambiguous findings columns in study directory: {matches}."
    )
  if not matches:
    return StudyFindings(column=None, by_study={})
  column = matches[0]
  by_study: dict[str, str] = {}
  for row in studies_raw:
    norm = {str(k).strip().lower(): v for k, v in row.items()}
    sid = ""
    for h in _STUDY_ID_HEADERS:
      if norm.get(h) is not None and str(norm.get(h)).strip():
        sid = str(norm[h]).strip()
        break
    text = row.get(column)
    if not sid or text is None:
      continue
    text_str = str(text).strip()
    if text_str and text_str.lower() != "nan":
      by_study[sid] = text_str
  return StudyFindings(column=column, by_study=by_study)


def findings_fragments(text: str) -> tuple[str, ...]:
  """Returns the full findings text plus each long sentence of it."""
  frags = [text.strip()]
  for piece in re.split(r"(?<=[.!?;])\s+|\n+", text):
    piece = piece.strip()
    if len(piece) >= _MIN_FRAGMENT_CHARS and piece not in frags:
      frags.append(piece)
  return tuple(f for f in frags if f)


def build_chronological_iteration_inputs(
    folds: Sequence[ChronologicalFold],
    context_level: Optional[
        Union[ContextLevel, str]
    ] = ContextLevel.DEMOGRAPHICS_AND_STUDIES,
) -> tuple[list[DataRecord], dict[str, str]]:
  """Flattens folds into held-out records and per-(persona, target) contexts.

  Args:
    folds: Output of split_persona_records_chronological().
    context_level: Prompt grounding level (no_info / demographics_only /
      demographics_and_studies), applied by build_persona_context_xml.

  Returns:
    (test_records, context_by_key) where context_by_key is keyed by
    persona_prompt_formatter.persona_context_key(user_id, target_study_id).
  """
  test_records: list[DataRecord] = []
  context_by_key: dict[str, str] = {}
  for fold in folds:
    test_records.extend(fold.test_records)
    for uid, ctx in fold.context_by_user.items():
      context_by_key[
          persona_prompt_formatter.persona_context_key(
              uid, fold.target_study_id
          )
      ] = persona_prompt_formatter.build_persona_context_xml(
          uid, list(ctx), context_level=context_level
      )
  return test_records, context_by_key


def _resolve_chronology(
    folds: Sequence[ChronologicalFold],
    timeline: StudyTimeline,
    chronology: Optional[ChronologyRule],
) -> ChronologyRule:
  """Returns the rule to audit with; it must match how the folds were built."""
  if chronology is None:
    chronology = ChronologyRule(timeline=timeline)
  elif chronology.timeline is not timeline:
    raise TemporalLeakageError(
        "Audit chronology uses a different timeline than the one passed in."
    )
  for fold in folds:
    if fold.ordering != chronology.ordering.value:
      raise TemporalLeakageError(
          f"Fold {fold.target_study_id!r} was built with ordering"
          f" {fold.ordering!r} but is audited with"
          f" {chronology.ordering.value!r}; the audit must enforce the rule"
          " the split used."
      )
  return chronology


def assert_folds_leak_free(
    folds: Sequence[ChronologicalFold],
    timeline: StudyTimeline,
    chronology: Optional[ChronologyRule] = None,
) -> int:
  """Structural temporal checks on the split itself.

  Args:
    folds: Chronological folds.
    timeline: Study timeline used to build them.
    chronology: Ordering rule used to build them (default: study_window).

  Returns:
    Number of context records checked.

  Raises:
    TemporalLeakageError: On any violation.
  """
  rule = _resolve_chronology(folds, timeline, chronology)
  seen_test: dict[tuple[str, str], str] = {}
  checked = 0
  for fold in folds:
    target = fold.target_study_id
    if target not in timeline or not timeline.window(target).is_dated:
      raise TemporalLeakageError(f"Target study {target!r} is not dated.")
    if target == study_timeline_lib.PROFILE_STUDY_ID:
      raise TemporalLeakageError("Profile can never be a target study.")
    if target in fold.context_study_ids:
      raise TemporalLeakageError(
          f"Target {target!r} is listed among its own context studies."
      )
    if not rule.is_per_persona:
      for sid in fold.context_study_ids:
        if not timeline.ends_strictly_before_start_of(sid, target):
          raise TemporalLeakageError(
              f"Context study {sid!r} does not end strictly before target"
              f" {target!r} starts."
          )
    else:
      for uid in fold.context_by_user:
        if uid not in fold.context_study_ids_by_user:
          raise TemporalLeakageError(
              f"Per-persona fold {target!r} has no eligible-study list for"
              f" persona {uid!r}."
          )
        for sid in fold.context_study_ids_for(uid):
          if not rule.context_precedes_target(uid, sid, target):
            raise TemporalLeakageError(
                f"Context study {sid!r} does not precede target {target!r}"
                f" for persona {uid!r}."
            )
    test_ids_by_user: dict[str, set[str]] = {}
    for rec in fold.test_records:
      if rec.study_id != target:
        raise TemporalLeakageError(
            f"Held-out record {rec.user_id}/{rec.data_id} belongs to"
            f" {rec.study_id!r}, not target {target!r}."
        )
      if rec.user_id not in fold.context_by_user:
        raise TemporalLeakageError(
            f"Held-out persona {rec.user_id!r} has no context entry for"
            f" target {target!r}."
        )
      key = (rec.user_id, rec.data_id)
      if key in seen_test:
        raise TemporalLeakageError(
            f"Held-out record {key} appears in folds {seen_test[key]!r} and"
            f" {target!r}."
        )
      seen_test[key] = target
      test_ids_by_user.setdefault(rec.user_id, set()).add(rec.data_id)
    for uid, ctx in fold.context_by_user.items():
      user_test_ids = test_ids_by_user.get(uid, set())
      user_allowed = set(fold.context_study_ids_for(uid))
      for rec in ctx:
        checked += 1
        if rec.user_id != uid:
          raise TemporalLeakageError(
              f"Context of {uid!r} contains another persona's record"
              f" {rec.user_id}/{rec.data_id}."
          )
        if rec.study_id == target or rec.data_id in user_test_ids:
          raise TemporalLeakageError(
              f"Target-study record {uid}/{rec.data_id} is in context for"
              f" target {target!r}."
          )
        if rec.study_id not in timeline:
          raise TemporalLeakageError(
              f"Context record {uid}/{rec.data_id} has unknown study"
              f" {rec.study_id!r}."
          )
        if (
            not rule.is_per_persona
            and not timeline.window(rec.study_id).is_dated
        ):
          raise TemporalLeakageError(
              f"Context record {uid}/{rec.data_id} comes from undated study"
              f" {rec.study_id!r}."
          )
        if not rule.context_precedes_target(uid, rec.study_id, target):
          raise TemporalLeakageError(
              f"Context record {uid}/{rec.data_id} from {rec.study_id!r} does"
              f" not precede target {target!r}"
              + (
                  f" for persona {uid!r}."
                  if rule.is_per_persona
                  else " (must end strictly before the target starts)."
              )
          )
        if rec.study_id not in user_allowed:
          raise TemporalLeakageError(
              f"Context record {uid}/{rec.data_id} comes from"
              f" {rec.study_id!r}, which is not an eligible context study"
              f" for target {target!r}."
          )
  return checked


def assert_context_map_complete(
    test_records: Sequence[DataRecord], context_by_key: Mapping[str, str]
) -> None:
  """Every held-out record must have its own (persona, target) context."""
  for rec in test_records:
    key = persona_prompt_formatter.persona_context_key(
        rec.user_id, rec.study_id
    )
    if key not in context_by_key:
      raise TemporalLeakageError(
          f"No chronological context for persona {rec.user_id!r} and target"
          f" {rec.study_id!r}; refusing to fall back to another context."
      )


class LosoSplitError(ValueError):
  """Raised when a leave-one-study-out split is structurally inconsistent."""


def assert_loso_folds_consistent(
    folds: Sequence[ChronologicalFold],
) -> int:
  """Cheap structural checks on a leave-one-study-out split.

  Verifies, for every fold: the target is not among its own context studies;
  every held-out record belongs to the target study and to a persona with a
  context entry; no (persona, study) pair is held out twice; no persona's
  context contains a target-study record, another persona's record, or a
  study item from a study outside that persona's eligible context list.

  Args:
    folds: Output of split_persona_records_loso().

  Returns:
    Number of context records checked.

  Raises:
    LosoSplitError: On any violation.
  """
  profile = study_timeline_lib.PROFILE_STUDY_ID
  seen_targets: set[str] = set()
  seen_user_study: dict[tuple[str, str], int] = {}
  checked = 0
  for fold in folds:
    target = fold.target_study_id
    if target == profile:
      raise LosoSplitError("Profile can never be a target study.")
    if target in seen_targets:
      raise LosoSplitError(f"Target {target!r} appears in two folds.")
    seen_targets.add(target)
    if target in fold.context_study_ids:
      raise LosoSplitError(
          f"Target {target!r} is listed among its own context studies."
      )
    if fold.excluded_study_ids != (target,):
      raise LosoSplitError(
          f"LOSO fold {target!r} must exclude exactly its target, got"
          f" {fold.excluded_study_ids}."
      )
    held_out_users: set[str] = set()
    for rec in fold.test_records:
      if rec.study_id != target:
        raise LosoSplitError(
            f"Held-out record {rec.user_id}/{rec.data_id} belongs to"
            f" {rec.study_id!r}, not target {target!r}."
        )
      if not rec.is_study_item:
        raise LosoSplitError(
            f"Held-out record {rec.user_id}/{rec.data_id} is context-only."
        )
      if rec.user_id not in fold.context_by_user:
        raise LosoSplitError(
            f"Held-out persona {rec.user_id!r} has no context entry for"
            f" target {target!r}."
        )
      held_out_users.add(rec.user_id)
    for uid in held_out_users:
      key = (uid, target)
      if key in seen_user_study:
        raise LosoSplitError(
            f"Persona {uid!r} / study {target!r} is held out in folds"
            f" {seen_user_study[key]} and {fold.fold}."
        )
      seen_user_study[key] = fold.fold
    for uid, ctx in fold.context_by_user.items():
      if uid not in held_out_users:
        raise LosoSplitError(
            f"Persona {uid!r} has a context entry but no held-out item for"
            f" target {target!r}."
        )
      allowed = set(fold.context_study_ids_for(uid))
      if target in allowed:
        raise LosoSplitError(
            f"Target {target!r} is an eligible context study for persona"
            f" {uid!r}."
        )
      for rec in ctx:
        checked += 1
        if rec.user_id != uid:
          raise LosoSplitError(
              f"Context of {uid!r} contains another persona's record"
              f" {rec.user_id}/{rec.data_id}."
          )
        if rec.study_id == target:
          raise LosoSplitError(
              f"Target-study record {uid}/{rec.data_id} is in context for"
              f" target {target!r}."
          )
        if rec.is_study_item and rec.study_id not in allowed:
          raise LosoSplitError(
              f"Context record {uid}/{rec.data_id} comes from"
              f" {rec.study_id!r}, which is not an eligible context study"
              f" for persona {uid!r} and target {target!r}."
          )
  return checked


def loso_split_summary(
    folds: Sequence[ChronologicalFold],
    *,
    context_level: Optional[Union[ContextLevel, str]] = None,
) -> dict[str, Any]:
  """Per-target counts of a leave-one-study-out split (loso_split.json).

  Args:
    folds: Output of split_persona_records_loso().
    context_level: Optional prompt grounding level, recorded when given.

  Returns:
    JSON-serializable summary with one entry per target in `targets`.
  """
  targets: list[dict[str, Any]] = []
  held_out_pairs = 0
  for fold in folds:
    n_ctx = sum(len(c) for c in fold.context_by_user.values())
    n_other_study = sum(
        1 for c in fold.context_by_user.values() for r in c if r.is_study_item
    )
    n_profile_only = sum(
        1
        for c in fold.context_by_user.values()
        if not any(r.is_study_item for r in c)
    )
    used_studies = sorted(
        {r.study_id for ctx in fold.context_by_user.values() for r in ctx}
    )
    held_out_pairs += len(fold.context_by_user)
    targets.append({
        "fold": fold.fold,
        "target_study_id": fold.target_study_id,
        "eligible_context_study_ids": list(fold.context_study_ids),
        "context_study_ids_used": used_studies,
        "num_personas": len(fold.context_by_user),
        "num_held_out_items": len(fold.test_records),
        "num_context_records": n_ctx,
        "num_other_study_context_records": n_other_study,
        "num_personas_profile_only": n_profile_only,
    })
  out: dict[str, Any] = {
      "split_unit": viability_taxonomy.SplitUnit.LOSO.value,
      "num_folds": len(folds),
      "num_held_out_items": sum(len(f.test_records) for f in folds),
      "num_persona_study_pairs": held_out_pairs,
      "targets": targets,
  }
  if context_level is not None:
    out["context_level"] = viability_taxonomy.parse_context_level(
        context_level
    ).value
  return out


def format_loso_split_summary(summary: Mapping[str, Any]) -> str:
  """Per-target table of a loso_split_summary() payload."""
  lines = [
      f"LOSO split: {summary['num_folds']} folds,"
      f" {summary['num_held_out_items']} held-out items,"
      f" {summary['num_persona_study_pairs']} (persona, study) pairs"
      + (
          f" (context_level={summary['context_level']})"
          if "context_level" in summary
          else ""
      ),
      (
          f"{'fold':>4}  {'target_study_id':<40} {'personas':>8}"
          f" {'held_out_items':>14} {'ctx_records':>11} {'other_study_ctx':>15}"
          f" {'profile_only':>12}"
      ),
  ]
  for t in summary["targets"]:
    lines.append(
        f"{t['fold']:>4}  {t['target_study_id']:<40} {t['num_personas']:>8}"
        f" {t['num_held_out_items']:>14} {t['num_context_records']:>11}"
        f" {t['num_other_study_context_records']:>15}"
        f" {t['num_personas_profile_only']:>12}"
    )
  return "\n".join(lines)


def _forbidden_fragments(
    fold: ChronologicalFold,
    findings: StudyFindings,
    user_id: Optional[str] = None,
) -> dict[str, tuple[str, ...]]:
  allowed = set(
      fold.context_study_ids
      if user_id is None
      else fold.context_study_ids_for(user_id)
  )
  return {
      sid: findings_fragments(text)
      for sid, text in findings.by_study.items()
      if sid not in allowed
  }


def _assert_text_clean(
    text: str,
    forbidden: Mapping[str, tuple[str, ...]],
    *,
    where: str,
) -> None:
  # Persona context XML escapes &, <, > and quotes; scan both the rendered
  # text and its unescaped form so findings containing those characters are
  # still caught.
  haystacks = [text]
  unescaped = persona_prompt_formatter.xml_unescape(text)
  if unescaped != text:
    haystacks.append(unescaped)
  for sid, frags in forbidden.items():
    for frag in frags:
      if any(frag in h for h in haystacks):
        raise TemporalLeakageError(
            f"{where} contains findings of study {sid!r} (not eligible"
            f" context): {frag[:80]!r}..."
        )


def assert_prompts_free_of_findings(
    folds: Sequence[ChronologicalFold],
    context_by_key: Mapping[str, str],
    studies: Mapping[str, Study],
    findings: StudyFindings,
    *,
    context_level: Optional[Union[ContextLevel, str]] = None,
    system_instruction: Optional[str] = None,
) -> tuple[int, int]:
  """Renders prompts with the production formatter and scans for findings.

  The full (system + user) prompt is rendered for the first held-out item of
  each (persona, target); since prompts differ across that persona's items
  only in the question text, every item's `data_description` is scanned too.

  Args:
    folds: Chronological folds.
    context_by_key: Context XML keyed by persona_context_key().
    studies: Parsed study directory (what the formatter sees).
    findings: Findings text per study from the raw directory.
    context_level: Context level passed to the formatter.
    system_instruction: Optional system instruction override.

  Returns:
    (full_prompts_checked, item_questions_checked).

  Raises:
    TemporalLeakageError: If any forbidden findings fragment is found.
  """
  prompts = 0
  items = 0
  for fold in folds:
    forbidden_by_user: dict[str, dict[str, tuple[str, ...]]] = {}
    first_by_user: dict[str, DataRecord] = {}
    for rec in fold.test_records:
      if rec.user_id not in forbidden_by_user:
        forbidden_by_user[rec.user_id] = _forbidden_fragments(
            fold, findings, rec.user_id
        )
      forbidden = forbidden_by_user[rec.user_id]
      if not forbidden:
        continue
      first_by_user.setdefault(rec.user_id, rec)
      _assert_text_clean(
          rec.data_description,
          forbidden,
          where=f"Question {rec.user_id}/{rec.data_id}",
      )
      items += 1
    for uid, rec in first_by_user.items():
      forbidden = forbidden_by_user[uid]
      sys_inst, user_prompt = persona_prompt_formatter.build_single_item_prompt(
          context_xml=persona_prompt_formatter.lookup_persona_context_xml(
              context_by_key, rec
          ),
          study=studies.get(rec.study_id),
          test_record=rec,
          context_level=context_level,
          system_instruction=system_instruction,
      )
      _assert_text_clean(
          sys_inst + "\n" + user_prompt,
          forbidden,
          where=f"Prompt for persona {uid!r} / target {fold.target_study_id!r}",
      )
      prompts += 1
  return prompts, items


def _excluded_breakdown(
    fold: ChronologicalFold, timeline: StudyTimeline
) -> dict[str, list[str]]:
  out: dict[str, list[str]] = {
      "target": [],
      "overlapping": [],
      "later": [],
      "undated": [],
  }
  target_start = fold.target_start
  if target_start is None:
    target_start = timeline.window(fold.target_study_id).fielding_start
  for sid in fold.excluded_study_ids:
    w = timeline.window(sid)
    if sid == fold.target_study_id:
      out["target"].append(sid)
    elif not w.is_dated:
      out["undated"].append(sid)
    elif (
        w.fielding_start is not None
        and target_start is not None
        and w.fielding_start >= target_start
    ):
      out["later"].append(sid)
    else:
      out["overlapping"].append(sid)
  return out


def run_chronological_leakage_audit(
    folds: Sequence[ChronologicalFold],
    timeline: StudyTimeline,
    context_by_key: Mapping[str, str],
    studies: Mapping[str, Study],
    findings: StudyFindings,
    *,
    context_level: Union[ContextLevel, str] = (
        ContextLevel.DEMOGRAPHICS_AND_STUDIES
    ),
    system_instruction: Optional[str] = None,
    chronology: Optional[ChronologyRule] = None,
) -> dict[str, Any]:
  """Runs every check and returns the leakage_audit.json payload.

  Args:
    folds: Chronological folds.
    timeline: Study timeline used to build the folds.
    context_by_key: Context XML keyed by persona_context_key().
    studies: Parsed study directory passed to the prompt formatter.
    findings: Findings text per study (see extract_study_findings).
    context_level: Prompt grounding level.
    system_instruction: Optional system instruction override.
    chronology: Ordering rule the folds were built with (default: study_window
      on `timeline`); enforced by every check and recorded.

  Returns:
    JSON-serializable audit report (only returned when all checks pass).

  Raises:
    TemporalLeakageError: On any violation.
  """
  level = viability_taxonomy.parse_context_level(context_level)
  rule = _resolve_chronology(folds, timeline, chronology)
  context_records_checked = assert_folds_leak_free(folds, timeline, rule)
  test_records = [r for f in folds for r in f.test_records]
  assert_context_map_complete(test_records, context_by_key)
  prompts_checked, items_checked = assert_prompts_free_of_findings(
      folds,
      context_by_key,
      studies,
      findings,
      context_level=level,
      system_instruction=system_instruction,
  )

  targets: list[dict[str, Any]] = []
  for fold in folds:
    w = timeline.window(fold.target_study_id)
    used_studies = sorted(
        {r.study_id for ctx in fold.context_by_user.values() for r in ctx}
    )
    used_ends: list[datetime.date] = []
    for sid in used_studies:
      end = timeline.window(sid).fielding_end
      if end is not None:
        used_ends.append(end)
    n_ctx = sum(len(c) for c in fold.context_by_user.values())
    n_prior_study = sum(
        1 for c in fold.context_by_user.values() for r in c if r.is_study_item
    )
    n_without_prior = sum(
        1
        for c in fold.context_by_user.values()
        if not any(r.is_study_item for r in c)
    )
    targets.append({
        "fold": fold.fold,
        "target_study_id": fold.target_study_id,
        "target_fielding_start": str(w.fielding_start),
        "target_fielding_end": str(w.fielding_end),
        "target_dates_confirmed": w.confirmed,
        "eligible_context_study_ids": list(fold.context_study_ids),
        "context_study_ids_used": used_studies,
        "profile_only_context": fold.profile_only_context,
        "excluded_studies": _excluded_breakdown(fold, timeline),
        "max_context_fielding_end": str(max(used_ends)) if used_ends else None,
        "num_personas": len(fold.context_by_user),
        "num_held_out_items": len(fold.test_records),
        "num_context_records": n_ctx,
        "num_prior_study_context_records": n_prior_study,
        "num_prior_study_records_in_prompts": (
            n_prior_study
            if level == ContextLevel.DEMOGRAPHICS_AND_STUDIES
            else 0
        ),
        "num_personas_without_prior_study_records": n_without_prior,
        "num_personas_placed_by_target_timestamp": sum(
            1
            for uid in fold.context_by_user
            if rule.uses_timestamp(uid, fold.target_study_id)
        ),
        "num_context_records_placed_by_timestamp": sum(
            1
            for uid, c in fold.context_by_user.items()
            for r in c
            if rule.uses_timestamp(uid, r.study_id)
        ),
    })

  return {
      "passed": True,
      "is_chronological_valid": True,
      "split_unit": viability_taxonomy.SplitUnit.CHRONOLOGICAL.value,
      "context_level": level.value,
      "chronological_ordering": rule.ordering.value,
      "timestamp_source": rule.timestamp_source,
      "timestamp_studies": (
          list(rule.response_timestamps.study_ids)
          if rule.is_per_persona and rule.response_timestamps is not None
          else []
      ),
      "rule": rule.describe(),
      "timeline_fully_confirmed": timeline.is_fully_confirmed,
      "unconfirmed_studies": list(timeline.unconfirmed_study_ids),
      "undated_studies": list(timeline.undated_study_ids),
      "findings_column": findings.column,
      "studies_with_findings": sorted(findings.by_study),
      "checks": {
          "context_records_checked": context_records_checked,
          "held_out_items": len(test_records),
          "full_prompts_scanned_for_findings": prompts_checked,
          "item_questions_scanned_for_findings": items_checked,
      },
      "targets": targets,
  }


# Header of the V3 earlier-answers block (v3_sequential_prediction.py).
V3_EARLIER_ANSWERS_HEADER = "[YOUR EARLIER ANSWERS IN THIS STUDY]"
_V3_STIMULUS_HEADER = "\n\n[STIMULUS / RESEARCH QUESTION]"
# Human free-text answers shorter than this are too generic to attribute
# (e.g. "No idea"), so only longer answers are searched for.
_MIN_V3_HUMAN_ANSWER_CHARS = 20
# The grounding context legitimately holds the persona's answers to OTHER
# studies, which can repeat short generic phrases ("Nothing at the moment");
# only longer answers are evidence of a target-study leak there. (Structural
# exclusion of target-study records is enforced by the split audits.)
_MIN_V3_GROUNDING_ANSWER_CHARS = 40


class V3PromptLeakageError(TemporalLeakageError):
  """Raised when a V3 prompt could carry a human target-study answer."""


def _v3_prompt_sections(user_prompt: str) -> tuple[str, str]:
  """(grounding section, earlier-answers block) of a rendered V3 prompt."""
  head, sep, _ = user_prompt.partition(_V3_STIMULUS_HEADER)
  if not sep:
    raise V3PromptLeakageError(
        "V3 prompt has no [STIMULUS / RESEARCH QUESTION] section."
    )
  idx = head.find(V3_EARLIER_ANSWERS_HEADER)
  if idx < 0:
    return head, ""
  return head[:idx], head[idx:]


def assert_v3_prompt_free_of_human_answers(
    user_prompt: str,
    *,
    expected_block: str,
    twin_answers: Sequence[str],
    human_target_answers: Sequence[str],
    where: str,
) -> None:
  """Fails fast if a V3 prompt could expose a human target-study answer.

  Checks, on the rendered prompt text (never softened, nothing skipped):
  1. the earlier-answers block is byte-identical to the block rendered from
     the chain's own twin answers (`expected_block`; "" means the prompt must
     have no block at all, e.g. the first item of a chain);
  2. no human target-study free-text answer (>= 20 chars) appears in that
     block, unless the twin itself produced that exact text;
  3. no human free-text answer of >= 40 chars appears in the grounding
     context before the block (shorter generic phrases can legitimately
     recur in the persona's answers to other studies).

  Closed-ended human answers are option strings that legitimately appear in
  question text, so they are covered by check 1 (every answer in the block
  must be a twin answer) rather than by substring search.

  Args:
    user_prompt: Rendered V3 user prompt.
    expected_block: Block rendered from the chain's twin answers ("" if none).
    twin_answers: The twin's drawn answers shown in the block.
    human_target_answers: The persona's human answers in the target study.
    where: Location label for the error message.

  Raises:
    V3PromptLeakageError: On any violation.
  """
  grounding, block = _v3_prompt_sections(user_prompt)
  if block.rstrip("\n") != expected_block.rstrip("\n"):
    raise V3PromptLeakageError(
        f"{where}: earlier-answers block does not match the twin's own"
        " answers for this chain (only twin outputs may be shown)."
    )
  twin_folded = [str(t).strip().casefold() for t in twin_answers]
  block_folded = block.casefold()
  grounding_folded = grounding.casefold()
  for human in human_target_answers:
    text = str(human or "").strip()
    if len(text) < _MIN_V3_HUMAN_ANSWER_CHARS:
      continue
    folded = text.casefold()
    if folded in block_folded and not any(folded in t for t in twin_folded):
      raise V3PromptLeakageError(
          f"{where}: a human target-study answer appears in the"
          f" earlier-answers block: {text[:80]!r}"
      )
    if (
        len(text) >= _MIN_V3_GROUNDING_ANSWER_CHARS
        and folded in grounding_folded
    ):
      raise V3PromptLeakageError(
          f"{where}: a human target-study answer appears in the grounding"
          f" context: {text[:80]!r}"
      )


def dumps_audit(report: Mapping[str, Any]) -> str:
  """Stable JSON serialization of an audit report."""
  return json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
