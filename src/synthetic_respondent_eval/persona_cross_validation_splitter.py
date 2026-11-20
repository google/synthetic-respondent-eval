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

"""Cross-validation splitting logic for persona research items and studies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
import dataclasses
import datetime
import logging
import math
import random
from typing import Optional, Union

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import study_timeline as study_timeline_lib
from synthetic_respondent_eval import viability_taxonomy

DataRecord = data_record.DataRecord
SplitUnit = viability_taxonomy.SplitUnit
StudyTimeline = study_timeline_lib.StudyTimeline
ChronologyRule = study_timeline_lib.ChronologyRule
ChronologicalOrdering = study_timeline_lib.ChronologicalOrdering

# `ChronologicalFold.ordering` value of leave-one-study-out folds.
LOSO_ORDERING = SplitUnit.LOSO.value


def filter_records_by_persona_cohort(
    records: Sequence[DataRecord],
    *,
    min_persona_studies: Optional[int] = None,
    persona_allowlist: Optional[Set[str]] = None,
) -> list[DataRecord]:
  """Filters records to eligible personas for controlled cohort experiments.

  Args:
    records: Complete sequence of DataRecords across all personas.
    min_persona_studies: If set and > 0, keeps only personas who have at least
      this many distinct non-Profile studies (`is_study_item`).
    persona_allowlist: Optional explicit set of user_ids to keep.

  Returns:
    Filtered list of DataRecords preserving original order.
  """
  if not min_persona_studies and persona_allowlist is None:
    return list(records)

  eligible_users: Optional[set[str]] = (
      set(persona_allowlist) if persona_allowlist is not None else None
  )
  if min_persona_studies is not None and min_persona_studies > 0:
    studies_by_user: dict[str, set[str]] = {}
    for rec in records:
      if rec.is_study_item:
        studies_by_user.setdefault(rec.user_id, set()).add(rec.study_id)
    multi_users = {
        uid
        for uid, sids in studies_by_user.items()
        if len(sids) >= min_persona_studies
    }
    eligible_users = (
        multi_users
        if eligible_users is None
        else (eligible_users & multi_users)
    )

  if eligible_users is None:
    return list(records)
  return [r for r in records if r.user_id in eligible_users]


def split_persona_records(
    records: Sequence[DataRecord],
    split_ratio: float = 0.80,
    rng: Optional[random.Random] = None,
    split_unit: Union[SplitUnit, str] = SplitUnit.QUESTION,
    randomization_mode: Optional[Union[SplitUnit, str]] = None,
    *,
    max_context_studies: Optional[int] = None,
    min_persona_studies: Optional[int] = None,
    persona_allowlist: Optional[Set[str]] = None,
) -> tuple[list[DataRecord], list[DataRecord]]:
  """Performs random train/test split per persona.

  In QUESTION mode (default), study questions are partitioned at the individual
  item level, stratified by data_type (e.g. Survey response vs Interview).
  In STUDY mode, whole studies are partitioned at the study level to prevent
  survey-flow cross-question data contamination between context and test sets.

  When `max_context_studies` (>= 0) is provided in STUDY mode, the held-out
  test studies for each persona remain identical to the un-capped split for the
  same RNG seed and `split_ratio`, while the non-Profile context studies are
  capped to the first `max_context_studies` sampled context studies (0 means
  Profile-only context). This enables exact within-subject k-study
  dose-response curves on a fixed holdout set.

  Args:
    records: Complete sequence of DataRecords across all personas.
    split_ratio: Float ratio of study items/studies to place into context.
    rng: Optional seeded random number generator.
    split_unit: Randomization unit ('question' or 'study').
    randomization_mode: Optional alias for split_unit. If specified, overrides
      split_unit.
    max_context_studies: Optional cap (>= 0) on the number of non-Profile
      studies placed in context per persona. None or negative means no cap.
    min_persona_studies: Optional minimum number of distinct non-Profile studies
      required for a persona to be included.
    persona_allowlist: Optional explicit set of user_ids to include.

  Returns:
    A tuple of (context_records, test_records).

  Raises:
    ValueError: If split_unit / randomization_mode is not a valid SplitUnit.
  """
  effective_unit = randomization_mode if randomization_mode else split_unit
  if isinstance(effective_unit, SplitUnit):
    pass
  elif isinstance(effective_unit, str):
    try:
      effective_unit = SplitUnit(effective_unit.lower())
    except ValueError:
      raise ValueError(
          f"Invalid split_unit: {effective_unit!r}. Must be 'question' or"
          " 'study'."
      )
  else:
    raise ValueError(
        f"Invalid split_unit: {effective_unit!r}. Must be SplitUnit.QUESTION or"
        " SplitUnit.STUDY."
    )

  if effective_unit == SplitUnit.CHRONOLOGICAL:
    raise ValueError(
        "split_unit='chronological' needs a study timeline; use"
        " split_persona_records_chronological() instead of"
        " split_persona_records()."
    )
  if effective_unit == SplitUnit.LOSO:
    raise ValueError(
        "split_unit='loso' is deterministic (one fold per study); use"
        " split_persona_records_loso() instead of split_persona_records()."
    )

  if rng is None:
    rng = random.Random()

  filtered_records = filter_records_by_persona_cohort(
      records,
      min_persona_studies=min_persona_studies,
      persona_allowlist=persona_allowlist,
  )

  context_records: list[DataRecord] = []
  test_records: list[DataRecord] = []

  # Group by user_id
  by_user: dict[str, list[DataRecord]] = {}
  for rec in filtered_records:
    by_user.setdefault(rec.user_id, []).append(rec)

  for _, user_records in by_user.items():
    user_context_only = [r for r in user_records if r.is_context_only]
    user_study_items = [r for r in user_records if r.is_study_item]

    # Context-only rows always go to context
    context_records.extend(user_context_only)

    if not user_study_items:
      continue

    if effective_unit == SplitUnit.STUDY:
      # Group study items by study_id
      studies_by_id: dict[str, list[DataRecord]] = {}
      for r in user_study_items:
        studies_by_id.setdefault(r.study_id, []).append(r)

      unique_study_ids = sorted(studies_by_id.keys())
      num_studies = len(unique_study_ids)

      if num_studies == 1:
        # Personas with 1 study: place all records of that study into test
        # holdout (context gets 0 study records, evaluating zero-shot transfer
        # from demographics alone).
        test_records.extend(user_study_items)
      else:
        shuffled_study_ids = list(unique_study_ids)
        rng.shuffle(shuffled_study_ids)
        num_context_studies = int(math.ceil(num_studies * split_ratio))
        num_context_studies = max(1, min(num_studies - 1, num_context_studies))

        selected_ctx_ids = shuffled_study_ids[:num_context_studies]
        if max_context_studies is not None and max_context_studies >= 0:
          selected_ctx_ids = selected_ctx_ids[:max_context_studies]

        for sid in selected_ctx_ids:
          context_records.extend(studies_by_id[sid])
        for sid in shuffled_study_ids[num_context_studies:]:
          test_records.extend(studies_by_id[sid])
    else:
      # QUESTION mode: Stratify study items by data_type (e.g. Survey response,
      # Interview) to prevent holdout variance skew across study types.
      by_data_type: dict[str, list[DataRecord]] = {}
      for r in user_study_items:
        by_data_type.setdefault(r.data_type, []).append(r)

      for data_type in sorted(by_data_type.keys()):
        shuffled = list(by_data_type[data_type])
        rng.shuffle(shuffled)

        num_context = int(math.ceil(len(shuffled) * split_ratio))
        if len(shuffled) >= 2:
          num_context = max(1, min(len(shuffled) - 1, num_context))

        selected_ctx = shuffled[:num_context]
        if max_context_studies is not None and max_context_studies == 0:
          selected_ctx = []
        context_records.extend(selected_ctx)
        test_records.extend(shuffled[num_context:])

  return context_records, test_records


@dataclasses.dataclass(frozen=True)
class ChronologicalFold:
  """One deterministic fold: predict `target_study_id` from eligible context.

  Built by `split_persona_records_chronological` (rolling origin: context =
  studies that precede the target) or `split_persona_records_loso`
  (leave-one-study-out: context = Profile + every other study, no timeline).

  Attributes:
    fold: 1-based fold index (fielding order of the target studies for
      chronological folds; sorted study_id order for LOSO folds).
    target_study_id: Study whose items are held out.
    target_start: Fielding start of the target study (chronological folds); None
      for LOSO folds, which have no timeline.
    context_study_ids: Studies (incl. Profile) eligible as context, in fielding
      order. Under study_window ordering: every dated study whose fielding ended
      strictly before `target_start`. Under per_persona
      ordering: the union of the per-persona eligible studies. Under LOSO:
        Profile followed by the sorted union of the per-persona context studies.
    excluded_study_ids: Every other study in the timeline (target, overlapping,
      later, undated), sorted. Under LOSO: just the target.
    context_by_user: user_id -> context records (Profile + eligible studies) for
      every persona with at least one record in the target study.
    test_records: All target-study study items (is_study_item) of those
      personas.
    ordering: ChronologicalOrdering value used to build the fold, or
      LOSO_ORDERING for LOSO folds.
    context_study_ids_by_user: user_id -> that persona's eligible context
      studies (in fielding order). Empty under study_window ordering, where
      every persona shares `context_study_ids`.
  """

  fold: int
  target_study_id: str
  target_start: Optional[datetime.date]
  context_study_ids: tuple[str, ...]
  excluded_study_ids: tuple[str, ...]
  context_by_user: Mapping[str, tuple[DataRecord, ...]]
  test_records: tuple[DataRecord, ...]
  ordering: str = ChronologicalOrdering.STUDY_WINDOW.value
  context_study_ids_by_user: Mapping[str, tuple[str, ...]] = dataclasses.field(
      default_factory=dict
  )

  @property
  def profile_only_context(self) -> bool:
    """True when Profile is the only eligible context study."""
    return self.context_study_ids == (study_timeline_lib.PROFILE_STUDY_ID,)

  @property
  def is_loso(self) -> bool:
    """True for leave-one-study-out folds (no timeline)."""
    return self.ordering == LOSO_ORDERING

  def context_study_ids_for(self, user_id: str) -> tuple[str, ...]:
    """Eligible context studies of one persona."""
    return self.context_study_ids_by_user.get(user_id, self.context_study_ids)


def _candidate_context_study_ids(
    timeline: StudyTimeline, chronology: ChronologyRule
) -> tuple[str, ...]:
  """Studies that may be context: dated (fielding order), then undated ones

  that per-persona timestamps can place in time (sorted).
  """
  dated = timeline.dated_study_ids
  if not chronology.is_per_persona or chronology.response_timestamps is None:
    return dated
  ts_studies = set(chronology.response_timestamps.study_ids)
  undated = tuple(
      sid for sid in timeline.undated_study_ids if sid in ts_studies
  )
  return dated + undated


def find_repeated_study_items(
    records: Sequence[DataRecord],
) -> dict[tuple[str, str, str], list[str]]:
  """(user_id, study_id, data_description) keys held by >1 study-item row.

  E.g. merchant study bfcfab38 stores two survey waves of one persona under
  one study id: both rows are held out and scored against conflicting truths.

  Args:
    records: DataRecords (context-only rows are ignored).

  Returns:
    {key: data_ids} for every repeated key, in first-seen order.
  """
  ids: dict[tuple[str, str, str], list[str]] = {}
  for r in records:
    if r.is_study_item:
      key = (r.user_id, r.study_id, r.data_description.strip())
      ids.setdefault(key, []).append(r.data_id)
  return {k: v for k, v in ids.items() if len(v) > 1}


def _cap_chronological_context_study_ids(
    user_ctx_ids: Sequence[str],
    user_studies: Mapping[str, Sequence[DataRecord]],
    profile_study_id: str,
    max_context_studies: Optional[int],
    recency_order: Optional[Sequence[str]] = None,
) -> tuple[str, ...]:
  """Caps non-Profile context studies for a persona to at most k studies.

  Args:
    user_ctx_ids: The persona's eligible context study ids (Profile included),
      in presentation order (which the result keeps).
    user_studies: The persona's records by study id.
    profile_study_id: Id of the always-kept Profile study.
    max_context_studies: Cap k (None / negative = no cap; 0 = Profile only).
    recency_order: Optional study ids from oldest to most recent. When given,
      the k most recent studies in this order are kept; ids missing from it
      count as older than every listed id. Default: the last k of `user_ctx_ids`
      (already chronological for the chronological split).

  Returns:
    The kept study ids, in `user_ctx_ids` order.
  """
  if max_context_studies is None or max_context_studies < 0:
    return tuple(user_ctx_ids)
  profile_ids = [sid for sid in user_ctx_ids if sid == profile_study_id]
  if max_context_studies == 0:
    return tuple(profile_ids)
  active_non_profile = [
      sid
      for sid in user_ctx_ids
      if sid != profile_study_id and user_studies.get(sid)
  ]
  if recency_order is not None:
    rank = {sid: i for i, sid in enumerate(recency_order)}
    active_non_profile.sort(key=lambda sid: (sid in rank, rank.get(sid, -1)))
  kept_non_profile = set(active_non_profile[-max_context_studies:])
  return tuple(
      sid
      for sid in user_ctx_ids
      if sid == profile_study_id or sid in kept_non_profile
  )


def split_persona_records_chronological(
    records: Sequence[DataRecord],
    timeline: StudyTimeline,
    target_studies: Optional[Sequence[str]] = None,
    *,
    chronology: Optional[ChronologyRule] = None,
    max_context_studies: Optional[int] = None,
    min_persona_studies: Optional[int] = None,
    persona_allowlist: Optional[Set[str]] = None,
) -> list[ChronologicalFold]:
  """Deterministic rolling-origin split ("predict the next study").

  For each dated target study T and each persona with records in T:
  test = all of that persona's T records; context = that persona's records
  from studies (Profile included) that precede T under `chronology`:
  - study_window (default): fielding_end < T.fielding_start;
  - per_persona: the persona's own response timestamps where available
    (study windows otherwise), strictly before T for that persona.
  Overlapping, later and undated studies never enter context. Undated studies
  are never targets.

  Args:
    records: All DataRecords across personas.
    timeline: Validated study timeline; must list every record study.
    target_studies: Optional explicit targets; default all dated non-Profile
      studies that have records.
    chronology: Ordering rule; default study_window on `timeline`. Its timeline
      must be `timeline`.
    max_context_studies: Optional cap (>= 0) on the number of non-Profile prior
      studies placed in context per persona. None or negative means no cap.
    min_persona_studies: Optional minimum number of distinct non-Profile studies
      required for a persona to be included.
    persona_allowlist: Optional explicit set of user_ids to include.

  Returns:
    Folds in fielding order of their target study.

  Raises:
    ValueError: If a record study is missing from the timeline, a target is
      invalid, `chronology` uses another timeline, or Profile does not precede
      a target for a held-out persona (Profile is always context, so that
      would be a leak).
  """
  if chronology is None:
    chronology = ChronologyRule(timeline=timeline)
  elif chronology.timeline is not timeline:
    raise ValueError("chronology.timeline must be the timeline passed in.")
  filtered_records = filter_records_by_persona_cohort(
      records,
      min_persona_studies=min_persona_studies,
      persona_allowlist=persona_allowlist,
  )
  record_study_ids = {r.study_id for r in filtered_records}
  study_timeline_lib.validate_record_studies_in_timeline(
      record_study_ids, timeline
  )
  targets = study_timeline_lib.resolve_target_studies(
      timeline, record_study_ids, target_studies
  )
  candidates = _candidate_context_study_ids(timeline, chronology)
  profile = study_timeline_lib.PROFILE_STUDY_ID

  by_user_study: dict[str, dict[str, list[DataRecord]]] = {}
  for rec in filtered_records:
    by_user_study.setdefault(rec.user_id, {}).setdefault(
        rec.study_id, []
    ).append(rec)

  folds: list[ChronologicalFold] = []
  for fold_idx, target in enumerate(targets, start=1):
    if not chronology.is_per_persona and not (
        timeline.ends_strictly_before_start_of(profile, target)
    ):
      raise ValueError(
          f"Profile fielding does not end strictly before target {target!r}"
          " starts; Profile records would leak post-target information."
      )
    target_start = timeline.window(target).fielding_start
    assert target_start is not None
    window_context_ids = tuple(
        sid
        for sid in timeline.dated_study_ids
        if timeline.ends_strictly_before_start_of(sid, target)
    )
    if max_context_studies == 0:
      window_context_ids = tuple(
          sid for sid in window_context_ids if sid == profile
      )
    context_by_user: dict[str, tuple[DataRecord, ...]] = {}
    ids_by_user: dict[str, tuple[str, ...]] = {}
    test_records: list[DataRecord] = []
    for uid in sorted(by_user_study):
      user_studies = by_user_study[uid]
      # Context-only rows (PROFILE / FIRMOGRAPHIC / ANALYTICS) are never held
      # out; if they sit in the target study they are neither test nor context.
      user_test = [r for r in user_studies.get(target, []) if r.is_study_item]
      if not user_test:
        continue
      if chronology.is_per_persona:
        if not chronology.context_precedes_target(uid, profile, target):
          raise ValueError(
              f"Profile does not precede target {target!r} for persona"
              f" {uid!r} (no response timestamp for the target and Profile's"
              " window does not end before it starts); Profile records would"
              " leak post-target information."
          )
        user_ctx_ids = tuple(
            sid
            for sid in candidates
            if chronology.context_precedes_target(uid, sid, target)
        )
        user_ctx_ids = _cap_chronological_context_study_ids(
            user_ctx_ids, user_studies, profile, max_context_studies
        )
        ids_by_user[uid] = user_ctx_ids
      else:
        user_ctx_ids = _cap_chronological_context_study_ids(
            window_context_ids, user_studies, profile, max_context_studies
        )
        if max_context_studies is not None and max_context_studies >= 0:
          ids_by_user[uid] = user_ctx_ids
      test_records.extend(user_test)
      context_by_user[uid] = tuple(
          rec for sid in user_ctx_ids for rec in user_studies.get(sid, [])
      )
    if chronology.is_per_persona or (
        max_context_studies is not None and max_context_studies >= 0
    ):
      union = {sid for ids in ids_by_user.values() for sid in ids}
      context_ids = tuple(sid for sid in candidates if sid in union)
    else:
      context_ids = window_context_ids
    context_set = set(context_ids)
    excluded_ids = tuple(
        sorted(sid for sid in timeline.windows if sid not in context_set)
    )
    folds.append(
        ChronologicalFold(
            fold=fold_idx,
            target_study_id=target,
            target_start=target_start,
            context_study_ids=context_ids,
            excluded_study_ids=excluded_ids,
            context_by_user=context_by_user,
            test_records=tuple(test_records),
            ordering=chronology.ordering.value,
            context_study_ids_by_user=ids_by_user,
        )
    )
  return folds


def split_persona_records_loso(
    records: Sequence[DataRecord],
    target_studies: Optional[Sequence[str]] = None,
    *,
    max_context_studies: Optional[int] = None,
    min_persona_studies: Optional[int] = None,
    persona_allowlist: Optional[Set[str]] = None,
    study_timeline: Optional[StudyTimeline] = None,
) -> list[ChronologicalFold]:
  """Deterministic exhaustive leave-one-study-out split (the headline design).

  For every non-Profile study S with study-item records and every persona who
  has study items in S: test = all of that persona's S study items; context =
  that persona's context-only records (Profile / firmographics / analytics)
  plus their study items from every OTHER study. Every study item is held out
  exactly once; iterations are repeated model-sampling draws over the same
  folds (like the chronological split). Personas whose only study is S get a
  Profile-only context fold (zero-shot transfer from demographics), exactly as
  the deprecated random `study` split did.

  Args:
    records: All DataRecords across personas.
    target_studies: Optional explicit targets; default every non-Profile study
      that has study-item records, in sorted study_id order.
    max_context_studies: Optional cap (>= 0) on the number of non-Profile
      studies placed in context per persona (0 = Profile only). With
      `study_timeline`, the persona's k most recently fielded context studies
      are kept (undated studies count as oldest); without it, the last k in
      study_id order (deterministic but not chronological: e.g. Welcome Survey,
      the oldest creator study, sorts last). None or negative means no cap. The
      presentation order of context studies never changes.
    min_persona_studies: Optional minimum number of distinct non-Profile studies
      required for a persona to be included.
    persona_allowlist: Optional explicit set of user_ids to include.
    study_timeline: Optional fielding timeline; only used to rank context
      studies by recency for `max_context_studies`.

  Returns:
    One fold per target study (sorted study_id order, `fold` 1-based) with
    `ordering == LOSO_ORDERING`, `target_start = None`,
    `excluded_study_ids == (target,)`.

  Raises:
    ValueError: If `target_studies` names Profile, a duplicate, or a study
      with no study-item records.
  """
  profile = study_timeline_lib.PROFILE_STUDY_ID
  filtered_records = filter_records_by_persona_cohort(
      records,
      min_persona_studies=min_persona_studies,
      persona_allowlist=persona_allowlist,
  )
  by_user_study: dict[str, dict[str, list[DataRecord]]] = {}
  study_item_ids: set[str] = set()
  for rec in filtered_records:
    by_user_study.setdefault(rec.user_id, {}).setdefault(
        rec.study_id, []
    ).append(rec)
    if rec.is_study_item and rec.study_id != profile:
      study_item_ids.add(rec.study_id)
  available = sorted(study_item_ids)
  capped = max_context_studies is not None and max_context_studies > 0
  recency_order: Optional[tuple[str, ...]] = None
  if capped and study_timeline is not None:
    recency_order = study_timeline.dated_study_ids
  elif capped:
    logging.warning(
        "LOSO --max_context_studies=%d without a study timeline keeps the"
        " last %d context studies in study_id order, not the most recent.",
        max_context_studies,
        max_context_studies,
    )

  if target_studies is None:
    targets = list(available)
  else:
    targets = [str(s).strip() for s in target_studies]
    if not targets:
      raise ValueError("target_studies must not be empty when given.")
    if len(set(targets)) != len(targets):
      raise ValueError(f"Duplicate target studies: {targets}.")
    if profile in targets:
      raise ValueError(f"{profile!r} can never be a target study.")
    unknown = sorted(set(targets) - study_item_ids)
    if unknown:
      raise ValueError(
          f"Unknown target studies {unknown}; studies with study-item records"
          f" are {available}."
      )
    targets = sorted(targets)

  folds: list[ChronologicalFold] = []
  for fold_idx, target in enumerate(targets, start=1):
    context_by_user: dict[str, tuple[DataRecord, ...]] = {}
    ids_by_user: dict[str, tuple[str, ...]] = {}
    test_records: list[DataRecord] = []
    for uid in sorted(by_user_study):
      user_studies = by_user_study[uid]
      user_test = [r for r in user_studies.get(target, []) if r.is_study_item]
      if not user_test:
        continue
      # Context-only rows (PROFILE / FIRMOGRAPHIC / ANALYTICS) always ground
      # the persona, whatever study they are filed under, except rows filed
      # under the target study itself (neither test nor context, as in the
      # chronological split). Study items of the other studies follow in
      # sorted study order; target study items never enter context.
      context_only = tuple(
          r
          for sid in sorted(user_studies)
          if sid != target
          for r in user_studies[sid]
          if r.is_context_only
      )
      other_study_items: dict[str, list[DataRecord]] = {}
      for sid in sorted(user_studies):
        if sid == target or sid == profile:
          continue
        items = [r for r in user_studies[sid] if r.is_study_item]
        if items:
          other_study_items[sid] = items
      user_ctx_ids = _cap_chronological_context_study_ids(
          (profile,) + tuple(sorted(other_study_items)),
          other_study_items,
          profile,
          max_context_studies,
          recency_order=recency_order,
      )
      ids_by_user[uid] = user_ctx_ids
      test_records.extend(user_test)
      context_by_user[uid] = context_only + tuple(
          r
          for sid in user_ctx_ids
          if sid != profile
          for r in other_study_items[sid]
      )
    union = {sid for ids in ids_by_user.values() for sid in ids}
    context_ids = (profile,) + tuple(
        sorted(sid for sid in union if sid != profile)
    )
    folds.append(
        ChronologicalFold(
            fold=fold_idx,
            target_study_id=target,
            target_start=None,
            context_study_ids=context_ids,
            excluded_study_ids=(target,),
            context_by_user=context_by_user,
            test_records=tuple(test_records),
            ordering=LOSO_ORDERING,
            context_study_ids_by_user=ids_by_user,
        )
    )
  return folds
