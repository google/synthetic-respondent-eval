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

"""Typed loader and validator for the study fielding timeline.

The timeline drives the `chronological` split unit: each target study is
predicted only from the Profile (recruitment screener) records and the studies
whose fielding window ended strictly before the target's fielding started.

The timeline CSV describes real studies, so it lives outside source control (e.g.
`./data/study_timeline.csv`). Required
columns:

  study_id,fielding_start,fielding_end,date_source,confirmed

Dates are ISO `YYYY-MM-DD`. A study with both dates empty is *undated*: it is
allowed in the file but is never usable as context and never a target.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import csv
import dataclasses
import datetime
import enum
import io
import logging
from typing import Optional, TextIO

PROFILE_STUDY_ID = "Profile"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "study_id",
    "fielding_start",
    "fielding_end",
    "date_source",
    "confirmed",
)

_TRUE_VALUES = frozenset({"true", "1", "yes", "y"})
_FALSE_VALUES = frozenset({"false", "0", "no", "n", ""})


@dataclasses.dataclass(frozen=True)
class StudyWindow:
  """Fielding window of one study.

  Attributes:
    study_id: Study identifier (matches DataRecord.study_id).
    fielding_start: First fielding day, or None when undated.
    fielding_end: Last fielding day (inclusive), or None when undated.
    date_source: Free-text provenance of the dates.
    confirmed: Whether the dates were confirmed by the study owner.
  """

  study_id: str
  fielding_start: Optional[datetime.date]
  fielding_end: Optional[datetime.date]
  date_source: str
  confirmed: bool

  @property
  def is_dated(self) -> bool:
    return self.fielding_start is not None and self.fielding_end is not None


@dataclasses.dataclass(frozen=True)
class StudyTimeline:
  """Validated mapping of study_id -> StudyWindow."""

  windows: Mapping[str, StudyWindow]

  def __contains__(self, study_id: object) -> bool:
    return study_id in self.windows

  def window(self, study_id: str) -> StudyWindow:
    if study_id not in self.windows:
      raise KeyError(f"Study {study_id!r} is not in the study timeline.")
    return self.windows[study_id]

  @property
  def dated_study_ids(self) -> tuple[str, ...]:
    """Dated study ids ordered by (fielding_start, fielding_end, study_id)."""
    dated = [w for w in self.windows.values() if w.is_dated]
    dated.sort(key=lambda w: (w.fielding_start, w.fielding_end, w.study_id))
    return tuple(w.study_id for w in dated)

  @property
  def undated_study_ids(self) -> tuple[str, ...]:
    return tuple(
        sorted(sid for sid, w in self.windows.items() if not w.is_dated)
    )

  @property
  def unconfirmed_study_ids(self) -> tuple[str, ...]:
    return tuple(
        sorted(sid for sid, w in self.windows.items() if not w.confirmed)
    )

  @property
  def is_fully_confirmed(self) -> bool:
    return not self.unconfirmed_study_ids

  def ends_strictly_before_start_of(
      self, context_study_id: str, target_study_id: str
  ) -> bool:
    """True iff both studies are dated and context ends before target starts.

    Args:
      context_study_id: Candidate context study.
      target_study_id: Target study being predicted.

    Returns:
      False for unknown or undated studies (never usable as context).
    """
    ctx = self.windows.get(context_study_id)
    tgt = self.windows.get(target_study_id)
    if ctx is None or tgt is None or not ctx.is_dated or not tgt.is_dated:
      return False
    assert ctx.fielding_end is not None and tgt.fielding_start is not None
    return ctx.fielding_end < tgt.fielding_start


def _parse_date(
    raw: str, *, study_id: str, column: str, line_no: int
) -> Optional[datetime.date]:
  value = raw.strip()
  if not value:
    return None
  try:
    return datetime.date.fromisoformat(value)
  except ValueError as e:
    raise ValueError(
        f"Study timeline line {line_no}: {column}={value!r} for study"
        f" {study_id!r} is not an ISO YYYY-MM-DD date."
    ) from e


def _parse_bool(raw: str, *, study_id: str, line_no: int) -> bool:
  value = raw.strip().lower()
  if value in _TRUE_VALUES:
    return True
  if value in _FALSE_VALUES:
    return False
  raise ValueError(
      f"Study timeline line {line_no}: confirmed={raw!r} for study"
      f" {study_id!r} is not a boolean (true/false)."
  )


def parse_study_timeline_rows(
    rows: Iterable[Mapping[str, Optional[str]]],
    *,
    log_fn: Callable[[str], None] = logging.warning,
) -> StudyTimeline:
  """Validates raw timeline rows and returns a StudyTimeline.

  Args:
    rows: Dict rows keyed by the REQUIRED_COLUMNS header names.
    log_fn: Sink for the loud warning listing undated / unconfirmed studies.

  Returns:
    A validated StudyTimeline.

  Raises:
    ValueError: On missing columns, empty or duplicate study ids, unparseable
      dates, half-dated rows, start > end, or a missing / undated Profile row.
  """
  windows: dict[str, StudyWindow] = {}
  used_shorthand = False
  for line_no, raw_row in enumerate(rows, start=2):
    row = dict(raw_row)
    if "study_id" not in row:
      for alias in ("Study id", "Study ID", "study"):
        if alias in row:
          row["study_id"] = row[alias]
          used_shorthand = True
          break
    if (
        "field_start_date" in row
        or "field_end_date" in row
        or any(
            c not in row for c in ("fielding_end", "date_source", "confirmed")
        )
    ):
      used_shorthand = True
      if "fielding_start" not in row and "field_start_date" in row:
        row["fielding_start"] = row["field_start_date"]
      if "fielding_end" not in row and "field_end_date" in row:
        row["fielding_end"] = row["field_end_date"]
      if not row.get("fielding_end") and row.get("fielding_start"):
        row["fielding_end"] = row["fielding_start"]
      row.setdefault("date_source", "user_supplied")
      row.setdefault("confirmed", "true")
    missing = [c for c in REQUIRED_COLUMNS if c not in row]
    if missing:
      raise ValueError(
          f"Study timeline is missing required columns {missing}; expected"
          f" header {','.join(REQUIRED_COLUMNS)}."
      )
    study_id = (row["study_id"] or "").strip()
    if not study_id:
      raise ValueError(f"Study timeline line {line_no}: empty study_id.")
    if study_id in windows:
      raise ValueError(
          f"Study timeline line {line_no}: duplicate study_id {study_id!r}."
      )
    start = _parse_date(
        row["fielding_start"] or "",
        study_id=study_id,
        column="fielding_start",
        line_no=line_no,
    )
    end = _parse_date(
        row["fielding_end"] or "",
        study_id=study_id,
        column="fielding_end",
        line_no=line_no,
    )
    if (start is None) != (end is None):
      raise ValueError(
          f"Study timeline line {line_no}: study {study_id!r} has only one of"
          " fielding_start / fielding_end. Provide both or leave both empty"
          " (undated)."
      )
    if start is not None and end is not None and start > end:
      raise ValueError(
          f"Study timeline line {line_no}: study {study_id!r} has"
          f" fielding_start {start} after fielding_end {end}."
      )
    windows[study_id] = StudyWindow(
        study_id=study_id,
        fielding_start=start,
        fielding_end=end,
        date_source=(row["date_source"] or "").strip(),
        confirmed=_parse_bool(
            row["confirmed"] or "", study_id=study_id, line_no=line_no
        ),
    )

  if PROFILE_STUDY_ID not in windows and used_shorthand:
    earliest = min(
        (w.fielding_start for w in windows.values() if w.fielding_start),
        default=datetime.date(2020, 1, 1),
    )
    prof_date = earliest - datetime.timedelta(days=1)
    windows[PROFILE_STUDY_ID] = StudyWindow(
        study_id=PROFILE_STUDY_ID,
        fielding_start=prof_date,
        fielding_end=prof_date,
        date_source="auto_inferred_before_earliest_study",
        confirmed=True,
    )
  if PROFILE_STUDY_ID not in windows:
    raise ValueError(
        f"Study timeline must contain a {PROFILE_STUDY_ID!r} row (recruitment"
        " screener date)."
    )
  if not windows[PROFILE_STUDY_ID].is_dated:
    raise ValueError(
        f"Study timeline: {PROFILE_STUDY_ID!r} must be dated; Profile records"
        " are always in context, so their collection date must be known."
    )

  timeline = StudyTimeline(windows=windows)
  if timeline.undated_study_ids:
    log_fn(
        "⚠️ STUDY TIMELINE: undated studies are EXCLUDED from chronological"
        " context and targets:"
        f" {list(timeline.undated_study_ids)}"
    )
  if timeline.unconfirmed_study_ids:
    log_fn(
        "⚠️ STUDY TIMELINE: dates are NOT confirmed for"
        f" {list(timeline.unconfirmed_study_ids)}; chronological results are"
        " provisional until these are confirmed."
    )
  return timeline


def load_study_timeline_csv(
    path: str,
    *,
    open_fn: Callable[[str], TextIO] = lambda p: open(p, "r", encoding="utf-8"),
    log_fn: Callable[[str], None] = logging.warning,
) -> StudyTimeline:
  """Loads and validates a study timeline CSV.

  Args:
    path: CSV path (local or, via `open_fn`, CNS).
    open_fn: Opens `path` for text reading (inject custom opener if needed).
    log_fn: Sink for loud warnings about undated / unconfirmed studies.

  Returns:
    A validated StudyTimeline.
  """
  with open_fn(path) as f:
    text = f.read()
  return parse_study_timeline_text(text, log_fn=log_fn)


def parse_study_timeline_text(
    text: str, *, log_fn: Callable[[str], None] = logging.warning
) -> StudyTimeline:
  """Parses CSV text (with header) into a validated StudyTimeline."""
  reader = csv.DictReader(io.StringIO(text))
  header = [h.strip() for h in reader.fieldnames or []]
  has_shorthand = any(
      k in header
      for k in ("field_start_date", "field_end_date", "Study id", "Study ID")
  )
  if not has_shorthand:
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
      raise ValueError(
          f"Study timeline is missing required columns {missing}; expected"
          f" header {','.join(REQUIRED_COLUMNS)}."
      )
  reader.fieldnames = header
  return parse_study_timeline_rows(list(reader), log_fn=log_fn)


def validate_record_studies_in_timeline(
    record_study_ids: Iterable[str], timeline: StudyTimeline
) -> None:
  """Fails fast if any record study is absent from the timeline.

  Args:
    record_study_ids: study_id values found in the data records.
    timeline: Validated timeline.

  Raises:
    ValueError: Listing study ids that the timeline does not mention. A study
      missing from the timeline is ambiguous (neither dated nor explicitly
      undated) and must be added before running a chronological split.
  """
  unknown = sorted({s for s in record_study_ids if s not in timeline})
  if unknown:
    raise ValueError(
        "Data records reference studies missing from the study timeline:"
        f" {unknown}. Add them to the timeline CSV (leave dates empty if"
        " unknown)."
    )


def resolve_target_studies(
    timeline: StudyTimeline,
    record_study_ids: Iterable[str],
    requested: Optional[Sequence[str]] = None,
) -> tuple[str, ...]:
  """Returns the chronological target studies in fielding order.

  Args:
    timeline: Validated timeline.
    record_study_ids: study_id values present in the records.
    requested: Optional explicit targets. Default: every dated non-Profile study
      that has records.

  Returns:
    Target study ids ordered by fielding start.

  Raises:
    ValueError: If a requested target is Profile, undated, unknown, or has no
      records, or if no target remains.
  """
  present = set(record_study_ids)
  dated = timeline.dated_study_ids
  if requested:
    req = [s.strip() for s in requested if s.strip()]
    for sid in req:
      if sid == PROFILE_STUDY_ID:
        raise ValueError(f"{PROFILE_STUDY_ID!r} can never be a target study.")
      if sid not in timeline:
        raise ValueError(f"Target study {sid!r} is not in the study timeline.")
      if not timeline.window(sid).is_dated:
        raise ValueError(
            f"Target study {sid!r} is undated; undated studies are never"
            " targets."
        )
      if sid not in present:
        raise ValueError(f"Target study {sid!r} has no data records.")
    targets = tuple(s for s in dated if s in set(req))
  else:
    targets = tuple(s for s in dated if s != PROFILE_STUDY_ID and s in present)
  if not targets:
    raise ValueError("No dated target studies with records to evaluate.")
  return targets


class ChronologicalOrdering(str, enum.Enum):
  """How "context happened before target" is decided for the chronological split.

  STUDY_WINDOW: study-level rule; a context study's fielding window must end
    strictly before the target study's window starts (same for every persona).
  PER_PERSONA: per-(persona, study) rule; a study the persona answered with a
    per-response timestamp is represented by that instant, otherwise by the
    study window. Context end must be strictly before target start for that
    persona. Profile (the recruitment screener snapshot) precedes every
    persona's own timestamped responses.
  """

  STUDY_WINDOW = "study_window"
  PER_PERSONA = "per_persona"


def parse_chronological_ordering(
    value: ChronologicalOrdering | str | None,
) -> ChronologicalOrdering:
  """Parses an ordering mode; None means STUDY_WINDOW."""
  if value is None or value == "":
    return ChronologicalOrdering.STUDY_WINDOW
  if isinstance(value, ChronologicalOrdering):
    return value
  try:
    return ChronologicalOrdering(str(value).strip().lower())
  except ValueError as e:
    raise ValueError(
        f"Invalid chronological ordering {value!r}; expected one of"
        f" {[m.value for m in ChronologicalOrdering]}."
    ) from e


PERSONA_TIMESTAMP_REQUIRED_COLUMNS: tuple[str, ...] = (
    "User",
    "study_id",
    "response_timestamp",
)


@dataclasses.dataclass(frozen=True)
class PersonaResponseTimestamps:
  """Per-(persona, study) response instants.

  The CSV describes real participants, so it lives outside source control (e.g.
`./data/ground_truth_audit/
  persona_study_response_timestamps.csv`). Columns: `User` (matches
  DataRecord.user_id, i.e. the consolidated data's `User`), `study_id`,
  `response_timestamp` (ISO `YYYY-MM-DD[ HH:MM[:SS]]`); extra columns such as
  `pid` are ignored.

  Attributes:
    by_user_study: (user_id, study_id) -> response timestamp.
    source: Provenance (e.g. the CSV path), recorded in the leakage audit.
  """

  by_user_study: Mapping[tuple[str, str], datetime.datetime]
  source: str = ""

  def get(self, user_id: str, study_id: str) -> Optional[datetime.datetime]:
    return self.by_user_study.get((user_id, study_id))

  @property
  def study_ids(self) -> tuple[str, ...]:
    return tuple(sorted({sid for _, sid in self.by_user_study}))

  @property
  def user_ids(self) -> tuple[str, ...]:
    return tuple(sorted({uid for uid, _ in self.by_user_study}))


def parse_persona_response_timestamps_text(
    text: str, *, source: str = ""
) -> PersonaResponseTimestamps:
  """Parses per-persona response timestamps CSV text (with header).

  Args:
    text: CSV text.
    source: Provenance string stored on the result.

  Returns:
    PersonaResponseTimestamps.

  Raises:
    ValueError: On missing columns, empty fields, unparseable timestamps, or a
      duplicate (User, study_id) pair.
  """
  reader = csv.DictReader(io.StringIO(text))
  header = [h.strip() for h in reader.fieldnames or []]
  missing = [c for c in PERSONA_TIMESTAMP_REQUIRED_COLUMNS if c not in header]
  if missing:
    raise ValueError(
        f"Persona response timestamps are missing required columns {missing};"
        f" expected at least {','.join(PERSONA_TIMESTAMP_REQUIRED_COLUMNS)}."
    )
  reader.fieldnames = header
  out: dict[tuple[str, str], datetime.datetime] = {}
  for line_no, row in enumerate(reader, start=2):
    uid = (row.get("User") or "").strip()
    sid = (row.get("study_id") or "").strip()
    raw_ts = (row.get("response_timestamp") or "").strip()
    if not uid or not sid or not raw_ts:
      raise ValueError(
          f"Persona response timestamps line {line_no}: User, study_id and"
          " response_timestamp must all be non-empty."
      )
    try:
      ts = datetime.datetime.fromisoformat(raw_ts)
    except ValueError as e:
      raise ValueError(
          f"Persona response timestamps line {line_no}:"
          f" response_timestamp={raw_ts!r} is not ISO YYYY-MM-DD[ HH:MM:SS]."
      ) from e
    if ts.tzinfo is not None:
      ts = ts.replace(tzinfo=None)
    key = (uid, sid)
    if key in out:
      raise ValueError(
          f"Persona response timestamps line {line_no}: duplicate (User,"
          f" study_id) {key!r}."
      )
    out[key] = ts
  return PersonaResponseTimestamps(by_user_study=out, source=source)


def load_persona_response_timestamps_csv(
    path: str,
    *,
    open_fn: Callable[[str], TextIO] = lambda p: open(p, "r", encoding="utf-8"),
) -> PersonaResponseTimestamps:
  """Loads per-persona response timestamps (inject custom opener if needed)."""
  with open_fn(path) as f:
    text = f.read()
  return parse_persona_response_timestamps_text(text, source=path)


_Instant = datetime.date  # datetime.datetime is a subclass of datetime.date.


def _strictly_before(a_end: _Instant, b_start: _Instant) -> bool:
  """a_end < b_start, comparing by date when either side is only a date."""
  if isinstance(a_end, datetime.datetime) and isinstance(
      b_start, datetime.datetime
  ):
    return a_end < b_start
  a = a_end.date() if isinstance(a_end, datetime.datetime) else a_end
  b = b_start.date() if isinstance(b_start, datetime.datetime) else b_start
  return a < b


@dataclasses.dataclass(frozen=True)
class ChronologyRule:
  """The single "context precedes target" rule used by split AND audit.

  Attributes:
    timeline: Validated study timeline (study windows; fallback for studies
      without per-response timestamps).
    ordering: STUDY_WINDOW (default; legacy behavior) or PER_PERSONA.
    response_timestamps: Required for PER_PERSONA.
  """

  timeline: StudyTimeline
  ordering: ChronologicalOrdering = ChronologicalOrdering.STUDY_WINDOW
  response_timestamps: Optional[PersonaResponseTimestamps] = None

  def __post_init__(self):
    object.__setattr__(
        self, "ordering", parse_chronological_ordering(self.ordering)
    )
    if (
        self.ordering == ChronologicalOrdering.PER_PERSONA
        and self.response_timestamps is None
    ):
      raise ValueError(
          "chronological ordering 'per_persona' requires persona response"
          " timestamps (see --persona_response_timestamps_csv)."
      )

  @property
  def is_per_persona(self) -> bool:
    return self.ordering == ChronologicalOrdering.PER_PERSONA

  @property
  def timestamp_source(self) -> Optional[str]:
    if not self.is_per_persona or self.response_timestamps is None:
      return None
    return self.response_timestamps.source or "<in-memory>"

  def _timestamp(
      self, user_id: str, study_id: str
  ) -> Optional[datetime.datetime]:
    if not self.is_per_persona or self.response_timestamps is None:
      return None
    return self.response_timestamps.get(user_id, study_id)

  def uses_timestamp(self, user_id: str, study_id: str) -> bool:
    """True if (persona, study) is placed in time by its own timestamp."""
    return self._timestamp(user_id, study_id) is not None

  def _span(
      self, user_id: str, study_id: str
  ) -> Optional[tuple[_Instant, _Instant]]:
    ts = self._timestamp(user_id, study_id)
    if ts is not None:
      return ts, ts
    w = self.timeline.windows.get(study_id)
    if w is None or w.fielding_start is None or w.fielding_end is None:
      return None
    return w.fielding_start, w.fielding_end

  def context_precedes_target(
      self, user_id: str, context_study_id: str, target_study_id: str
  ) -> bool:
    """Whether `user_id`'s context study ended strictly before the target.

    Args:
      user_id: Persona (ignored under STUDY_WINDOW).
      context_study_id: Candidate context study.
      target_study_id: Target study.

    Returns:
      False for the target itself and for studies that cannot be placed in
      time (unknown / undated and no timestamp).
    """
    if context_study_id == target_study_id:
      return False
    if not self.is_per_persona:
      return self.timeline.ends_strictly_before_start_of(
          context_study_id, target_study_id
      )
    if context_study_id == PROFILE_STUDY_ID and self.uses_timestamp(
        user_id, target_study_id
    ):
      # Profile is the persona's recruitment screener snapshot, collected
      # before any of that persona's own study responses.
      return True
    ctx = self._span(user_id, context_study_id)
    tgt = self._span(user_id, target_study_id)
    if ctx is None or tgt is None:
      return False
    return _strictly_before(ctx[1], tgt[0])

  def describe(self) -> str:
    if not self.is_per_persona:
      return (
          "context = Profile + studies with fielding_end <"
          " target.fielding_start (strict); overlapping, later and undated"
          " studies excluded; undated studies never targets"
      )
    return (
        "per persona: each (persona, study) is placed at the persona's"
        " response_timestamp when available, else at the study fielding"
        " window; context end < target start (strict; datetime when both"
        " sides have timestamps, else by date); Profile precedes every"
        " persona's own timestamped responses, else uses its window;"
        " undated studies without timestamps excluded; undated studies never"
        " targets"
    )
