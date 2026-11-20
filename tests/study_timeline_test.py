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

"""Unit tests for study_timeline."""

import datetime
import io

from absl.testing import absltest

from synthetic_respondent_eval import study_timeline

_HEADER = "study_id,fielding_start,fielding_end,date_source,confirmed\n"
_VALID = (
    _HEADER
    + "Profile,2026-03-13,2026-04-10,plan,false\n"
    + "STUDY_B,2026-05-15,2026-05-31,plan,true\n"
    + "STUDY_A,2026-04-15,2026-04-30,plan,true\n"
    + "STUDY_UNDATED,,,unknown,false\n"
)


def _parse(text: str, sink: list[str] | None = None):
  return study_timeline.parse_study_timeline_text(
      text, log_fn=(sink.append if sink is not None else lambda _: None)
  )


class ParseStudyTimelineTest(absltest.TestCase):

  def test_valid_timeline_orders_dated_and_logs_undated_loudly(self):
    logs: list[str] = []
    tl = _parse(_VALID, logs)
    self.assertEqual(tl.dated_study_ids, ("Profile", "STUDY_A", "STUDY_B"))
    self.assertEqual(tl.undated_study_ids, ("STUDY_UNDATED",))
    self.assertEqual(tl.unconfirmed_study_ids, ("Profile", "STUDY_UNDATED"))
    self.assertFalse(tl.is_fully_confirmed)
    self.assertTrue(any("STUDY_UNDATED" in m and "EXCLUDED" in m for m in logs))
    self.assertTrue(any("NOT confirmed" in m for m in logs))
    self.assertFalse(tl.window("STUDY_UNDATED").is_dated)
    self.assertTrue(tl.window("STUDY_A").confirmed)

  def test_strictly_before_is_strict_and_false_for_undated(self):
    tl = _parse(
        _HEADER
        + "Profile,2026-01-01,2026-01-10,x,true\n"
        + "S1,2026-02-01,2026-02-10,x,true\n"
        + "S2,2026-02-10,2026-02-20,x,true\n"
        + "S3,2026-02-11,2026-02-20,x,true\n"
        + "U,,,x,true\n"
    )
    self.assertFalse(tl.ends_strictly_before_start_of("S1", "S2"))  # same day
    self.assertTrue(tl.ends_strictly_before_start_of("S1", "S3"))
    self.assertFalse(tl.ends_strictly_before_start_of("U", "S3"))
    self.assertFalse(tl.ends_strictly_before_start_of("S1", "U"))
    self.assertFalse(tl.ends_strictly_before_start_of("NOPE", "S3"))
    self.assertFalse(tl.ends_strictly_before_start_of("S3", "S3"))

  def test_rejects_bad_date(self):
    with self.assertRaisesRegex(ValueError, "ISO YYYY-MM-DD"):
      _parse(_HEADER + "Profile,2026-13-01,2026-04-10,x,true\n")

  def test_rejects_start_after_end(self):
    with self.assertRaisesRegex(ValueError, "after fielding_end"):
      _parse(
          _HEADER
          + "Profile,2026-03-13,2026-04-10,x,true\n"
          + "S,2026-05-31,2026-05-01,x,true\n"
      )

  def test_rejects_half_dated_row(self):
    with self.assertRaisesRegex(ValueError, "only one of"):
      _parse(
          _HEADER
          + "Profile,2026-03-13,2026-04-10,x,true\n"
          + "S,2026-05-01,,x,true\n"
      )

  def test_profile_must_exist_and_be_dated(self):
    with self.assertRaisesRegex(ValueError, "must contain a 'Profile'"):
      _parse(_HEADER + "S,2026-05-01,2026-05-02,x,true\n")
    with self.assertRaisesRegex(ValueError, "must be dated"):
      _parse(_HEADER + "Profile,,,x,true\n")

  def test_rejects_duplicates_missing_columns_and_bad_bool(self):
    with self.assertRaisesRegex(ValueError, "duplicate study_id"):
      _parse(
          _HEADER
          + "Profile,2026-03-13,2026-04-10,x,true\n"
          + "Profile,2026-03-13,2026-04-10,x,true\n"
      )
    with self.assertRaisesRegex(ValueError, "missing required columns"):
      _parse("study_id,fielding_start\nProfile,2026-03-13\n")
    with self.assertRaisesRegex(ValueError, "not a boolean"):
      _parse(_HEADER + "Profile,2026-03-13,2026-04-10,x,maybe\n")
    with self.assertRaisesRegex(ValueError, "empty study_id"):
      _parse(_HEADER + ",2026-03-13,2026-04-10,x,true\n")

  def test_load_csv_uses_injected_open(self):
    tl = study_timeline.load_study_timeline_csv(
        "/fake/path.csv",
        open_fn=lambda _: io.StringIO(_VALID),
        log_fn=lambda _: None,
    )
    self.assertIn("STUDY_A", tl)

  def test_shorthand_3col_timeline_infers_profile_and_defaults(self):
    shorthand = (
        "study_id,field_start_date,field_end_date\n"
        "WAVE_1,2026-01-10,2026-01-20\n"
        "WAVE_2,2026-02-01,2026-02-15\n"
    )
    tl = _parse(shorthand)
    self.assertIn("Profile", tl)
    self.assertEqual(
        tl.window("Profile").fielding_end, datetime.date(2026, 1, 9)
    )
    self.assertTrue(tl.window("WAVE_1").confirmed)
    self.assertEqual(tl.window("WAVE_1").date_source, "user_supplied")
    self.assertTrue(tl.ends_strictly_before_start_of("Profile", "WAVE_1"))
    self.assertTrue(tl.ends_strictly_before_start_of("WAVE_1", "WAVE_2"))

  def test_shorthand_2col_timeline_infers_end_date_and_profile(self):
    for header in ("study_id,field_start_date", "Study id,fielding_start"):
      tl = _parse(f"{header}\nWAVE_1,2026-01-10\nWAVE_2,2026-02-01\n")
      self.assertIn("Profile", tl)
      self.assertEqual(
          tl.window("WAVE_1").fielding_end, datetime.date(2026, 1, 10)
      )
      self.assertTrue(tl.ends_strictly_before_start_of("WAVE_1", "WAVE_2"))


class TargetsAndRecordValidationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.tl = _parse(_VALID)

  def test_unknown_record_study_fails_fast(self):
    study_timeline.validate_record_studies_in_timeline(
        ["Profile", "STUDY_A", "STUDY_UNDATED"], self.tl
    )
    with self.assertRaisesRegex(ValueError, "STUDY_MISSING"):
      study_timeline.validate_record_studies_in_timeline(
          ["Profile", "STUDY_MISSING"], self.tl
      )

  def test_default_targets_skip_profile_undated_and_studies_without_records(
      self,
  ):
    targets = study_timeline.resolve_target_studies(
        self.tl, ["Profile", "STUDY_A", "STUDY_UNDATED"]
    )
    self.assertEqual(targets, ("STUDY_A",))

  def test_requested_targets_are_validated_and_ordered(self):
    present = ["Profile", "STUDY_A", "STUDY_B", "STUDY_UNDATED"]
    self.assertEqual(
        study_timeline.resolve_target_studies(
            self.tl, present, ["STUDY_B", "STUDY_A"]
        ),
        ("STUDY_A", "STUDY_B"),
    )
    with self.assertRaisesRegex(ValueError, "never be a target"):
      study_timeline.resolve_target_studies(self.tl, present, ["Profile"])
    with self.assertRaisesRegex(ValueError, "undated"):
      study_timeline.resolve_target_studies(self.tl, present, ["STUDY_UNDATED"])
    with self.assertRaisesRegex(ValueError, "not in the study timeline"):
      study_timeline.resolve_target_studies(self.tl, present, ["NOPE"])
    with self.assertRaisesRegex(ValueError, "no data records"):
      study_timeline.resolve_target_studies(
          self.tl, ["Profile", "STUDY_A"], ["STUDY_B"]
      )

  def test_no_targets_raises(self):
    with self.assertRaisesRegex(ValueError, "No dated target studies"):
      study_timeline.resolve_target_studies(self.tl, ["Profile"])


_TS_TIMELINE = (
    _HEADER
    + "Profile,2026-03-01,2026-04-20,plan,true\n"
    + "W,2026-04-16,2026-06-01,ts,true\n"
    + "D1,2026-05-22,2026-06-02,ts,true\n"
    + "X,2026-06-05,2026-06-10,calendar,true\n"
    + "D2,2026-06-08,2026-06-25,ts,true\n"
)
_TS_CSV = (
    "User,pid,study_id,response_timestamp\n"
    "u1,p1,W,2026-04-17 10:00:00\n"
    "u1,p1,D1,2026-05-25 09:00:00\n"
    "u1,p1,D2,2026-06-20 09:00:00\n"
    "u2,p2,W,2026-05-30 12:00:00\n"
    "u2,p2,D1,2026-05-23 08:00:00\n"
    "u2,p2,D2,2026-06-08 09:00:00\n"
)


class ChronologyRuleTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.timeline = _parse(_TS_TIMELINE)
    self.ts = study_timeline.parse_persona_response_timestamps_text(
        _TS_CSV, source="synthetic.csv"
    )

  def test_parse_timestamps(self):
    self.assertEqual(self.ts.study_ids, ("D1", "D2", "W"))
    self.assertEqual(self.ts.user_ids, ("u1", "u2"))
    self.assertEqual(
        self.ts.get("u2", "W"), datetime.datetime(2026, 5, 30, 12, 0, 0)
    )
    self.assertIsNone(self.ts.get("u2", "X"))
    self.assertEqual(self.ts.source, "synthetic.csv")

  def test_parse_timestamps_rejects_bad_input(self):
    parse = study_timeline.parse_persona_response_timestamps_text
    with self.assertRaisesRegex(ValueError, "missing required columns"):
      parse("User,study_id\nu1,W\n")
    with self.assertRaisesRegex(ValueError, "duplicate"):
      parse(
          "User,study_id,response_timestamp\nu1,W,2026-01-01\nu1,W,2026-01-02\n"
      )
    with self.assertRaisesRegex(ValueError, "not ISO"):
      parse("User,study_id,response_timestamp\nu1,W,yesterday\n")
    with self.assertRaisesRegex(ValueError, "non-empty"):
      parse("User,study_id,response_timestamp\nu1,,2026-01-01\n")

  def test_load_timestamps_uses_injected_open(self):
    loaded = study_timeline.load_persona_response_timestamps_csv(
        "/data/xx/ts.csv", open_fn=lambda p: io.StringIO(_TS_CSV)
    )
    self.assertEqual(loaded.source, "/data/xx/ts.csv")
    self.assertLen(loaded.by_user_study, 6)

  def test_ordering_parse(self):
    parse = study_timeline.parse_chronological_ordering
    self.assertEqual(
        parse(None), study_timeline.ChronologicalOrdering.STUDY_WINDOW
    )
    self.assertEqual(
        parse("PER_PERSONA"), study_timeline.ChronologicalOrdering.PER_PERSONA
    )
    with self.assertRaises(ValueError):
      parse("by_vibes")

  def test_per_persona_requires_timestamps(self):
    with self.assertRaisesRegex(ValueError, "requires persona response"):
      study_timeline.ChronologyRule(
          self.timeline, study_timeline.ChronologicalOrdering.PER_PERSONA
      )

  def test_study_window_rule_ignores_timestamps(self):
    rule = study_timeline.ChronologyRule(
        self.timeline, response_timestamps=self.ts
    )
    self.assertFalse(rule.is_per_persona)
    self.assertIsNone(rule.timestamp_source)
    # W ends Jun 1, D1 starts May 22: never context, for anyone.
    self.assertFalse(rule.context_precedes_target("u1", "W", "D1"))
    self.assertTrue(rule.context_precedes_target("u1", "Profile", "D1"))

  def test_per_persona_rule(self):
    rule = study_timeline.ChronologyRule(
        self.timeline, study_timeline.ChronologicalOrdering.PER_PERSONA, self.ts
    )
    self.assertEqual(rule.timestamp_source, "synthetic.csv")
    yes = rule.context_precedes_target
    # Both timestamped: strict per-persona order.
    self.assertTrue(yes("u1", "W", "D1"))
    self.assertFalse(yes("u2", "W", "D1"))  # u2 answered W after own D1.
    self.assertTrue(yes("u2", "D1", "W"))
    self.assertFalse(yes("u1", "D1", "D1"))
    # Profile window overlaps W, but Profile precedes own timestamped answers.
    self.assertTrue(yes("u1", "Profile", "W"))
    # Mixed: X has no timestamps -> its window (ends Jun 10), compared by date.
    self.assertTrue(yes("u1", "X", "D2"))  # u1 D2 on Jun 20.
    self.assertFalse(yes("u2", "X", "D2"))  # u2 D2 on Jun 8.
    self.assertTrue(yes("u2", "D1", "X"))  # May 23 < Jun 5.
    # Persona without timestamps falls back to windows.
    self.assertFalse(yes("u3", "W", "D1"))
    self.assertTrue(yes("u3", "D1", "D2"))  # Window: Jun 2 < Jun 8.
    self.assertFalse(yes("u3", "Profile", "W"))  # Apr 20 !< Apr 16.
    self.assertTrue(rule.uses_timestamp("u1", "W"))
    self.assertFalse(rule.uses_timestamp("u1", "X"))
    self.assertIn("per persona", rule.describe())


if __name__ == "__main__":
  absltest.main()
