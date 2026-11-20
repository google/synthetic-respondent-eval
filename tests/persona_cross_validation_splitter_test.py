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

"""Unit tests for persona_cross_validation_splitter."""

import random
from typing import Any, cast
import unittest
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import persona_cross_validation_splitter
from synthetic_respondent_eval import persona_prompt_formatter
from synthetic_respondent_eval import study_timeline
from synthetic_respondent_eval import viability_taxonomy


class PersonaCrossValidationSplitterTest(unittest.TestCase):
  """Tests for persona_cross_validation_splitter."""

  def test_split_persona_records_invariants(self):
    records = [
        data_record.DataRecord(
            "U1", "S1", "F1", "FIRMOGRAPHIC", "Revenue", "$10M"
        ),
        data_record.DataRecord("U1", "S1", "A1", "ANALYTICS", "GMV", "100k"),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S1", "Q2", "SURVEY", "Q2", "5"),
        data_record.DataRecord("U1", "S1", "Q3", "SURVEY", "Q3", "3"),
        data_record.DataRecord("U1", "S1", "Q4", "SURVEY", "Q4", "2"),
        data_record.DataRecord("U1", "S1", "Q5", "SURVEY", "Q5", "1"),
        data_record.DataRecord("U2", "S1", "F2", "FIRMOGRAPHIC", "AOV", "$50"),
        data_record.DataRecord("U2", "S1", "Q6", "SURVEY", "Q6", "5"),
        data_record.DataRecord("U2", "S1", "Q7", "SURVEY", "Q7", "4"),
    ]
    rng = random.Random(42)
    context, test = persona_cross_validation_splitter.split_persona_records(
        records, split_ratio=0.80, rng=rng
    )

    # All firmographics & analytics must be in context
    context_types = [r.data_type for r in context]
    test_types = [r.data_type for r in test]
    self.assertIn("FIRMOGRAPHIC", context_types)
    self.assertIn("ANALYTICS", context_types)
    self.assertNotIn("FIRMOGRAPHIC", test_types)
    self.assertNotIn("ANALYTICS", test_types)

    # U1 has 5 study items -> 4 context, 1 test
    u1_test = [r for r in test if r.user_id == "U1"]
    u1_context_study = [
        r for r in context if r.user_id == "U1" and r.is_study_item
    ]
    self.assertEqual(len(u1_test), 1)
    self.assertEqual(len(u1_context_study), 4)

    # U2 has 2 study items -> 1 context, 1 test
    u2_test = [r for r in test if r.user_id == "U2"]
    u2_context_study = [
        r for r in context if r.user_id == "U2" and r.is_study_item
    ]
    self.assertEqual(len(u2_test), 1)
    self.assertEqual(len(u2_context_study), 1)

  def test_split_persona_records_question_mode_backward_compatibility(self):
    records = [
        data_record.DataRecord("U1", "S1", "F1", "FIRMOGRAPHIC", "Rev", "10M"),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S1", "Q2", "SURVEY", "Q2", "5"),
        data_record.DataRecord("U1", "S1", "Q3", "SURVEY", "Q3", "3"),
        data_record.DataRecord("U1", "S1", "Q4", "SURVEY", "Q4", "2"),
        data_record.DataRecord("U1", "S1", "Q5", "SURVEY", "Q5", "1"),
    ]
    # Default (no arg)
    ctx_def, test_def = persona_cross_validation_splitter.split_persona_records(
        records, split_ratio=0.80, rng=random.Random(42)
    )
    self.assertEqual(len(test_def), 1)
    self.assertEqual(len([r for r in ctx_def if r.is_study_item]), 4)
    self.assertIn("FIRMOGRAPHIC", [r.data_type for r in ctx_def])

    # Explicit SplitUnit.QUESTION
    ctx_q, test_q = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.80,
        rng=random.Random(42),
        split_unit=viability_taxonomy.SplitUnit.QUESTION,
    )
    self.assertEqual([r.data_id for r in ctx_q], [r.data_id for r in ctx_def])
    self.assertEqual([r.data_id for r in test_q], [r.data_id for r in test_def])

    # String "question"
    ctx_str, test_str = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.80,
        rng=random.Random(42),
        split_unit="question",
    )
    self.assertEqual([r.data_id for r in ctx_str], [r.data_id for r in ctx_def])
    self.assertEqual(
        [r.data_id for r in test_str], [r.data_id for r in test_def]
    )

    # randomization_mode="question"
    ctx_mode, test_mode = (
        persona_cross_validation_splitter.split_persona_records(
            records,
            split_ratio=0.80,
            rng=random.Random(42),
            randomization_mode="question",
        )
    )
    self.assertEqual(
        [r.data_id for r in ctx_mode], [r.data_id for r in ctx_def]
    )
    self.assertEqual(
        [r.data_id for r in test_mode], [r.data_id for r in test_def]
    )

  def test_split_persona_records_question_mode_stratified_by_data_type(self):
    records = [
        data_record.DataRecord("U1", "S0", "F1", "FIRMOGRAPHIC", "Rev", "10M"),
    ]
    for i in range(10):
      records.append(
          data_record.DataRecord(
              "U1",
              "S1",
              f"SURVEY_{i}",
              "Survey response",
              f"SQ_{i}",
              str(i % 5 + 1),
          )
      )
      records.append(
          data_record.DataRecord(
              "U1", "S2", f"INTERVIEW_{i}", "Interview", f"IQ_{i}", f"Ans {i}"
          )
      )

    ctx, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.80,
        rng=random.Random(42),
        split_unit=viability_taxonomy.SplitUnit.QUESTION,
    )

    # Firmographics 100% in context
    self.assertIn("F1", [r.data_id for r in ctx])
    self.assertNotIn("F1", [r.data_id for r in test])

    # Exactly 2 survey responses and 2 interview items in test set
    test_surveys = [r for r in test if r.data_type == "Survey response"]
    test_interviews = [r for r in test if r.data_type == "Interview"]
    self.assertEqual(len(test_surveys), 2)
    self.assertEqual(len(test_interviews), 2)

    # Context receives exactly 8 of each
    ctx_surveys = [
        r for r in ctx if r.user_id == "U1" and r.data_type == "Survey response"
    ]
    ctx_interviews = [
        r for r in ctx if r.user_id == "U1" and r.data_type == "Interview"
    ]
    self.assertEqual(len(ctx_surveys), 8)
    self.assertEqual(len(ctx_interviews), 8)

    # Context and test are disjoint and conserve all study items
    self.assertEqual(
        len({r.data_id for r in ctx} & {r.data_id for r in test}), 0
    )
    all_study_ids = [f"SURVEY_{i}" for i in range(10)] + [
        f"INTERVIEW_{i}" for i in range(10)
    ]
    self.assertCountEqual(
        [r.data_id for r in ctx if r.is_study_item] + [r.data_id for r in test],
        all_study_ids,
    )

  def test_split_persona_records_study_mode_zero_overlap(self):
    # Persona U1 has 5 studies (S1 to S5), 2 items each, plus firmographics
    # Persona U2 has 3 studies (S1, S2, S3), 3 items each, plus telemetry
    records = [
        data_record.DataRecord(
            "U1", "S0", "F1", "FIRMOGRAPHIC", "Industry", "Tech"
        ),
        data_record.DataRecord("U1", "S1", "U1_S1_1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S1", "U1_S1_2", "SURVEY", "Q2", "5"),
        data_record.DataRecord("U1", "S2", "U1_S2_1", "SURVEY", "Q3", "3"),
        data_record.DataRecord("U1", "S2", "U1_S2_2", "SURVEY", "Q4", "2"),
        data_record.DataRecord("U1", "S3", "U1_S3_1", "SURVEY", "Q5", "1"),
        data_record.DataRecord("U1", "S3", "U1_S3_2", "SURVEY", "Q6", "4"),
        data_record.DataRecord("U1", "S4", "U1_S4_1", "SURVEY", "Q7", "3"),
        data_record.DataRecord("U1", "S4", "U1_S4_2", "SURVEY", "Q8", "2"),
        data_record.DataRecord("U1", "S5", "U1_S5_1", "SURVEY", "Q9", "5"),
        data_record.DataRecord("U1", "S5", "U1_S5_2", "SURVEY", "Q10", "4"),
        data_record.DataRecord("U2", "S0", "T1", "ANALYTICS", "DAU", "1000"),
        data_record.DataRecord("U2", "S1", "U2_S1_1", "SURVEY", "Q1", "1"),
        data_record.DataRecord("U2", "S1", "U2_S1_2", "SURVEY", "Q2", "2"),
        data_record.DataRecord("U2", "S1", "U2_S1_3", "SURVEY", "Q3", "3"),
        data_record.DataRecord("U2", "S2", "U2_S2_1", "SURVEY", "Q4", "4"),
        data_record.DataRecord("U2", "S2", "U2_S2_2", "SURVEY", "Q5", "5"),
        data_record.DataRecord("U2", "S2", "U2_S2_3", "SURVEY", "Q6", "1"),
        data_record.DataRecord("U2", "S3", "U2_S3_1", "SURVEY", "Q7", "2"),
        data_record.DataRecord("U2", "S3", "U2_S3_2", "SURVEY", "Q8", "3"),
        data_record.DataRecord("U2", "S3", "U2_S3_3", "SURVEY", "Q9", "4"),
    ]
    rng = random.Random(123)
    context, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.80,
        rng=rng,
        split_unit=viability_taxonomy.SplitUnit.STUDY,
    )

    # Context-only records must all be in context, none in test
    self.assertIn("FIRMOGRAPHIC", [r.data_type for r in context])
    self.assertIn("ANALYTICS", [r.data_type for r in context])
    self.assertNotIn("FIRMOGRAPHIC", [r.data_type for r in test])
    self.assertNotIn("ANALYTICS", [r.data_type for r in test])

    # Verify for each user: set(context_study_ids) & set(test_study_ids) == set()
    for uid in ("U1", "U2"):
      u_ctx_studies = {
          r.study_id for r in context if r.user_id == uid and r.is_study_item
      }
      u_test_studies = {
          r.study_id for r in test if r.user_id == uid and r.is_study_item
      }
      self.assertEqual(
          u_ctx_studies & u_test_studies,
          set(),
          f"Contamination detected for user {uid}: overlapping studies"
          f" {u_ctx_studies & u_test_studies}",
      )
      self.assertTrue(u_ctx_studies)
      self.assertTrue(u_test_studies)

    # U1: 5 studies with 0.80 split -> ceil(5 * 0.8) = 4 context studies, 1 test study
    u1_ctx_studies = {
        r.study_id for r in context if r.user_id == "U1" and r.is_study_item
    }
    u1_test_studies = {
        r.study_id for r in test if r.user_id == "U1" and r.is_study_item
    }
    self.assertEqual(len(u1_ctx_studies), 4)
    self.assertEqual(len(u1_test_studies), 1)

    # U2: 3 studies with 0.80 split -> ceil(3 * 0.8) = 3 -> clamped to min(3-1, 3) = 2 context, 1 test
    u2_ctx_studies = {
        r.study_id for r in context if r.user_id == "U2" and r.is_study_item
    }
    u2_test_studies = {
        r.study_id for r in test if r.user_id == "U2" and r.is_study_item
    }
    self.assertEqual(len(u2_ctx_studies), 2)
    self.assertEqual(len(u2_test_studies), 1)

    # All study records are conserved
    all_study_records = [r for r in records if r.is_study_item]
    split_study_records = [r for r in context if r.is_study_item] + test
    self.assertCountEqual(
        [r.data_id for r in all_study_records],
        [r.data_id for r in split_study_records],
    )

  def test_split_persona_records_study_mode_single_study_persona(self):
    records = [
        data_record.DataRecord("U1", "S0", "F1", "FIRMOGRAPHIC", "Rev", "10M"),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S1", "Q2", "SURVEY", "Q2", "5"),
        data_record.DataRecord("U1", "S1", "Q3", "SURVEY", "Q3", "3"),
    ]
    context, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.80,
        rng=random.Random(42),
        split_unit=viability_taxonomy.SplitUnit.STUDY,
    )

    # Demographics/firmographics 100% in context
    self.assertEqual(len(context), 1)
    self.assertEqual(context[0].data_id, "F1")

    # All study records in test holdout
    self.assertEqual(len(test), 3)
    self.assertCountEqual([r.data_id for r in test], ["Q1", "Q2", "Q3"])

    # Overlap between study IDs in context and test must be empty
    ctx_studies = {r.study_id for r in context if r.is_study_item}
    test_studies = {r.study_id for r in test if r.is_study_item}
    self.assertEqual(ctx_studies & test_studies, set())
    self.assertEqual(ctx_studies, set())
    self.assertEqual(test_studies, {"S1"})

    # XML context produced from context has empty <historical_study_data>
    xml = persona_prompt_formatter.build_persona_context_xml("U1", context)
    self.assertIn("  <historical_study_data>\n  </historical_study_data>", xml)

  def test_split_persona_records_study_mode_clamping_for_two_studies(self):
    records = [
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S2", "Q2", "SURVEY", "Q2", "5"),
    ]
    # split_ratio 0.99 would produce ceil(2 * 0.99) = 2 without min clamp
    context, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.99,
        rng=random.Random(42),
        split_unit=viability_taxonomy.SplitUnit.STUDY,
    )
    self.assertEqual(len(context), 1)
    self.assertEqual(len(test), 1)
    self.assertNotEqual(context[0].study_id, test[0].study_id)

  def test_split_persona_records_invalid_split_unit_raises(self):
    records = [
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
    ]
    with self.assertRaises(ValueError):
      persona_cross_validation_splitter.split_persona_records(
          records, split_unit="nonexistent"
      )
    with self.assertRaises(ValueError):
      persona_cross_validation_splitter.split_persona_records(
          records, randomization_mode="invalid"
      )
    with self.assertRaises(ValueError):
      persona_cross_validation_splitter.split_persona_records(
          records, split_unit=cast(Any, 123)
      )

  def test_split_persona_records_alias_fallback_and_case_insensitivity(self):
    records = [
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q1", "4"),
        data_record.DataRecord("U1", "S2", "Q2", "SURVEY", "Q2", "5"),
    ]
    # Empty string randomization_mode should cleanly fall back to split_unit
    ctx, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_unit=viability_taxonomy.SplitUnit.STUDY,
        randomization_mode="",
    )
    self.assertEqual(len(ctx), 1)
    self.assertEqual(len(test), 1)
    self.assertNotEqual(ctx[0].study_id, test[0].study_id)

    # Uppercase string input
    ctx_up, test_up = persona_cross_validation_splitter.split_persona_records(
        records,
        split_unit="STUDY",
    )
    self.assertEqual(len(ctx_up), 1)
    self.assertEqual(len(test_up), 1)


_CHRONO_TIMELINE_CSV = (
    "study_id,fielding_start,fielding_end,date_source,confirmed\n"
    "Profile,2026-03-01,2026-03-10,x,true\n"
    "W,2026-04-01,2026-04-10,x,true\n"
    "D1,2026-05-01,2026-05-31,x,true\n"
    "D2,2026-05-20,2026-06-10,x,true\n"  # overlaps D1
    "D3,2026-07-01,2026-07-05,x,true\n"
    "U,,,unknown,false\n"
)


def _chrono_records() -> list[data_record.DataRecord]:
  rec = data_record.DataRecord
  return [
      rec("A", "Profile", "A_p1", "Profile", "Country", "US"),
      rec("A", "W", "A_w1", "Survey response", "W q1", "w-answer-A"),
      rec("A", "D1", "A_d1", "Survey response", "D1 q1", "d1-answer-A"),
      rec("A", "D2", "A_d2", "Survey response", "D2 q1", "d2-answer-A"),
      rec("A", "D3", "A_d3", "Survey response", "D3 q1", "d3-answer-A"),
      rec("A", "U", "A_u1", "Interview", "U q1", "u-answer-A"),
      rec("B", "Profile", "B_p1", "Profile", "Country", "UK"),
      rec("B", "D1", "B_d1", "Survey response", "D1 q1", "d1-answer-B"),
      rec("B", "D1", "B_d1b", "Survey response", "D1 q2", "d1b-answer-B"),
  ]


class ChronologicalSplitTest(unittest.TestCase):
  """Tests for split_persona_records_chronological."""

  def setUp(self):
    super().setUp()
    self.timeline = study_timeline.parse_study_timeline_text(
        _CHRONO_TIMELINE_CSV, log_fn=lambda _: None
    )

  def _folds(self, targets=None):
    return (
        persona_cross_validation_splitter.split_persona_records_chronological(
            _chrono_records(), self.timeline, targets
        )
    )

  def test_rolling_origin_context_per_target(self):
    folds = {f.target_study_id: f for f in self._folds()}
    self.assertEqual(list(folds), ["W", "D1", "D2", "D3"])
    self.assertEqual([f.fold for f in folds.values()], [1, 2, 3, 4])
    self.assertEqual(folds["W"].context_study_ids, ("Profile",))
    self.assertTrue(folds["W"].profile_only_context)
    self.assertEqual(folds["D1"].context_study_ids, ("Profile", "W"))
    # D1 overlaps D2, so it is not context for D2.
    self.assertEqual(folds["D2"].context_study_ids, ("Profile", "W"))
    self.assertEqual(
        folds["D3"].context_study_ids, ("Profile", "W", "D1", "D2")
    )
    self.assertFalse(folds["D3"].profile_only_context)
    self.assertIn("U", folds["D3"].excluded_study_ids)
    self.assertIn("D1", folds["D2"].excluded_study_ids)

  def test_test_and_context_records(self):
    folds = {f.target_study_id: f for f in self._folds()}
    d1 = folds["D1"]
    self.assertEqual(sorted(d1.context_by_user), ["A", "B"])
    self.assertEqual(
        sorted(r.data_id for r in d1.test_records), ["A_d1", "B_d1", "B_d1b"]
    )
    self.assertEqual(
        [r.data_id for r in d1.context_by_user["A"]], ["A_p1", "A_w1"]
    )
    self.assertEqual([r.data_id for r in d1.context_by_user["B"]], ["B_p1"])
    # Persona B has no W/D2/D3 records, so it is absent from those folds.
    self.assertEqual(list(folds["W"].context_by_user), ["A"])
    self.assertEqual(
        [r.data_id for r in folds["D3"].context_by_user["A"]],
        ["A_p1", "A_w1", "A_d1", "A_d2"],
    )
    all_ctx_ids = {
        r.data_id
        for f in folds.values()
        for ctx in f.context_by_user.values()
        for r in ctx
    }
    all_test_ids = {r.data_id for f in folds.values() for r in f.test_records}
    self.assertNotIn("A_u1", all_ctx_ids | all_test_ids)  # undated: never used

  def test_deterministic_and_target_subset(self):
    self.assertEqual(self._folds(), self._folds())
    folds = self._folds(["D3", "W"])
    self.assertEqual([f.target_study_id for f in folds], ["W", "D3"])
    self.assertEqual([f.fold for f in folds], [1, 2])

  def test_boundary_same_day_is_excluded(self):
    tl = study_timeline.parse_study_timeline_text(
        "study_id,fielding_start,fielding_end,date_source,confirmed\n"
        "Profile,2026-03-01,2026-03-10,x,true\n"
        "W,2026-04-01,2026-04-10,x,true\n"
        "D1,2026-04-10,2026-04-20,x,true\n",
        log_fn=lambda _: None,
    )
    recs = [
        r for r in _chrono_records() if r.study_id in ("Profile", "W", "D1")
    ]
    folds = (
        persona_cross_validation_splitter.split_persona_records_chronological(
            recs, tl, ["D1"]
        )
    )
    self.assertEqual(folds[0].context_study_ids, ("Profile",))

  def test_profile_overlapping_target_fails_fast(self):
    tl = study_timeline.parse_study_timeline_text(
        "study_id,fielding_start,fielding_end,date_source,confirmed\n"
        "Profile,2026-03-01,2026-04-05,x,true\n"
        "W,2026-04-01,2026-04-10,x,true\n",
        log_fn=lambda _: None,
    )
    recs = [r for r in _chrono_records() if r.study_id in ("Profile", "W")]
    with self.assertRaisesRegex(ValueError, "Profile fielding does not end"):
      persona_cross_validation_splitter.split_persona_records_chronological(
          recs, tl
      )

  def test_record_study_missing_from_timeline_fails_fast(self):
    recs = _chrono_records() + [
        data_record.DataRecord("A", "NEW", "A_n", "Survey response", "q", "a")
    ]
    with self.assertRaisesRegex(ValueError, "NEW"):
      persona_cross_validation_splitter.split_persona_records_chronological(
          recs, self.timeline
      )

  def test_random_splitter_refuses_chronological(self):
    for unit in (viability_taxonomy.SplitUnit.CHRONOLOGICAL, "chronological"):
      with self.assertRaisesRegex(ValueError, "needs a study timeline"):
        persona_cross_validation_splitter.split_persona_records(
            _chrono_records(), split_unit=unit
        )


# Synthetic per-persona fixture: W's window overlaps D1's, and Profile's
# window overlaps W's, so only per-response timestamps can order them.
_PP_TIMELINE_CSV = (
    "study_id,fielding_start,fielding_end,date_source,confirmed\n"
    "Profile,2026-03-01,2026-04-20,x,true\n"
    "W,2026-04-16,2026-06-01,ts,true\n"
    "D1,2026-05-22,2026-06-02,ts,true\n"
    "X,2026-06-05,2026-06-10,calendar,true\n"
    "D2,2026-06-08,2026-06-25,ts,true\n"
)
_PP_TIMESTAMPS_CSV = (
    "User,pid,study_id,response_timestamp\n"
    "u1,p1,W,2026-04-17 10:00:00\n"
    "u1,p1,D1,2026-05-25 09:00:00\n"
    "u1,p1,D2,2026-06-20 09:00:00\n"
    "u2,p2,W,2026-05-30 12:00:00\n"
    "u2,p2,D1,2026-05-23 08:00:00\n"
    "u2,p2,D2,2026-06-08 09:00:00\n"
)


def _pp_records() -> list[data_record.DataRecord]:
  rec = data_record.DataRecord
  out = []
  for u in ("u1", "u2"):
    out.append(rec(u, "Profile", f"{u}_p", "Profile", "Country", "US"))
    for sid in ("W", "D1", "X", "D2"):
      out.append(
          rec(u, sid, f"{u}_{sid}", "Survey response", f"{sid} q", f"{sid}-{u}")
      )
  return out


def _pp_rule(ordering: str = "per_persona") -> study_timeline.ChronologyRule:
  timeline = study_timeline.parse_study_timeline_text(
      _PP_TIMELINE_CSV, log_fn=lambda _: None
  )
  return study_timeline.ChronologyRule(
      timeline,
      study_timeline.parse_chronological_ordering(ordering),
      study_timeline.parse_persona_response_timestamps_text(
          _PP_TIMESTAMPS_CSV, source="synthetic.csv"
      ),
  )


class PerPersonaChronologicalSplitTest(unittest.TestCase):
  """Tests for per_persona ordering in split_persona_records_chronological."""

  def _folds(self, rule, targets=None):
    return {
        f.target_study_id: f
        for f in persona_cross_validation_splitter.split_persona_records_chronological(
            _pp_records(), rule.timeline, targets, chronology=rule
        )
    }

  def test_per_persona_context_follows_own_response_order(self):
    folds = self._folds(_pp_rule(), ["W", "D1", "D2"])
    d1 = folds["D1"]
    self.assertEqual(d1.ordering, "per_persona")
    self.assertEqual(d1.context_study_ids_for("u1"), ("Profile", "W"))
    # u2 answered W after their own D1.
    self.assertEqual(d1.context_study_ids_for("u2"), ("Profile",))
    self.assertEqual(d1.context_study_ids, ("Profile", "W"))
    self.assertEqual([r.data_id for r in d1.context_by_user["u2"]], ["u2_p"])
    # Target W: Profile precedes own Welcome; u2 answered D1 before W.
    w = folds["W"]
    self.assertEqual(w.context_study_ids_for("u1"), ("Profile",))
    self.assertEqual(w.context_study_ids_for("u2"), ("Profile", "D1"))
    # X has no timestamps: window (ends Jun 10) vs each persona's D2 answer.
    d2 = folds["D2"]
    self.assertEqual(
        d2.context_study_ids_for("u1"), ("Profile", "W", "D1", "X")
    )
    self.assertEqual(d2.context_study_ids_for("u2"), ("Profile", "W", "D1"))

  def test_study_window_mode_is_unchanged_and_stricter(self):
    rule = _pp_rule("study_window")
    folds = self._folds(rule, ["D1", "D2"])
    self.assertEqual(folds["D1"].ordering, "study_window")
    self.assertEqual(folds["D1"].context_study_ids, ("Profile",))
    self.assertEqual(folds["D1"].context_study_ids_by_user, {})
    self.assertEqual(folds["D1"].context_study_ids_for("u1"), ("Profile",))
    legacy = {
        f.target_study_id: f
        for f in persona_cross_validation_splitter.split_persona_records_chronological(
            _pp_records(), rule.timeline, ["D1", "D2"]
        )
    }
    self.assertEqual(legacy, folds)
    # Profile overlaps W, so W can't be a study-window target.
    with self.assertRaisesRegex(ValueError, "Profile fielding does not end"):
      self._folds(rule, ["W"])

  def test_profile_without_target_timestamp_falls_back_to_window(self):
    rule = _pp_rule()
    recs = _pp_records() + [
        data_record.DataRecord("u3", "Profile", "u3_p", "Profile", "C", "US"),
        data_record.DataRecord(
            "u3", "W", "u3_W", "Survey response", "W q", "a"
        ),
    ]
    with self.assertRaisesRegex(ValueError, "persona 'u3'"):
      persona_cross_validation_splitter.split_persona_records_chronological(
          recs, rule.timeline, ["W"], chronology=rule
      )

  def test_chronology_must_use_same_timeline(self):
    rule = _pp_rule()
    other = study_timeline.parse_study_timeline_text(
        _PP_TIMELINE_CSV, log_fn=lambda _: None
    )
    with self.assertRaisesRegex(ValueError, "same|must be the timeline"):
      persona_cross_validation_splitter.split_persona_records_chronological(
          _pp_records(), other, ["D1"], chronology=rule
      )


def _cohort_records() -> list[data_record.DataRecord]:
  """A: 3 studies, B: 2 studies, C: 1 study, D: profile only."""
  rec = data_record.DataRecord
  return [
      rec("A", "Profile", "A_p", "Profile", "Country", "US"),
      rec("A", "S1", "A_s1", "Survey response", "q", "a"),
      rec("A", "S2", "A_s2", "Survey response", "q", "a"),
      rec("A", "S3", "A_s3", "Survey response", "q", "a"),
      rec("B", "Profile", "B_p", "Profile", "Country", "UK"),
      rec("B", "S1", "B_s1", "Survey response", "q", "b"),
      rec("B", "S2", "B_s2", "Survey response", "q", "b"),
      rec("B", "S2", "B_s2b", "Survey response", "q2", "b"),
      rec("C", "Profile", "C_p", "Profile", "Country", "FR"),
      rec("C", "S1", "C_s1", "Survey response", "q", "c"),
      rec("D", "Profile", "D_p", "Profile", "Country", "DE"),
  ]


class FilterRecordsByPersonaCohortTest(unittest.TestCase):
  """Tests for filter_records_by_persona_cohort."""

  def _users(self, recs):
    return sorted({r.user_id for r in recs})

  def test_no_filters_returns_copy_in_order(self):
    records = _cohort_records()
    out = persona_cross_validation_splitter.filter_records_by_persona_cohort(
        records
    )
    self.assertEqual(out, records)
    self.assertIsNot(out, records)
    # min_persona_studies=0 / None and no allowlist are both "no filter".
    self.assertEqual(
        persona_cross_validation_splitter.filter_records_by_persona_cohort(
            records, min_persona_studies=0
        ),
        records,
    )

  def test_min_persona_studies_counts_distinct_non_profile_studies(self):
    records = _cohort_records()
    f = persona_cross_validation_splitter.filter_records_by_persona_cohort
    self.assertEqual(
        self._users(f(records, min_persona_studies=1)), ["A", "B", "C"]
    )
    # B has 3 study records but only 2 distinct studies.
    self.assertEqual(self._users(f(records, min_persona_studies=2)), ["A", "B"])
    self.assertEqual(self._users(f(records, min_persona_studies=3)), ["A"])
    self.assertEqual(f(records, min_persona_studies=4), [])
    # Kept personas keep every record (Profile included) in original order.
    kept = f(records, min_persona_studies=3)
    self.assertEqual([r.data_id for r in kept], ["A_p", "A_s1", "A_s2", "A_s3"])

  def test_allowlist_keeps_only_listed_personas(self):
    records = _cohort_records()
    f = persona_cross_validation_splitter.filter_records_by_persona_cohort
    self.assertEqual(
        self._users(f(records, persona_allowlist={"B", "D"})), ["B", "D"]
    )
    # Unknown ids are ignored; an empty allowlist keeps nothing.
    self.assertEqual(
        self._users(f(records, persona_allowlist=frozenset({"ZZZ", "C"}))),
        ["C"],
    )
    self.assertEqual(f(records, persona_allowlist={"ZZZ"}), [])
    self.assertEqual(f(records, persona_allowlist=frozenset()), [])

  def test_allowlist_and_min_studies_intersect(self):
    records = _cohort_records()
    out = persona_cross_validation_splitter.filter_records_by_persona_cohort(
        records, min_persona_studies=2, persona_allowlist={"B", "C", "nope"}
    )
    self.assertEqual(self._users(out), ["B"])

  def test_random_and_chronological_splitters_apply_cohort_filter(self):
    records = _cohort_records()
    ctx, test = persona_cross_validation_splitter.split_persona_records(
        records,
        split_ratio=0.5,
        rng=random.Random(1),
        split_unit="study",
        min_persona_studies=2,
    )
    self.assertEqual(self._users(ctx + test), ["A", "B"])
    tl = study_timeline.parse_study_timeline_text(
        "study_id,fielding_start,fielding_end,date_source,confirmed\n"
        "Profile,2026-01-01,2026-01-10,x,true\n"
        "S1,2026-02-01,2026-02-10,x,true\n"
        "S2,2026-03-01,2026-03-10,x,true\n"
        "S3,2026-04-01,2026-04-10,x,true\n",
        log_fn=lambda _: None,
    )
    folds = (
        persona_cross_validation_splitter.split_persona_records_chronological(
            records, tl, ["S1"], persona_allowlist={"A", "C"}
        )
    )
    self.assertEqual(
        sorted(r.user_id for r in folds[0].test_records), ["A", "C"]
    )


class CapChronologicalContextStudyIdsTest(unittest.TestCase):
  """Tests for _cap_chronological_context_study_ids."""

  _CAP = staticmethod(
      persona_cross_validation_splitter._cap_chronological_context_study_ids
  )
  _IDS = ("Profile", "S1", "S2", "S3", "S4")

  def _user_studies(self, *present):
    rec = data_record.DataRecord
    return {
        sid: [rec("A", sid, f"A_{sid}", "Survey response", "q", "a")]
        for sid in present
    }

  def test_none_or_negative_cap_keeps_everything(self):
    studies = self._user_studies("Profile", "S1", "S2")
    self.assertEqual(self._CAP(self._IDS, studies, "Profile", None), self._IDS)
    self.assertEqual(self._CAP(self._IDS, studies, "Profile", -1), self._IDS)

  def test_zero_cap_is_profile_only(self):
    studies = self._user_studies("Profile", "S1", "S2")
    self.assertEqual(self._CAP(self._IDS, studies, "Profile", 0), ("Profile",))
    # No Profile among the candidates -> nothing.
    self.assertEqual(self._CAP(("S1", "S2"), studies, "Profile", 0), ())

  def test_cap_keeps_the_most_recent_studies_the_persona_answered(self):
    # The persona has records in S1, S2 and S4 only; S3 is skipped when
    # counting towards the cap and the most recent (last) ones are kept.
    studies = self._user_studies("Profile", "S1", "S2", "S4")
    self.assertEqual(
        self._CAP(self._IDS, studies, "Profile", 1), ("Profile", "S4")
    )
    self.assertEqual(
        self._CAP(self._IDS, studies, "Profile", 2), ("Profile", "S2", "S4")
    )
    # "Most recent" means last in the candidate order the caller passes
    # (fielding order); the surviving ids keep that order.
    self.assertEqual(
        self._CAP(("S4", "Profile", "S1"), studies, "Profile", 1),
        ("Profile", "S1"),
    )

  def test_cap_larger_than_available_keeps_all_answered_studies(self):
    studies = self._user_studies("Profile", "S1", "S2")
    self.assertEqual(
        self._CAP(self._IDS, studies, "Profile", 10), ("Profile", "S1", "S2")
    )
    # Unanswered eligible studies (S3, S4) are dropped even under a large cap
    # since they would not contribute context records anyway.
    self.assertNotIn("S3", self._CAP(self._IDS, studies, "Profile", 10))

  def test_split_honors_max_context_studies(self):
    tl = study_timeline.parse_study_timeline_text(
        "study_id,fielding_start,fielding_end,date_source,confirmed\n"
        "Profile,2026-01-01,2026-01-10,x,true\n"
        "S1,2026-02-01,2026-02-10,x,true\n"
        "S2,2026-03-01,2026-03-10,x,true\n"
        "S3,2026-04-01,2026-04-10,x,true\n",
        log_fn=lambda _: None,
    )
    records = _cohort_records()
    split = (
        persona_cross_validation_splitter.split_persona_records_chronological
    )
    uncapped = split(records, tl, ["S3"])[0]
    self.assertEqual(
        uncapped.context_study_ids_for("A"), ("Profile", "S1", "S2")
    )
    capped = split(records, tl, ["S3"], max_context_studies=1)[0]
    self.assertEqual(capped.context_study_ids_for("A"), ("Profile", "S2"))
    self.assertEqual(
        [r.data_id for r in capped.context_by_user["A"]], ["A_p", "A_s2"]
    )
    self.assertEqual(capped.test_records, uncapped.test_records)
    large = split(records, tl, ["S3"], max_context_studies=99)[0]
    self.assertEqual(large.context_study_ids_for("A"), ("Profile", "S1", "S2"))
    profile_only = split(records, tl, ["S3"], max_context_studies=0)[0]
    self.assertEqual(profile_only.context_study_ids, ("Profile",))
    self.assertTrue(profile_only.profile_only_context)


def _loso_records() -> list[data_record.DataRecord]:
  """Personas: A (W, D1, D3 + U interview), B (D1 only), C (D1, D3)."""
  rec = data_record.DataRecord
  return [
      rec("A", "Profile", "A_p1", "Profile", "Country", "US"),
      rec("A", "W", "A_w1", "Survey response", "W q1", "w-answer-A"),
      rec("A", "D1", "A_d1", "Survey response", "D1 q1", "d1-answer-A"),
      rec("A", "D3", "A_d3", "Survey response", "D3 q1", "d3-answer-A"),
      rec("A", "U", "A_u1", "Interview", "U q1", "u-answer-A"),
      rec("B", "Profile", "B_p1", "Profile", "Country", "UK"),
      rec("B", "D1", "B_d1", "Survey response", "D1 q1", "d1-answer-B"),
      rec("B", "D1", "B_d1b", "Survey response", "D1 q2", "d1b-answer-B"),
      rec("C", "Profile", "C_p1", "Profile", "Country", "BR"),
      rec("C", "D1", "C_d1", "Survey response", "D1 q1", "d1-answer-C"),
      rec("C", "D3", "C_d3", "Survey response", "D3 q1", "d3-answer-C"),
      rec("C", "D3", "C_d3b", "Survey response", "D3 q2", "d3b-answer-C"),
  ]


class LosoSplitTest(unittest.TestCase):
  """Tests for split_persona_records_loso (exhaustive leave-one-study-out)."""

  def _folds(self, targets=None, **kwargs):
    return persona_cross_validation_splitter.split_persona_records_loso(
        _loso_records(), targets, **kwargs
    )

  def test_one_fold_per_study_in_sorted_order(self):
    folds = self._folds()
    self.assertEqual([f.target_study_id for f in folds], ["D1", "D3", "U", "W"])
    self.assertEqual([f.fold for f in folds], [1, 2, 3, 4])
    for f in folds:
      self.assertEqual(
          f.ordering, persona_cross_validation_splitter.LOSO_ORDERING
      )
      self.assertTrue(f.is_loso)
      self.assertIsNone(f.target_start)
      self.assertEqual(f.excluded_study_ids, (f.target_study_id,))

  def test_every_study_item_held_out_exactly_once(self):
    folds = self._folds()
    held_out = [r.data_id for f in folds for r in f.test_records]
    expected = [r.data_id for r in _loso_records() if r.is_study_item]
    self.assertCountEqual(held_out, expected)
    self.assertEqual(len(held_out), len(set(held_out)))
    pairs = [
        (uid, f.target_study_id) for f in folds for uid in f.context_by_user
    ]
    self.assertEqual(len(pairs), len(set(pairs)))
    for f in folds:
      for r in f.test_records:
        self.assertEqual(r.study_id, f.target_study_id)
        self.assertIn(r.user_id, f.context_by_user)

  def test_context_is_profile_plus_all_other_studies(self):
    folds = {f.target_study_id: f for f in self._folds()}
    d1 = folds["D1"]
    self.assertEqual(sorted(d1.context_by_user), ["A", "B", "C"])
    self.assertEqual(
        [r.data_id for r in d1.context_by_user["A"]],
        ["A_p1", "A_d3", "A_u1", "A_w1"],
    )
    self.assertEqual(d1.context_study_ids_for("A"), ("Profile", "D3", "U", "W"))
    self.assertEqual(
        [r.data_id for r in d1.context_by_user["C"]], ["C_p1", "C_d3", "C_d3b"]
    )
    self.assertEqual(d1.context_study_ids, ("Profile", "D3", "U", "W"))
    for f in folds.values():
      self.assertEqual(f.context_study_ids[0], "Profile")
      self.assertNotIn(f.target_study_id, f.context_study_ids)
      for uid, ctx in f.context_by_user.items():
        self.assertNotIn(f.target_study_id, f.context_study_ids_for(uid))
        self.assertEqual(f.context_study_ids_for(uid)[0], "Profile")
        self.assertNotIn(f.target_study_id, {r.study_id for r in ctx})
        self.assertTrue(any(r.is_context_only for r in ctx))

  def test_single_study_persona_gets_profile_only_fold(self):
    folds = {f.target_study_id: f for f in self._folds()}
    d1 = folds["D1"]
    self.assertEqual([r.data_id for r in d1.context_by_user["B"]], ["B_p1"])
    self.assertEqual(d1.context_study_ids_for("B"), ("Profile",))
    self.assertEqual(
        sorted(r.data_id for r in d1.test_records if r.user_id == "B"),
        ["B_d1", "B_d1b"],
    )
    # Persona B only appears in the D1 fold.
    for sid in ("D3", "U", "W"):
      self.assertNotIn("B", folds[sid].context_by_user)
    # The W / U folds hold only A, whose context has the other studies.
    self.assertEqual(list(folds["W"].context_by_user), ["A"])
    self.assertEqual(
        folds["W"].context_study_ids_for("A"), ("Profile", "D1", "D3", "U")
    )

  def test_max_context_studies_cap(self):
    folds0 = {f.target_study_id: f for f in self._folds(max_context_studies=0)}
    for f in folds0.values():
      self.assertEqual(f.context_study_ids, ("Profile",))
      self.assertTrue(f.profile_only_context)
      for ctx in f.context_by_user.values():
        self.assertTrue(all(r.is_context_only for r in ctx))
    # Held-out items are identical to the uncapped split.
    full = {f.target_study_id: f for f in self._folds()}
    for sid, f in folds0.items():
      self.assertEqual(f.test_records, full[sid].test_records)
    folds1 = {f.target_study_id: f for f in self._folds(max_context_studies=1)}
    # Last of the persona's sorted other studies is kept (deterministic).
    self.assertEqual(folds1["D1"].context_study_ids_for("A"), ("Profile", "W"))
    self.assertEqual(folds1["D1"].context_study_ids_for("C"), ("Profile", "D3"))
    self.assertEqual(folds1["D1"].context_study_ids_for("B"), ("Profile",))
    self.assertEqual(
        [r.data_id for r in folds1["D1"].context_by_user["A"]],
        ["A_p1", "A_w1"],
    )
    self.assertEqual(folds1["D1"].context_study_ids, ("Profile", "D3", "W"))

  def test_max_context_studies_cap_keeps_most_recent_with_timeline(self):
    tl = study_timeline.parse_study_timeline_text(
        _CHRONO_TIMELINE_CSV, log_fn=lambda _: None
    )
    # A's other studies for target D1: W (Apr), D3 (Jul), U (undated).
    folds1 = {
        f.target_study_id: f
        for f in self._folds(max_context_studies=1, study_timeline=tl)
    }
    # Most recent (D3), not the alphabetically last (W).
    self.assertEqual(folds1["D1"].context_study_ids_for("A"), ("Profile", "D3"))
    folds2 = {
        f.target_study_id: f
        for f in self._folds(max_context_studies=2, study_timeline=tl)
    }
    # Undated U ranks oldest; presentation order (sorted ids) is unchanged.
    self.assertEqual(
        folds2["D1"].context_study_ids_for("A"), ("Profile", "D3", "W")
    )
    # Uncapped folds do not depend on the timeline.
    self.assertEqual(self._folds(), self._folds(study_timeline=tl))

  def test_find_repeated_study_items(self):
    rec = data_record.DataRecord
    records = _loso_records() + [
        rec("C", "D3", "C_d3_w2", "Survey response", "D3 q1 ", "other-wave"),
        rec("C", "Profile", "C_p1_dup", "Profile", "Country", "BR"),
    ]
    self.assertEqual(
        persona_cross_validation_splitter.find_repeated_study_items(records),
        {("C", "D3", "D3 q1"): ["C_d3", "C_d3_w2"]},
    )
    self.assertEqual(
        persona_cross_validation_splitter.find_repeated_study_items(
            _loso_records()
        ),
        {},
    )

  def test_target_studies_subset_and_unknown(self):
    folds = self._folds(["W", "D1"])
    self.assertEqual([f.target_study_id for f in folds], ["D1", "W"])
    self.assertEqual([f.fold for f in folds], [1, 2])
    # Context still includes studies that are not targets.
    self.assertIn("D3", folds[0].context_study_ids_for("A"))
    with self.assertRaisesRegex(ValueError, "Unknown target studies"):
      self._folds(["W", "NOPE"])
    with self.assertRaisesRegex(ValueError, "never be a target"):
      self._folds(["Profile"])
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      self._folds(["W", "W"])
    with self.assertRaisesRegex(ValueError, "must not be empty"):
      self._folds([])

  def test_cohort_filters(self):
    folds = {f.target_study_id: f for f in self._folds(min_persona_studies=2)}
    # B has one study and is dropped entirely.
    for f in folds.values():
      self.assertNotIn("B", f.context_by_user)
    self.assertEqual(sorted(folds["D1"].context_by_user), ["A", "C"])
    folds_allow = {
        f.target_study_id: f for f in self._folds(persona_allowlist={"B"})
    }
    self.assertEqual(list(folds_allow), ["D1"])
    self.assertEqual(list(folds_allow["D1"].context_by_user), ["B"])

  def test_deterministic_across_calls(self):
    self.assertEqual(self._folds(), self._folds())
    self.assertEqual(
        self._folds(max_context_studies=1), self._folds(max_context_studies=1)
    )

  def test_context_only_rows_of_target_study_are_neither_test_nor_context(
      self,
  ):
    rec = data_record.DataRecord
    records = _loso_records() + [
        rec("A", "D1", "A_d1_fact", "ANALYTICS", "Views", "100"),
    ]
    folds = {
        f.target_study_id: f
        for f in persona_cross_validation_splitter.split_persona_records_loso(
            records
        )
    }
    d1_ids = {r.data_id for r in folds["D1"].context_by_user["A"]}
    self.assertNotIn("A_d1_fact", d1_ids)
    self.assertNotIn("A_d1_fact", {r.data_id for r in folds["D1"].test_records})
    # ... but it grounds A in every other fold.
    self.assertIn(
        "A_d1_fact", {r.data_id for r in folds["W"].context_by_user["A"]}
    )

  def test_split_persona_records_rejects_loso(self):
    with self.assertRaisesRegex(ValueError, "split_persona_records_loso"):
      persona_cross_validation_splitter.split_persona_records(
          _loso_records(), split_unit="loso"
      )


if __name__ == "__main__":
  unittest.main()
