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

"""Unit tests for chronological_leakage_audit (and its runner wiring)."""

import dataclasses
import json
from typing import Any

from absl.testing import absltest

from synthetic_respondent_eval import chronological_leakage_audit
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import google_sheet_ingestion
from synthetic_respondent_eval import monte_carlo_iteration_runner
from synthetic_respondent_eval import persona_cross_validation_splitter
from synthetic_respondent_eval import persona_prompt_formatter
from synthetic_respondent_eval import study_timeline
from synthetic_respondent_eval import viability_taxonomy

DataRecord = data_record.DataRecord
Study = viability_taxonomy.Study
TemporalLeakageError = chronological_leakage_audit.TemporalLeakageError

_TIMELINE_CSV = (
    "study_id,fielding_start,fielding_end,date_source,confirmed\n"
    "Profile,2026-03-01,2026-03-10,x,true\n"
    "W,2026-04-01,2026-04-10,x,true\n"
    "D1,2026-05-01,2026-05-31,x,true\n"
    "D2,2026-05-20,2026-06-10,x,true\n"
    "U,,,unknown,false\n"
)

_FINDINGS = {
    "W": "Creators prioritize brand-audience fit over pay rates overall.",
    "D1": (
        "Media kits are rarely updated by small creators. Scam inquiries are"
        " the top vetting concern for every tier."
    ),
    "D2": "Community posts drive the majority of sponsor discovery today.",
    "U": "Long term bets prototype tested poorly with mid tier creators.",
}


def _records() -> list[DataRecord]:
  return [
      DataRecord("A", "Profile", "A_p1", "Profile", "Country", "US"),
      DataRecord("A", "W", "A_w1", "Survey response", "W q1", "w-answer-A"),
      DataRecord("A", "D1", "A_d1", "Survey response", "D1 q1", "d1-answer-A"),
      DataRecord("A", "D2", "A_d2", "Survey response", "D2 q1", "d2-answer-A"),
      DataRecord("A", "U", "A_u1", "Interview", "U q1", "u-answer-A"),
      DataRecord("B", "Profile", "B_p1", "Profile", "Country", "UK"),
      DataRecord("B", "D1", "B_d1", "Survey response", "D1 q1", "d1-answer-B"),
  ]


def _studies_raw() -> list[dict[str, Any]]:
  return [
      {
          "Study ID": sid,
          "Study Name": f"Study {sid}",
          "Description": f"Objective of {sid}.",
          "Study inisghts and recommendations": _FINDINGS.get(sid, ""),
      }
      for sid in ("W", "D1", "D2", "U")
  ]


class _Fixture:

  def __init__(
      self,
      context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES,
  ):
    self.timeline = study_timeline.parse_study_timeline_text(
        _TIMELINE_CSV, log_fn=lambda _: None
    )
    self.records = _records()
    self.studies, _ = google_sheet_ingestion.parse_studies_and_records(
        _studies_raw(), []
    )
    self.findings = chronological_leakage_audit.extract_study_findings(
        _studies_raw()
    )
    self.context_level = context_level
    self.folds = (
        persona_cross_validation_splitter.split_persona_records_chronological(
            self.records, self.timeline
        )
    )
    self.test_recs, self.context_by_key = (
        chronological_leakage_audit.build_chronological_iteration_inputs(
            self.folds, context_level
        )
    )

  def audit(self, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(
        folds=self.folds,
        timeline=self.timeline,
        context_by_key=self.context_by_key,
        studies=self.studies,
        findings=self.findings,
        context_level=self.context_level,
    )
    kwargs.update(overrides)
    return chronological_leakage_audit.run_chronological_leakage_audit(**kwargs)


def _replace_context(
    fold: persona_cross_validation_splitter.ChronologicalFold,
    uid: str,
    extra: DataRecord,
) -> persona_cross_validation_splitter.ChronologicalFold:
  ctx = dict(fold.context_by_user)
  ctx[uid] = tuple(ctx[uid]) + (extra,)
  return dataclasses.replace(fold, context_by_user=ctx)


class AuditPassesTest(absltest.TestCase):

  def test_clean_split_passes_with_per_target_report(self):
    fx = _Fixture()
    report = fx.audit()
    self.assertTrue(report["passed"])
    self.assertEqual(
        report["findings_column"], "Study inisghts and recommendations"
    )
    self.assertEqual(report["undated_studies"], ["U"])
    by_target = {t["target_study_id"]: t for t in report["targets"]}
    self.assertEqual(list(by_target), ["W", "D1", "D2"])
    w = by_target["W"]
    self.assertTrue(w["profile_only_context"])
    self.assertEqual(w["max_context_fielding_end"], "2026-03-10")
    self.assertEqual(w["num_personas"], 1)
    self.assertEqual(w["num_held_out_items"], 1)
    d1 = by_target["D1"]
    self.assertEqual(d1["num_personas"], 2)
    self.assertEqual(d1["num_held_out_items"], 2)
    self.assertEqual(d1["context_study_ids_used"], ["Profile", "W"])
    self.assertEqual(d1["max_context_fielding_end"], "2026-04-10")
    self.assertEqual(d1["num_personas_without_prior_study_records"], 1)
    d2 = by_target["D2"]
    self.assertEqual(
        d2["excluded_studies"],
        {
            "target": ["D2"],
            "overlapping": ["D1"],
            "later": [],
            "undated": ["U"],
        },
    )
    self.assertEqual(report["checks"]["held_out_items"], 4)
    self.assertEqual(report["checks"]["full_prompts_scanned_for_findings"], 4)
    json.loads(chronological_leakage_audit.dumps_audit(report))

  def test_context_levels_change_prompt_records_not_split(self):
    for level, expect_in_prompt in (
        (viability_taxonomy.ContextLevel.NO_INFO, False),
        (viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY, False),
        (viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES, True),
    ):
      fx = _Fixture(level)
      report = fx.audit()
      d1 = {t["target_study_id"]: t for t in report["targets"]}["D1"]
      self.assertEqual(d1["num_prior_study_context_records"], 1)
      self.assertEqual(
          d1["num_prior_study_records_in_prompts"], 1 if expect_in_prompt else 0
      )
      xml = fx.context_by_key[
          persona_prompt_formatter.persona_context_key("A", "D1")
      ]
      self.assertEqual("w-answer-A" in xml, expect_in_prompt)
      self.assertNotIn("d1-answer-A", xml)
      self.assertNotIn("d2-answer-A", xml)

  def test_context_lookup_is_per_target(self):
    fx = _Fixture()
    a_d1 = next(r for r in fx.test_recs if r.data_id == "A_d1")
    a_w = next(r for r in fx.test_recs if r.data_id == "A_w1")
    self.assertIn(
        "w-answer-A",
        persona_prompt_formatter.lookup_persona_context_xml(
            fx.context_by_key, a_d1
        ),
    )
    self.assertNotIn(
        "w-answer-A",
        persona_prompt_formatter.lookup_persona_context_xml(
            fx.context_by_key, a_w
        ),
    )
    # Per-user keys (question / study splits) still resolve as before.
    self.assertEqual(
        persona_prompt_formatter.lookup_persona_context_xml({"A": "x"}, a_w),
        "x",
    )


class AuditFailsFastTest(absltest.TestCase):

  def _swap_fold(self, fx: _Fixture, target: str, new_fold: Any) -> list[Any]:
    return [new_fold if f.target_study_id == target else f for f in fx.folds]

  def test_target_record_in_context_raises(self):
    fx = _Fixture()
    d1 = next(f for f in fx.folds if f.target_study_id == "D1")
    leak = next(r for r in fx.records if r.data_id == "A_d1")
    folds = self._swap_fold(fx, "D1", _replace_context(d1, "A", leak))
    with self.assertRaisesRegex(TemporalLeakageError, "Target-study record"):
      fx.audit(folds=folds)

  def test_overlapping_or_later_record_in_context_raises(self):
    fx = _Fixture()
    d2 = next(f for f in fx.folds if f.target_study_id == "D2")
    leak = next(r for r in fx.records if r.data_id == "A_d1")  # overlaps D2
    folds = self._swap_fold(fx, "D2", _replace_context(d2, "A", leak))
    with self.assertRaisesRegex(TemporalLeakageError, "strictly before"):
      fx.audit(folds=folds)

  def test_undated_record_in_context_raises(self):
    fx = _Fixture()
    d1 = next(f for f in fx.folds if f.target_study_id == "D1")
    leak = next(r for r in fx.records if r.data_id == "A_u1")
    folds = self._swap_fold(fx, "D1", _replace_context(d1, "A", leak))
    with self.assertRaisesRegex(TemporalLeakageError, "undated"):
      fx.audit(folds=folds)

  def test_ineligible_context_study_listed_raises(self):
    fx = _Fixture()
    d2 = next(f for f in fx.folds if f.target_study_id == "D2")
    bad = dataclasses.replace(
        d2, context_study_ids=d2.context_study_ids + ("D1",)
    )
    with self.assertRaisesRegex(TemporalLeakageError, "Context study 'D1'"):
      fx.audit(folds=self._swap_fold(fx, "D2", bad))

  def test_missing_context_key_raises(self):
    fx = _Fixture()
    ctx = dict(fx.context_by_key)
    del ctx[persona_prompt_formatter.persona_context_key("B", "D1")]
    ctx["B"] = "per-user fallback must not be used"
    with self.assertRaisesRegex(TemporalLeakageError, "refusing to fall back"):
      fx.audit(context_by_key=ctx)

  def test_target_findings_in_study_description_raises(self):
    fx = _Fixture()
    studies = dict(fx.studies)
    studies["D1"] = Study(
        study_id="D1",
        study_name="Study D1",
        study_description=(
            "Objective. Scam inquiries are the top vetting"
            " concern for every tier."
        ),
    )
    with self.assertRaisesRegex(TemporalLeakageError, "findings of study 'D1'"):
      fx.audit(studies=studies)

  def test_later_findings_in_context_raise_but_earlier_findings_allowed(self):
    fx = _Fixture()
    key = persona_prompt_formatter.persona_context_key("A", "D2")
    ok = dict(fx.context_by_key)
    ok[key] = ok[key] + _FINDINGS["W"]  # W ended before D2 started
    fx.audit(context_by_key=ok)
    bad = dict(fx.context_by_key)
    bad[key] = bad[key] + _FINDINGS["U"]  # undated study findings
    with self.assertRaisesRegex(TemporalLeakageError, "findings of study 'U'"):
      fx.audit(context_by_key=bad)

  def test_findings_in_question_text_raise(self):
    fx = _Fixture()
    w = next(f for f in fx.folds if f.target_study_id == "W")
    rec = w.test_records[0]
    leaky = dataclasses.replace(rec, data_description="Q: " + _FINDINGS["D2"])
    folds = self._swap_fold(
        fx, "W", dataclasses.replace(w, test_records=(leaky,))
    )
    with self.assertRaisesRegex(TemporalLeakageError, "Question A/A_w1"):
      fx.audit(folds=folds)

  def test_findings_with_xml_special_chars_still_caught_after_escaping(self):
    fx = _Fixture()
    key = persona_prompt_formatter.persona_context_key("A", "D2")
    needle = (
        'Creators & brands said "deals < $5k" are not worth the vetting time'
        " at any tier."
    )
    findings = chronological_leakage_audit.StudyFindings(
        column=fx.findings.column,
        by_study={**fx.findings.by_study, "U": needle},
    )
    bad = dict(fx.context_by_key)
    # Leak the findings through the production formatter so they are escaped
    # (&amp; &lt; &quot;) exactly as a real prompt would carry them.
    bad[key] = bad[key] + persona_prompt_formatter.xml_text(needle)
    self.assertNotIn(needle, bad[key])
    with self.assertRaisesRegex(TemporalLeakageError, "findings of study 'U'"):
      fx.audit(context_by_key=bad, findings=findings)


class FindingsColumnTest(absltest.TestCase):

  def test_extract_findings_column_variants(self):
    f = chronological_leakage_audit.extract_study_findings(_studies_raw())
    self.assertEqual(f.column, "Study inisghts and recommendations")
    self.assertEqual(set(f.by_study), {"W", "D1", "D2", "U"})
    none = chronological_leakage_audit.extract_study_findings(
        [{"Study ID": "W", "Description": "d"}]
    )
    self.assertIsNone(none.column)
    with self.assertRaisesRegex(ValueError, "Ambiguous"):
      chronological_leakage_audit.extract_study_findings(
          [{"Study ID": "W", "Insights": "a", "Key findings": "b"}]
      )

  def test_fragments_include_sentences(self):
    frags = chronological_leakage_audit.findings_fragments(_FINDINGS["D1"])
    self.assertIn("Media kits are rarely updated by small creators.", frags)
    self.assertEqual(frags[0], _FINDINGS["D1"])

  def test_study_ingestion_never_carries_findings_column(self):
    """The findings column must not reach Study (hence prompts) in ANY split."""
    studies, _ = google_sheet_ingestion.parse_studies_and_records(
        _studies_raw(), []
    )
    for sid, study in studies.items():
      for value in dataclasses.asdict(study).values():
        if sid in _FINDINGS:
          self.assertNotIn(_FINDINGS[sid], value)


class RunnerChronologicalTest(absltest.TestCase):

  def test_iteration_prompts_only_see_the_past(self):
    fx = _Fixture()
    prompts: list[str] = []

    def generate(sys_inst: str, user_prompt: str, *args: Any, **kw: Any) -> str:
      del sys_inst, args, kw
      prompts.append(user_prompt)
      return json.dumps({"rationale": "r", "response_text": "x"})

    res = monte_carlo_iteration_runner.run_monte_carlo_iteration(
        fx.studies,
        fx.records,
        iteration_id=2,
        generate_fn=generate,
        split_unit="chronological",
        study_timeline=fx.timeline,
    )
    self.assertEqual(
        sorted(p.data_id for p in res.predictions),
        ["A_d1", "A_d2", "A_w1", "B_d1"],
    )
    self.assertEqual(res.metrics_row["num_test_items"], 4)
    by_q = {}
    for p in prompts:
      for marker in ("W q1", "D1 q1", "D2 q1"):
        if f"Question / Prompt: {marker}" in p:
          by_q.setdefault(marker, []).append(p)
    for p in by_q["W q1"]:
      self.assertNotIn("w-answer-A", p)
      self.assertNotIn("d1-answer", p)
    for p in by_q["D2 q1"]:
      self.assertIn("w-answer-A", p)
      self.assertNotIn("d1-answer-A", p)  # D1 overlaps D2
      self.assertNotIn("u-answer-A", p)
    for p in prompts:
      for text in _FINDINGS.values():
        self.assertNotIn(text, p)

  def test_chronological_without_timeline_raises(self):
    fx = _Fixture()
    with self.assertRaisesRegex(ValueError, "requires study_timeline"):
      monte_carlo_iteration_runner.run_monte_carlo_iteration(
          fx.studies,
          fx.records,
          iteration_id=1,
          generate_fn=lambda s, u: "{}",
          split_unit=viability_taxonomy.SplitUnit.CHRONOLOGICAL,
      )


# Synthetic per-persona fixture (see persona_cross_validation_splitter_test).
_PP_TIMELINE_CSV = (
    "study_id,fielding_start,fielding_end,date_source,confirmed\n"
    "Profile,2026-03-01,2026-04-20,x,true\n"
    "W,2026-04-16,2026-06-01,ts,true\n"
    "D1,2026-05-22,2026-06-02,ts,true\n"
)
_PP_TIMESTAMPS_CSV = (
    "User,pid,study_id,response_timestamp\n"
    "u1,p1,W,2026-04-17 10:00:00\n"
    "u1,p1,D1,2026-05-25 09:00:00\n"
    "u2,p2,W,2026-05-30 12:00:00\n"
    "u2,p2,D1,2026-05-23 08:00:00\n"
)
_PP_W_FINDINGS = (
    "Welcome respondents strongly prefer flat-fee sponsorship deals."
)


def _pp_records() -> list[DataRecord]:
  out = []
  for u in ("u1", "u2"):
    out.append(DataRecord(u, "Profile", f"{u}_p", "Profile", "Country", "US"))
    for sid in ("W", "D1"):
      out.append(
          DataRecord(
              u, sid, f"{u}_{sid}", "Survey response", f"{sid} q", f"{sid}-{u}"
          )
      )
  return out


class _PerPersonaFixture:

  def __init__(self):
    self.timeline = study_timeline.parse_study_timeline_text(
        _PP_TIMELINE_CSV, log_fn=lambda _: None
    )
    self.rule = study_timeline.ChronologyRule(
        self.timeline,
        study_timeline.ChronologicalOrdering.PER_PERSONA,
        study_timeline.parse_persona_response_timestamps_text(
            _PP_TIMESTAMPS_CSV, source="synthetic.csv"
        ),
    )
    raw = [
        {
            "Study ID": sid,
            "Study Name": f"Study {sid}",
            "Description": f"Objective of {sid}.",
            "Study inisghts and recommendations": (
                _PP_W_FINDINGS if sid == "W" else ""
            ),
        }
        for sid in ("W", "D1")
    ]
    self.studies, _ = google_sheet_ingestion.parse_studies_and_records(raw, [])
    self.findings = chronological_leakage_audit.extract_study_findings(raw)
    self.folds = (
        persona_cross_validation_splitter.split_persona_records_chronological(
            _pp_records(), self.timeline, ["D1"], chronology=self.rule
        )
    )
    _, self.context_by_key = (
        chronological_leakage_audit.build_chronological_iteration_inputs(
            self.folds
        )
    )

  def audit(self, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(
        folds=self.folds,
        timeline=self.timeline,
        context_by_key=self.context_by_key,
        studies=self.studies,
        findings=self.findings,
        chronology=self.rule,
    )
    kwargs.update(overrides)
    return chronological_leakage_audit.run_chronological_leakage_audit(**kwargs)


class PerPersonaAuditTest(absltest.TestCase):

  def test_per_persona_audit_passes_and_records_mode(self):
    fx = _PerPersonaFixture()
    report = fx.audit()
    self.assertTrue(report["passed"])
    self.assertEqual(report["chronological_ordering"], "per_persona")
    self.assertEqual(report["timestamp_source"], "synthetic.csv")
    self.assertEqual(report["timestamp_studies"], ["D1", "W"])
    self.assertIn("per persona", report["rule"])
    (target,) = report["targets"]
    self.assertEqual(target["num_personas_placed_by_target_timestamp"], 2)
    # Only u1's W record is placed (and allowed) by its timestamp.
    self.assertEqual(target["num_context_records_placed_by_timestamp"], 1)
    json.loads(chronological_leakage_audit.dumps_audit(report))

  def test_study_window_report_records_mode(self):
    report = _Fixture().audit()
    self.assertEqual(report["chronological_ordering"], "study_window")
    self.assertIsNone(report["timestamp_source"])

  def test_auditing_with_a_different_rule_raises(self):
    fx = _PerPersonaFixture()
    with self.assertRaisesRegex(TemporalLeakageError, "ordering"):
      fx.audit(chronology=None)
    with self.assertRaisesRegex(TemporalLeakageError, "ordering"):
      chronological_leakage_audit.assert_folds_leak_free(fx.folds, fx.timeline)

  def test_record_after_personas_own_target_raises(self):
    fx = _PerPersonaFixture()
    fold = fx.folds[0]
    u2_w = next(r for r in _pp_records() if r.data_id == "u2_W")
    leaked = _replace_context(fold, "u2", u2_w)
    with self.assertRaisesRegex(TemporalLeakageError, "does not precede"):
      chronological_leakage_audit.assert_folds_leak_free(
          [leaked], fx.timeline, fx.rule
      )
    # A record that precedes the target but is not on the persona's
    # eligible-study list is rejected too.
    ids_u1 = dict(fold.context_study_ids_by_user)
    ids_u1["u1"] = ("Profile",)
    unlisted = dataclasses.replace(fold, context_study_ids_by_user=ids_u1)
    with self.assertRaisesRegex(TemporalLeakageError, "not an eligible"):
      chronological_leakage_audit.assert_folds_leak_free(
          [unlisted], fx.timeline, fx.rule
      )
    ids = dict(fold.context_study_ids_by_user)
    ids["u2"] = ("Profile", "W")
    leaked_list = dataclasses.replace(leaked, context_study_ids_by_user=ids)
    with self.assertRaisesRegex(TemporalLeakageError, "does not precede"):
      chronological_leakage_audit.assert_folds_leak_free(
          [leaked_list], fx.timeline, fx.rule
      )

  def test_findings_are_checked_per_persona(self):
    fx = _PerPersonaFixture()
    key_u1 = persona_prompt_formatter.persona_context_key("u1", "D1")
    key_u2 = persona_prompt_formatter.persona_context_key("u2", "D1")
    ok = dict(fx.context_by_key)
    ok[key_u1] = ok[key_u1] + "\n" + _PP_W_FINDINGS
    fx.audit(context_by_key=ok)  # W precedes D1 for u1.
    bad = dict(fx.context_by_key)
    bad[key_u2] = bad[key_u2] + "\n" + _PP_W_FINDINGS
    with self.assertRaisesRegex(TemporalLeakageError, "findings of study 'W'"):
      fx.audit(context_by_key=bad)

  def test_runner_split_uses_same_per_persona_ordering(self):
    fx = _PerPersonaFixture()
    build = monte_carlo_iteration_runner.build_iteration_split_and_contexts
    common = dict(
        iteration_id=1,
        split_ratio=0.8,
        rng_seed=0,
        split_unit="chronological",
        randomization_mode=None,
        resolved_context_level=(
            viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES
        ),
        target_studies=["D1"],
    )
    _, ctx = build(_pp_records(), chronology=fx.rule, **common)
    key_u1 = persona_prompt_formatter.persona_context_key("u1", "D1")
    key_u2 = persona_prompt_formatter.persona_context_key("u2", "D1")
    self.assertIn("W-u1", ctx[key_u1])
    self.assertNotIn("W-u2", ctx[key_u2])
    _, ctx_window = build(_pp_records(), study_timeline=fx.timeline, **common)
    self.assertNotIn("W-u1", ctx_window[key_u1])


def _loso_records() -> list[DataRecord]:
  return [
      DataRecord("A", "Profile", "A-p", "Profile", "Country", "US"),
      DataRecord("A", "W", "A-w1", "Survey response", "W q1", "a-w1"),
      DataRecord("A", "D1", "A-d1", "Survey response", "D1 q1", "a-d1"),
      DataRecord("A", "D2", "A-d2", "Interview", "D2 q1", "a-d2"),
      DataRecord("B", "Profile", "B-p", "Profile", "Country", "UK"),
      DataRecord("B", "D1", "B-d1", "Survey response", "D1 q1", "b-d1"),
  ]


class LosoConsistencyTest(absltest.TestCase):
  """Tests for assert_loso_folds_consistent / loso_split_summary."""

  def _folds(self):
    return persona_cross_validation_splitter.split_persona_records_loso(
        _loso_records()
    )

  def test_valid_folds_pass_and_summary_counts(self):
    folds = self._folds()
    checked = chronological_leakage_audit.assert_loso_folds_consistent(folds)
    # A: 3 folds x (Profile + 2 other items) = 9; B: 1 fold x Profile = 1.
    self.assertEqual(checked, 10)
    summary = chronological_leakage_audit.loso_split_summary(
        folds, context_level="demographics_and_studies"
    )
    self.assertEqual(summary["split_unit"], "loso")
    self.assertEqual(summary["num_folds"], 3)
    self.assertEqual(summary["num_held_out_items"], 4)
    self.assertEqual(summary["num_persona_study_pairs"], 4)
    self.assertEqual(summary["context_level"], "demographics_and_studies")
    by_target = {t["target_study_id"]: t for t in summary["targets"]}
    self.assertEqual(list(by_target), ["D1", "D2", "W"])
    d1 = by_target["D1"]
    self.assertEqual(d1["fold"], 1)
    self.assertEqual(d1["num_personas"], 2)
    self.assertEqual(d1["num_held_out_items"], 2)
    self.assertEqual(d1["num_context_records"], 4)
    self.assertEqual(d1["num_other_study_context_records"], 2)
    self.assertEqual(d1["num_personas_profile_only"], 1)
    self.assertEqual(d1["eligible_context_study_ids"], ["Profile", "D2", "W"])
    self.assertEqual(by_target["W"]["num_personas_profile_only"], 0)
    # JSON-serializable and the table renders every target.
    text = chronological_leakage_audit.dumps_audit(summary)
    self.assertEqual(json.loads(text)["num_folds"], 3)
    table = chronological_leakage_audit.format_loso_split_summary(summary)
    for sid in ("D1", "D2", "W"):
      self.assertIn(sid, table)

  def test_leaky_fold_raises(self):
    folds = self._folds()
    d1 = folds[0]
    self.assertEqual(d1.target_study_id, "D1")
    # Smuggle a target-study record into persona A's context.
    leaky_ctx = dict(d1.context_by_user)
    leaky_ctx["A"] = d1.context_by_user["A"] + (
        DataRecord("A", "D1", "A-d1x", "Survey response", "D1 q2", "leak"),
    )
    leaky = dataclasses.replace(d1, context_by_user=leaky_ctx)
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "Target-study record"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent(
          [leaky] + list(folds[1:])
      )
    # Target listed as its own context study.
    bad_ids = dataclasses.replace(
        d1, context_study_ids=d1.context_study_ids + ("D1",)
    )
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "own context"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent([bad_ids])
    # Same (persona, study) held out twice.
    dup = dataclasses.replace(d1, fold=9)
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "appears in two folds"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent([d1, dup])
    dup2 = dataclasses.replace(folds[2], target_study_id="D1")
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "appears in two folds"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent([d1, dup2])
    # Held-out record from another study.
    wrong_test = dataclasses.replace(
        d1, test_records=d1.test_records + (_loso_records()[1],)
    )
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "not target"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent([wrong_test])
    # Context study item outside the persona's eligible list.
    narrowed = dataclasses.replace(
        d1, context_study_ids_by_user={"A": ("Profile", "W"), "B": ("Profile",)}
    )
    with self.assertRaisesRegex(
        chronological_leakage_audit.LosoSplitError, "not an eligible"
    ):
      chronological_leakage_audit.assert_loso_folds_consistent([narrowed])

  def test_iteration_inputs_key_by_persona_context_key(self):
    folds = self._folds()
    test_recs, ctx = (
        chronological_leakage_audit.build_chronological_iteration_inputs(
            folds, "demographics_and_studies"
        )
    )
    chronological_leakage_audit.assert_context_map_complete(test_recs, ctx)
    self.assertLen(test_recs, 4)
    key = persona_prompt_formatter.persona_context_key("A", "D1")
    self.assertIn(key, ctx)
    self.assertIn("a-w1", ctx[key])
    self.assertIn("a-d2", ctx[key])
    self.assertNotIn("a-d1", ctx[key])
    key_b = persona_prompt_formatter.persona_context_key("B", "D1")
    self.assertNotIn("b-d1", ctx[key_b])
    for rec in test_recs:
      self.assertEqual(
          persona_prompt_formatter.chronological_target_study_id(ctx, rec),
          rec.study_id,
      )


if __name__ == "__main__":
  absltest.main()
