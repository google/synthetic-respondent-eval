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

"""Unit tests for direct_decision_forecaster."""

import dataclasses
import json
from typing import Any

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import direct_decision_forecaster as ddf
from synthetic_respondent_eval import exponential_backoff_retry
from synthetic_respondent_eval import research_question_metrics as rqm

_TOUCH = (
    '[single] The question was: "Which touchpoint matters most?". Question'
    " type: Single-select. The answer options were: • Channel page • Media kit"
    " • Instagram profile"
)
_SEG = (
    '[single] The question was: "Do you work with an agency?". Question type:'
    " Single-select. The answer options were: • Yes • No"
)
_LIKERT = (
    '[single] The question was: "How comfortable are you?". Question type:'
    " Single-select (Likert scale, 1 to 5 scale). The answer options were: •"
    " Very uncomfortable • Uncomfortable • Neutral • Comfortable • Very"
    " comfortable"
)
_PRIOR_ITEM = (
    '[single] The question was: "Do you use a media kit?". Question type:'
    " Single-select. The answer options were: • Yes • No"
)
_S1_INSIGHT = "S1 insight: creators overwhelmingly rely on their channel page."
_S2_INSIGHT = "S2 insight: the channel page is the top touchpoint by far here."
_S3_INSIGHT = "S3 insight: undated study findings that must never leak out."
_S4_INSIGHT = "S4 insight: overlapping study findings that must never leak."

_TIMELINE = """study_id,fielding_start,fielding_end,date_source,confirmed
Profile,2026-01-01,2026-01-10,plan,false
S1,2026-02-01,2026-02-10,plan,false
S2,2026-03-01,2026-03-10,plan,false
S3,,,unknown,false
S4,2026-02-20,2026-03-01,plan,false
"""


def _human_long() -> pd.DataFrame:
  rows = []

  def add(study, desc, answers, dtype="Survey response"):
    for i, a in enumerate(answers):
      rows.append({
          "User": f"u{i}",
          "Study id": study,
          "Data type": dtype,
          "Data description": desc,
          "Data point": a,
      })

  add(
      "S2",
      _TOUCH,
      ["Channel page"] * 6 + ["Media kit"] * 3 + ["Instagram profile"],
  )
  add("S2", _SEG, ["Yes"] * 5 + ["No"] * 5)
  add("S2", _LIKERT, ["Comfortable"] * 5 + ["Neutral"] * 5)
  add("S1", _PRIOR_ITEM, ["Yes"] * 7 + ["No"] * 3)
  add("S3", _TOUCH, ["Media kit"] * 7 + ["Channel page"] * 3)
  add("S4", _PRIOR_ITEM, ["No"] * 10)
  add(
      "Profile",
      "Country of Residence",
      ["United States"] * 6 + ["India"] * 4,
      dtype="Profile",
  )
  add(
      "Profile",
      "Account Channel ID",
      [f"UC{i}" for i in range(10)],
      dtype="Profile",
  )
  return pd.DataFrame(rows)


def _directory() -> pd.DataFrame:
  return pd.DataFrame({
      "Study ID": ["S1", "S2", "S3", "S4"],
      "Study Name": ["Survey one", "Survey two", "Survey three", "Survey four"],
      "Description": [
          "Design of S1.",
          "Design of S2.",
          "Design of S3.",
          "Design of S4.",
      ],
      ddf.INSIGHTS_COLUMN: [_S1_INSIGHT, _S2_INSIGHT, _S3_INSIGHT, _S4_INSIGHT],
  })


def _specs() -> list[dict[str, Any]]:
  return [
      {
          "study_id": "S2",
          "rq_id": "RQ1",
          "research_question": "touch?",
          "separability": "high",
          "not_scored_reason": None,
          "checks": [
              {
                  "type": "top_k_overlap",
                  "item": '[single] The question was: "Which touchpoint',
                  "k": 1,
              },
              {
                  "type": "threshold",
                  "stat": {"item": _TOUCH, "options": ["Channel page"]},
                  "threshold": 0.5,
              },
              {
                  "type": "segment_order",
                  "stat": {"item": _LIKERT, "mean": True},
                  "segment": {
                      "item": _SEG,
                      "group_a": ["Yes"],
                      "group_b": ["No"],
                  },
              },
          ],
      },
      {
          "study_id": "S3",
          "rq_id": "RQ1",
          "research_question": "touch?",
          "separability": "high",
          "not_scored_reason": None,
          "checks": [{"type": "top_k_overlap", "item": _TOUCH, "k": 1}],
      },
      {
          "study_id": "S2",
          "rq_id": "RQ9",
          "research_question": "open",
          "separability": "low",
          "not_scored_reason": "interview",
          "checks": [],
      },
  ]


def _schema_answer(schema: dict[str, Any], good: bool) -> str:
  out = {}
  for key, prop in schema["properties"].items():
    opts = prop["items"]["properties"]["option"]["enum"]
    if "Channel page" in opts:
      pct = (
          {"Channel page": 60, "Media kit": 30, "Instagram profile": 10}
          if good
          else {"Channel page": 20, "Media kit": 70, "Instagram profile": 10}
      )
    elif "Neutral" in opts:
      top = "Comfortable" if key.endswith("segment_a") == good else "Neutral"
      pct = {o: 100 if o == top else 0 for o in opts}
    else:
      pct = {o: 100 / len(opts) for o in opts}
    out[key] = [{"option": o, "percent": pct[o]} for o in opts]
  return json.dumps(out)


class TimelineTest(absltest.TestCase):

  def test_prior_studies_strictly_before_and_dated(self):
    tl = ddf.parse_study_timeline(_TIMELINE)
    self.assertEqual(ddf.prior_study_ids("S2", tl), ["Profile", "S1"])
    self.assertEqual(ddf.prior_study_ids("S1", tl), ["Profile"])
    self.assertEqual(ddf.prior_study_ids("Profile", tl), [])
    with self.assertRaises(ddf.UndatedStudyError):
      ddf.prior_study_ids("S3", tl)
    with self.assertRaises(ddf.UndatedStudyError):
      ddf.prior_study_ids("UNKNOWN", tl)

  def test_leakage_guard(self):
    tl = ddf.parse_study_timeline(_TIMELINE)
    for bad in (["S2"], ["S3"], ["S4"], ["UNKNOWN"]):
      with self.assertRaises(ddf.LeakageError):
        ddf.assert_no_leakage("S2", bad, tl)
    with self.assertRaises(ddf.LeakageError):
      ddf.assert_no_leakage("S3", ["S1"], tl)
    with self.assertRaises(ddf.LeakageError):
      ddf.assert_no_leakage(
          "S2",
          ["S1"],
          tl,
          prompt="xx " + _S2_INSIGHT,
          forbidden_texts=[_S2_INSIGHT],
      )
    ddf.assert_no_leakage(
        "S2", ["S1"], tl, prompt=_S1_INSIGHT, forbidden_texts=[_S2_INSIGHT]
    )


class ParseForecastTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.single = ddf.ForecastTarget(
        "item_1",
        _TOUCH,
        rqm.CATEGORICAL,
        ("Channel page", "Media kit", "Instagram profile"),
    )
    self.multi = ddf.ForecastTarget(
        "item_2", "[multiple] x", rqm.MULTI_SELECT, ("A", "B")
    )

  def _resp(self, entries):
    return json.dumps(entries)

  def test_valid_and_normalized(self):
    out = ddf.parse_forecast(
        self._resp({
            "item_1": [
                {"option": "Channel page", "percent": 55},
                {"option": "Media kit", "percent": 33},
                {"option": "Instagram profile", "percent": 22},
            ],
            "item_2": [
                {"option": "A", "percent": 80},
                {"option": "B", "percent": 70},
            ],
        }),
        [self.single, self.multi],
    )
    np.testing.assert_allclose(out["item_1"], [0.5, 0.3, 0.2])
    np.testing.assert_allclose(out["item_2"], [0.8, 0.7])

  def test_rejects_bad_responses(self):
    good = [
        {"option": "Channel page", "percent": 50},
        {"option": "Media kit", "percent": 30},
        {"option": "Instagram profile", "percent": 20},
    ]
    bad_cases = [
        "not json",
        self._resp({}),
        self._resp({"item_1": good[:2]}),
        self._resp({"item_1": good + [{"option": "Other", "percent": 1}]}),
        self._resp({"item_1": good + [good[0]]}),
        self._resp({"item_1": [dict(g, percent=5) for g in good]}),
        self._resp({"item_1": [dict(good[0], percent=150)] + good[1:]}),
    ]
    for text in bad_cases:
      with self.assertRaises(ddf.ForecastParseError, msg=text):
        ddf.parse_forecast(text, [self.single])


class EndToEndTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.human = _human_long()
    self.qtypes = ddf.item_question_types(self.human)
    self.timeline = ddf.parse_study_timeline(_TIMELINE)
    self.descs = ddf.study_descriptions(self.human)

  def _build(self, prior):
    return ddf.build_requests(
        _specs(),
        prior_data=prior,
        human_long=self.human,
        directory=_directory(),
        timeline=self.timeline,
        qtypes=self.qtypes,
    )

  def test_question_types(self):
    self.assertEqual(self.qtypes[("S2", _LIKERT)], rqm.LIKERT)
    self.assertIn(self.qtypes[("S2", _TOUCH)], rqm.CLOSED_TYPES)

  def test_none_variant_has_no_data_or_findings(self):
    requests, manifest = self._build(ddf.PRIOR_NONE)
    self.assertEqual(
        [(r.study_id, r.rq_id) for r in requests],
        [("S2", "RQ1"), ("S3", "RQ1")],
    )
    for r in requests:
      self.assertEqual(r.included_studies, ())
      for insight in (_S1_INSIGHT, _S2_INSIGHT, _S3_INSIGHT, _S4_INSIGHT):
        self.assertNotIn(insight, r.prompt)
      self.assertNotIn("%", r.prompt.split("TASK")[0])
    self.assertIn("not_scored", manifest[-1]["skip_reason"])
    keys = list(requests[0].schema["properties"])
    self.assertEqual(keys, ["item_1", "item_2__segment_a", "item_2__segment_b"])
    self.assertIn("Do you work with an agency?", requests[0].prompt)

  def test_prior_studies_variant_context_and_skip(self):
    requests, manifest = self._build(ddf.PRIOR_STUDIES)
    self.assertEqual([(r.study_id, r.rq_id) for r in requests], [("S2", "RQ1")])
    prompt = requests[0].prompt
    self.assertEqual(requests[0].included_studies, ("Profile", "S1"))
    self.assertIn(_S1_INSIGHT, prompt)
    self.assertIn("Yes 70%", prompt)
    self.assertIn("United States 60%", prompt)
    self.assertNotIn("UC1", prompt)
    for leaked in (_S2_INSIGHT, _S3_INSIGHT, _S4_INSIGHT):
      self.assertNotIn(leaked, prompt)
    skipped = [m for m in manifest if m["study_id"] == "S3"]
    self.assertIn("undated_target", skipped[0]["skip_reason"])

  def test_forecasts_scored_with_same_check_logic(self):
    requests, manifest = self._build(ddf.PRIOR_NONE)
    calls = []

    def generate(system, prompt, schema):
      del system
      calls.append(prompt)
      return _schema_answer(schema, good=len(calls) % 2 == 1)

    samples = ddf.run_forecasts(
        requests[:1], generate, num_samples=4, max_workers=1
    )
    reference = ddf.human_long_to_predictions(self.human, self.qtypes)
    rq, checks = ddf.evaluate_forecasts(
        _specs(),
        requests[:1],
        samples,
        reference,
        descriptions_by_study=self.descs,
        manifest=manifest,
        segment_answers=rqm.segment_answers_from_long(self.human),
        cfg=rqm.BootstrapConfig(num_resamples=20),
    )
    row = rq.set_index(["study_id", "rq_id"]).loc[("S2", "RQ1")]
    self.assertEqual(row["status"], "scored")
    self.assertAlmostEqual(row["twin_boot_pass_rate"], 0.5)
    self.assertEqual(row["num_valid_samples"], 4)
    self.assertBetween(row["human_ceiling"], 0.0, 1.0)
    # The forecast pass rate is emitted once, in the harmonized column.
    self.assertNotIn("forecast_pass_rate", rq.columns)
    s3 = rq.set_index(["study_id", "rq_id"]).loc[("S3", "RQ1")]
    self.assertEqual(s3["status"], "not_scored")
    self.assertEqual(len(checks), 3)
    self.assertEqual(checks.iloc[0]["human_conclusion"], "Channel page")

  def test_perfect_forecast_matches_human_rows(self):
    requests, _ = self._build(ddf.PRIOR_NONE)
    samples = ddf.run_forecasts(
        requests[:1],
        lambda s, p, schema: _schema_answer(schema, True),
        num_samples=3,
        max_workers=2,
    )
    reference = ddf.human_long_to_predictions(self.human, self.qtypes)
    rq, _ = ddf.evaluate_forecasts(
        _specs()[:1],
        requests[:1],
        samples,
        reference,
        descriptions_by_study=self.descs,
        segment_answers=rqm.segment_answers_from_long(self.human),
        cfg=rqm.BootstrapConfig(num_resamples=0),
    )
    self.assertEqual(rq.iloc[0]["twin_boot_pass_rate"], 1.0)
    self.assertTrue(rq.iloc[0]["pass"])
    self.assertTrue(rq.iloc[0]["mean_forecast_pass"])

  def test_profile_segment_attribute_without_inline_options_builds_and_scores(
      self,
  ):
    spec = [{
        "study_id": "S2",
        "rq_id": "RQ_PROF_SEG",
        "research_question": "US vs India comfort?",
        "checks": [{
            "type": "segment_order",
            "stat": {"item": _LIKERT, "mean": True},
            "segment": {
                "item": "Country of Residence",
                "group_a": ["United States"],
                "group_b": ["India"],
            },
        }],
    }]
    requests, _ = ddf.build_requests(
        spec,
        prior_data=ddf.PRIOR_NONE,
        human_long=self.human,
        directory=_directory(),
        timeline=self.timeline,
        qtypes=self.qtypes,
    )
    self.assertLen(requests, 1)
    self.assertIn("Country of Residence", requests[0].prompt)
    self.assertIn('"United States"', requests[0].prompt)
    self.assertIn('"India"', requests[0].prompt)


class RunForecastsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    target = ddf.ForecastTarget(
        "item_1", "[single] q", rqm.CATEGORICAL, ("A", "B")
    )
    self.req = ddf.RQRequest(
        "S", "RQ1", "prompt", ddf.build_response_schema([target]), (target,), ()
    )
    self.good = json.dumps({
        "item_1": [
            {"option": "A", "percent": 60},
            {"option": "B", "percent": 40},
        ]
    })

  def test_failures_within_budget_are_recorded(self):
    calls = []

    def generate(system, prompt, schema):
      del system, prompt, schema
      calls.append(1)
      return "garbage" if len(calls) == 1 else self.good

    out = ddf.run_forecasts(
        [self.req],
        generate,
        num_samples=20,
        max_workers=1,
        max_failure_frac=0.05,
    )
    self.assertLen(out, 20)
    self.assertLen([s for s in out if s.error], 1)
    round_trip = ddf.samples_from_jsonl(ddf.samples_to_jsonl(out))
    self.assertEqual(round_trip, out)

  def test_failures_over_budget_raise(self):
    with self.assertRaises(ddf.ForecastFailureBudgetExceeded):
      ddf.run_forecasts(
          [self.req],
          lambda s, p, sc: "",
          num_samples=10,
          max_workers=1,
          max_failure_frac=0.05,
      )

  def test_resume_reuses_only_matching_checkpointed_samples(self):
    first = ddf.run_forecasts(
        [self.req], lambda s, p, sc: self.good, num_samples=3, max_workers=1
    )
    stale = dataclasses.replace(first[2], prompt_sha="other")
    calls, seen = [], []

    def generate(system, prompt, schema):
      del system, prompt, schema
      calls.append(1)
      return self.good

    out = ddf.run_forecasts(
        [self.req],
        generate,
        num_samples=4,
        max_workers=1,
        completed=first[:2] + [stale],
        on_sample=seen.append,
    )
    self.assertLen(out, 4)
    self.assertLen(calls, 2)  # Samples 2 (stale fingerprint) and 3.
    self.assertEqual(sorted(s.sample_index for s in seen), [2, 3])

  def test_assemble_batch_outputs(self):
    outputs = {
        ddf.sample_key("S", "RQ1", k): (self.good, "") for k in range(19)
    }
    out = ddf.assemble_samples(
        [self.req], outputs, num_samples=20, max_failure_frac=0.05
    )
    self.assertLen(out, 20)
    self.assertEqual(out[19].error, "missing batch output")
    shares = out[0].shares
    assert shares is not None
    self.assertAlmostEqual(shares["item_1"][0], 0.6)
    outputs[ddf.sample_key("S", "RQ1", 0)] = ("", "RESOURCE_EXHAUSTED")
    with self.assertRaises(ddf.ForecastFailureBudgetExceeded):
      ddf.assemble_samples(
          [self.req], outputs, num_samples=20, max_failure_frac=0.05
      )

  def test_permanent_rpc_error_propagates(self):
    def generate(system, prompt, schema):
      raise exponential_backoff_retry.PermanentRPCError("no stub")

    with self.assertRaises(exponential_backoff_retry.PermanentRPCError):
      ddf.run_forecasts([self.req], generate, num_samples=3, max_workers=1)

  def test_write_in_options_hidden_and_reinserted_with_zero(self):
    self.assertTrue(ddf.is_write_in_option("Others - Please Specify"))
    self.assertTrue(ddf.is_write_in_option("Other specified option"))
    self.assertFalse(
        ddf.is_write_in_option("Yes - other shifts - Please specify")
    )
    target = ddf.ForecastTarget(
        "item_1",
        "[single] q",
        rqm.CATEGORICAL,
        ("A", "B", "Other specified option"),
        forecast_options=("A", "B"),
    )
    schema = ddf.build_response_schema([target])
    self.assertEqual(
        schema["properties"]["item_1"]["items"]["properties"]["option"]["enum"],
        ["A", "B"],
    )
    shares = ddf.parse_forecast(self.good, [target])
    np.testing.assert_allclose(shares["item_1"], [0.6, 0.4, 0.0])
    fn = ddf.forecast_distribution_fn(
        [target], {"item_1": [0.6, 0.4]}, ["[single] q"]
    )
    np.testing.assert_allclose(fn("[single] q", None).shares, [0.6, 0.4, 0.0])

  def test_diversified_prior_rotates_system_instructions(self):
    systems = []

    def generate(system, prompt, schema):
      del prompt, schema
      systems.append(system)
      return self.good

    ddf.run_forecasts(
        [self.req], generate, num_samples=4, max_workers=1, diversify_prior=True
    )
    self.assertLen(set(systems), len(ddf.SYSTEM_INSTRUCTION_VARIANTS))
    self.assertNotEqual(
        ddf.prompt_sha(self.req), ddf.prompt_sha(self.req, diversify_prior=True)
    )


class PartialRescoreTest(absltest.TestCase):

  def test_newer_specs_skip_unforecast_checks_and_missing_samples(self):
    human = _human_long()
    qtypes = ddf.item_question_types(human)
    descs = ddf.study_descriptions(human)
    old = _specs()[:1]
    old[0] = dict(old[0], checks=old[0]["checks"][:2])  # no segment check
    requests, manifest = ddf.build_requests(
        old,
        prior_data=ddf.PRIOR_NONE,
        human_long=human,
        directory=_directory(),
        timeline=ddf.parse_study_timeline(_TIMELINE),
        qtypes=qtypes,
    )
    samples = ddf.run_forecasts(
        requests,
        lambda s, p, schema: _schema_answer(schema, True),
        num_samples=2,
        max_workers=1,
    )
    reference = ddf.human_long_to_predictions(human, qtypes)
    new = _specs()[:1]  # adds a segment_order check never forecast
    rq, checks = ddf.evaluate_forecasts(
        new,
        requests,
        samples,
        reference,
        descriptions_by_study=descs,
        manifest=manifest,
        segment_answers=rqm.segment_answers_from_long(human),
        cfg=rqm.BootstrapConfig(num_resamples=0),
        fingerprint=ddf.prompt_sha,
    )
    row = rq.iloc[0]
    self.assertEqual(row["status"], "scored")
    self.assertTrue(row["forecast_partial"])
    self.assertEqual(row["n_checks_forecast"], 2)
    self.assertEqual(row["n_checks"], 3)
    self.assertEqual(row["stale_sample_share"], 0.0)
    self.assertEqual(list(checks["check_index"]), [0, 1])
    rq2, _ = ddf.evaluate_forecasts(
        new,
        requests,
        [],
        reference,
        descriptions_by_study=descs,
        manifest=manifest,
        segment_answers=rqm.segment_answers_from_long(human),
        cfg=rqm.BootstrapConfig(num_resamples=0),
    )
    self.assertEqual(rq2.iloc[0]["status"], "not_scored")

  def test_coded_labels_enable_open_rq_forecasting_and_scoring(self):
    human = _human_long()
    qtypes = ddf.item_question_types(human)
    coded_desc = (
        '[single] Coded label S1/RQ_IDI/stance. The question was: "Overall'
        ' stance?". Question type: Single-choice. The answer options were:'
        " • Positive • Negative • Not expressed"
    )
    coded_df = pd.DataFrame({
        "iteration_id": [1, 1, 1],
        "user_id": ["u1", "u2", "u3"],
        "study_id": ["S1", "S1", "S1"],
        "data_id": ["c1", "c1", "c1"],
        "data_description": [coded_desc] * 3,
        "question_type": [rqm.CATEGORICAL] * 3,
        "ground_truth_point": ["Positive", "Positive", "Negative"],
        "predicted_response_text": ["Positive", "Negative", "Negative"],
    })
    combined_long, coded_qtypes = ddf.merge_coded_labels_into_human_long(
        human, coded_df
    )
    qtypes.update(coded_qtypes)
    idi_spec = [{
        "study_id": "S1",
        "rq_id": "RQ_IDI",
        "research_question": "Are creators mostly positive?",
        "answer_type": "categorical",
        "checks": [{
            "type": "order",
            "stat_a": {"item": coded_desc, "options": ["Positive"]},
            "stat_b": {"item": coded_desc, "options": ["Negative"]},
        }],
    }]
    requests, manifest = ddf.build_requests(
        idi_spec,
        prior_data=ddf.PRIOR_NONE,
        human_long=combined_long,
        directory=_directory(),
        timeline=ddf.parse_study_timeline(_TIMELINE),
        qtypes=qtypes,
    )
    samples = ddf.run_forecasts(
        requests,
        lambda s, p, schema: json.dumps({
            "item_1": [
                {"option": "Positive", "percent": 70},
                {"option": "Negative", "percent": 20},
                {"option": "Not expressed", "percent": 10},
            ]
        }),
        num_samples=2,
        max_workers=1,
    )
    reference = ddf.human_long_to_predictions(combined_long, qtypes)
    rq_frame, _ = ddf.evaluate_forecasts(
        idi_spec,
        requests,
        samples,
        reference,
        descriptions_by_study=ddf.study_descriptions(combined_long),
        manifest=manifest,
        segment_answers=rqm.segment_answers_from_long(combined_long),
        cfg=rqm.BootstrapConfig(num_resamples=0),
        fingerprint=ddf.prompt_sha,
    )
    self.assertEqual(rq_frame.iloc[0]["status"], "scored")
    self.assertTrue(bool(rq_frame.iloc[0]["pass"]))


if __name__ == "__main__":
  absltest.main()
