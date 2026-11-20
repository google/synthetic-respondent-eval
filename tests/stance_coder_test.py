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

"""Unit tests for stance_coder (fake generate_fn, no network)."""

import dataclasses
import json
from typing import Any

from absl.testing import absltest
import numpy as np
import pandas as pd

from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import exponential_backoff_retry
from synthetic_respondent_eval import research_question_metrics as rqm
from synthetic_respondent_eval import stance_coder as sc

_NE = sc.NOT_EXPRESSED
_Q1 = (
    'The question was: "What do you think of the media kit?". Question type:'
    " Open-text."
)
_Q2 = (
    'The question was: "How welcomed did you feel, 1 to 5?". Question type:'
    " Open-text."
)
_Q3 = (
    'The question was: "Which features matter most?". Question type: Open-text.'
)
_RATING = ["Very poor", "Poor", "Fair", "Good", "Excellent", _NE]

_SPEC = {
    "rqs": [{
        "study_id": "S1",
        "rq_id": "RQ1",
        "research_question": "Media kit?",
        "linked_items": [
            'The question was: "What do you think of the media',
            _Q2,
            _Q3,
        ],
        "variables": [
            {
                "name": "stance",
                "coding_question": "Overall stance toward the media kit.",
                "categories": ["Positive", "Mixed", "Negative", _NE],
            },
            {
                "name": "welcomed_rating",
                "coding_question": (
                    "Rating 1 to 5 mapped 1=Very poor ... 5=Excellent."
                ),
                "categories": _RATING,
                "ordered": True,
                "items": [1],
            },
            {
                "name": "features",
                "multi": True,
                "coding_question": "Features mentioned as priorities.",
                "categories": [
                    "Brand matching, discovery or compatibility",
                    "AI contract analyzer",
                    "Media kit customization",
                    "Other feature",
                    _NE,
                ],
                "items": [2],
            },
        ],
    }]
}


def _predictions() -> pd.DataFrame:
  rows = []

  def add(it, uid, desc, gt, pred, dropped=False):
    rows.append({
        "iteration_id": it,
        "user_id": uid,
        "study_id": "S1",
        "data_description": desc,
        "question_type": "qualitative_open",
        "ground_truth_point": gt,
        "predicted_response_text": pred,
        "is_dropped": dropped,
    })

  for u in ("u1", "u2", "u3"):
    add(2, u, _Q1, f"late human {u}", f"late twin {u}")  # later iteration
    add(1, u, _Q1, f"human likes kit {u}", f"twin likes kit {u}")
  add(1, "u1", _Q2, "a five", "a four")
  add(1, "u2", _Q2, "", "a three")  # no human text -> row unused
  add(1, "u3", _Q3, "matching and contracts", "contracts")
  add(1, "u4", _Q1, "dropped", "dropped", dropped=True)
  add(1, "u5", 'The question was: "Unrelated?"', "x", "y")
  return pd.DataFrame(rows)


def _fake_generate(
    calls: list[tuple[str, str, dict[str, Any]]],
    fail_users: frozenset[str] = frozenset(),
):

  def generate(system: str, prompt: str, schema: dict[str, Any]) -> str:
    calls.append((system, prompt, schema))
    if any(f"kit {u}" in prompt for u in fail_users):
      raise RuntimeError("transient")
    out: dict[str, Any] = {}
    props = schema["properties"]
    if "stance" in props:
      out["stance"] = "Positive" if "human" in prompt else "Mixed"
    if "welcomed_rating" in props:
      out["welcomed_rating"] = "Excellent" if "a five" in prompt else "Good"
    if "features" in props:
      out["features"] = (
          [
              "Brand matching, discovery or compatibility",
              "AI contract analyzer",
              _NE,
          ]
          if "matching" in prompt
          else ["AI contract analyzer"]
      )
    return json.dumps(out)

  return generate


class StanceCoderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.specs = sc.load_coding_spec(json.dumps(_SPEC))

  def test_coded_description_parses_as_closed_item(self):
    for var in self.specs[0].variables:
      desc = sc.coded_description("S1", "RQ1", var)
      self.assertEqual(rqm.item_options(desc), list(var.categories))
      self.assertEqual(
          [
              discrete_option_matcher.strip_option_prefix(o).strip()
              for o in discrete_option_matcher.extract_discrete_options(desc)
          ],
          list(var.categories),
      )
      self.assertTrue(
          desc.startswith(sc.coded_item_ref("S1", "RQ1", var.name, var.multi))
      )
    self.assertEqual(
        sc.coded_description("S1", "RQ1", self.specs[0].variables[0]),
        '[single] Coded label S1/RQ1/stance. The question was: "Overall stance'
        ' toward the media kit.". Question type: Single-select. The answer'
        " options were: • Positive • Mixed • Negative • Not expressed",
    )

  def test_rating_labels_have_polarity_ranks_one_to_five(self):
    pol = rqm.option_polarity(_RATING)
    np.testing.assert_array_equal(pol[:5], [1, 2, 3, 4, 5])
    self.assertTrue(np.isnan(pol[5]))

  def test_spec_validation(self):
    bad = json.loads(json.dumps(_SPEC))
    bad["rqs"][0]["variables"][0]["categories"] = ["Yes", "No", "Maybe"]
    with self.assertRaisesRegex(sc.CodingSpecError, "Not expressed"):
      sc.load_coding_spec(json.dumps(bad))
    bad = json.loads(json.dumps(_SPEC))
    bad["rqs"][0]["variables"][1]["categories"] = [
        "Good",
        "Poor",
        "Fair",
        "Excellent",
        "Very poor",
        _NE,
    ]
    with self.assertRaisesRegex(sc.CodingSpecError, "polarity"):
      sc.load_coding_spec(json.dumps(bad))
    bad = json.loads(json.dumps(_SPEC))
    bad["rqs"][0]["variables"][0]["coding_question"] = 'Say "hi"'
    with self.assertRaisesRegex(sc.CodingSpecError, "quotes"):
      sc.load_coding_spec(json.dumps(bad))

  def test_build_units_uses_same_earliest_rows_for_both_sides(self):
    units, resolution = sc.build_units(_predictions(), self.specs)
    self.assertLen(units, 6)  # u1..u3 x 2 sides; u4 dropped, u5 unrelated
    self.assertEqual(list(resolution["n_descriptions"]), [1, 1, 1])
    by_key = {u.key: u for u in units}
    h, t = by_key["S1|RQ1|u1|human"], by_key["S1|RQ1|u1|twin"]
    self.assertEqual([d for d, _ in h.answers], [d for d, _ in t.answers])
    self.assertEqual(h.answers[0][1], "human likes kit u1")  # iteration 1
    self.assertEqual(t.answers[1][1], "a four")
    self.assertEqual(h.variables, ("stance", "welcomed_rating"))
    # u2's rating row has no human text, so neither side sees it.
    self.assertEqual(by_key["S1|RQ1|u2|twin"].variables, ("stance",))
    self.assertLen(by_key["S1|RQ1|u2|twin"].answers, 1)
    self.assertEqual(
        by_key["S1|RQ1|u3|human"].variables, ("stance", "features")
    )

  def test_prompt_is_side_blind_and_schema_has_enums(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    u = [x for x in units if x.key == "S1|RQ1|u3|twin"][0]
    prompt = sc.build_prompt(u, self.specs[0])
    self.assertNotIn("twin", prompt.replace("twin likes kit u3", ""))
    self.assertNotIn("human", prompt)
    schema = sc.response_schema(u, self.specs[0])
    self.assertEqual(schema["required"], ["stance", "features"])
    self.assertEqual(
        schema["properties"]["stance"]["enum"],
        ["Positive", "Mixed", "Negative", _NE],
    )
    self.assertEqual(schema["properties"]["features"]["type"], "array")

  def test_parse_response_rejects_off_schema(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    u = [x for x in units if x.key == "S1|RQ1|u1|human"][0]
    with self.assertRaises(sc.CodingParseError):
      sc.parse_response('{"stance": "Great"}', u, self.specs[0])
    with self.assertRaises(sc.CodingParseError):
      sc.parse_response('{"stance": "Positive"}', u, self.specs[0])
    with self.assertRaises(sc.CodingParseError):
      sc.parse_response("not json", u, self.specs[0])

  def test_end_to_end_rows_score_with_rq_metrics(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    calls = []
    results = sc.run_coding(
        units, self.specs, _fake_generate(calls), max_workers=2
    )
    self.assertLen(calls, 6)
    for system, _, _ in calls:
      self.assertEqual(system, sc.SYSTEM_INSTRUCTION)
    rows, counts = sc.coded_rows(results, self.specs)
    self.assertEqual(counts["pairs_emitted"], 3)
    self.assertLen(rows, 3 + 1 + 1)
    feat = rows[rows["coded_variable"] == "features"].iloc[0]
    self.assertEqual(
        feat["ground_truth_point"],
        "Brand matching, discovery or compatibility; AI contract analyzer",
    )  # Not expressed dropped
    self.assertEqual(feat["question_type"], rqm.MULTI_SELECT)
    rating = rows[rows["coded_variable"] == "welcomed_rating"].iloc[0]
    self.assertEqual(
        (rating["ground_truth_point"], rating["predicted_response_text"]),
        ("Excellent", "Good"),
    )
    self.assertEqual(rating["question_type"], rqm.LIKERT)

    stance_ref = sc.coded_item_ref("S1", "RQ1", "stance")
    specs = [{
        "study_id": "S1",
        "rq_id": "RQ1",
        "checks": [
            {
                "type": "top_k_overlap",
                "item": stance_ref,
                "k": 1,
                "exclude_options": [_NE],
            },
            {
                "type": "threshold",
                "stat": {
                    "item": sc.coded_item_ref("S1", "RQ1", "welcomed_rating"),
                    "mean": True,
                },
                "threshold": 3.99,
            },
            {
                "type": "order",
                "stat_a": {
                    "item": sc.coded_item_ref(
                        "S1", "RQ1", "features", multi=True
                    ),
                    "options": ["AI contract analyzer"],
                },
                "stat_b": {
                    "item": sc.coded_item_ref(
                        "S1", "RQ1", "features", multi=True
                    ),
                    "options": ["Media kit customization"],
                },
            },
        ],
    }]
    rq_frame, check_frame = rqm.evaluate_specs(
        rows,
        rqm.load_specs(json.dumps({"specs": specs})),
        cfg=rqm.BootstrapConfig(num_resamples=0),
    )
    self.assertEqual(rq_frame["status"].tolist(), ["scored"])
    self.assertEqual(check_frame["pass"].tolist(), [False, True, True])
    self.assertAlmostEqual(check_frame["human_value"].iloc[1], 5.0)
    self.assertAlmostEqual(check_frame["twin_value"].iloc[1], 4.0)
    rq_self, _ = rqm.evaluate_specs(
        rows,
        rqm.load_specs(json.dumps({"specs": specs})),
        cfg=rqm.BootstrapConfig(num_resamples=20),
        self_check=True,
    )
    self.assertTrue(rq_self["pass"].iloc[0])

  def test_cache_reuse_and_failure_budget(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    calls = []
    first = sc.run_coding(
        units, self.specs, _fake_generate(calls), max_workers=1
    )
    cached = sc.results_from_jsonl(sc.results_to_jsonl(first))
    calls2 = []
    again = sc.run_coding(
        units, self.specs, _fake_generate(calls2), completed=cached
    )
    self.assertEmpty(calls2)
    self.assertLen(again, len(units))
    # A different model invalidates the cache, except equivalent legacy
    # 3.7/3.8 models.
    calls_eq = []
    sc.run_coding(
        units,
        self.specs,
        _fake_generate(calls_eq),
        model="models/gemini-3.7-flash",
        completed=cached,
    )
    self.assertEmpty(calls_eq)
    calls3 = []
    sc.run_coding(
        units, self.specs, _fake_generate(calls3), model="m2", completed=cached
    )
    self.assertLen(calls3, len(units))
    # One persona fails on both sides: within a 40% budget it is dropped.
    res = sc.run_coding(
        units,
        self.specs,
        _fake_generate([], frozenset({"u2"})),
        max_failure_frac=0.4,
    )
    rows, counts = sc.coded_rows(res, self.specs)
    self.assertEqual(counts["units_failed"], 2)
    self.assertNotIn("u2", set(rows["user_id"]))
    with self.assertRaises(sc.CodingFailureBudgetExceeded):
      sc.run_coding(
          units,
          self.specs,
          _fake_generate([], frozenset({"u2"})),
          max_failure_frac=0.05,
          max_workers=1,
      )

  def test_results_from_batch_outputs(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    calls = []
    gen = _fake_generate(calls)
    first = sc.run_coding(units[:2], self.specs, gen, max_workers=1)
    _, pending_plans, _ = sc.split_cached(
        units, self.specs, first, model=sc.DEFAULT_MODEL
    )
    pending = [p.unit for p in pending_plans]
    self.assertEqual([u.key for u in pending], [u.key for u in units[2:]])
    index = {(s.study_id, s.rq_id): s for s in self.specs}
    outputs = {}
    for u in pending:
      spec = index[(u.study_id, u.rq_id)]
      outputs[u.key] = (
          gen("", sc.build_prompt(u, spec), sc.response_schema(u, spec)),
          "",
      )
    outputs[pending[0].key] = ("", "batch item failed")
    with self.assertRaises(sc.CodingFailureBudgetExceeded):
      sc.results_from_outputs(units, self.specs, outputs, completed=first)
    # 1 of 6 units but 1 of 3 pairs failed: the pair budget is the stricter.
    with self.assertRaisesRegex(sc.CodingFailureBudgetExceeded, "pairs"):
      sc.results_from_outputs(
          units, self.specs, outputs, completed=first, max_failure_frac=0.2
      )
    res = sc.results_from_outputs(
        units,
        self.specs,
        outputs,
        completed=first,
        max_failure_frac=0.2,
        max_pair_failure_frac=0.5,
    )
    self.assertLen(res, len(units))
    self.assertEqual(sum(1 for r in res if r.error), 1)
    rows, counts = sc.coded_rows(res, self.specs)
    self.assertEqual(counts["pairs_unpaired"], 1)
    self.assertNotEmpty(rows)

  def test_permanent_error_propagates(self):
    units, _ = sc.build_units(_predictions(), self.specs)

    def boom(system, prompt, schema):
      del system, prompt, schema
      raise exponential_backoff_retry.PermanentRPCError("no stub")

    with self.assertRaises(exponential_backoff_retry.PermanentRPCError):
      sc.run_coding(units, self.specs, boom, max_workers=1)

  def test_worked_example_coding_spec_format_and_cohens_kappa(self):
    worked_spec = {
        "coding_spec": {
            "study_id": "AUTODUB_PILOT",
            "rq_id": "RQ1",
            "research_question": (
                "What is the primary concern creators raise about enabling"
                " Auto-Dubbing?"
            ),
            "linked_items": ["AUTODUB_OPEN_1"],
            "variables": [{
                "name": "concern_theme",
                "coding_question": (
                    "Primary concern expressed about Auto-Dubbing."
                ),
                "categories": [
                    "Voice authenticity / robotic tone",
                    "Translation accuracy / cultural nuance",
                    "Revenue split / monetization",
                    "Channel analytics clutter",
                    "Not expressed",
                ],
                "multi": False,
            }],
        }
    }
    specs = sc.load_coding_spec(json.dumps(worked_spec))
    self.assertLen(specs, 1)
    self.assertEqual(specs[0].study_id, "AUTODUB_PILOT")
    self.assertEqual(specs[0].variables[0].name, "concern_theme")

    desc = sc.coded_description("AUTODUB_PILOT", "RQ1", specs[0].variables[0])
    coded_rows = pd.DataFrame([
        {
            "study_id": "AUTODUB_PILOT",
            "rq_id": "RQ1",
            "coded_variable": "concern_theme",
            "user_id": f"u{i}",
            "data_description": desc,
            "question_type": rqm.CATEGORICAL,
            "ground_truth_point": gt,
            "predicted_response_text": pred,
            "is_dropped": False,
        }
        for i, (gt, pred) in enumerate([
            (
                "Voice authenticity / robotic tone",
                "Voice authenticity / robotic tone",
            ),
            (
                "Voice authenticity / robotic tone",
                "Voice authenticity / robotic tone",
            ),
            (
                "Translation accuracy / cultural nuance",
                "Translation accuracy / cultural nuance",
            ),
            (
                "Revenue split / monetization",
                "Voice authenticity / robotic tone",
            ),
        ])
    ])
    kappa_df = sc.compute_cohens_kappa(coded_rows, min_pairs=1)
    self.assertLen(kappa_df, 2)  # variable row + ALL row
    row0 = kappa_df.iloc[0]
    self.assertEqual(int(row0["n_pairs"]), 4)
    self.assertAlmostEqual(float(row0["raw_agreement"]), 0.75)
    self.assertGreater(float(row0["cohens_kappa"]), 0.4)
    self.assertEqual(int(row0["n_pairs_informative"]), 4)
    self.assertAlmostEqual(float(row0["frac_both_not_expressed"]), 0.0)

  def test_kappa_reports_both_not_expressed_and_weights_all_row(self):
    desc = sc.coded_description("S1", "RQ1", self.specs[0].variables[0])
    multi_desc = sc.coded_description("S1", "RQ1", self.specs[0].variables[2])

    def row(uid, d, qtype, gt, pred, var, it=1):
      return {
          "iteration_id": it,
          "user_id": uid,
          "study_id": "S1",
          "rq_id": "RQ1",
          "coded_variable": var,
          "data_description": d,
          "question_type": qtype,
          "ground_truth_point": gt,
          "predicted_response_text": pred,
          "is_dropped": False,
      }

    rows = [
        # 2 both-NE pairs + 2 informative pairs (1 agree, 1 disagree).
        row("a", desc, rqm.CATEGORICAL, _NE, _NE, "stance"),
        row("b", desc, rqm.CATEGORICAL, _NE, _NE, "stance"),
        row("c", desc, rqm.CATEGORICAL, "Positive", "Positive", "stance"),
        row("d", desc, rqm.CATEGORICAL, "Negative", "Positive", "stance"),
        # A later iteration must not double count persona c.
        row("c", desc, rqm.CATEGORICAL, "Negative", "Negative", "stance", it=2),
        # Multi-select variable with a single pair.
        row(
            "a",
            multi_desc,
            rqm.MULTI_SELECT,
            "AI contract analyzer",
            "AI contract analyzer; Other feature",
            "features",
        ),
    ]
    out = sc.compute_cohens_kappa(pd.DataFrame(rows), min_pairs=1).set_index(
        "coded_variable"
    )
    st = out.loc["stance"]
    self.assertEqual(int(st["n_pairs"]), 4)
    self.assertEqual(int(st["n_pairs_informative"]), 2)
    self.assertAlmostEqual(float(st["frac_both_not_expressed"]), 0.5)
    self.assertAlmostEqual(float(st["raw_agreement"]), 0.75)
    self.assertFalse(np.isnan(st["cohens_kappa_excl_both_ne"]))
    all_row = out.loc["ALL"]
    self.assertEqual(int(all_row["n_pairs"]), 5)
    # Pair-weighted: (0.5 * 4 + 0.0 * 1) / 5.
    self.assertAlmostEqual(float(all_row["frac_both_not_expressed"]), 0.4)

  def test_coded_rows_flag_not_expressed_and_carry_target_study(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    results = sc.run_coding(
        units, self.specs, _fake_generate([]), max_workers=1
    )
    rows, counts = sc.coded_rows(results, self.specs)
    self.assertIn("rows_both_not_expressed", counts)
    self.assertTrue((rows["target_study_id"] == "S1").all())
    self.assertIn("human_not_expressed", rows.columns)
    self.assertFalse(rows["human_not_expressed"].any())

  def test_results_from_outputs_checkpoints_before_budget_abort(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    gen = _fake_generate([])
    index = {(s.study_id, s.rq_id): s for s in self.specs}
    outputs = {}
    for u in units:
      spec = index[(u.study_id, u.rq_id)]
      outputs[u.key] = (
          gen("", sc.build_prompt(u, spec), sc.response_schema(u, spec)),
          "",
      )
    outputs[units[0].key] = ("", "batch item failed")
    saved = []
    with self.assertRaises(sc.CodingFailureBudgetExceeded):
      sc.results_from_outputs(
          units,
          self.specs,
          outputs,
          max_failure_frac=0.0,
          on_result=saved.append,
      )
    self.assertLen(saved, len(units) - 1)
    self.assertTrue(all(r.codes is not None and not r.error for r in saved))
    # Saved results are reusable as a cache: only the failed unit is pending.
    _, pending_plans, _ = sc.split_cached(
        units, self.specs, saved, model=sc.DEFAULT_MODEL
    )
    pending = [p.unit for p in pending_plans]
    self.assertEqual([u.key for u in pending], [units[0].key])
    # On success, on_result sees only newly coded units, not cached ones.
    saved2 = []
    sc.results_from_outputs(
        units,
        self.specs,
        outputs,
        completed=saved,
        max_failure_frac=1.0,
        on_result=saved2.append,
    )
    self.assertEmpty(saved2)

  def test_spec_defaults_and_unknown_keys(self):
    doc = json.loads(json.dumps(_SPEC))
    doc["model"] = "models/x"
    doc["version"] = "v9"
    doc["temperature"] = 0.0
    self.assertEqual(
        sc.coding_spec_defaults(json.dumps(doc)),
        {"model": "models/x", "version": "v9"},
    )
    doc["model"] = "models/gemini-3.7-flash"
    self.assertEqual(
        sc.coding_spec_defaults(json.dumps(doc))["model"], sc.DEFAULT_MODEL
    )
    # Known root keys are accepted .
    sc.load_coding_spec(json.dumps(doc))
    doc["bogus"] = 1
    with self.assertRaisesRegex(sc.CodingSpecError, "bogus"):
      sc.load_coding_spec(json.dumps(doc))
    bad = json.loads(json.dumps(_SPEC))
    bad["rqs"][0]["variables"][0]["categoires"] = ["x"]
    with self.assertRaisesRegex(sc.CodingSpecError, "categoires"):
      sc.load_coding_spec(json.dumps(bad))

  def test_build_units_skips_closed_items_and_flags_unresolved_refs(self):
    preds = _predictions()
    closed = preds.iloc[[0]].copy()
    closed["data_description"] = _Q1
    closed["question_type"] = "likert_ordinal"
    closed["user_id"] = "u9"
    preds = pd.concat([preds, closed], ignore_index=True)
    units, resolution = sc.build_units(preds, self.specs)
    self.assertNotIn("u9", {u.user_id for u in units})
    self.assertIn("warning", resolution.columns)
    self.assertTrue((resolution["warning"] == "").all())
    spec_bad = json.loads(json.dumps(_SPEC))
    spec_bad["rqs"][0]["linked_items"].append('The question was: "Nope"')
    _, res2 = sc.build_units(preds, sc.load_coding_spec(json.dumps(spec_bad)))
    self.assertIn("no held-out description", res2.iloc[-1]["warning"])
    with self.assertRaisesRegex(ValueError, "missing columns"):
      sc.heldout_open_rows(preds.drop(columns=["iteration_id"]))

  # ---- v2 prompt / reliability features ------------------------------------

  def _unit(self, key: str) -> sc.CodingUnit:
    units, _ = sc.build_units(_predictions(), self.specs)
    return [x for x in units if x.key == key][0]

  def test_prompt_hides_research_question_unless_asked(self):
    u = self._unit("S1|RQ1|u1|human")
    self.assertNotIn("Media kit?", sc.build_prompt(u, self.specs[0]))
    self.assertIn(
        "Media kit?",
        sc.build_prompt(u, self.specs[0], include_research_question=True),
    )
    self.assertIn(
        "explicitly raises",
        sc.build_prompt(self._unit("S1|RQ1|u3|human"), self.specs[0]),
    )

  def test_evidence_is_optional_and_never_part_of_the_label(self):
    u = self._unit("S1|RQ1|u1|human")
    spec = self.specs[0]
    schema = sc.response_schema(u, spec)
    self.assertIn("stance_evidence", schema["properties"])
    self.assertNotIn("stance_evidence", schema["required"])
    self.assertNotIn(
        "stance_evidence",
        sc.response_schema(u, spec, request_evidence=False)["properties"],
    )
    self.assertNotIn(
        sc.EVIDENCE_SUFFIX, sc.build_prompt(u, spec, request_evidence=False)
    )
    codes, evidence = sc.parse_response(
        json.dumps({
            "stance": "Positive",
            "stance_evidence": "x" * 500,
            "welcomed_rating": "Good",
            "welcomed_rating_evidence": "",
        }),
        u,
        spec,
    )
    self.assertEqual(codes, {"stance": "Positive", "welcomed_rating": "Good"})
    self.assertEqual(evidence, {"stance": "x" * sc.MAX_EVIDENCE_CHARS})
    # Missing evidence keys are fine.
    self.assertEqual(
        sc.parse_response(
            json.dumps({"stance": "Positive", "welcomed_rating": "Good"}),
            u,
            spec,
        )[0],
        codes,
    )
    bad = json.loads(json.dumps(_SPEC))
    bad["rqs"][0]["variables"][0]["name"] = "stance_evidence"
    with self.assertRaisesRegex(sc.CodingSpecError, "_evidence"):
      sc.load_coding_spec(json.dumps(bad))

  def test_evidence_lands_in_coded_rows_and_cache(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    base = _fake_generate([])

    def gen(system, prompt, schema):
      out = json.loads(base(system, prompt, schema))
      out["stance_evidence"] = "likes kit"
      return json.dumps(out)

    results = sc.run_coding(units, self.specs, gen, max_workers=1)
    rows, _ = sc.coded_rows(results, self.specs)
    st = rows[rows["coded_variable"] == "stance"]
    self.assertTrue((st["human_evidence"] == "likes kit").all())
    self.assertTrue((st["twin_evidence"] == "likes kit").all())
    rating = rows[rows["coded_variable"] == "welcomed_rating"].iloc[0]
    self.assertEqual(rating["human_evidence"], "")
    back = sc.results_from_jsonl(sc.results_to_jsonl(results))
    self.assertEqual(back[0].evidence, {"stance": "likes kit"})
    self.assertEqual(back[0].prompt_version, sc.PROMPT_VERSION)
    # Old cache rows without the new fields still load.
    old = json.loads(sc.results_to_jsonl(results[:1]))
    for k in ("evidence", "prompt_version", "answers_truncated"):
      old.pop(k)
    self.assertEqual(sc.results_from_jsonl(json.dumps(old))[0].evidence, {})

  def test_category_order_variants_and_fingerprint(self):
    u = self._unit("S1|RQ1|u3|human")
    spec = self.specs[0]
    feat = spec.variables[2]
    self.assertEqual(
        sc.ordered_categories(feat, u, "reversed"),
        tuple(reversed(feat.categories)),
    )
    shuffled = sc.ordered_categories(feat, u, "shuffled")
    self.assertCountEqual(shuffled, feat.categories)
    self.assertEqual(shuffled, sc.ordered_categories(feat, u, "shuffled"))
    other = self._unit("S1|RQ1|u3|twin")
    self.assertNotEqual(
        shuffled, sc.ordered_categories(feat, other, "shuffled")
    )
    # Likert scales are never scrambled, only reversed.
    rating = spec.variables[1]
    self.assertEqual(
        sc.ordered_categories(rating, u, "shuffled"), rating.categories
    )
    schema = sc.response_schema(u, spec, category_order="reversed")
    self.assertEqual(
        schema["properties"]["features"]["items"]["enum"],
        list(reversed(feat.categories)),
    )
    fps = {
        sc.unit_fingerprint(
            u, spec, "m", config=sc.PromptConfig(category_order=o)
        )
        for o in sc.CATEGORY_ORDERS
    }
    self.assertLen(fps, 3)
    self.assertNotEqual(
        sc.unit_fingerprint(u, spec, "m"),
        sc.unit_fingerprint(
            u, spec, "m", config=sc.PromptConfig(request_evidence=False)
        ),
    )
    with self.assertRaises(ValueError):
      sc.PromptConfig(category_order="random")
    # Reversed order parses to the same canonical labels.
    text = json.dumps({
        "stance": "Mixed",
        "features": [
            _NE,
            "AI contract analyzer",
            "Brand matching, discovery or compatibility",
        ],
    })
    self.assertEqual(
        sc.parse_response(text, u, spec)[0]["features"],
        ["Brand matching, discovery or compatibility", "AI contract analyzer"],
    )

  def test_parse_response_bare_string_empty_list_and_max_selected(self):
    u = self._unit("S1|RQ1|u3|human")
    spec = self.specs[0]
    codes, _ = sc.parse_response(
        json.dumps({"stance": "Mixed", "features": "AI contract analyzer"}),
        u,
        spec,
    )
    self.assertEqual(codes["features"], ["AI contract analyzer"])
    with self.assertRaisesRegex(sc.CodingParseError, "non-empty"):
      sc.parse_response(
          json.dumps({"stance": "Mixed", "features": []}), u, spec
      )
    self.assertEqual(
        sc.parse_response(
            json.dumps({"stance": "Mixed", "features": [_NE]}), u, spec
        )[0]["features"],
        [_NE],
    )
    capped = json.loads(json.dumps(_SPEC))
    capped["rqs"][0]["variables"][2]["max_selected"] = 1
    spec1 = sc.load_coding_spec(json.dumps(capped))[0]
    self.assertIn("at most 1", sc.build_prompt(u, spec1))
    with self.assertRaisesRegex(sc.CodingParseError, "max_selected"):
      sc.parse_response(
          json.dumps({
              "stance": "Mixed",
              "features": ["AI contract analyzer", "Other feature"],
          }),
          u,
          spec1,
      )
    for bad_value in (0, 5, True):
      capped["rqs"][0]["variables"][2]["max_selected"] = bad_value
      with self.assertRaisesRegex(sc.CodingSpecError, "max_selected"):
        sc.load_coding_spec(json.dumps(capped))
    capped["rqs"][0]["variables"][2]["max_selected"] = 2
    capped["rqs"][0]["variables"][0]["max_selected"] = 2  # single-select
    with self.assertRaisesRegex(sc.CodingSpecError, "multi-select"):
      sc.load_coding_spec(json.dumps(capped))

  def test_truncation_is_counted(self):
    preds = _predictions()
    long = "x" * (sc.MAX_ANSWER_CHARS + 5)
    preds.loc[
        (preds["user_id"] == "u1")
        & (preds["iteration_id"] == 1)
        & (preds["data_description"] == _Q1),
        "ground_truth_point",
    ] = long
    units, _ = sc.build_units(preds, self.specs)
    by_key = {u.key: u for u in units}
    self.assertEqual(by_key["S1|RQ1|u1|human"].answers_truncated, 1)
    self.assertEqual(by_key["S1|RQ1|u1|twin"].answers_truncated, 0)
    self.assertIn(
        "[truncated]", sc.build_prompt(by_key["S1|RQ1|u1|human"], self.specs[0])
    )
    results = sc.run_coding(
        units, self.specs, _fake_generate([]), max_workers=1
    )
    _, counts = sc.coded_rows(results, self.specs)
    self.assertEqual(counts["answers_truncated"], 1)
    self.assertEqual(counts["pairs_failed"], 0)

  def test_pair_failure_budget_in_run_coding(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    # Only the human side of u2 fails: 1/6 units but 1/3 pairs.
    base = _fake_generate([])

    def gen(system, prompt, schema):
      if "human likes kit u2" in prompt:
        raise RuntimeError("boom")
      return base(system, prompt, schema)

    with self.assertRaisesRegex(sc.CodingFailureBudgetExceeded, "pairs"):
      sc.run_coding(units, self.specs, gen, max_workers=1, max_failure_frac=0.2)
    res = sc.run_coding(
        units,
        self.specs,
        gen,
        max_workers=1,
        max_failure_frac=0.2,
        max_pair_failure_frac=0.34,
    )
    _, counts = sc.coded_rows(res, self.specs)
    self.assertEqual(counts["pairs_failed"], 1)
    self.assertEqual(counts["pairs_emitted"], 2)

  def test_split_cached_and_unit_plan(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    self.assertIs(units[0].spec, self.specs[0])
    first = sc.run_coding(
        units[:2], self.specs, _fake_generate([]), max_workers=1
    )
    cached, pending, prints = sc.split_cached(units, self.specs, first)
    self.assertEqual([c.key for c in cached], [u.key for u in units[:2]])
    self.assertEqual([p.unit.key for p in pending], [u.key for u in units[2:]])
    self.assertLen(prints, len(units))
    self.assertEqual(pending[0].fingerprint, prints[pending[0].unit.key])
    # Units without a carried spec fall back to the spec index.
    bare = dataclasses.replace(units[0], spec=None)
    _, pend2, _ = sc.split_cached([bare], self.specs, [])
    self.assertEqual(pend2[0].spec, self.specs[0])
    with self.assertRaises(KeyError):
      sc.split_cached([bare], [], [])

  def test_set_alpha_jaccard_hand_computed_and_edge_cases(self):
    # h1={A}, t1={A}; h2={A,B}, t2={B}: D_o = 0.25, D_e = 3.5/6.
    h = np.array([[1, 0], [1, 1]], dtype=bool)
    t = np.array([[1, 0], [0, 1]], dtype=bool)
    self.assertAlmostEqual(sc.set_alpha_jaccard(h, t), 1 - 0.25 / (3.5 / 6))
    self.assertAlmostEqual(sc.set_alpha_jaccard(h, h), 1.0)
    const = np.array([[1, 0], [1, 0]], dtype=bool)
    self.assertAlmostEqual(sc.set_alpha_jaccard(const, const), 1.0)
    self.assertTrue(np.isnan(sc.set_alpha_jaccard(h[:1], t[:1])))
    # Partial overlap only: {A} vs {A,B} on every unit.
    self.assertAlmostEqual(
        sc.set_alpha_jaccard(
            np.array([[1, 0]] * 3, dtype=bool),
            np.array([[1, 1]] * 3, dtype=bool),
        ),
        1 - 0.5 / (9 * 0.5 / 15),
    )

  def test_compute_kappa_multi_select_alpha_and_all_not_expressed(self):
    desc = sc.coded_description("S1", "RQ1", self.specs[0].variables[0])
    multi_desc = sc.coded_description("S1", "RQ1", self.specs[0].variables[2])
    a, b = "AI contract analyzer", "Other feature"

    def row(uid, d, qtype, gt, pred, var):
      return {
          "iteration_id": 1,
          "user_id": uid,
          "study_id": "S1",
          "rq_id": "RQ1",
          "coded_variable": var,
          "data_description": d,
          "question_type": qtype,
          "ground_truth_point": gt,
          "predicted_response_text": pred,
          "is_dropped": False,
      }

    rows = [
        row("a", multi_desc, rqm.MULTI_SELECT, a, a, "features"),
        row("b", multi_desc, rqm.MULTI_SELECT, f"{a}; {b}", b, "features"),
        # All-NE single-select: perfect but uninformative agreement.
        row("a", desc, rqm.CATEGORICAL, _NE, _NE, "stance"),
        row("b", desc, rqm.CATEGORICAL, _NE, _NE, "stance"),
    ]
    out = sc.compute_cohens_kappa(pd.DataFrame(rows)).set_index(
        "coded_variable"
    )
    self.assertAlmostEqual(
        out.loc["features", "set_alpha_jaccard"], 1 - 0.25 / (3.5 / 6)
    )
    self.assertAlmostEqual(out.loc["features", "raw_agreement"], 0.75)
    self.assertTrue(np.isnan(out.loc["stance", "set_alpha_jaccard"]))
    # All-NE: chance agreement is 1, so kappa is undefined (NaN), not 1.0.
    self.assertTrue(np.isnan(out.loc["stance", "cohens_kappa"]))
    self.assertEqual(int(out.loc["stance", "n_pairs_informative"]), 0)
    self.assertTrue(np.isnan(out.loc["stance", "cohens_kappa_excl_both_ne"]))
    self.assertAlmostEqual(
        out.loc["ALL", "set_alpha_jaccard"], 1 - 0.25 / (3.5 / 6)
    )
    # Constant single category on both sides: p_e = 1, kappa undefined (NaN)
    # even when the pair-count floor is met; raw agreement carries the signal.
    const = [
        row(u, desc, rqm.CATEGORICAL, "Positive", "Positive", "stance")
        for u in "abcdef"
    ]
    k = sc.compute_cohens_kappa(pd.DataFrame(const)).iloc[0]
    self.assertTrue(np.isnan(k["cohens_kappa"]))
    self.assertAlmostEqual(k["raw_agreement"], 1.0)
    self.assertEqual(int(k["n_vars_kappa"]), 0)

  def test_kappa_degenerate_and_small_n_are_nan_and_study_summary_pools(self):
    stance = self.specs[0].variables[0]
    rq_of = {"a_single": "RQ1", "b_informative": "RQ2", "c_small": "RQ1"}

    def row(uid, sid, var, gt, pred):
      return {
          "iteration_id": 1,
          "user_id": uid,
          "study_id": sid,
          "rq_id": rq_of[var],
          "coded_variable": var,
          "data_description": sc.coded_description(sid, rq_of[var], stance),
          "question_type": rqm.CATEGORICAL,
          "ground_truth_point": gt,
          "predicted_response_text": pred,
          "is_dropped": False,
      }

    rows = [
        # S1/"a_single": one agreeing pair -> used to be kappa 1.0.
        row("u1", "S1", "a_single", "Positive", "Positive"),
        # S1/"b_informative": 6 pairs, 4 agree, labels vary -> defined kappa.
        *[
            row(f"u{i}", "S1", "b_informative", gt, pred)
            for i, (gt, pred) in enumerate([
                ("Positive", "Positive"),
                ("Negative", "Negative"),
                ("Positive", "Positive"),
                ("Negative", "Negative"),
                ("Positive", "Negative"),
                ("Negative", "Positive"),
            ])
        ],
        # S2: only a 2-pair variable -> below the pair floor.
        row("u1", "S2", "c_small", "Positive", "Positive"),
        row("u2", "S2", "c_small", "Negative", "Negative"),
    ]
    kappa_df = sc.compute_cohens_kappa(pd.DataFrame(rows))
    by_var = kappa_df.set_index("coded_variable")
    self.assertTrue(np.isnan(by_var.loc["a_single", "cohens_kappa"]))
    self.assertTrue(np.isnan(by_var.loc["c_small", "cohens_kappa"]))
    informative = by_var.loc["b_informative", "cohens_kappa"]
    self.assertAlmostEqual(informative, (4 / 6 - 0.5) / 0.5)
    # ALL pools only defined kappas.
    self.assertAlmostEqual(by_var.loc["ALL", "cohens_kappa"], informative)
    self.assertEqual(int(by_var.loc["ALL", "n_vars_kappa"]), 1)

    by_study = sc.summarize_kappa_by_study(kappa_df).set_index("study_id")
    # S1's kappa is the pooled defined value, not its alphabetically first
    # (degenerate) variable; S2 has no defined kappa.
    self.assertAlmostEqual(by_study.loc["S1", "cohens_kappa"], informative)
    self.assertEqual(int(by_study.loc["S1", "n_vars"]), 2)
    self.assertEqual(int(by_study.loc["S1", "n_vars_kappa"]), 1)
    self.assertTrue(np.isnan(by_study.loc["S2", "cohens_kappa"]))
    self.assertAlmostEqual(by_study.loc["S2", "raw_agreement"], 1.0)
    self.assertIn("ALL", by_study.index)

  def test_coder_reliability_rows_pairs_two_coders_on_human_side(self):
    units, _ = sc.build_units(_predictions(), self.specs)
    base = _fake_generate([])
    first = sc.run_coding(units, self.specs, base, max_workers=1)
    human_units = [u for u in units if u.side == sc.HUMAN]

    def second(system, prompt, schema):
      out = json.loads(base(system, prompt, schema))
      if "stance" in out:
        out["stance"] = "Mixed"
      return json.dumps(out)

    other = sc.run_coding(
        human_units, self.specs, second, model="m2", max_workers=1
    )
    rows = sc.coder_reliability_rows(first, other, self.specs)
    self.assertLen(rows, 5)
    st = rows[rows["coded_variable"] == "stance"]
    self.assertTrue((st["ground_truth_point"] == "Positive").all())
    self.assertTrue((st["predicted_response_text"] == "Mixed").all())
    rel = sc.compute_cohens_kappa(rows).set_index("coded_variable")
    self.assertAlmostEqual(rel.loc["stance", "raw_agreement"], 0.0)
    self.assertAlmostEqual(rel.loc["welcomed_rating", "raw_agreement"], 1.0)

  def test_flat_variables_shorthand_and_parentheses_in_prompt(self):
    flat_spec = {
        "variables": [{
            "study_id": "S1",
            "rq_id": "RQ1",
            "question_ids": [_Q1],
            "var_name": "mentions_pricing",
            "coding_prompt": (
                "Does the respondent mention pricing (cost, fees, or"
                " commission)?"
            ),
            "categories": ["Yes", _NE],
        }]
    }
    specs = sc.load_coding_spec(json.dumps(flat_spec))
    self.assertLen(specs, 1)
    self.assertEqual(specs[0].variables[0].name, "mentions_pricing")
    self.assertEqual(specs[0].variables[0].categories, ("Yes", _NE))


if __name__ == "__main__":
  absltest.main()
