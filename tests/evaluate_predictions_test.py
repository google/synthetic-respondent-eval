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

"""Unit tests for evaluate_predictions."""

import dataclasses
import json
import os

from absl.testing import absltest
from absl.testing import flagsaver
import pandas as pd

from synthetic_respondent_eval import evaluate_predictions
from synthetic_respondent_eval import prediction_persistence
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import single_item_prediction
from synthetic_respondent_eval import validity_test_frames


class EvaluatePredictionsTest(absltest.TestCase):

  def test_load_predictions_from_jsonl_run_dir(self):
    run_dir = self.create_tempdir().full_path
    iter_dir = os.path.join(run_dir, "iter_001")
    os.makedirs(iter_dir, exist_ok=True)
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="u001",
        study_id="s1",
        data_id="d001",
        data_type="Survey response",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="Matches creator profile.",
        predicted_numeric=4.0,
        predicted_response_text="4",
        raw_response_json='{"predicted_point": "4"}',
        data_description="q0: How satisfied are you? (1 = Low, 5 = High)",
        cns_path=os.path.join(iter_dir, "u001_d001.json"),
        item_rmse=0.0,
        individual_accuracy=1.0,
        context_level="full",
        prompt_char_count=320,
    )
    prediction_persistence.write_iteration_predictions_jsonl(
        run_dir, "", 1, [pred]
    )

    df = evaluate_predictions.load_predictions_from_run(run_dir=run_dir)
    self.assertLen(df, 1)
    self.assertEqual(df.iloc[0]["user_id"], "u001")
    self.assertEqual(int(df.iloc[0]["prompt_char_count"]), 320)

  def test_evaluate_run_end_to_end_with_rq_specs_and_zero_shot(self):
    out_dir = self.create_tempdir().full_path
    twin_preds = pd.concat(
        [
            validity_test_frames.likert_frame(
                n_users=30, n_questions=2, n_iterations=1, studies=("s1",)
            ),
            validity_test_frames.choice_frame(
                n_users=30, copy_prob=1.0, seed=1
            ),
        ],
        ignore_index=True,
    )
    zs_preds = pd.concat(
        [
            validity_test_frames.likert_frame(
                n_users=30,
                n_questions=2,
                n_iterations=1,
                studies=("s1",),
                twin_fn=lambda y, _: 6.0 - y,
            ),
            validity_test_frames.choice_frame(
                n_users=30, copy_prob=0.0, seed=2
            ),
        ],
        ignore_index=True,
    )
    cat_desc = validity_test_frames.CATEGORICAL_DESC.format(q="Pick one")
    rq_specs = [{
        "study_id": "s1",
        "rq_id": "RQ1",
        "title": "Top choice on Pick one",
        "separability": "high",
        "checks": [{
            "type": "top_k_overlap",
            "item": cat_desc,
            "k": 1,
        }],
    }]

    res = evaluate_predictions.evaluate_run(
        twin_preds,
        output_dir=out_dir,
        rq_specs=rq_specs,
        zero_shot_predictions=zs_preds,
        num_resamples=40,
        seed=42,
        ledger_jsonl_path=os.path.join(out_dir, "eval_run_ledger.jsonl"),
    )

    self.assertTrue(
        os.path.exists(os.path.join(out_dir, "evaluation_summary.json"))
    )
    self.assertTrue(
        os.path.exists(
            os.path.join(out_dir, "00_locked_specs", "eval_manifest.json")
        )
    )
    self.assertTrue(
        os.path.exists(os.path.join(out_dir, "eval_run_ledger.jsonl"))
    )
    self.assertTrue(
        os.path.exists(os.path.join(out_dir, "questions_catalog.csv"))
    )
    self.assertTrue(
        os.path.exists(os.path.join(out_dir, "rq_level", "rq_level_rqs.csv"))
    )
    with open(os.path.join(out_dir, "evaluation_summary.json")) as f:
      summary = json.load(f)
    self.assertEqual(summary["rq_level"]["n_scored_rqs"], 1)
    self.assertAlmostEqual(summary["rq_level"]["point_pass_rate"], 1.0)
    self.assertIn("three_state_pass_rate", summary["rq_level"])
    self.assertIn("spec_manifest", summary)
    self.assertNotIn("zero_shot_lift", res)
    self.assertFalse(res["zero_shot_baseline_skill"].empty)
    # Zero-Shot RQ parity is wired through to the summary (twin passes, the
    # reversed zero-shot arm fails -> lift of +1.0 on the single RQ).
    self.assertIsNotNone(summary["rq_level"]["zero_shot_rq_match_rate"])
    self.assertIsNotNone(summary["rq_level"]["rq_lift_over_zero_shot"])

  def test_coded_labels_are_isolated_from_item_metrics_and_zero_shot(self):
    out_dir = self.create_tempdir().full_path
    twin_preds = validity_test_frames.choice_frame(
        n_users=20, copy_prob=1.0, seed=1
    )
    zs_preds = validity_test_frames.choice_frame(
        n_users=20, copy_prob=0.0, seed=2
    )
    coded_desc = (
        '[single] Coded label s1/RQ9/stance. The question was: "Stance?".'
        " Question type: Single-select. The answer options were: • positive"
        " • negative • Not expressed"
    )
    coded = pd.DataFrame([
        {
            "iteration_id": 1,
            "user_id": f"u{i:03d}",
            "study_id": "s1",
            "data_id": "coded/s1/RQ9/stance",
            "data_description": coded_desc,
            "question_type": "categorical_nominal",
            "ground_truth_point": "positive",
            "predicted_response_text": "positive",
            "is_dropped": False,
            "rq_id": "RQ9",
            "coded_variable": "stance",
        }
        for i in range(20)
    ])
    rq_specs = [{
        "study_id": "s1",
        "rq_id": "RQ9",
        "checks": [{
            "type": "threshold",
            "stat": {"item": "coded:s1:RQ9:stance", "options": ["positive"]},
            "threshold": 0.5,
        }],
    }]
    res = evaluate_predictions.evaluate_run(
        twin_preds,
        output_dir=out_dir,
        rq_specs=rq_specs,
        coded_labels_dfs=[coded],
        zero_shot_predictions=zs_preds,
        num_resamples=10,
        seed=0,
    )
    # 1. Item-level frames never see the synthetic coded item.
    self.assertNotIn(coded_desc, set(res["catalog"]["question_text"]))
    n_rows_skill = int(res["baseline_skill"]["n_rows"].max())
    self.assertLessEqual(n_rows_skill, len(twin_preds))
    # 2. The twin's coded RQ is scored...
    twin_rq = res["rq_level_rqs"].set_index("rq_id").loc["RQ9"]
    self.assertEqual(twin_rq["status"], "scored")
    self.assertTrue(twin_rq["pass"])
    # 3. ...but the Zero-Shot arm never inherits the twin's codes: with no
    # zero-shot coded labels the coded RQ cannot be scored for the baseline.
    summary = res["summary_dict"]["rq_level"]
    self.assertIsNone(summary["zero_shot_rq_match_rate"])
    self.assertIn("coded_stance_kappa", res)
    self.assertFalse(res["coded_stance_kappa"].empty)

  def test_catalog_exclude_role_filters_items_and_counts_targets(self):
    preds = validity_test_frames.choice_frame(n_users=12, copy_prob=1.0, seed=3)
    catalog = questions_catalog.propose_questions_catalog(preds)
    entries = list(catalog.entries)
    self.assertNotEmpty(entries)
    excluded_text = entries[0].question_text
    entries[0] = dataclasses.replace(
        entries[0], role="", question_role="exclude"
    )
    catalog = questions_catalog.QuestionsCatalog(entries)
    self.assertEqual(
        catalog.excluded_descriptions(),
        frozenset({(entries[0].study_id, excluded_text)}),
    )
    self.assertEqual(catalog.n_eval_target_questions(), len(entries) - 1)
    filtered = catalog.filter_excluded(preds)
    self.assertNotIn(excluded_text, set(filtered["data_description"]))
    self.assertLess(len(filtered), len(preds))
    res = evaluate_predictions.evaluate_run(
        preds, catalog=catalog, num_resamples=5
    )
    self.assertEqual(res["summary_dict"]["n_eval_questions"], len(entries) - 1)
    self.assertEqual(res["summary_dict"]["n_excluded_questions"], 1)

  def test_profile_duplicates_leave_headline_and_get_own_bucket(self):
    preds = pd.concat(
        [
            validity_test_frames.likert_frame(
                n_users=30, n_questions=2, n_iterations=1, studies=("s1",)
            ),
            validity_test_frames.choice_frame(
                n_users=30, copy_prob=1.0, seed=1
            ),
        ],
        ignore_index=True,
    )
    cat_desc = validity_test_frames.CATEGORICAL_DESC.format(q="Pick one")
    catalog = questions_catalog.propose_questions_catalog(preds)
    entries = [
        dataclasses.replace(
            e, role="", question_role="profile_duplicate_target"
        )
        if e.question_text.strip() == cat_desc.strip()
        else e
        for e in catalog.entries
    ]
    catalog = questions_catalog.QuestionsCatalog(entries)
    dup_key = next(
        (e.study_id, e.question_text)
        for e in entries
        if e.effective_question_role == "profile_duplicate_target"
    )
    rq_specs = [{
        "study_id": dup_key[0],
        "rq_id": "RQ1",
        "separability": "high",
        "checks": [{"type": "top_k_overlap", "item": cat_desc, "k": 1}],
    }]

    out_dir = self.create_tempdir().full_path
    res = evaluate_predictions.evaluate_run(
        preds,
        output_dir=out_dir,
        catalog=catalog,
        rq_specs=rq_specs,
        num_resamples=5,
    )
    summary = res["summary_dict"]
    self.assertEqual(summary["n_headline_dropped_questions"], 1)
    n_dup_rows = int((preds["data_description"] == cat_desc).sum())
    self.assertEqual(summary["n_headline_dropped_predictions"], n_dup_rows)
    self.assertEqual(summary["n_predictions"], len(preds) - n_dup_rows)
    # The duplicate item is out of the headline fidelity table and in its own.
    self.assertTrue(
        os.path.exists(
            os.path.join(out_dir, "baseline_skill_profile_duplicate.csv")
        )
    )
    dup_dir = os.path.join(
        out_dir, "distribution_fidelity", "profile_duplicate"
    )
    self.assertTrue(os.path.isdir(dup_dir))
    self.assertIn("profile_duplicate_bucket", summary)
    self.assertFalse(res["profile_duplicate_baseline_skill"].empty)
    # The RQ reading the duplicate item is not scored.
    rq = res["rq_level_rqs"].iloc[0]
    self.assertEqual(rq["status"], "not_scored")
    self.assertEqual(
        rq["detail"], evaluate_predictions.PROFILE_DUPLICATE_NOT_SCORED_REASON
    )

    # headline_drop_roles=() restores the pooled behaviour.
    pooled = evaluate_predictions.evaluate_run(
        preds,
        catalog=catalog,
        rq_specs=rq_specs,
        num_resamples=5,
        headline_drop_roles=(),
    )
    self.assertEqual(pooled["summary_dict"]["n_headline_dropped_questions"], 0)
    self.assertEqual(pooled["summary_dict"]["n_predictions"], len(preds))
    self.assertEqual(pooled["rq_level_rqs"].iloc[0]["status"], "scored")

  def test_assert_safe_output_dir_rejects_git_paths(self):
    with self.assertRaises(ValueError):
      evaluate_predictions.assert_safe_output_dir(
          "/tmp/project/.git/out"
      )

  def _consolidated_with_profiles(self, preds, n_users):
    rows = []
    for u in range(n_users):
      uid = f"u{u:03d}"
      for desc, val in (
          ("Country of Residence", "US" if u % 2 else "DE"),
          ("Creator Segment Tier", "Tier A" if u % 3 else "Tier B"),
          ("Primary Content Vertical", "Gaming"),
      ):
        rows.append({
            "User": uid,
            "Study id": "profile",
            "Data type": "Profile",
            "Data description": desc,
            "Data point": val,
        })
    for r in preds.itertuples():
      rows.append({
          "User": r.user_id,
          "Study id": r.study_id,
          "Data type": r.data_type,
          "Data description": r.data_description,
          "Data point": r.ground_truth_point,
      })
    return pd.DataFrame(rows)

  def test_analyses_subset_and_attribute_slices(self):
    out_dir = self.create_tempdir().full_path
    preds = pd.concat(
        [
            validity_test_frames.likert_frame(
                n_users=24, n_questions=2, n_iterations=1, studies=("s1",)
            ),
            validity_test_frames.choice_frame(n_users=24, seed=4),
        ],
        ignore_index=True,
    )
    consolidated = self._consolidated_with_profiles(preds, 24)
    res = evaluate_predictions.evaluate_run(
        preds,
        output_dir=out_dir,
        consolidated_df=consolidated,
        analyses=("catalog", "skill", "slices"),
        num_resamples=10,
        slice_min_personas=4,
    )
    # Requested analyses ran and wrote their artifacts ...
    self.assertFalse(res["baseline_skill"].empty)
    self.assertFalse(res["concept_items"].empty)
    self.assertTrue(os.path.exists(os.path.join(out_dir, "baseline_skill.csv")))
    self.assertTrue(
        os.path.exists(os.path.join(out_dir, "slices", "slice_attributes.csv"))
    )
    attr = res["attribute_slices"]
    self.assertEqual(set(attr["slice_type"]), {"market", "tier", "vertical"})
    self.assertIn(
        "US", set(attr[attr["slice_type"] == "market"]["slice_value"])
    )
    # ... skipped analyses left empty frames and no files.
    self.assertTrue(res["distribution_fidelity"].empty)
    self.assertTrue(res["rq_level_rqs"].empty)
    self.assertFalse(
        os.path.exists(os.path.join(out_dir, "distribution_fidelity"))
    )
    self.assertEqual(res["summary_dict"]["distribution_fidelity"], {})
    # All result keys are present regardless of the subset.
    self.assertIn("coded_stance_kappa", res)
    with self.assertRaises(ValueError):
      evaluate_predictions.evaluate_run(preds, analyses=("skill", "bogus"))

  def test_slices_without_profile_csv_skip_attribute_slices(self):
    preds = validity_test_frames.choice_frame(n_users=12, seed=5)
    res = evaluate_predictions.evaluate_run(
        preds, analyses=("slices",), num_resamples=5
    )
    self.assertTrue(res["attribute_slices"].empty)
    self.assertFalse(res["cost_time"].empty)

  def test_rq_self_check_and_rq_output_dir(self):
    tmp = self.create_tempdir().full_path
    preds = validity_test_frames.choice_frame(n_users=20, copy_prob=0.0, seed=2)
    parquet = os.path.join(tmp, "all_predictions.parquet")
    preds.to_parquet(parquet, index=False)
    cat_desc = validity_test_frames.CATEGORICAL_DESC.format(q="Pick one")
    specs_json = os.path.join(tmp, "specs.json")
    with open(specs_json, "w") as f:
      json.dump(
          {
              "specs": [{
                  "study_id": "s1",
                  "rq_id": "RQ1",
                  "checks": [
                      {"type": "top_k_overlap", "item": cat_desc, "k": 1}
                  ],
              }]
          },
          f,
      )
    rq_self_dir = os.path.join(tmp, "rq_self")
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        rq_specs_json=specs_json,
        analyses=["rq"],
        rq_self_check=True,
        rq_output_dir=rq_self_dir,
        num_resamples=10,
        seed=3,
    ):
      evaluate_predictions.main(["bin"])
    self_rq = pd.read_csv(
        os.path.join(rq_self_dir, "rq_level_rqs_self_check.csv")
    )
    self.assertTrue(bool(self_rq.iloc[0]["pass"]))

    # Normal RQ run into explicit rq_output_dir.
    rq_dir = os.path.join(tmp, "rq_twin")
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        rq_specs_json=specs_json,
        analyses=["rq"],
        rq_output_dir=rq_dir,
        num_resamples=10,
        seed=3,
    ):
      evaluate_predictions.main(["bin"])
    for fname in (
        "rq_level_rqs.csv",
        "rq_level_checks.csv",
        "rq_level_summary.csv",
    ):
      self.assertTrue(os.path.exists(os.path.join(rq_dir, fname)), fname)
    with self.assertRaises(ValueError):
      evaluate_predictions.evaluate_run(preds, analyses=("evoi",))


def _iter_frame():
  rows = []
  for it in (1, 2):
    for u in ("u0", "u1"):
      rows.append({
          "iteration_id": it,
          "user_id": u,
          "study_id": "S",
          "data_id": f"d_{u}",
          "data_description": "Q1",
          "predicted_response_text": f"it{it}",
      })
  return pd.DataFrame(rows)


class IterationAndDuplicatePolicyTest(absltest.TestCase):

  def test_default_scores_one_iteration(self):
    out, scope = evaluate_predictions.select_iterations(_iter_frame())
    self.assertEqual(out["iteration_id"].unique().tolist(), [1])
    self.assertEqual(scope["label"], "single_draw")
    self.assertEqual(scope["n_iterations_available"], 2)

  def test_pooled_is_labelled_ensemble(self):
    out, scope = evaluate_predictions.select_iterations(
        _iter_frame(), evaluate_predictions.ITERATION_POLICY_POOLED
    )
    self.assertLen(out, 4)
    self.assertEqual(scope["label"], "ensemble_pooled_2")

  def test_explicit_iteration_ids(self):
    out, scope = evaluate_predictions.select_iterations(
        _iter_frame(), iteration_ids=[2]
    )
    self.assertEqual(out["iteration_id"].unique().tolist(), [2])
    self.assertEqual(scope["policy"], "explicit")
    with self.assertRaisesRegex(ValueError, "not in predictions"):
      evaluate_predictions.select_iterations(_iter_frame(), iteration_ids=[3])

  def test_duplicate_items_keep_last_and_drop_all(self):
    df = _iter_frame()
    df = df[df["iteration_id"] == 1]
    wave2 = df[df["user_id"] == "u0"].assign(
        data_id="d_u0_w2", predicted_response_text="wave2"
    )
    df = pd.concat([df, wave2], ignore_index=True)
    kept, n = evaluate_predictions.resolve_duplicate_items(df)
    self.assertEqual(n, 2)
    self.assertLen(kept, 3)
    last, _ = evaluate_predictions.resolve_duplicate_items(
        df, evaluate_predictions.DUPLICATE_POLICY_KEEP_LAST
    )
    self.assertEqual(
        last[last["user_id"] == "u0"]["data_id"].tolist(), ["d_u0_w2"]
    )
    dropped, _ = evaluate_predictions.resolve_duplicate_items(
        df, evaluate_predictions.DUPLICATE_POLICY_DROP_ALL
    )
    self.assertEqual(dropped["user_id"].tolist(), ["u1"])

  def test_evaluate_run_records_iteration_scope(self):
    both = validity_test_frames.likert_frame(n_users=20, n_iterations=2)
    single = evaluate_predictions.evaluate_run(
        both, analyses=("skill",), num_resamples=5
    )
    pooled = evaluate_predictions.evaluate_run(
        both,
        analyses=("skill",),
        num_resamples=5,
        iteration_policy=evaluate_predictions.ITERATION_POLICY_POOLED,
    )
    self.assertEqual(
        single["summary_dict"]["n_predictions"] * 2,
        pooled["summary_dict"]["n_predictions"],
    )
    self.assertEqual(
        single["summary_dict"]["iteration_scope"]["label"], "single_draw"
    )
    self.assertEqual(
        pooled["summary_dict"]["iteration_scope"]["label"], "ensemble_pooled_2"
    )

  def test_byop_shorthand_columns_and_spec_lock_ledger(self):
    rows = []
    for i in range(12):
      rows.append({
          "User": f"u{i}",
          "Study id": "S_BYOP",
          "question_id": "Q_TIER",
          "question_type": "categorical_single",
          "ground_truth": "Free" if i < 8 else "Paid",
          "prediction": "Free" if i < 7 else "Paid",
          "options": "Free|Paid",
      })
    byop_df = pd.DataFrame(rows)
    out = evaluate_predictions.evaluate_run(
        byop_df,
        analyses=("catalog", "skill", "fidelity"),
        num_resamples=5,
    )
    self.assertFalse(
        pd.isna(
            out["summary_dict"]["baseline_skill"]["all_closed"][
                "twin_accuracy"
            ]["estimate"]
        )
    )
    fid_df = out["distribution_fidelity"]
    self.assertNotEmpty(fid_df)

  def test_spec_lock_ledger_tracks_honest_and_post_eval_tampered_flows(self):
    honest_dir = self.create_tempdir().full_path
    honest_ledger = os.path.join(honest_dir, "ledger.jsonl")
    preds = validity_test_frames.choice_frame(n_users=16, copy_prob=1.0, seed=1)
    cat_desc = validity_test_frames.CATEGORICAL_DESC.format(q="Pick one")
    rq_specs = [{
        "study_id": "s1",
        "rq_id": "RQ1",
        "checks": [{"type": "top_k_overlap", "item": cat_desc, "k": 1}],
    }]
    # Step 1: catalog-only draft does not record an eval_run.
    draft_res = evaluate_predictions.evaluate_run(
        preds,
        output_dir=honest_dir,
        analyses=("catalog",),
        ledger_jsonl_path=honest_ledger,
    )
    self.assertEqual(
        draft_res["summary_dict"]["spec_manifest"][
            "spec_versions_evaluated_on_predictions"
        ],
        0,
    )
    # Step 2: rq_self_check locks the spec and catalog before eval_run.
    lock_res = evaluate_predictions.evaluate_run(
        preds,
        output_dir=honest_dir,
        rq_specs=rq_specs,
        analyses=("rq",),
        rq_self_check=True,
        num_resamples=5,
        ledger_jsonl_path=honest_ledger,
    )
    self.assertTrue(
        lock_res["summary_dict"]["spec_manifest"]["locked_before_predictions"]
    )
    # Step 3: eval_run with matching spec + catalog succeeds under
    # enforce_spec_lock.
    eval_res = evaluate_predictions.evaluate_run(
        preds,
        output_dir=honest_dir,
        rq_specs=rq_specs,
        analyses=("catalog", "rq"),
        num_resamples=5,
        ledger_jsonl_path=honest_ledger,
        enforce_spec_lock=True,
    )
    manifest = eval_res["summary_dict"]["spec_manifest"]
    self.assertTrue(manifest["locked_before_predictions"])
    self.assertFalse(manifest["post_eval_spec_change_detected"])
    self.assertEqual(manifest["spec_versions_evaluated_on_predictions"], 1)

    # Step 4: modifying rq_specs after eval_run triggers
    # post_eval_spec_change_detected and raises ValueError when
    # enforce_spec_lock=True.
    tampered_specs = [{
        "study_id": "s1",
        "rq_id": "RQ1",
        "checks": [{"type": "top_k_overlap", "item": cat_desc, "k": 2}],
    }]
    with self.assertRaisesRegex(
        ValueError, "Post-evaluation specification change detected"
    ):
      evaluate_predictions.evaluate_run(
          preds,
          output_dir=honest_dir,
          rq_specs=tampered_specs,
          analyses=("rq",),
          num_resamples=5,
          ledger_jsonl_path=honest_ledger,
          enforce_spec_lock=True,
      )
    with self.assertWarns(UserWarning):
      warn_res = evaluate_predictions.evaluate_run(
          preds,
          output_dir=honest_dir,
          rq_specs=tampered_specs,
          analyses=("rq",),
          num_resamples=5,
          ledger_jsonl_path=honest_ledger,
          enforce_spec_lock=False,
      )
    warn_manifest = warn_res["summary_dict"]["spec_manifest"]
    self.assertFalse(warn_manifest["locked_before_predictions"])
    self.assertTrue(warn_manifest["post_eval_spec_change_detected"])
    self.assertEqual(warn_manifest["spec_versions_evaluated_on_predictions"], 2)

  def test_rq_self_check_fails_on_error_rq_and_records_coding_spec_hash(self):
    preds = validity_test_frames.choice_frame(n_users=12, copy_prob=1.0, seed=1)
    bad_specs = [{
        "study_id": "s1",
        "rq_id": "RQ_BAD",
        "checks": [{"type": "top_k_overlap", "item": "NONEXISTENT_Q", "k": 1}],
    }]
    with self.assertRaisesRegex(ValueError, "status='error'"):
      evaluate_predictions.evaluate_run(
          preds,
          rq_specs=bad_specs,
          analyses=("rq",),
          rq_self_check=True,
          num_resamples=0,
      )
    res = evaluate_predictions.evaluate_run(
        preds,
        analyses=("catalog",),
        coding_spec_sha256="abc123def456",
    )
    self.assertEqual(
        res["summary_dict"]["spec_manifest"]["coding_spec_sha256"],
        "abc123def456",
    )


if __name__ == "__main__":
  absltest.main()
