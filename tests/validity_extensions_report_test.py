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

"""CLI entrypoint test for validity_extensions_report."""

import os

from absl.testing import absltest
from absl.testing import flagsaver
import numpy as np
import pandas as pd

from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import validity_extensions_report
from synthetic_respondent_eval import validity_test_frames


def _predictions():
  return pd.concat(
      [
          validity_test_frames.likert_frame(
              n_users=40, n_questions=4, n_iterations=2, studies=("s1", "s2")
          ),
          validity_test_frames.choice_frame(n_users=40, copy_prob=0.9, seed=1),
      ],
      ignore_index=True,
  )


class ValidityExtensionsReportTest(absltest.TestCase):

  def test_main_runs_subset_and_writes_csvs(self):
    tmp = self.create_tempdir().full_path
    parquet = os.path.join(tmp, "all_predictions.parquet")
    _predictions().to_parquet(parquet, index=False)
    out_dir = os.path.join(tmp, "out")
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        output_dir=out_dir,
        analyses=["likert_bias", "structure", "ppi", "subgroup"],
        num_resamples=10,
        n_repeats=3,
        ppi_labeled_sizes=["5", "10"],
        seed=1,
    ):
      validity_extensions_report.main(["bin"])
    for name in ("likert_bias", "structure", "ppi"):
      path = os.path.join(out_dir, f"{name}.csv")
      self.assertTrue(os.path.exists(path), name)
      frame = pd.read_csv(path)
      self.assertFalse(frame.empty, name)
      self.assertIn("metric", frame.columns, name)
    # subgroup needs --profile_csv and is skipped (no file, no error).
    self.assertFalse(os.path.exists(os.path.join(out_dir, "subgroup.csv")))

  def test_unknown_analysis_and_missing_parquet_raise(self):
    with flagsaver.flagsaver(
        predictions_parquet="x.parquet", analyses=["nope"]
    ):
      with self.assertRaises(validity_extensions_report.app.UsageError):
        validity_extensions_report.main(["bin"])
    with flagsaver.flagsaver(predictions_parquet=""):
      with self.assertRaises(validity_extensions_report.app.UsageError):
        validity_extensions_report.main(["bin"])

  def test_structure_reference_csv_adds_relationship_fidelity(self):
    preds = _predictions()
    # Reference panel: the run's personas plus 160 others answering the same
    # Likert items (same question keys).
    others = validity_test_frames.likert_frame(
        n_users=160, n_questions=4, n_iterations=1, studies=("s1", "s2"), seed=5
    )
    others["user_id"] = "r" + others["user_id"]
    lik = pd.concat(
        [preds[preds["question_type"] == "likert_ordinal"], others],
        ignore_index=True,
    )
    reference = pd.DataFrame({
        "User": lik["user_id"],
        "Study id": lik["study_id"],
        "Data type": lik["data_type"],
        "Data description": lik["data_description"],
        "Data point": lik["ground_truth_point"],
    }).drop_duplicates(["User", "Study id", "Data description"])
    tmp = self.create_tempdir().full_path
    parquet = os.path.join(tmp, "all_predictions.parquet")
    preds.to_parquet(parquet, index=False)
    ref_csv = os.path.join(tmp, "panel.csv")
    reference.to_csv(ref_csv, index=False)
    out_dir = os.path.join(tmp, "out")
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        output_dir=out_dir,
        analyses=["structure"],
        num_resamples=5,
        structure_reference_csv=ref_csv,
        structure_reference_draws=20,
        seed=1,
    ):
      validity_extensions_report.main(["bin"])
    frame = pd.read_csv(os.path.join(out_dir, "structure.csv"))
    rf = frame[
        (frame["metric"] == "relationship_fidelity")
        & (frame["pair_scope"] == "all")
    ]
    self.assertLen(rf, 1)
    self.assertEqual(rf["item_pool"].iloc[0], "likert_mean")
    self.assertTrue(np.isfinite(rf["estimate"].iloc[0]))
    pairs = pd.read_csv(os.path.join(out_dir, "structure_pairs.csv"))
    self.assertNotEmpty(pairs)
    # Second arm restricted to the first arm's pairs (dir lookup).
    keys = validity_extensions_report.load_common_pair_keys([out_dir])
    self.assertEqual(keys, set(pairs["pair_key"]))
    out2 = os.path.join(tmp, "out2")
    sub_csv = os.path.join(tmp, "sub_pairs.csv")
    pairs.head(4).to_csv(sub_csv, index=False)
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        output_dir=out2,
        analyses=["structure"],
        num_resamples=5,
        structure_reference_csv=ref_csv,
        structure_reference_draws=20,
        structure_common_pairs_with=[out_dir, sub_csv],
        seed=1,
    ):
      validity_extensions_report.main(["bin"])
    frame = pd.read_csv(os.path.join(out2, "structure.csv"))
    n = frame[
        (frame["metric"] == "n_reference_pairs")
        & (frame["pair_scope"] == "all")
    ].set_index("pair_set")
    self.assertEqual(n.loc["common", "estimate"], 4)
    self.assertEqual(n.loc["own", "estimate"], len(pairs))

  def test_shared_estimand_matches_per_analysis_recompute(self):
    preds = _predictions()
    cfg = persona_level_frames.BootstrapConfig(num_resamples=10, seed=0)
    shared = validity_extensions_report.run_analyses(
        preds,
        ["structure", "ppi"],
        cfg=cfg,
        n_repeats=3,
        ppi_labeled_sizes=(5, 10),
        seed=0,
        verbose=False,
    )
    for name in ("structure", "ppi"):
      alone = validity_extensions_report.run_analyses(
          preds,
          [name],
          cfg=cfg,
          n_repeats=3,
          ppi_labeled_sizes=(5, 10),
          seed=0,
          verbose=False,
      )[name]
      pd.testing.assert_frame_equal(shared[name], alone)

  def test_prepare_predictions_first_iteration_and_role_drop(self):
    preds = _predictions()
    lik = preds[preds["question_type"] == "likert_ordinal"]
    dup = lik[["study_id", "data_description"]].drop_duplicates().iloc[0]
    proposed = questions_catalog.propose_questions_catalog(preds)
    cat_df = proposed.to_dataframe()
    is_dup = (cat_df["study_id"] == dup["study_id"]) & (
        cat_df["question_text"] == dup["data_description"]
    )
    self.assertEqual(is_dup.sum(), 1)
    cat_df.loc[is_dup, "role"] = "profile_duplicate_target"
    cat_df.loc[is_dup, "question_role"] = "profile_duplicate_target"
    catalog = questions_catalog.QuestionsCatalog.from_dataframe(cat_df)

    out, info = validity_extensions_report.prepare_predictions(
        preds, catalog=catalog
    )
    first = int(preds["iteration_id"].min())
    self.assertEqual(set(out["iteration_id"].astype(int)), {first})
    self.assertEqual(info["n_iterations_available"], 2)
    self.assertEqual(info["n_iterations_used"], 1)
    self.assertEqual(info["n_dropped_questions"], 1)
    hit = (out["study_id"] == dup["study_id"]) & (
        out["data_description"] == dup["data_description"]
    )
    self.assertFalse(hit.any())

    pooled, info = validity_extensions_report.prepare_predictions(
        preds,
        iteration_policy=validity_extensions_report.ITERATION_POLICY_POOLED,
        headline_drop_roles=(),
        catalog=catalog,
    )
    self.assertLen(pooled, len(preds))
    self.assertEqual(info["n_dropped_rows"], 0)
    with self.assertRaises(ValueError):
      validity_extensions_report.prepare_predictions(
          preds, iteration_policy="bogus"
      )

  def test_main_writes_item_correlation(self):
    tmp = self.create_tempdir().full_path
    parquet = os.path.join(tmp, "all_predictions.parquet")
    _predictions().to_parquet(parquet, index=False)
    out_dir = os.path.join(tmp, "out")
    with flagsaver.flagsaver(
        predictions_parquet=parquet,
        output_dir=out_dir,
        analyses=["item_correlation"],
    ):
      validity_extensions_report.main(["bin"])
    frame = pd.read_csv(os.path.join(out_dir, "item_correlation.csv"))
    lik = frame[
        (frame["estimand_type"] == "likert_mean")
        & (frame["metric"] == "mean_r")
    ]
    self.assertLen(lik, 1)
    # likert_frame's default twin copies the human answer.
    self.assertAlmostEqual(lik["estimate"].iloc[0], 1.0, places=6)


if __name__ == "__main__":
  absltest.main()
