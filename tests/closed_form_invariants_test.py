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

"""Closed-Form Mathematical Invariant Suite for Digital Twins Verification (W4).

Verifies 7 closed-form mathematical invariants across the production pipeline
modules (`item_accuracy_metrics`, `baseline_skill_metrics`,
`distribution_fidelity_metrics`, `research_question_metrics`,
`structure_subgroup_metrics`, `persona_cross_validation_splitter`,
`study_timeline`, `chronological_leakage_audit`, `persona_prompt_formatter`,
`grouped_item_requests`, `evaluate_predictions`, `paired_run_comparison_lib`,
and `prediction_powered_inference`) on both exact closed-form synthetic frames
and the real N=150 creator dataset (`w1_loso_full_n150_iter1` +
`creator_bcx_all_v2_coded_specv2.json`).

Usage:
  # Full mode (runs full N=150 Oracle Twin + all 7 LOSO & 5 Chrono folds,
  # writes invariant_results.csv and invariant_summary.json):
  PYTHONPATH=.../w4_mutants/sandbox python3 -P closed_form_invariants_test.py

  # Fast mode (for per-mutant execution inside run_mutants.py):
  PYTHONPATH=.../w4_mutants/sandbox python3 -P closed_form_invariants_test.py
  --fast
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Optional

from absl.testing import absltest
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SANDBOX = os.environ.get("DT_SANDBOX_PATH", os.path.join(HERE, "sandbox"))
if SANDBOX not in sys.path:
  sys.path.insert(0, SANDBOX)

# pylint: disable=g-import-not-at-top,wrong-import-position
from synthetic_respondent_eval import baseline_skill_metrics as bsm
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import distribution_fidelity_metrics as dfm
from synthetic_respondent_eval import evaluate_predictions as ep
from synthetic_respondent_eval import grouped_item_requests as gir
from synthetic_respondent_eval import item_accuracy_metrics as iam
from synthetic_respondent_eval import paired_run_comparison_lib as prc
from synthetic_respondent_eval import persona_cross_validation_splitter as pcvs
from synthetic_respondent_eval import persona_level_frames as plf
from synthetic_respondent_eval import persona_prompt_formatter as ppf
from synthetic_respondent_eval import prediction_powered_inference as ppi
from synthetic_respondent_eval import questions_catalog as qc
from synthetic_respondent_eval import research_question_metrics as rqm
from synthetic_respondent_eval import structure_subgroup_metrics as ssm
from synthetic_respondent_eval import study_timeline as stl

# pylint: enable=g-import-not-at-top,wrong-import-position

SCRATCH = "/tmp/synthetic_eval_scratch"
REAL_RUN_DIR = os.path.join(SCRATCH, "pilot_runs/w1_loso_full_n150_iter1")
REAL_PREDS_PARQUET = os.path.join(REAL_RUN_DIR, "all_predictions.parquet")
REAL_CODED_CSV = os.path.join(REAL_RUN_DIR, "stance_coded/coded_labels.csv")
RQ_SPECS_JSON = os.path.join(
    SCRATCH,
    "creator_digital_twins/rq_specs/creator_bcx_all_v2_coded_specv2.json",
)
GT_OPTION_S_CSV = os.path.join(
    SCRATCH, "creator_digital_twins/w1_specs/creator_full_panel_w1_optionS.csv"
)
GT_FULL_CSV = os.path.join(
    SCRATCH, "creator_digital_twins/creator_full_panel_consolidated_data.csv"
)
ALLOWLIST_150_CSV = os.path.join(
    SCRATCH, "creator_digital_twins/w1_specs/stratified_150.csv"
)
POSTSTRAT_WEIGHTS_CSV = os.path.join(
    SCRATCH, "creator_digital_twins/w1_specs/poststrat_weights.csv"
)
STUDY_TIMELINE_CSV = os.path.join(
    SCRATCH, "creator_digital_twins/study_timeline.csv"
)
PERSONA_TIMESTAMPS_CSV = os.path.join(
    SCRATCH,
    "creator_digital_twins/ground_truth_audit/persona_study_response_timestamps.csv",
)


class InvariantRecorder:
  """Collects invariant check results and asserts zero-tolerance pass criteria."""

  def __init__(self) -> None:
    self.rows: list[dict[str, Any]] = []
    self.failures: list[str] = []

  def check_close(
      self,
      *,
      invariant_id: str,
      subcheck_id: str,
      invariant_name: str,
      module_fn: str,
      dataset_scope: str,
      expected_desc: str,
      expected_val: float,
      observed_val: float,
      tol: float = 1e-12,
      notes: str = "",
  ) -> None:
    if observed_val is None or (
        isinstance(observed_val, float) and math.isnan(observed_val)
    ):
      diff = float("inf")
      passed = False
    else:
      diff = abs(float(observed_val) - float(expected_val))
      passed = diff <= tol
    status = "PASS" if passed else "FAIL"
    self.rows.append({
        "Invariant_ID": invariant_id,
        "Subcheck_ID": subcheck_id,
        "Invariant_Name": invariant_name,
        "Module_Function": module_fn,
        "Dataset_Scope": dataset_scope,
        "Expected_Formula_or_Value": expected_desc,
        "Expected_Numeric": float(expected_val),
        "Observed_Value": (
            float(observed_val)
            if observed_val is not None and not math.isnan(float(observed_val))
            else np.nan
        ),
        "Max_Abs_Diff": diff,
        "Tolerance": tol,
        "Status": status,
        "Notes": notes,
    })
    if not passed:
      self.failures.append(
          f"[{subcheck_id}] {invariant_name} ({module_fn}):"
          f" expected={expected_val} ({expected_desc}),"
          f" observed={observed_val}, diff={diff} > tol={tol}. {notes}"
      )

  def check_true(
      self,
      *,
      invariant_id: str,
      subcheck_id: str,
      invariant_name: str,
      module_fn: str,
      dataset_scope: str,
      expected_desc: str,
      condition: bool,
      observed_val: float = 1.0,
      expected_val: float = 1.0,
      max_abs_diff: float = 0.0,
      tol: float = 0.0,
      notes: str = "",
  ) -> None:
    status = "PASS" if condition else "FAIL"
    self.rows.append({
        "Invariant_ID": invariant_id,
        "Subcheck_ID": subcheck_id,
        "Invariant_Name": invariant_name,
        "Module_Function": module_fn,
        "Dataset_Scope": dataset_scope,
        "Expected_Formula_or_Value": expected_desc,
        "Expected_Numeric": float(expected_val),
        "Observed_Value": float(observed_val),
        "Max_Abs_Diff": float(max_abs_diff),
        "Tolerance": float(tol),
        "Status": status,
        "Notes": notes,
    })
    if not condition:
      self.failures.append(
          f"[{subcheck_id}] {invariant_name} ({module_fn}): "
          f"condition failed ({expected_desc}), observed={observed_val}, "
          f"diff={max_abs_diff}. {notes}"
      )


# ----------------------------------------------------------------------------
# Helper frames for fast & closed-form tests
# ----------------------------------------------------------------------------

LIKERT_5_DESC = (
    '[single] The question was: "How satisfied are you with the Studio App?". '
    "Question type: Single-select. The answer options were: "
    "• 1 - Extremely dissatisfied • 2 - Dissatisfied • 3 - Neutral "
    "• 4 - Satisfied • 5 - Extremely satisfied"
)
CAT_4_DESC = (
    '[single] The question was: "Which surface do you use most?". '
    "Question type: Single-select. The answer options were: "
    "• Option A • Option B • Option C • Option D"
)
MULTI_4_DESC = (
    '[multiple] The question was: "Which tools do you use?". '
    "Question type: Multi-select. The answer options were: "
    "• Tool 1 • Tool 2 • Tool 3 • Tool 4"
)
POLARITY_5_DESC = (
    '[single] The question was: "How helpful is the analytics tab?". '
    "Question type: Single-select. The answer options were: "
    "• Not at all helpful • Slightly helpful • Moderately helpful "
    "• Very helpful • Extremely helpful"
)


def _build_analytic_micro_panel() -> pd.DataFrame:
  """Builds the 5-persona, 3-question exact closed-form micro-panel."""
  users = ["u1", "u2", "u3", "u4", "u5"]
  rows: list[dict[str, Any]] = []
  # Q1: 5-point Likert (1..5)
  # Human: [1, 2, 3, 4, 5], Twin: [2, 2, 3, 5, 4]
  lk_labels = {
      1: "1 - Extremely dissatisfied",
      2: "2 - Dissatisfied",
      3: "3 - Neutral",
      4: "4 - Satisfied",
      5: "5 - Extremely satisfied",
  }
  y_lk = [1, 2, 3, 4, 5]
  f_lk = [2, 2, 3, 5, 4]
  for i, u in enumerate(users):
    acc = iam.compute_item_individual_accuracy(
        data_description=LIKERT_5_DESC,
        data_type="survey response",
        ground_truth_point=lk_labels[y_lk[i]],
        predicted_response_text=lk_labels[f_lk[i]],
        ground_truth_numeric=float(y_lk[i]),
        predicted_numeric=float(f_lk[i]),
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ANALYTIC",
        "data_id": f"lk_{u}",
        "data_type": "survey response",
        "data_description": LIKERT_5_DESC,
        "question_type": "likert_ordinal",
        "ground_truth_point": lk_labels[y_lk[i]],
        "ground_truth_numeric": float(y_lk[i]),
        "predicted_response_text": lk_labels[f_lk[i]],
        "predicted_numeric": float(f_lk[i]),
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  # Q2: 4-option Categorical {Option A, Option B, Option C, Option D}
  # Human: [A, A, B, C, D], Twin: [A, B, B, C, A]
  y_cat = ["Option A", "Option A", "Option B", "Option C", "Option D"]
  f_cat = ["Option A", "Option B", "Option B", "Option C", "Option A"]
  for i, u in enumerate(users):
    acc = iam.compute_item_individual_accuracy(
        data_description=CAT_4_DESC,
        data_type="survey response",
        ground_truth_point=y_cat[i],
        predicted_response_text=f_cat[i],
        ground_truth_numeric=None,
        predicted_numeric=None,
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ANALYTIC",
        "data_id": f"cat_{u}",
        "data_type": "survey response",
        "data_description": CAT_4_DESC,
        "question_type": "categorical_nominal",
        "ground_truth_point": y_cat[i],
        "ground_truth_numeric": np.nan,
        "predicted_response_text": f_cat[i],
        "predicted_numeric": np.nan,
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  # Q3: 4-option Multi-select {Tool 1, Tool 2, Tool 3, Tool 4}
  y_ms = [
      "Tool 1; Tool 2",
      "Tool 1",
      "Tool 1; Tool 2; Tool 3",
      "Tool 4",
      "Tool 1; Tool 4",
  ]
  f_ms = [
      "Tool 1; Tool 3",
      "Tool 1",
      "Tool 1; Tool 2",
      "Tool 2",
      "Tool 1; Tool 4",
  ]
  for i, u in enumerate(users):
    acc = iam.compute_item_individual_accuracy(
        data_description=MULTI_4_DESC,
        data_type="survey response",
        ground_truth_point=y_ms[i],
        predicted_response_text=f_ms[i],
        ground_truth_numeric=None,
        predicted_numeric=None,
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ANALYTIC",
        "data_id": f"ms_{u}",
        "data_type": "survey response",
        "data_description": MULTI_4_DESC,
        "question_type": "multi_select",
        "ground_truth_point": y_ms[i],
        "ground_truth_numeric": np.nan,
        "predicted_response_text": f_ms[i],
        "predicted_numeric": np.nan,
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# INVARIANT 1: Oracle Twin Invariant (Real N=150 Dataset + Synthetic)
# ----------------------------------------------------------------------------


def run_invariant_1_oracle_twin(
    rec: InvariantRecorder, fast: bool = False
) -> None:
  """Verifies Oracle Twin (y_hat == y_true) achieves 1.0 accuracy/r/RQ and 0.0 TVD/W1."""
  raw_preds = pd.DataFrame()
  raw_coded = pd.DataFrame()
  if fast:
    # Fast mode: construct Oracle Twin from synthetic micro-panel + 10-persona
    # multi-question frame with RQs covering all check types (including
    # top_k_overlap).
    micro = _build_analytic_micro_panel()
    oracle = micro.copy()
    oracle["predicted_response_text"] = oracle["ground_truth_point"]
    oracle["predicted_numeric"] = oracle["ground_truth_numeric"]
    oracle["individual_accuracy"] = [
        iam.compute_item_individual_accuracy(
            data_description=str(r.data_description),
            data_type=str(r.data_type),
            ground_truth_point=str(r.ground_truth_point),
            predicted_response_text=str(r.predicted_response_text),
            ground_truth_numeric=(
                None
                if pd.isna(r.ground_truth_numeric)
                else float(r.ground_truth_numeric)
            ),
            predicted_numeric=(
                None
                if pd.isna(r.predicted_numeric)
                else float(r.predicted_numeric)
            ),
        )
        for r in oracle.itertuples(index=False)
    ]
    scope = "Synthetic Oracle Micro-Panel (fast mode)"
  else:
    raw_preds = pd.read_parquet(REAL_PREDS_PARQUET)
    raw_coded = pd.read_csv(REAL_CODED_CSV)
    # Apply headline preparation (iteration_policy='first', drop profile
    # duplicates)
    cat = qc.propose_questions_catalog(raw_preds)
    iter_preds, _ = ep.select_iterations(raw_preds, policy="first")
    dedup_preds, _ = ep.resolve_duplicate_items(iter_preds, policy="keep_last")
    kept_preds, _ = cat.split_headline(dedup_preds, qc.HEADLINE_DROP_ROLES)
    oracle = kept_preds.copy()
    oracle["predicted_response_text"] = oracle["ground_truth_point"].astype(
        object
    )
    oracle["predicted_numeric"] = oracle["ground_truth_numeric"]
    accs = []
    for r in oracle.itertuples(index=False):
      is_closed = r.question_type in bsm.CLOSED_TYPES and not getattr(
          r, "is_dropped", False
      )
      if not is_closed:
        accs.append(np.nan)
        continue
      gt_s = "" if pd.isna(r.ground_truth_point) else str(r.ground_truth_point)
      pr_s = ""
      if not pd.isna(r.predicted_response_text):
        pr_s = str(r.predicted_response_text)
      gt_n = None
      if not pd.isna(r.ground_truth_numeric):
        gt_n = float(r.ground_truth_numeric)
      pr_n = None
      if not pd.isna(r.predicted_numeric):
        pr_n = float(r.predicted_numeric)
      accs.append(
          iam.compute_item_individual_accuracy(
              data_description=str(r.data_description),
              data_type=str(r.data_type),
              ground_truth_point=gt_s,
              predicted_response_text=pr_s,
              ground_truth_numeric=gt_n,
              predicted_numeric=pr_n,
          )
      )
    oracle["individual_accuracy"] = accs
    scope = (
        "Real N=150 Creator Panel (w1_loso_full_n150_iter1, headline closed"
        " items)"
    )

  # 1. Item accuracies by closed type
  for qtype, sub_id, label in [
      ("likert_ordinal", "INV1_01", "Oracle Likert Individual Accuracy == 1.0"),
      (
          "categorical_nominal",
          "INV1_02",
          "Oracle Categorical Top-1 Accuracy == 1.0",
      ),
      (
          "multi_select",
          "INV1_03",
          "Oracle Multi-Select Option Agreement == 1.0",
      ),
  ]:
    sub = oracle[
        (oracle["question_type"] == qtype)
        & (~oracle["is_dropped"].astype(bool))
    ]
    mean_acc = float(sub["individual_accuracy"].dropna().mean())
    rec.check_close(
        invariant_id="INV1",
        subcheck_id=sub_id,
        invariant_name=label,
        module_fn="item_accuracy_metrics.compute_item_individual_accuracy",
        dataset_scope=scope,
        expected_desc="1.0 (exact match on all rows)",
        expected_val=1.0,
        observed_val=mean_acc,
        tol=1e-12,
        notes=f"n_rows={len(sub['individual_accuracy'].dropna())}",
    )

  # 2. Within-question r and Pooled normalized r on Likert rows
  norm = bsm.likert_normalized(oracle)
  users = sorted(norm["user_id"].unique())
  full_w = np.ones((1, len(users)))
  within_r = float(
      bsm._within_question_corr_from_weights(norm, full_w, pd.Index(users))[0]
  )
  x = norm["gt_norm"] - norm["gt_norm"].mean()
  y = norm["pred_norm"] - norm["pred_norm"].mean()
  pooled_r = float(
      (x * y).sum() / math.sqrt(float((x * x).sum() * (y * y).sum()))
  )
  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_04",
      invariant_name="Oracle Within-Question Likert Pearson r == 1.0",
      module_fn="baseline_skill_metrics._within_question_corr_from_weights",
      dataset_scope=scope,
      expected_desc="1.0 (zero residual error per question)",
      expected_val=1.0,
      observed_val=within_r,
      tol=1e-12,
      notes=f"n_likert_rows={len(norm)}",
  )
  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_05",
      invariant_name="Oracle Pooled Normalized Likert Pearson r == 1.0",
      module_fn="baseline_skill_metrics.likert_normalized",
      dataset_scope=scope,
      expected_desc="1.0",
      expected_val=1.0,
      observed_val=pooled_r,
      tol=1e-12,
      notes=f"n_likert_rows={len(norm)}",
  )

  # 3. Distribution Fidelity: TVD == 0.0, 1-Wasserstein == 0.0, Multi-select MAE
  # == 0.0
  rep = dfm.run_report(
      oracle,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )
  per_q = rep["per_question"]
  tvd_vals = per_q["tvd"].dropna()
  wass_vals = per_q["wasserstein_norm"].dropna()
  ms_topk_vals = per_q["topk_overlap"].dropna()
  ms_l1_vals = per_q["selection_rate_mae"].dropna()

  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_06",
      invariant_name="Oracle Mean & Max Categorical/Likert TVD == 0.0",
      module_fn="distribution_fidelity_metrics.run_report",
      dataset_scope=scope,
      expected_desc="0.0 across all single-choice/Likert questions",
      expected_val=0.0,
      observed_val=float(tvd_vals.max()),
      tol=1e-12,
      notes=(
          f"n_questions={len(tvd_vals)}, mean_tvd={float(tvd_vals.mean()):.3e}"
      ),
  )
  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_07",
      invariant_name="Oracle Mean & Max Normalized 1-Wasserstein == 0.0",
      module_fn="distribution_fidelity_metrics.run_report",
      dataset_scope=scope,
      expected_desc="0.0 across all Likert questions",
      expected_val=0.0,
      observed_val=float(wass_vals.max()),
      tol=1e-12,
      notes=(
          f"n_likert_questions={len(wass_vals)},"
          f" mean_w1={float(wass_vals.mean()):.3e}"
      ),
  )
  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_08",
      invariant_name="Oracle Multi-Select Top-K Overlap == 1.0",
      module_fn="distribution_fidelity_metrics.run_report",
      dataset_scope=scope,
      expected_desc="1.0 across all multi-select questions",
      expected_val=1.0,
      observed_val=float(ms_topk_vals.min()),
      tol=1e-12,
      notes=f"n_multiselect_questions={len(ms_topk_vals)}",
  )
  rec.check_close(
      invariant_id="INV1",
      subcheck_id="INV1_09",
      invariant_name="Oracle Multi-Select Mean Per-Option L1 Error == 0.0",
      module_fn="distribution_fidelity_metrics.run_report",
      dataset_scope=scope,
      expected_desc="0.0 across all multi-select questions",
      expected_val=0.0,
      observed_val=float(ms_l1_vals.max()),
      tol=1e-12,
      notes=f"n_multiselect_questions={len(ms_l1_vals)}",
  )

  # 4. RQ Pass Rate == 100% and Subgroup Recovery r == 1.0
  if not fast:
    oracle_coded = raw_coded.copy()
    oracle_coded["predicted_response_text"] = oracle_coded["ground_truth_point"]
    oracle_coded["twin_not_expressed"] = oracle_coded["human_not_expressed"]
    merged_oracle = rqm.merge_coded_labels(raw_preds.copy(), oracle_coded)
    # Set Oracle predictions on all rows of merged_oracle
    merged_oracle["predicted_response_text"] = merged_oracle[
        "ground_truth_point"
    ].astype(object)
    merged_oracle["predicted_numeric"] = merged_oracle["ground_truth_numeric"]
    with open(RQ_SPECS_JSON, "r") as f:
      spec_doc = rqm.load_specs(f.read())
    seg_answers = rqm.segment_answers_from_long(pd.read_csv(GT_OPTION_S_CSV))
    rqs_df, checks_df = rqm.evaluate_specs(
        merged_oracle,
        spec_doc,
        cfg=rqm.BootstrapConfig(num_resamples=0, min_personas=5),
        segment_answers=seg_answers,
    )
    decidable_rqs = rqs_df[
        (rqs_df["status"] == "scored") & (rqs_df["human_state"] == "CONCLUSIVE")
    ]
    rq_pass_rate = float(decidable_rqs["pass"].astype(bool).mean())
    n_decidable_rqs = len(decidable_rqs)
    n_passed_rqs = int(decidable_rqs["pass"].astype(bool).sum())
    decidable_checks = checks_df[checks_df["human_state"] == "CONCLUSIVE"]
    check_pass_rate = float(decidable_checks["pass"].astype(bool).mean())
    rec.check_close(
        invariant_id="INV1",
        subcheck_id="INV1_10",
        invariant_name=(
            "Oracle RQ Decision Parity Pass Rate == 100.0% (69/69 RQs)"
        ),
        module_fn="research_question_metrics.evaluate_specs",
        dataset_scope=(
            "Real N=150 Creator Panel + creator_bcx_all_v2_coded_specv2.json"
        ),
        expected_desc="1.0 (all decidable RQs pass)",
        expected_val=1.0,
        observed_val=rq_pass_rate,
        tol=1e-12,
        notes=(
            f"passed={n_passed_rqs}/{n_decidable_rqs} RQs,"
            f" checks={int(decidable_checks['pass'].astype(bool).sum())}/{len(decidable_checks)}"
        ),
    )
    rec.check_close(
        invariant_id="INV1",
        subcheck_id="INV1_11",
        invariant_name=(
            "Oracle RQ Check-Level Pass Rate == 100.0% (All Conclusive Checks)"
        ),
        module_fn="research_question_metrics.evaluate_specs",
        dataset_scope=(
            "Real N=150 Creator Panel + creator_bcx_all_v2_coded_specv2.json"
        ),
        expected_desc="1.0 (all decidable checks pass)",
        expected_val=1.0,
        observed_val=check_pass_rate,
        tol=1e-12,
        notes=f"n_checks={len(decidable_checks)}",
    )

    # Subgroup Effect Vector Correlation r == 1.0 and Structure Correlation r ==
    # 1.0
    est = plf.estimand_frame(oracle)
    attributes = ssm.profile_attributes_from_consolidated(
        pd.read_csv(GT_FULL_CSV)
    )
    sub_rep = ssm.subgroup_report(
        oracle,
        attributes,
        estimand=est,
        cfg=plf.BootstrapConfig(num_resamples=0),
    )
    sub_all_pool = sub_rep[sub_rep["item_pool"] == "all"]
    sub_corrs = sub_all_pool[
        sub_all_pool["metric"] == "corr_subgroup_deviation"
    ]["estimate"].dropna()
    sub_maes = sub_all_pool[sub_all_pool["metric"] == "twin_mae_in_level"][
        "estimate"
    ].dropna()
    sub_r = float(sub_corrs.mean())
    sub_mae = float(sub_maes.max())
    rec.check_close(
        invariant_id="INV1",
        subcheck_id="INV1_12",
        invariant_name="Oracle Subgroup Effect Vector Correlation r == 1.0",
        module_fn="structure_subgroup_metrics.subgroup_report",
        dataset_scope=scope,
        expected_desc="1.0 (d_twin == d_human across all subgroup cells)",
        expected_val=1.0,
        observed_val=sub_r,
        tol=1e-12,
        notes=f"n_attributes={len(sub_corrs)}, max_mae={sub_mae:.3e}",
    )
    rec.check_close(
        invariant_id="INV1",
        subcheck_id="INV1_13",
        invariant_name="Oracle Subgroup Effect Mean Absolute Error == 0.0",
        module_fn="structure_subgroup_metrics.subgroup_report",
        dataset_scope=scope,
        expected_desc="0.0",
        expected_val=0.0,
        observed_val=sub_mae,
        tol=1e-12,
        notes=f"n_levels={len(sub_maes)}",
    )
    struct_stats = ssm.structure_stats(est)
    rec.check_close(
        invariant_id="INV1",
        subcheck_id="INV1_14",
        invariant_name="Oracle Inter-Item Correlation Structure r == 1.0",
        module_fn="structure_subgroup_metrics.structure_stats",
        dataset_scope=scope,
        expected_desc="1.0 (pairwise item correlations identical)",
        expected_val=1.0,
        observed_val=float(struct_stats["corr_of_item_correlations"]),
        tol=1e-12,
        notes=f"n_item_pairs={int(struct_stats['n_item_pairs'])}",
    )


# ----------------------------------------------------------------------------
# INVARIANT 2: Anti-Oracle / Adversarial Twin Invariant
# ----------------------------------------------------------------------------


def run_invariant_2_adversarial_twin(rec: InvariantRecorder) -> None:
  """Verifies Adversarial Twin hits exact lower bounds (0.0 accuracy/Jaccard/RQ, 1.0 TVD/W1)."""
  users = [f"u{i}" for i in range(1, 11)]
  rows: list[dict[str, Any]] = []
  # 1. Likert 1..5 where human is at 1 ("1 - Extremely dissatisfied") and twin
  # is at 5 ("5 - Extremely satisfied")
  for i, u in enumerate(users):
    y_val = 1 if i < 5 else 5
    f_val = 5 if i < 5 else 1
    y_txt = (
        "1 - Extremely dissatisfied"
        if y_val == 1
        else "5 - Extremely satisfied"
    )
    f_txt = (
        "5 - Extremely satisfied"
        if f_val == 5
        else "1 - Extremely dissatisfied"
    )
    acc = iam.compute_item_individual_accuracy(
        data_description=LIKERT_5_DESC,
        data_type="survey response",
        ground_truth_point=y_txt,
        predicted_response_text=f_txt,
        ground_truth_numeric=float(y_val),
        predicted_numeric=float(f_val),
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ADV",
        "data_id": f"adv_lk_{u}",
        "data_type": "survey response",
        "data_description": LIKERT_5_DESC,
        "question_type": "likert_ordinal",
        "ground_truth_point": y_txt,
        "ground_truth_numeric": float(y_val),
        "predicted_response_text": f_txt,
        "predicted_numeric": float(f_val),
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  # Second Likert question with all humans at 1 and all twins at 5 -> W1 == 1.0
  # and TVD == 1.0
  lk2_desc = LIKERT_5_DESC.replace("the Studio App", "Creator Support")
  for u in users:
    acc = iam.compute_item_individual_accuracy(
        data_description=lk2_desc,
        data_type="survey response",
        ground_truth_point="1 - Extremely dissatisfied",
        predicted_response_text="5 - Extremely satisfied",
        ground_truth_numeric=1.0,
        predicted_numeric=5.0,
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ADV",
        "data_id": f"adv_lk2_{u}",
        "data_type": "survey response",
        "data_description": lk2_desc,
        "question_type": "likert_ordinal",
        "ground_truth_point": "1 - Extremely dissatisfied",
        "ground_truth_numeric": 1.0,
        "predicted_response_text": "5 - Extremely satisfied",
        "predicted_numeric": 5.0,
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  # 2. Categorical 4-option where human is always Option A and twin is always
  # Option D
  for u in users:
    acc = iam.compute_item_individual_accuracy(
        data_description=CAT_4_DESC,
        data_type="survey response",
        ground_truth_point="Option A",
        predicted_response_text="Option D",
        ground_truth_numeric=None,
        predicted_numeric=None,
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ADV",
        "data_id": f"adv_cat_{u}",
        "data_type": "survey response",
        "data_description": CAT_4_DESC,
        "question_type": "categorical_nominal",
        "ground_truth_point": "Option A",
        "ground_truth_numeric": np.nan,
        "predicted_response_text": "Option D",
        "predicted_numeric": np.nan,
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  # 3. Multi-select 4-option where twin picks exact set complement S_twin =
  # Omega \ S_human
  for i, u in enumerate(users):
    y_txt = "Tool 1; Tool 2" if i < 7 else "Tool 1; Tool 3"
    f_txt = "Tool 3; Tool 4" if i < 7 else "Tool 2; Tool 4"
    acc = iam.compute_item_individual_accuracy(
        data_description=MULTI_4_DESC,
        data_type="survey response",
        ground_truth_point=y_txt,
        predicted_response_text=f_txt,
        ground_truth_numeric=None,
        predicted_numeric=None,
    )
    rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ADV",
        "data_id": f"adv_ms_{u}",
        "data_type": "survey response",
        "data_description": MULTI_4_DESC,
        "question_type": "multi_select",
        "ground_truth_point": y_txt,
        "ground_truth_numeric": np.nan,
        "predicted_response_text": f_txt,
        "predicted_numeric": np.nan,
        "individual_accuracy": acc,
        "is_dropped": False,
    })

  adv_df = pd.DataFrame(rows)
  scope = "Synthetic Adversarial / Anti-Oracle Panel (N=10)"

  # Check Likert opposite-extreme accuracy == 0.0
  lk_acc = float(
      adv_df[adv_df["question_type"] == "likert_ordinal"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_01",
      invariant_name="Adversarial Opposite-Extreme Likert Accuracy == 0.0",
      module_fn="item_accuracy_metrics.compute_individual_accuracy_likert",
      dataset_scope=scope,
      expected_desc="0.0 (1 - |5 - 1| / (5 - 1) = 0.0)",
      expected_val=0.0,
      observed_val=lk_acc,
      tol=1e-12,
  )

  # Check Categorical disjoint option accuracy == 0.0
  cat_acc = float(
      adv_df[adv_df["question_type"] == "categorical_nominal"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_02",
      invariant_name="Adversarial Disjoint Categorical Top-1 Accuracy == 0.0",
      module_fn="item_accuracy_metrics.compute_individual_accuracy_categorical",
      dataset_scope=scope,
      expected_desc="0.0 (0 exact matches)",
      expected_val=0.0,
      observed_val=cat_acc,
      tol=1e-12,
  )

  # Check Multi-select complement accuracy == 0.0
  ms_acc = float(
      adv_df[adv_df["question_type"] == "multi_select"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_03",
      invariant_name=(
          "Adversarial Complement Multi-Select Option Agreement == 0.0"
      ),
      module_fn="item_accuracy_metrics.compute_individual_accuracy_multiselect",
      dataset_scope=scope,
      expected_desc=(
          "0.0 (0 of K options agreed when S_twin = Omega \\ S_human)"
      ),
      expected_val=0.0,
      observed_val=ms_acc,
      tol=1e-12,
  )

  # Check Distribution Fidelity on Adversarial Panel
  rep_adv = dfm.run_report(
      adv_df,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )
  pq = rep_adv["per_question"].set_index("question_key")
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_04",
      invariant_name="Adversarial Disjoint Categorical TVD == 1.0",
      module_fn="distribution_fidelity_metrics._tvd",
      dataset_scope=scope,
      expected_desc="1.0 (0.5 * (|1 - 0| + |0 - 1|) = 1.0)",
      expected_val=1.0,
      observed_val=float(pq.loc[f"STUDY_ADV||{CAT_4_DESC}", "tvd"]),
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_05",
      invariant_name=(
          "Adversarial Opposite-Pole Likert Normalized 1-Wasserstein == 1.0"
      ),
      module_fn="distribution_fidelity_metrics._wasserstein",
      dataset_scope=scope,
      expected_desc="1.0 (all human mass at 1, all twin mass at K=5)",
      expected_val=1.0,
      observed_val=float(pq.loc[f"STUDY_ADV||{lk2_desc}", "wasserstein_norm"]),
      tol=1e-12,
  )
  # Check within-persona multi-select Jaccard disagreement on complementary
  # draws (1.0 disagreement == 0.0 Jaccard)
  _, _, jacc_dis = dfm._within_stats(
      [frozenset(["a", "b"]), frozenset(["c", "d"])], multi_select=True
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_06",
      invariant_name=(
          "Adversarial Complement Multi-Select Jaccard == 0.0 (Disagreement =="
          " 1.0)"
      ),
      module_fn="distribution_fidelity_metrics._within_stats",
      dataset_scope=scope,
      expected_desc=(
          "0.0 (1.0 - disagreement == |S_1 cap S_2| / |S_1 cup S_2| == 0.0)"
      ),
      expected_val=0.0,
      observed_val=1.0 - float(jacc_dis),
      tol=1e-12,
  )

  # Check Adversarial RQ directional checks -> 0.0 pass rate
  seg_map = {
      ("STUDY_ADV", CAT_4_DESC): pd.DataFrame({
          "user_id": users,
          "answer": ["Option A" if i < 5 else "Option B" for i in range(10)],
      })
  }
  adv_specs = [{
      "study_id": "STUDY_ADV",
      "rq_id": "RQ_ADV_1",
      "topic": "t",
      "research_question": "rq1",
      "checks": [
          {
              "type": "order",
              "stat_a": {"item": CAT_4_DESC, "options": ["Option A"]},
              "stat_b": {"item": CAT_4_DESC, "options": ["Option D"]},
          },
          {
              "type": "segment_order",
              "stat": {"item": LIKERT_5_DESC, "mean": True},
              "segment": {
                  "item": CAT_4_DESC,
                  "group_a": ["Option B"],
                  "group_b": ["Option A"],
              },
          },
          {
              "type": "diff_threshold",
              "stat_a": {"item": CAT_4_DESC, "options": ["Option A"]},
              "stat_b": {"item": CAT_4_DESC, "options": ["Option D"]},
              "threshold": 0.5,
          },
      ],
  }]
  _, checks_df = rqm.evaluate_specs(
      adv_df,
      adv_specs,
      cfg=rqm.BootstrapConfig(num_resamples=0, min_personas=5),
      segment_answers=seg_map,
  )
  rec.check_close(
      invariant_id="INV2",
      subcheck_id="INV2_07",
      invariant_name="Adversarial Directional RQ Check Pass Rate == 0.0",
      module_fn="research_question_metrics.evaluate_specs",
      dataset_scope=scope,
      expected_desc=(
          "0.0 (all inverted order/segment_order/diff_threshold checks fail)"
      ),
      expected_val=0.0,
      observed_val=float(checks_df["pass"].astype(bool).mean()),
      tol=1e-12,
      notes=f"checks_passed={int(checks_df['pass'].astype(bool).sum())}/{len(checks_df)}",
  )


# ----------------------------------------------------------------------------
# INVARIANT 3: Exact Analytic Formula Match (5-Persona Micro-Panel)
# ----------------------------------------------------------------------------


def run_invariant_3_exact_analytic_formulas(rec: InvariantRecorder) -> None:
  """Verifies exact closed-form hand-derived values on the 5-persona micro-panel."""
  micro = _build_analytic_micro_panel()
  scope = "5-Persona Exact Analytic Micro-Panel"

  # 3.1 Likert accuracy: [0.75, 1.0, 1.0, 0.75, 0.75] -> mean = 4.25 / 5 = 0.85
  lk_acc = float(
      micro[micro["question_type"] == "likert_ordinal"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_01",
      invariant_name="Analytic 5-Point Likert Mean Accuracy == 17/20 (0.85)",
      module_fn="item_accuracy_metrics.compute_individual_accuracy_likert",
      dataset_scope=scope,
      expected_desc="(0.75 + 1.0 + 1.0 + 0.75 + 0.75) / 5 = 0.85",
      expected_val=0.85,
      observed_val=lk_acc,
      tol=1e-12,
  )

  # 3.2 Categorical accuracy: [1, 0, 1, 1, 0] -> mean = 3/5 = 0.60
  cat_acc = float(
      micro[micro["question_type"] == "categorical_nominal"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_02",
      invariant_name="Analytic 4-Option Categorical Accuracy == 3/5 (0.60)",
      module_fn="item_accuracy_metrics.compute_individual_accuracy_categorical",
      dataset_scope=scope,
      expected_desc="3 / 5 = 0.60",
      expected_val=0.60,
      observed_val=cat_acc,
      tol=1e-12,
  )

  # 3.3 Multi-select option agreement: (0.50 + 1.00 + 0.75 + 0.50 + 1.00) / 5 =
  # 0.75
  ms_acc = float(
      micro[micro["question_type"] == "multi_select"][
          "individual_accuracy"
      ].mean()
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_03",
      invariant_name=(
          "Analytic 4-Option Multi-Select Option Agreement == 3/4 (0.75)"
      ),
      module_fn="item_accuracy_metrics.compute_individual_accuracy_multiselect",
      dataset_scope=scope,
      expected_desc="(2/4 + 4/4 + 3/4 + 2/4 + 4/4) / 5 = 0.75",
      expected_val=0.75,
      observed_val=ms_acc,
      tol=1e-12,
  )

  # 3.4 Distribution Fidelity on Micro-Panel:
  # - Likert TVD: p=[0.2,0.2,0.2,0.2,0.2], q=[0,0.4,0.2,0.2,0.2] -> TVD = 0.20
  # - Likert W1: P=[0.2,0.4,0.6,0.8,1.0], Q=[0,0.4,0.6,0.8,1.0] -> W1 = 0.20 / 4
  # = 0.05
  # - Categorical TVD: p=[0.4,0.2,0.2,0.2], q=[0.4,0.4,0.2,0.0] -> TVD = 0.20
  # - Multi-select Jaccard & union normalization (catches M02):
  # 1) iam.compute_individual_accuracy_multiselect(["Tool 1", "Tool 2"], ["Tool
  # 1", "Tool 3"])
  # without all_options: union is {"tool 1", "tool 2", "tool 3"} (k=3),
  # mismatches=2 -> acc = 1 - 2/3 = 1/3
  #      (if M02 uses len(s_human)=2, acc = 1 - 2/2 = 0.0 != 1/3!)
  # 2) dfm._within_stats([frozenset(["a", "b"]), frozenset(["a", "c"])],
  # multi_select=True):
  #      union=3, inter=1 -> disagreement = 1 - 1/3 = 2/3, Jaccard = 1/3
  #      (if M02 uses len(a)=2, disagreement = 1 - 1/2 = 0.5 != 2/3!)
  # - Multi-select Mean Option L1 Error: (0 + 0 + 0 + 0.20) / 4 = 0.05
  rep_micro = dfm.run_report(
      micro,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )
  pq = rep_micro["per_question"].set_index("question_key")
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_04",
      invariant_name="Analytic Likert TVD == 1/5 (0.20)",
      module_fn="distribution_fidelity_metrics._tvd",
      dataset_scope=scope,
      expected_desc="0.5 * (|0.2 - 0.0| + |0.2 - 0.4|) = 0.20",
      expected_val=0.20,
      observed_val=float(pq.loc[f"STUDY_ANALYTIC||{LIKERT_5_DESC}", "tvd"]),
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_05",
      invariant_name="Analytic Likert Normalized 1-Wasserstein == 1/20 (0.05)",
      module_fn="distribution_fidelity_metrics._wasserstein",
      dataset_scope=scope,
      expected_desc="(|0.2 - 0.0| + 0 + 0 + 0) / (5 - 1) = 0.05",
      expected_val=0.05,
      observed_val=float(
          pq.loc[f"STUDY_ANALYTIC||{LIKERT_5_DESC}", "wasserstein_norm"]
      ),
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_06",
      invariant_name="Analytic Categorical TVD == 1/5 (0.20)",
      module_fn="distribution_fidelity_metrics._tvd",
      dataset_scope=scope,
      expected_desc="0.5 * (0 + |0.2 - 0.4| + 0 + |0.2 - 0.0|) = 0.20",
      expected_val=0.20,
      observed_val=float(pq.loc[f"STUDY_ANALYTIC||{CAT_4_DESC}", "tvd"]),
      tol=1e-12,
  )
  ms_union_acc = iam.compute_individual_accuracy_multiselect(
      ["Tool 1", "Tool 2"], ["Tool 1", "Tool 3"]
  )
  _, _, within_dis = dfm._within_stats(
      [frozenset(["t1", "t2"]), frozenset(["t1", "t3"])], multi_select=True
  )
  within_jacc = 1.0 - float(within_dis)
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_07",
      invariant_name=(
          "Analytic Multi-Select Jaccard & Union Normalization == 1/3"
      ),
      module_fn=(
          "distribution_fidelity_metrics._within_stats &"
          " item_accuracy_metrics.compute_individual_accuracy_multiselect"
      ),
      dataset_scope=scope,
      expected_desc=(
          "|{t1,t2} cap {t1,t3}| / |{t1,t2} cup {t1,t3}| = 1/3 (and union acc ="
          " 1/3)"
      ),
      expected_val=2.0 / 3.0,
      observed_val=float(ms_union_acc or 0.0) + within_jacc,
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_08",
      invariant_name=(
          "Analytic Multi-Select Mean Per-Option L1 Error == 1/20 (0.05)"
      ),
      module_fn="distribution_fidelity_metrics.question_metric_arrays",
      dataset_scope=scope,
      expected_desc=(
          "(|0.8-0.8| + |0.4-0.4| + |0.2-0.2| + |0.4-0.2|) / 4 = 0.05"
      ),
      expected_val=0.05,
      observed_val=float(
          pq.loc[f"STUDY_ANALYTIC||{MULTI_4_DESC}", "selection_rate_mae"]
      ),
      tol=1e-12,
  )

  # 3.5 Post-stratification weight subset normalization check (catches M13):
  # Suppose Study A has 5 respondents u1..u5 with weights 0.4 each (sum = 2.0 !=
  # 5.0),
  # while Study B has 5 respondents u6..u10 with weights 1.6 each (so panel mean
  # weight == 1.0!).
  # Within Study A, all 5 respondents have equal weight 0.4, so re-normalizing
  # within
  # Study A's respondent subset must give the EXACT same TVD (0.20) and
  # top1_share_human (0.40)
  # as unweighted! If M13 divides by len(q.user_idx)=5 instead of w.sum()=2.0,
  # human shares sum to 0.40!
  weights_nonunit = {
      "u1": 0.4,
      "u2": 0.4,
      "u3": 0.4,
      "u4": 0.4,
      "u5": 0.4,
      "u6": 1.6,
      "u7": 1.6,
      "u8": 1.6,
      "u9": 1.6,
      "u10": 1.6,
  }
  dummy_b = micro[micro["question_type"] == "categorical_nominal"].copy()
  dummy_b["study_id"] = "STUDY_B"
  dummy_b["user_id"] = ["u6", "u7", "u8", "u9", "u10"]
  rep_w = dfm.run_report(
      pd.concat([micro, dummy_b], ignore_index=True),
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
      persona_weights=weights_nonunit,
  )
  pq_w = rep_w["per_question"].set_index("question_key")
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_09",
      invariant_name=(
          "Post-Stratification Weight Subset Normalization (Sum of Shares =="
          " 1.0)"
      ),
      module_fn="distribution_fidelity_metrics._weighted_mean",
      dataset_scope=scope,
      expected_desc=(
          "top1_share_human(Study A, w=0.4) == 0.40 and TVD == 0.20 (sum=0.60)"
      ),
      expected_val=0.60,
      observed_val=float(
          pq_w.loc[f"STUDY_ANALYTIC||{CAT_4_DESC}", "top1_share_human"]
          + pq_w.loc[f"STUDY_ANALYTIC||{CAT_4_DESC}", "tvd"]
      ),
      tol=1e-12,
  )

  # 3.6 Exact RQ Check & Aggregation Mechanics (catches M05, M06, M07, M08, M09,
  # M10, M11, M12):
  # Build a 5-persona polarity item on STUDY_ANALYTIC:
  # Human: 3 'Very helpful', 1 'Moderately helpful', 1 'Not at all helpful'
  # -> positive_share = 3/5 = 0.60, negative_share = 1/5 = 0.20
  # Twin: 3 'Extremely helpful', 1 'Moderately helpful', 1 'Slightly helpful'
  # -> positive_share = 3/5 = 0.60, negative_share = 1/5 = 0.20
  pol_rows = []
  y_pol = [
      "Very helpful",
      "Very helpful",
      "Very helpful",
      "Moderately helpful",
      "Not at all helpful",
  ]
  f_pol = [
      "Extremely helpful",
      "Extremely helpful",
      "Extremely helpful",
      "Moderately helpful",
      "Slightly helpful",
  ]
  for i, u in enumerate(["u1", "u2", "u3", "u4", "u5"]):
    pol_rows.append({
        "iteration_id": 1,
        "user_id": u,
        "study_id": "STUDY_ANALYTIC",
        "data_id": f"pol_{u}",
        "data_type": "survey response",
        "data_description": POLARITY_5_DESC,
        "question_type": "likert_ordinal",
        "ground_truth_point": y_pol[i],
        "ground_truth_numeric": float(i + 1),
        "predicted_response_text": f_pol[i],
        "predicted_numeric": float(i + 1),
        "individual_accuracy": 1.0,
        "is_dropped": False,
    })
  micro_ext = pd.concat([micro, pd.DataFrame(pol_rows)], ignore_index=True)

  # Construct RQ specs testing:
  # - Check 0: order check where human has a tie (Option B share 0.2 == Option C
  # share 0.2 -> sign 0)
  # and twin has Option B (0.4) > Option C (0.2) -> sign +1 (must FAIL; if M05
  # turns tie 0 into +1, it falsely PASSES!)
  # - Check 1: top_k_overlap k=1, min_overlap=1 on MULTI_4_DESC (Tool 1 is top-1
  # in both with share 0.80 -> passes; fails under M06 > need)
  # - Check 2: threshold check at exact boundary threshold=0.60 with op=">=" on
  # POLARITY_5_DESC positive_share=0.60 (passes; fails under M08 > thr)
  # - Check 3: multi-select option_share threshold=0.75 on Tool 1 (4/5 = 0.80 >=
  # 0.75 passes; fails under M09 where 4/9 = 0.444 < 0.75)
  # - RQ has 4 checks with min_checks_pass=3 (Check 0 fails, Checks 1,2,3 pass
  # -> 3/4 >= 3 so RQ PASSES! Fails under M11 requiring all 4 checks, and fails
  # under M12 if min_personas=5 uses <= 5!)
  analytic_specs = [{
      "study_id": "STUDY_ANALYTIC",
      "rq_id": "RQ_ANALYTIC_1",
      "topic": "analytic",
      "research_question": "Exact boundary and tie test",
      "min_checks_pass": 3,
      "checks": [
          {
              "type": "order",
              "stat_a": {"item": CAT_4_DESC, "options": ["Option B"]},
              "stat_b": {"item": CAT_4_DESC, "options": ["Option C"]},
          },
          {
              "type": "top_k_overlap",
              "item": MULTI_4_DESC,
              "k": 1,
              "min_overlap": 1,
          },
          {
              "type": "threshold",
              "stat": {
                  "item": POLARITY_5_DESC,
                  "mean": True,
                  "normalized": True,
              },
              "operator": ">=",
              "threshold": 0.55,
          },
          {
              "type": "threshold",
              "stat": {
                  "item": MULTI_4_DESC,
                  "options": ["Tool 1"],
              },
              "operator": ">=",
              "threshold": 0.75,
          },
      ],
  }]
  rq_df, chk_df = rqm.evaluate_specs(
      micro_ext,
      analytic_specs,
      cfg=rqm.BootstrapConfig(num_resamples=0, min_personas=5),
  )
  # RQ-level aggregation: status == 'scored' (n=5 >= min_personas=5) and pass ==
  # True (3/4 >= min_checks_pass=3)
  rq_row = rq_df.iloc[0]
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_14",
      invariant_name=(
          "RQ Aggregation (min_checks_pass=3 of 4) & min_personas=5 Boundary"
          " Gate"
      ),
      module_fn="research_question_metrics.required_passes & evaluate_specs",
      dataset_scope=scope,
      expected_desc="status=='scored' and pass==True -> 1.0",
      expected_val=1.0,
      observed_val=1.0
      if (rq_row["status"] == "scored" and bool(rq_row.get("pass", False)))
      else 0.0,
      tol=1e-12,
      notes=(
          f"status={rq_row['status']},"
          f" checks_passed={rq_row.get('checks_passed')}/{rq_row.get('n_checks')}"
      ),
  )
  if "check_index" in chk_df.columns and not chk_df.empty:
    chk_by_idx = chk_df.set_index("check_index")
    # Check 0 (tie in human Option B == Option C == 0.2 vs twin 0.4 > 0.2) must
    # be False (0.0)
    rec.check_close(
        invariant_id="INV3",
        subcheck_id="INV3_10",
        invariant_name=(
            "Order Check Exact Tie Handling (Human Tie 0 != Twin +1 ->"
            " Pass=False)"
        ),
        module_fn="research_question_metrics.check_conclusion (order)",
        dataset_scope=scope,
        expected_desc=(
            "0.0 (human Option B=0.2 == Option C=0.2 is tie 0, twin is +1)"
        ),
        expected_val=0.0,
        observed_val=float(bool(chk_by_idx.loc[0, "pass"])),
        tol=1e-12,
    )
    # Check 1 (top_k_overlap k=1, min_overlap=1) must be True (1.0)
    rec.check_close(
        invariant_id="INV3",
        subcheck_id="INV3_11",
        invariant_name=(
            "Top-K Overlap Boundary (len(inter) == min_overlap == 1 ->"
            " Pass=True)"
        ),
        module_fn="research_question_metrics.check_passes (top_k_overlap)",
        dataset_scope=scope,
        expected_desc=(
            "1.0 (top-1 option {'Tool 1'} matches with overlap 1 >= 1)"
        ),
        expected_val=1.0,
        observed_val=float(bool(chk_by_idx.loc[1, "pass"])),
        tol=1e-12,
    )
    # Check 2 (polarity normalized mean == 0.55 >= 0.55) must have human_value
    # == 0.55 and pass == True
    rec.check_close(
        invariant_id="INV3",
        subcheck_id="INV3_12",
        invariant_name=(
            "Polarity Normalized Mean & Exact Threshold Boundary (0.55 >= 0.55"
            " -> Pass=True)"
        ),
        module_fn=(
            "research_question_metrics.respondent_polarity & check_conclusion"
        ),
        dataset_scope=scope,
        expected_desc="human_value == 0.55 and pass == 1.0 (1.55 sum)",
        expected_val=1.55,
        observed_val=float(chk_by_idx.loc[2, "human_value"])
        + float(bool(chk_by_idx.loc[2, "pass"])),
        tol=1e-12,
    )
    # Check 3 (multi-select respondent share 4/5 = 0.80 >= 0.75) must have
    # human_value == 0.80 and pass == True
    rec.check_close(
        invariant_id="INV3",
        subcheck_id="INV3_13",
        invariant_name=(
            "Multi-Select Option Share Normalized by Respondents (4/5 = 0.80,"
            " not 4/9)"
        ),
        module_fn="research_question_metrics.StudyEvaluator.distribution",
        dataset_scope=scope,
        expected_desc="human_value == 0.80 and pass == 1.0 (1.80 sum)",
        expected_val=1.80,
        observed_val=float(chk_by_idx.loc[3, "human_value"])
        + float(bool(chk_by_idx.loc[3, "pass"])),
        tol=1e-12,
    )

  # 3.7 Deduplication keep_last invariant (catches M18):
  dup_df = pd.DataFrame([
      {
          "iteration_id": 1,
          "user_id": "u1",
          "study_id": "S1",
          "data_description": CAT_4_DESC,
          "predicted_response_text": "Option B",
      },
      {
          "iteration_id": 1,
          "user_id": "u1",
          "study_id": "S1",
          "data_description": CAT_4_DESC,
          "predicted_response_text": "Option A",
      },
  ])
  deduped, n_dup = ep.resolve_duplicate_items(dup_df, policy="keep_last")
  kept_val = str(deduped.iloc[0]["predicted_response_text"])
  rec.check_true(
      invariant_id="INV3",
      subcheck_id="INV3_15",
      invariant_name="Duplicate Item Resolution keep_last Keeps Final Retry",
      module_fn="evaluate_predictions.resolve_duplicate_items",
      dataset_scope="Synthetic Duplicate Pair",
      expected_desc="kept row == 'Option A' (last) and n_dup == 2",
      condition=(kept_val == "Option A" and n_dup == 2),
      observed_val=1.0 if (kept_val == "Option A" and n_dup == 2) else 0.0,
      expected_val=1.0,
      notes=f"kept={kept_val}, n_dup={n_dup}",
  )

  # 3.8 Exact Binomial McNemar Two-Sided p-value (catches M19):
  # For b=2, c=8 (n=10): 2 * (1 + 10 + 45) / 1024 = 112 / 1024 = 0.109375
  p_mcn = prc._mcnemar_exact(2, 8)
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_16",
      invariant_name=(
          "Exact Two-Sided Binomial McNemar p(2, 8) == 112/1024 (0.109375)"
      ),
      module_fn="paired_run_comparison_lib._mcnemar_exact",
      dataset_scope="Exact Binomial Discordant Counts (b=2, c=8)",
      expected_desc="2 * sum_{k=0..2} C(10, k) / 2^10 = 0.109375",
      expected_val=112.0 / 1024.0,
      observed_val=p_mcn,
      tol=1e-12,
  )

  # 3.9 Step-Down Holm-Bonferroni Monotonicity Invariant (catches M20):
  # Raw p-values: [0.01, 0.04, 0.03, 0.20] (m=4)
  # Sorted: 0.01 (idx 0), 0.03 (idx 2), 0.04 (idx 1), 0.20 (idx 3)
  # Multipliers [4, 3, 2, 1] -> [0.04, 0.09, 0.08, 0.20]
  # Step-down cumulative max -> [0.04, 0.09, 0.09, 0.20]
  # Restored to original index order -> [0.04, 0.09, 0.09, 0.20]
  raw_p = [0.01, 0.04, 0.03, 0.20]
  expected_holm = [0.04, 0.09, 0.09, 0.20]
  obs_holm = prc.holm_bonferroni(raw_p)
  max_holm_diff = max(abs(a - b) for a, b in zip(obs_holm, expected_holm))
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_17",
      invariant_name=(
          "Step-Down Holm-Bonferroni Monotonicity max(p_adj[i], p_adj[i-1])"
      ),
      module_fn="paired_run_comparison_lib.holm_bonferroni",
      dataset_scope="4-Comparison Multiplicity Vector [0.01, 0.04, 0.03, 0.20]",
      expected_desc=(
          "p_adj[1] == max(2*0.04, 3*0.03) == 0.09 (monotonic step-down)"
      ),
      expected_val=0.09,
      observed_val=float(obs_holm[1]),
      tol=1e-12,
      notes=f"obs_holm={obs_holm}, max_diff={max_holm_diff:.3e}",
  )

  # 3.10 Signed Segment Difference Invariant (catches M10):
  # When Segment A has share 0.20 and Segment B has share 0.70, signed diff d =
  # a - b = -0.50
  # and segment_order conclusion is -1 (and diff_threshold >= 0.25 is False).
  def _seg_dist_fn(
      unused_item: str, seg: Optional[str]
  ) -> rqm.ShareDistribution:
    share_a = 0.20 if seg == rqm.SEGMENT_A else 0.70
    return rqm.ShareDistribution(
        options=["Option A", "Option B"],
        question_type=rqm.CATEGORICAL,
        shares=np.array([share_a, 1.0 - share_a]),
        polarity=np.array([np.nan, np.nan]),
    )

  seg_sign, _ = rqm.check_conclusion(
      {"type": "segment_order", "stat": {"item": "Q", "options": ["Option A"]}},
      _seg_dist_fn,
  )
  dt_pass, dt_diff = rqm.check_conclusion(
      {
          "type": "diff_threshold",
          "segment": "seg",
          "stat": {"item": "Q", "options": ["Option A"]},
          "threshold": 0.25,
      },
      _seg_dist_fn,
  )
  rec.check_close(
      invariant_id="INV3",
      subcheck_id="INV3_18",
      invariant_name=(
          "Signed Segment Difference (a=0.20, b=0.70 -> a-b=-0.50, sign=-1,"
          " pass=False)"
      ),
      module_fn=(
          "research_question_metrics.check_conclusion (segment_order &"
          " diff_threshold)"
      ),
      dataset_scope="Segment Share Pair (seg_A=0.20, seg_B=0.70)",
      expected_desc=(
          "seg_sign == -1, seg_diff == -0.50, dt_pass == False (-1.50 sum)"
      ),
      expected_val=-1.50,
      observed_val=float(seg_sign or 0) + float(dt_diff) + float(bool(dt_pass)),
      tol=1e-12,
  )


# ----------------------------------------------------------------------------
# INVARIANT 4: Scale-Shift & Permutation Invariance
# ----------------------------------------------------------------------------


def run_invariant_4_scale_and_permutation_invariance(
    rec: InvariantRecorder,
) -> None:
  """Verifies persona permutation, option re-indexing, grouped JSON key order, and affine Likert shifts."""
  micro = _build_analytic_micro_panel()
  scope = "5-Persona Micro-Panel Under Permutations & Affine Shifts"

  # 4.1 Persona ID & Row Order Permutation Invariance
  rng = np.random.default_rng(42)
  perm_map = {
      "u1": "u_alpha",
      "u2": "u_beta",
      "u3": "u_gamma",
      "u4": "u_delta",
      "u5": "u_epsilon",
  }
  micro_perm = micro.copy()
  micro_perm["user_id"] = micro_perm["user_id"].map(perm_map)
  micro_perm = micro_perm.iloc[rng.permutation(len(micro_perm))].reset_index(
      drop=True
  )

  pq_orig = dfm.run_report(
      micro,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )["per_question"]
  pq_perm = dfm.run_report(
      micro_perm,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )["per_question"]
  merged_pq = pq_orig.merge(
      pq_perm, on=["question_key"], suffixes=("_orig", "_perm")
  )
  max_perm_diff = max(
      float(
          (merged_pq["tvd_orig"] - merged_pq["tvd_perm"]).dropna().abs().max()
      ),
      float(
          (
              merged_pq["wasserstein_norm_orig"]
              - merged_pq["wasserstein_norm_perm"]
          )
          .dropna()
          .abs()
          .max()
      ),
      float(
          (
              merged_pq["selection_rate_mae_orig"]
              - merged_pq["selection_rate_mae_perm"]
          )
          .dropna()
          .abs()
          .max()
      ),
  )
  rec.check_close(
      invariant_id="INV4",
      subcheck_id="INV4_01",
      invariant_name="Persona ID Relabeling & Row Permutation Invariance",
      module_fn="distribution_fidelity_metrics.run_report",
      dataset_scope=scope,
      expected_desc="max |metric(permuted) - metric(original)| == 0.0",
      expected_val=0.0,
      observed_val=max_perm_diff,
      tol=1e-12,
  )

  # 4.2 Categorical & Multi-Select Option List Permutation Invariance
  cat_reindexed_desc = (
      '[single] The question was: "Which surface do you use most?". '
      "Question type: Single-select. The answer options were: "
      "• Option D • Option B • Option A • Option C"
  )
  ms_reindexed_desc = (
      '[multiple] The question was: "Which tools do you use?". '
      "Question type: Multi-select. The answer options were: "
      "• Tool 4 • Tool 2 • Tool 1 • Tool 3"
  )
  micro_opt_perm = micro.copy()
  micro_opt_perm["data_description"] = micro_opt_perm[
      "data_description"
  ].replace({
      CAT_4_DESC: cat_reindexed_desc,
      MULTI_4_DESC: ms_reindexed_desc,
  })
  pq_opt = dfm.run_report(
      micro_opt_perm,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )["per_question"].set_index("question_key")
  orig_idx = pq_orig.set_index("question_key")
  opt_diff = max(
      abs(
          float(pq_opt.loc[f"STUDY_ANALYTIC||{cat_reindexed_desc}", "tvd"])
          - float(orig_idx.loc[f"STUDY_ANALYTIC||{CAT_4_DESC}", "tvd"])
      ),
      abs(
          float(
              pq_opt.loc[
                  f"STUDY_ANALYTIC||{ms_reindexed_desc}", "selection_rate_mae"
              ]
          )
          - float(
              orig_idx.loc[
                  f"STUDY_ANALYTIC||{MULTI_4_DESC}", "selection_rate_mae"
              ]
          )
      ),
  )
  rec.check_close(
      invariant_id="INV4",
      subcheck_id="INV4_02",
      invariant_name="Categorical & Multi-Select Option Permutation Invariance",
      module_fn="distribution_fidelity_metrics & item_accuracy_metrics",
      dataset_scope=scope,
      expected_desc="TVD and Multi-Select L1 unchanged under option reordering",
      expected_val=0.0,
      observed_val=opt_diff,
      tol=1e-12,
  )

  # 4.3 Positive Affine Likert Scale Shift Invariance: [1..5] -> [0..4] (y' = y
  # - 1)
  lk_0_4_desc = (
      '[single] The question was: "How satisfied are you with the Studio App on'
      ' a scale from 0 to 4?". Question type: Single-select. The answer options'
      " were: • 0 - Extremely dissatisfied • 1 - Dissatisfied • 2 - Neutral • 3"
      " - Satisfied • 4 - Extremely satisfied"
  )
  lk_sub = micro[micro["question_type"] == "likert_ordinal"].copy()
  lk_shifted = lk_sub.copy()
  lk_shifted["data_description"] = lk_0_4_desc
  lk_shifted["ground_truth_numeric"] = lk_sub["ground_truth_numeric"] - 1.0
  lk_shifted["predicted_numeric"] = lk_sub["predicted_numeric"] - 1.0
  for col in ("ground_truth_point", "predicted_response_text"):
    lk_shifted[col] = (
        lk_sub[col]
        .str.replace("1 -", "0 -")
        .str.replace("2 -", "1 -")
        .str.replace("3 -", "2 -")
        .str.replace("4 -", "3 -")
        .str.replace("5 -", "4 -")
    )
  shifted_accs = [
      iam.compute_item_individual_accuracy(
          data_description=lk_0_4_desc,
          data_type="survey response",
          ground_truth_point=str(r.ground_truth_point),
          predicted_response_text=str(r.predicted_response_text),
          ground_truth_numeric=float(r.ground_truth_numeric),
          predicted_numeric=float(r.predicted_numeric),
      )
      for r in lk_shifted.itertuples(index=False)
  ]
  pq_shift = dfm.run_report(
      lk_shifted,
      cfg=dfm.BootstrapConfig(num_resamples=0),
      fidelity_ceiling_draws=0,
      spread_twin_draws=0,
  )["per_question"]
  w1_shift = float(pq_shift.iloc[0]["wasserstein_norm"])
  w1_orig = float(
      orig_idx.loc[f"STUDY_ANALYTIC||{LIKERT_5_DESC}", "wasserstein_norm"]
  )
  norm_orig = bsm.likert_normalized(lk_sub)
  norm_shift = bsm.likert_normalized(lk_shifted)
  affine_diff = max(
      abs(
          float(np.mean([float(x or 0.0) for x in shifted_accs]))
          - float(lk_sub["individual_accuracy"].mean())
      ),
      abs(w1_shift - w1_orig),
      float(
          (
              norm_orig["gt_norm"].to_numpy() - norm_shift["gt_norm"].to_numpy()
          ).max()
      ),
      float(
          (
              norm_orig["pred_norm"].to_numpy()
              - norm_shift["pred_norm"].to_numpy()
          ).max()
      ),
  )
  rec.check_close(
      invariant_id="INV4",
      subcheck_id="INV4_03",
      invariant_name=(
          "Positive Affine Likert Scale Shift Invariance ([1..5] -> [0..4])"
      ),
      module_fn=(
          "item_accuracy_metrics & distribution_fidelity_metrics &"
          " baseline_skill_metrics"
      ),
      dataset_scope=scope,
      expected_desc=(
          "Likert accuracy, normalized W1, and [0,1] normalized values"
          " invariant"
      ),
      expected_val=0.0,
      observed_val=affine_diff,
      tol=1e-12,
  )

  # 4.4 Grouped Item Request Key-Order Permutation Invariance (catches M17):
  req_items = [
      data_record.DataRecord(
          user_id="u1",
          study_id="S1",
          data_id="item_alpha",
          data_type="survey response",
          data_description=CAT_4_DESC,
          data_point="Option A",
      ),
      data_record.DataRecord(
          user_id="u1",
          study_id="S1",
          data_id="item_beta",
          data_type="survey response",
          data_description=CAT_4_DESC,
          data_point="Option B",
      ),
  ]
  # JSON response has keys in reverse order ("item_beta" first, "item_alpha"
  # second)
  reversed_json = json.dumps({
      "item_beta": {
          "response_text": "Option B",
          "rationale": "r_beta",
      },
      "item_alpha": {
          "response_text": "Option A",
          "rationale": "r_alpha",
      },
  })
  key_map = {"item_alpha": req_items[0], "item_beta": req_items[1]}
  unpacked = gir.unpack_multi_item_response(
      reversed_json, key_map, total_prompt_chars=100
  )
  key_match = (
      unpacked[0].predicted_response_text == "Option A"
      and unpacked[1].predicted_response_text == "Option B"
  )
  rec.check_true(
      invariant_id="INV4",
      subcheck_id="INV4_04",
      invariant_name=(
          "Grouped Response Unpacker Key-Order Permutation Invariance"
      ),
      module_fn="grouped_item_requests.unpack_multi_item_response",
      dataset_scope=(
          "Permuted JSON Key Map {'item_beta': ..., 'item_alpha': ...}"
      ),
      expected_desc=(
          "unpacked[0]=='Option A' (item_alpha) and unpacked[1]=='Option B'"
          " (item_beta)"
      ),
      condition=key_match,
      observed_val=1.0 if key_match else 0.0,
      expected_val=1.0,
      notes=f"got={[u.predicted_response_text for u in unpacked]}",
  )


# ----------------------------------------------------------------------------
# INVARIANT 5: Metric Bounds & Triangle Inequalities
# ----------------------------------------------------------------------------


def run_invariant_5_bounds_and_triangle_inequalities(
    rec: InvariantRecorder,
) -> None:
  """Verifies range bounds [0,1], symmetry, triangle inequality, and W1 <= TVD across 200 random PMFs."""
  rng = np.random.default_rng(20261022)
  n_trials = 200
  max_tvd_bound_violation = 0.0
  max_w1_bound_violation = 0.0
  max_symmetry_diff = 0.0
  max_tvd_triangle_violation = 0.0
  max_w1_triangle_violation = 0.0
  max_w1_exceeds_tvd = 0.0

  for k in (2, 4, 5, 7, 10):
    p = rng.dirichlet(np.ones(k), size=n_trials)
    q = rng.dirichlet(np.ones(k), size=n_trials)
    r = rng.dirichlet(np.ones(k), size=n_trials)

    tvd_pq = dfm._tvd(p, q)
    tvd_qp = dfm._tvd(q, p)
    tvd_qr = dfm._tvd(q, r)
    tvd_pr = dfm._tvd(p, r)
    tvd_pp = dfm._tvd(p, p)

    v = np.linspace(0.0, 1.0, k)
    w1_pq = dfm._wasserstein(p, q, v)
    w1_qp = dfm._wasserstein(q, p, v)
    w1_qr = dfm._wasserstein(q, r, v)
    w1_pr = dfm._wasserstein(p, r, v)
    w1_pp = dfm._wasserstein(p, p, v)

    # Bounds [0, 1]
    max_tvd_bound_violation = max(
        max_tvd_bound_violation,
        float(np.maximum(0.0, -tvd_pq).max()),
        float(np.maximum(0.0, tvd_pq - 1.0).max()),
        float(np.abs(tvd_pp).max()),
    )
    max_w1_bound_violation = max(
        max_w1_bound_violation,
        float(np.maximum(0.0, -w1_pq).max()),
        float(np.maximum(0.0, w1_pq - 1.0).max()),
        float(np.abs(w1_pp).max()),
    )
    # Symmetry
    max_symmetry_diff = max(
        max_symmetry_diff,
        float(np.abs(tvd_pq - tvd_qp).max()),
        float(np.abs(w1_pq - w1_qp).max()),
    )
    # Triangle inequalities: d(p, r) <= d(p, q) + d(q, r)
    max_tvd_triangle_violation = max(
        max_tvd_triangle_violation,
        float(np.maximum(0.0, tvd_pr - (tvd_pq + tvd_qr)).max()),
    )
    max_w1_triangle_violation = max(
        max_w1_triangle_violation,
        float(np.maximum(0.0, w1_pr - (w1_pq + w1_qr)).max()),
    )
    # Normalized 1-Wasserstein <= TVD on [1..K]
    max_w1_exceeds_tvd = max(
        max_w1_exceeds_tvd,
        float(np.maximum(0.0, w1_pq - tvd_pq).max()),
    )

  scope = "1,000 Random Dirichlet PMF Triples Across K in {2, 4, 5, 7, 10}"
  rec.check_close(
      invariant_id="INV5",
      subcheck_id="INV5_01",
      invariant_name=(
          "TVD & Normalized 1-Wasserstein Range Bounds [0, 1] and d(p, p) == 0"
      ),
      module_fn="distribution_fidelity_metrics._tvd & _wasserstein",
      dataset_scope=scope,
      expected_desc="0 <= TVD, W1 <= 1 and d(p, p) == 0",
      expected_val=0.0,
      observed_val=max(max_tvd_bound_violation, max_w1_bound_violation),
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV5",
      subcheck_id="INV5_02",
      invariant_name="TVD & 1-Wasserstein Symmetry d(p, q) == d(q, p)",
      module_fn="distribution_fidelity_metrics._tvd & _wasserstein",
      dataset_scope=scope,
      expected_desc="max |d(p, q) - d(q, p)| == 0.0",
      expected_val=0.0,
      observed_val=max_symmetry_diff,
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV5",
      subcheck_id="INV5_03",
      invariant_name=(
          "TVD Triangle Inequality TVD(p, r) <= TVD(p, q) + TVD(q, r)"
      ),
      module_fn="distribution_fidelity_metrics._tvd",
      dataset_scope=scope,
      expected_desc="max(0, TVD(p, r) - TVD(p, q) - TVD(q, r)) == 0.0",
      expected_val=0.0,
      observed_val=max_tvd_triangle_violation,
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV5",
      subcheck_id="INV5_04",
      invariant_name=(
          "1-Wasserstein Triangle Inequality W1(p, r) <= W1(p, q) + W1(q, r)"
      ),
      module_fn="distribution_fidelity_metrics._wasserstein",
      dataset_scope=scope,
      expected_desc="max(0, W1(p, r) - W1(p, q) - W1(q, r)) == 0.0",
      expected_val=0.0,
      observed_val=max_w1_triangle_violation,
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV5",
      subcheck_id="INV5_05",
      invariant_name=(
          "Ordinal Dominance Inequality Normalized W1(p, q) <= TVD(p, q)"
      ),
      module_fn="distribution_fidelity_metrics._tvd & _wasserstein",
      dataset_scope=scope,
      expected_desc="max(0, W1_norm(p, q) - TVD(p, q)) == 0.0",
      expected_val=0.0,
      observed_val=max_w1_exceeds_tvd,
      tol=1e-12,
  )


# ----------------------------------------------------------------------------
# INVARIANT 6: Partition Disjointness & Zero-Leakage Invariant
# ----------------------------------------------------------------------------


def run_invariant_6_partition_disjointness_and_zero_leakage(
    rec: InvariantRecorder, fast: bool = False
) -> None:
  """Verifies LOSO & Chronological zero-leakage invariants."""
  # 6.1 Synthetic boundary check for LOSO (catches M14) and Chronological same-
  # day boundary (catches M15)
  syn_records = [
      data_record.DataRecord(
          user_id="u1",
          study_id="Profile",
          data_id="prof_1",
          data_type="profile attribute",
          data_description="Country of Residence",
          data_point="US",
      ),
      data_record.DataRecord(
          user_id="u1",
          study_id="S_PRIOR",
          data_id="s_prior_1",
          data_type="survey response",
          data_description=CAT_4_DESC,
          data_point="Option A",
      ),
      data_record.DataRecord(
          user_id="u1",
          study_id="S_SAME_DAY_BOUNDARY",
          data_id="s_boundary_1",
          data_type="survey response",
          data_description=CAT_4_DESC,
          data_point="Option B",
      ),
      data_record.DataRecord(
          user_id="u1",
          study_id="S_TARGET",
          data_id="s_target_1",
          data_type="survey response",
          data_description=CAT_4_DESC,
          data_point="Option C",
      ),
  ]
  loso_folds = pcvs.split_persona_records_loso(
      syn_records,
      target_studies=["S_TARGET"],
  )
  loso_fold = loso_folds[0]
  loso_ctx_records = []
  for recs in loso_fold.context_by_user.values():
    loso_ctx_records.extend(recs)
  ctx_studies_loso = {r.study_id for r in loso_ctx_records}
  ctx_ids_loso = {r.data_id for r in loso_ctx_records}
  tgt_ids_loso = {r.data_id for r in loso_fold.test_records}
  loso_leak_count = len(ctx_studies_loso & {"S_TARGET"}) + len(
      ctx_ids_loso & tgt_ids_loso
  )
  rec.check_close(
      invariant_id="INV6",
      subcheck_id="INV6_01",
      invariant_name=(
          "LOSO Partition Disjointness (Context_Studies cap {Target} == empty)"
      ),
      module_fn="persona_cross_validation_splitter.split_persona_records_loso",
      dataset_scope="Synthetic Boundary Records",
      expected_desc="0 target study records or item IDs in context",
      expected_val=0.0,
      observed_val=float(loso_leak_count),
      tol=0.0,
  )

  # Chronological boundary check: S_SAME_DAY_BOUNDARY ends 2026-05-10, S_TARGET
  # starts 2026-05-10
  tl_text = (
      "study_id,fielding_start,fielding_end,date_source,confirmed\n"
      "Profile,2026-03-01,2026-03-15,plan,true\n"
      "S_PRIOR,2026-04-01,2026-04-15,plan,true\n"
      "S_SAME_DAY_BOUNDARY,2026-05-01,2026-05-10,plan,true\n"
      "S_TARGET,2026-05-10,2026-05-20,plan,true\n"
  )
  syn_tl = stl.parse_study_timeline_text(tl_text, log_fn=lambda _: None)
  chrono_folds = pcvs.split_persona_records_chronological(
      syn_records,
      timeline=syn_tl,
      target_studies=["S_TARGET"],
  )
  chrono_fold = chrono_folds[0]
  chrono_ctx_studies = set()
  for recs in chrono_fold.context_by_user.values():
    for r in recs:
      chrono_ctx_studies.add(r.study_id)
  # S_SAME_DAY_BOUNDARY must NOT be in chrono_ctx_studies because 2026-05-10 is
  # not strictly < 2026-05-10
  same_day_leaked = 1 if "S_SAME_DAY_BOUNDARY" in chrono_ctx_studies else 0
  rec.check_close(
      invariant_id="INV6",
      subcheck_id="INV6_02",
      invariant_name=(
          "Chronological Strict Inequality Boundary (t_end == t_start Excluded)"
      ),
      module_fn=(
          "study_timeline._strictly_before &"
          " split_persona_records_chronological"
      ),
      dataset_scope=(
          "Same-Day Boundary Timeline (end=2026-05-10 vs start=2026-05-10)"
      ),
      expected_desc="0 studies with t_end == t_start admitted into context",
      expected_val=0.0,
      observed_val=float(same_day_leaked),
      tol=0.0,
      notes=f"context_studies={sorted(chrono_ctx_studies)}",
  )

  # 6.2 Prompt Formatter Zero-Leakage for no_info Baseline (catches M16):
  no_info_xml = ppf.build_persona_context_xml(
      user_id="u1",
      context_records=syn_records,
      context_level="no_info",
  )
  no_info_clean = (
      no_info_xml == ppf.NO_INFO_PERSONA_XML
      and "<firmographics>" not in no_info_xml
      and "<persona_profile>" not in no_info_xml
  )
  rec.check_true(
      invariant_id="INV6",
      subcheck_id="INV6_03",
      invariant_name=(
          "no_info Prompt Formatter Zero-Leakage (No <firmographics> or"
          " <persona_profile>)"
      ),
      module_fn="persona_prompt_formatter.build_persona_context_xml",
      dataset_scope="ContextLevel.NO_INFO with Profile & Study Records",
      expected_desc=(
          "xml == NO_INFO_PERSONA_XML and '<firmographics>' not in xml"
      ),
      condition=no_info_clean,
      observed_val=0.0 if no_info_clean else 1.0,
      expected_val=0.0,
      notes=f"xml_len={len(no_info_xml)}",
  )

  # 6.3 Full Real N=150 Creator Panel Audit across all 7 LOSO Folds and all
  # Chronological Folds
  if not fast:
    allowlist = set(
        pd.read_csv(ALLOWLIST_150_CSV)["user_id"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    panel_df = pd.read_csv(GT_OPTION_S_CSV).fillna("")
    panel_df = panel_df[
        panel_df["User"].astype(str).str.strip().isin(allowlist)
    ].copy()
    all_panel_records: list[data_record.DataRecord] = []
    for idx, r in enumerate(panel_df.itertuples(index=False)):
      uid = str(r.User).strip()
      sid = str(getattr(r, "Study_id", getattr(r, "_1", ""))).strip()
      dtype = str(getattr(r, "Data_type", getattr(r, "_2", ""))).strip()
      desc = str(getattr(r, "Data_description", getattr(r, "_3", ""))).strip()
      pt = str(getattr(r, "Data_point", getattr(r, "_4", ""))).strip()
      all_panel_records.append(
          data_record.DataRecord(
              user_id=uid,
              study_id=sid,
              data_id=f"rec_{idx}",
              data_type=dtype,
              data_description=desc,
              data_point=pt,
          )
      )
    real_tl = stl.load_study_timeline_csv(
        STUDY_TIMELINE_CSV, log_fn=lambda _: None
    )
    real_ts = stl.load_persona_response_timestamps_csv(PERSONA_TIMESTAMPS_CSV)

    # Audit all 7 LOSO folds
    real_loso_folds = pcvs.split_persona_records_loso(
        all_panel_records, persona_allowlist=allowlist
    )
    loso_total_splits = 0
    loso_violations = 0
    for fold in real_loso_folds:
      target_study = fold.target_study_id
      tgt_i = {r.data_id for r in fold.test_records}
      for uid, ctx_recs in fold.context_by_user.items():
        loso_total_splits += 1
        ctx_s = {r.study_id for r in ctx_recs}
        ctx_i = {r.data_id for r in ctx_recs}
        if (target_study in ctx_s) or (ctx_i & tgt_i):
          loso_violations += 1

    rec.check_close(
        invariant_id="INV6",
        subcheck_id="INV6_04",
        invariant_name=(
            "Real N=150 All 7 LOSO Folds Partition Disjointness (0 Violations)"
        ),
        module_fn=(
            "persona_cross_validation_splitter.split_persona_records_loso"
        ),
        dataset_scope=(
            f"Real N=150 Panel Across All {len(real_loso_folds)} Studies"
            f" ({loso_total_splits} persona-study splits)"
        ),
        expected_desc=(
            "0 context/target study or item overlaps across all 7 LOSO folds"
        ),
        expected_val=0.0,
        observed_val=float(loso_violations),
        tol=0.0,
        notes=(
            f"studies={len(real_loso_folds)},"
            f" splits_checked={loso_total_splits}"
        ),
    )

    # Audit all Chronological folds (per_persona ordering)
    rule_pp = stl.ChronologyRule(
        real_tl, stl.ChronologicalOrdering.PER_PERSONA, real_ts
    )
    real_chrono_folds = pcvs.split_persona_records_chronological(
        all_panel_records,
        timeline=real_tl,
        chronology=rule_pp,
        persona_allowlist=allowlist,
    )
    chrono_total_splits = 0
    chrono_violations = 0
    chrono_folds_with_prior_study = 0
    for fold in real_chrono_folds:
      target_study = fold.target_study_id
      had_prior = False
      for uid, ctx_recs in fold.context_by_user.items():
        chrono_total_splits += 1
        for r in ctx_recs:
          if r.is_study_item:
            had_prior = True
          if not rule_pp.context_precedes_target(uid, r.study_id, target_study):
            chrono_violations += 1
      if had_prior:
        chrono_folds_with_prior_study += 1

    rec.check_close(
        invariant_id="INV6",
        subcheck_id="INV6_05",
        invariant_name=(
            "Real N=150 All Chronological Folds Strict Precedence (0"
            " Future/Concurrent Leaks)"
        ),
        module_fn="persona_cross_validation_splitter.split_persona_records_chronological",
        dataset_scope=(
            f"Real N=150 Panel ({chrono_folds_with_prior_study} folds with"
            f" prior study context, {chrono_total_splits} splits)"
        ),
        expected_desc=(
            "0 context records failing strict temporal precedence t_end <"
            " t_start"
        ),
        expected_val=0.0,
        observed_val=float(chrono_violations),
        tol=0.0,
        notes=(
            f"folds={len(real_chrono_folds)},"
            f" folds_with_prior_study={chrono_folds_with_prior_study},"
            f" splits_checked={chrono_total_splits}"
        ),
    )


# ----------------------------------------------------------------------------
# INVARIANT 7: PPI++ Reduction to Classical Mean When lambda_hat = 0
# ----------------------------------------------------------------------------


def run_invariant_7_ppi_reduction(rec: InvariantRecorder) -> None:
  """Verifies PPI++ reduces identically to classical mean & t-interval when lambda_hat = 0."""
  rng = np.random.default_rng(12345)
  y_lab = rng.normal(loc=0.65, scale=0.18, size=25)
  # Case 7a: Constant twin predictions -> Var(f) == 0 -> lambda_hat == 0.0
  f_lab_const = np.full_like(y_lab, 0.50)
  f_unl_const = np.full(125, 0.50)
  est_ppi, lo_ppi, hi_ppi, lam_const = ppi.ppi_mean(
      y_lab, f_lab_const, f_unl_const, alpha=0.05
  )
  est_cls, lo_cls, hi_cls = ppi._classical(y_lab, alpha=0.05)

  rec.check_close(
      invariant_id="INV7",
      subcheck_id="INV7_01",
      invariant_name=(
          "PPI++ Zero-Signal Twin (Var(f)=0) Gives lambda_hat == 0.0"
      ),
      module_fn="prediction_powered_inference.ppi_mean",
      dataset_scope="n=25 Labeled, N_u=125 Unlabeled, Constant Twin f=0.50",
      expected_desc="lambda_hat == 0.0",
      expected_val=0.0,
      observed_val=lam_const,
      tol=1e-12,
  )
  rec.check_close(
      invariant_id="INV7",
      subcheck_id="INV7_02",
      invariant_name=(
          "PPI++ Zero-Signal Estimate & CI Identical to Classical Human Mean"
      ),
      module_fn="prediction_powered_inference.ppi_mean vs _classical",
      dataset_scope="n=25 Labeled, N_u=125 Unlabeled, Constant Twin f=0.50",
      expected_desc=(
          "max(|est_ppi - est_cls|, |lo_ppi - lo_cls|, |hi_ppi - hi_cls|)"
          " == 0.0"
      ),
      expected_val=0.0,
      observed_val=max(
          abs(est_ppi - est_cls), abs(lo_ppi - lo_cls), abs(hi_ppi - hi_cls)
      ),
      tol=1e-12,
      notes=f"est_ppi={est_ppi:.6f}, ci=[{lo_ppi:.6f}, {hi_ppi:.6f}]",
  )

  # Case 7b: Orthogonal / zero-covariance non-constant twin -> Cov_L(y, f) == 0
  # -> lambda_hat == 0.0
  y_orth = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 0.0, 1.0, 2.0])
  f_orth = np.array([1.0, -2.0, 2.0, -2.0, 1.0, 1.0, -2.0, 2.0, -2.0, 1.0])
  # Verify sample covariance is exactly 0.0: sum(y_orth * f_orth) = 2*(-2 + 2 +
  # 0 - 2 + 2) = 0
  f_unl_orth = rng.normal(size=100)
  est_ppi_o, lo_ppi_o, hi_ppi_o, lam_orth = ppi.ppi_mean(
      y_orth, f_orth, f_unl_orth, alpha=0.05
  )
  est_cls_o, lo_cls_o, hi_cls_o = ppi._classical(y_orth, alpha=0.05)
  rec.check_close(
      invariant_id="INV7",
      subcheck_id="INV7_03",
      invariant_name=(
          "PPI++ Zero-Covariance Non-Constant Twin (Cov(y,f)=0) Matches"
          " Classical Exactly"
      ),
      module_fn="prediction_powered_inference.ppi_mean",
      dataset_scope="n=10 Orthogonal Labeled Vectors (Cov_L(y, f) == 0.0)",
      expected_desc=(
          "lambda_hat == 0.0 and CI matches classical t-interval to 1e-12"
      ),
      expected_val=0.0,
      observed_val=max(
          abs(lam_orth),
          abs(est_ppi_o - est_cls_o),
          abs(lo_ppi_o - lo_cls_o),
          abs(hi_ppi_o - hi_cls_o),
      ),
      tol=1e-12,
  )

  # Case 7c: Anti-correlated twin (f = -y) clips lambda_hat to 0.0 (never
  # inflates variance)
  f_anti = -y_lab
  f_unl_anti = -rng.normal(loc=0.65, scale=0.18, size=125)
  _, lo_ppi_a, hi_ppi_a, lam_anti = ppi.ppi_mean(
      y_lab, f_anti, f_unl_anti, alpha=0.05
  )
  rec.check_close(
      invariant_id="INV7",
      subcheck_id="INV7_04",
      invariant_name=(
          "PPI++ Anti-Correlated Twin (Cov(y,f)<0) Clips lambda_hat to 0.0"
      ),
      module_fn="prediction_powered_inference.ppi_mean",
      dataset_scope="n=25 Labeled with f = -y",
      expected_desc=(
          "lambda_hat clipped to 0.0 and CI width == classical CI width"
      ),
      expected_val=0.0,
      observed_val=max(
          abs(lam_anti),
          abs((hi_ppi_a - lo_ppi_a) - (hi_cls - lo_cls)),
      ),
      tol=1e-12,
  )

  # Case 7d: Oracle Twin (f == y) with N_u = 10,000 achieves strict CI width
  # reduction
  y_full = rng.normal(loc=0.50, scale=0.20, size=10025)
  y_l = y_full[:25]
  f_l = y_l.copy()
  f_u = y_full[25:].copy()
  _, lo_p_perf, hi_p_perf, lam_perf = ppi.ppi_mean(y_l, f_l, f_u, alpha=0.05)
  _, lo_c_perf, hi_c_perf = ppi._classical(y_l, alpha=0.05)
  width_ratio = (hi_p_perf - lo_p_perf) / (hi_c_perf - lo_c_perf)
  rec.check_true(
      invariant_id="INV7",
      subcheck_id="INV7_05",
      invariant_name=(
          "PPI++ Perfect Twin (f == y, N_u >> n) Shrinks CI Width Towards 0"
      ),
      module_fn="prediction_powered_inference.ppi_mean",
      dataset_scope="n=25 Labeled, N_u=10,000 Unlabeled, f == y",
      expected_desc="lambda_hat > 0.99 and width_ppi / width_classical < 0.05",
      condition=(lam_perf > 0.99 and width_ratio < 0.05),
      observed_val=width_ratio,
      expected_val=0.0,
      max_abs_diff=max(0.0, width_ratio - 0.05),
      tol=0.0,
      notes=f"lambda_hat={lam_perf:.6f}, width_ratio={width_ratio:.6f}",
  )


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--fast",
      action="store_true",
      help="Run fast in-memory invariant checks (for mutation testing).",
  )
  parser.add_argument(
      "--out_csv",
      default=os.path.join(HERE, "invariant_results.csv"),
      help="Output CSV path (written only when not --fast).",
  )
  parser.add_argument(
      "--out_json",
      default=os.path.join(HERE, "invariant_summary.json"),
      help="Output JSON summary path (written only when not --fast).",
  )
  args = parser.parse_args()

  rec = InvariantRecorder()
  run_invariant_1_oracle_twin(rec, fast=args.fast)
  run_invariant_2_adversarial_twin(rec)
  run_invariant_3_exact_analytic_formulas(rec)
  run_invariant_4_scale_and_permutation_invariance(rec)
  run_invariant_5_bounds_and_triangle_inequalities(rec)
  run_invariant_6_partition_disjointness_and_zero_leakage(rec, fast=args.fast)
  run_invariant_7_ppi_reduction(rec)

  df = pd.DataFrame(rec.rows)
  if not args.fast:
    df.to_csv(args.out_csv, index=False)
    summary = {
        "total_subchecks": len(df),
        "passed_subchecks": int((df["Status"] == "PASS").sum()),
        "failed_subchecks": int((df["Status"] == "FAIL").sum()),
        "all_passed": len(rec.failures) == 0,
        "by_invariant": {
            inv_id: {
                "n_subchecks": len(g),
                "n_passed": int((g["Status"] == "PASS").sum()),
                "max_abs_diff": float(g["Max_Abs_Diff"].max()),
                "status": "PASS" if (g["Status"] == "PASS").all() else "FAIL",
            }
            for inv_id, g in df.groupby("Invariant_ID", sort=True)
        },
    }
    with open(args.out_json, "w") as f:
      json.dump(summary, f, indent=2)
    print(
        f"Wrote {args.out_csv} ({len(df)} subchecks:"
        f" {summary['passed_subchecks']} PASS, {summary['failed_subchecks']}"
        " FAIL)"
    )

  if rec.failures:
    for msg in rec.failures:
      print("INVARIANT FAILURE:", msg, file=sys.stderr)
    return 1
  return 0


class ClosedFormInvariantsTest(absltest.TestCase):

  def test_all_closed_form_invariants(self):
    rec = InvariantRecorder()
    run_invariant_1_oracle_twin(rec, fast=True)
    run_invariant_2_adversarial_twin(rec)
    run_invariant_3_exact_analytic_formulas(rec)
    run_invariant_4_scale_and_permutation_invariance(rec)
    run_invariant_5_bounds_and_triangle_inequalities(rec)
    run_invariant_6_partition_disjointness_and_zero_leakage(rec, fast=True)
    run_invariant_7_ppi_reduction(rec)
    self.assertEmpty(rec.failures, "\n".join(rec.failures))


if __name__ == "__main__":
  if "--fast" in sys.argv or "--out_csv" in sys.argv:
    sys.exit(main())
  absltest.main()
