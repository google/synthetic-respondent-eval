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
"""Tests for scorecard writer (report.py)."""

from __future__ import annotations

import math

import pandas as pd

from synthetic_respondent_eval import report


def test_write_scorecard_preregistered_and_sections(tmp_path):
  metrics_df = pd.DataFrame([
      {
          "metric": "crowd_fidelity",
          "question_type": "all_closed",
          "bucket": "headline",
          "estimate": 0.81234,
          "ci_low": 0.7511,
          "ci_high": 0.8739,
          "n_items": 5,
          "n_rows": 200,
          "n_personas": 40,
      },
      {
          "metric": "persona_lift",
          "question_type": "all_closed",
          "bucket": "headline",
          "estimate": 4.5,
          "ci_low": 1.2,
          "ci_high": 7.8,
          "n_items": 5,
          "n_rows": 200,
          "n_personas": 40,
      },
  ])
  ag_df = pd.DataFrame([
      {
          "study_id": "ALL",
          "rq_id": "ALL",
          "coded_variable": "ALL",
          "multi": False,
          "n_pairs": 40,
          "n_pairs_informative": 32,
          "raw_agreement": 0.85,
          "cohens_kappa": 0.72,
          "kappa_excl_both_ne": 0.70,
          "mean_jaccard": math.nan,
          "coder_kappa": math.nan,
      }
  ])
  parity_summary = {
      "raw_parity": 0.9,
      "normalized_parity": 0.95,
      "stakes_weighted_parity": 0.92,
      "n_rqs_scored": 10,
      "n_rqs_inconclusive": 2,
      "n_rqs_not_scored": 1,
      "n_rqs_error": 1,
  }
  forecast_summary = {
      "raw_parity": 0.6,
      "normalized_parity": 0.63,
      "normalized_pass_rate": 0.58,
  }

  out = report.write_scorecard(
      tmp_path,
      metrics=metrics_df,
      parity_summary=parity_summary,
      coding_agreement=ag_df,
      forecast_summary=forecast_summary,
      preregistered=True,
      notes=["Small test note."],
  )
  text = out.read_text(encoding="utf-8")
  lines = text.splitlines()
  assert lines[0] == "Pre-registered: yes"
  assert "crowd_fidelity" in text
  assert "81.2%" in text
  assert "[75.1%, 87.4%]" in text
  assert "450.0 pp" in text
  assert "open_ended_agreement (cohens_kappa)" in text
  assert "decision_raw_parity" in text
  assert "| 10/-/- |" in text
  assert "forecast_raw_parity" in text
  assert "n_rqs_inconclusive: 2" in text
  assert "n_rqs_not_scored: 1" in text
  assert "n_rqs_error: 1" in text
  assert "Small test note." in text


def test_write_scorecard_not_preregistered_empty(tmp_path):
  out = report.write_scorecard(
      tmp_path,
      metrics=None,
      parity_summary=None,
      coding_agreement=None,
      forecast_summary=None,
      preregistered=False,
  )
  lines = out.read_text(encoding="utf-8").splitlines()
  assert lines[0] == "NOT PRE-REGISTERED"
  assert "No metrics available." in "\n".join(lines)
