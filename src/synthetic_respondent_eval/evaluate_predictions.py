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

"""Unified offline evaluation pipeline for Digital Twins predictions.

Decouples evaluation from inference (`run_pipeline --pipeline_stage=inference`)
so that item-level skill, distributional fidelity, slice metrics, 3-state
and research-question grading (with an optional Zero-Shot baseline arm) can
be recomputed in seconds from persisted `all_predictions.parquet` or
`iter_NNN/predictions.jsonl` without re-running model inference.

Usage:
  synthetic-respondent-eval \\
    --run_dir=./data/runs/<exp> \\
    --profile_csv=./data/creator_full_panel_consolidated_data.csv \\
    --rq_specs_json=./data/rq_specs/all_studies_rq_specs.json \\
    --zero_shot_run_dir=./data/runs/<no_info_exp> \\
    --output_dir=./data/eval_runs/<exp>
"""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import hashlib
import json
import os
from typing import Any, Optional
import warnings

from absl import app
from absl import flags
import numpy as np
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import bootstrap_intervals
from synthetic_respondent_eval import distribution_fidelity_metrics as dfm
from synthetic_respondent_eval import prediction_persistence
from synthetic_respondent_eval import prev_study_marginals_baseline as psm
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import research_question_metrics as rqm
from synthetic_respondent_eval import slice_metrics as sm
from synthetic_respondent_eval import stance_coder
from synthetic_respondent_eval import structure_subgroup_metrics
from synthetic_respondent_eval import study_timeline
from synthetic_respondent_eval import _io as gfile

# Analyses selectable via --analyses. `catalog` controls writing the catalog
# CSV, the locked-spec manifest and the ledger (the catalog itself is always
# built because every other analysis filters on it); `kappa` is the
# stance-coder Cohen's kappa table; `prev_marginals` is opt-in.
ANALYSIS_CATALOG = "catalog"
ANALYSIS_SKILL = "skill"
ANALYSIS_FIDELITY = "fidelity"
ANALYSIS_SLICES = "slices"
ANALYSIS_RQ = "rq"
ANALYSIS_KAPPA = "kappa"
ANALYSIS_PREV_MARGINALS = "prev_marginals"
DEFAULT_ANALYSES: tuple[str, ...] = (
    ANALYSIS_CATALOG,
    ANALYSIS_SKILL,
    ANALYSIS_FIDELITY,
    ANALYSIS_SLICES,
    ANALYSIS_RQ,
    ANALYSIS_KAPPA,
)
ALL_ANALYSES: tuple[str, ...] = (
    *DEFAULT_ANALYSES,
    ANALYSIS_PREV_MARGINALS,
)

# `not_scored_reason` of RQs whose checks read a headline-dropped
# (profile-duplicate) item.
PROFILE_DUPLICATE_NOT_SCORED_REASON = "profile_duplicate_item"

# --iteration_policy values.
ITERATION_POLICY_FIRST = "first"
ITERATION_POLICY_POOLED = "pooled"
ITERATION_POLICIES = (ITERATION_POLICY_FIRST, ITERATION_POLICY_POOLED)

# --duplicate_item_policy values.
DUPLICATE_POLICY_KEEP_ALL = "keep_all"
DUPLICATE_POLICY_KEEP_LAST = "keep_last"
DUPLICATE_POLICY_DROP_ALL = "drop_all"
DUPLICATE_POLICIES = (
    DUPLICATE_POLICY_KEEP_ALL,
    DUPLICATE_POLICY_KEEP_LAST,
    DUPLICATE_POLICY_DROP_ALL,
)
_ITEM_KEY = ("iteration_id", "user_id", "study_id", "data_description")

_RUN_DIR = flags.DEFINE_string(
    "run_dir",
    "",
    "Run directory containing all_predictions.parquet or"
    " iter_*/predictions.jsonl.",
)
_PREDICTIONS_PARQUET = flags.DEFINE_string(
    "predictions_parquet",
    "",
    "Explicit path to all_predictions.parquet (overrides --run_dir).",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir",
    "",
    "Directory for evaluation outputs (defaults to <run_dir>/eval).",
)
_PROFILE_CSV = flags.DEFINE_string(
    "profile_csv",
    "",
    "Optional consolidated long-format human data CSV (User, Study id, Data"
    " type, Data description, Data point) for study counts, segments, and RQ"
    " segment filters.",
)
_QUESTIONS_CATALOG_CSV = flags.DEFINE_string(
    "questions_catalog_csv",
    "",
    "Optional questions_catalog.csv path; if omitted, proposes one from the"
    " predictions DataFrame and writes questions_catalog.csv to --output_dir.",
)
_RQ_SPECS_JSON = flags.DEFINE_string(
    "rq_specs_json",
    "",
    "Optional path to RQ specs JSON (all_studies_rq_specs.json).",
)
_CODING_SPEC_JSON = flags.DEFINE_string(
    "coding_spec_json",
    "",
    "Optional path to stance-coding spec JSON (hashed into eval_manifest.json"
    " and checked on spec_lock when provided).",
)
_CODED_LABELS_CSV = flags.DEFINE_list(
    "coded_labels_csv",
    [],
    "Optional comma-separated coded_labels.csv files from :stance_coder for"
    " the twin run (RQ-level grading only).",
)
_ZERO_SHOT_CODED_LABELS_CSV = flags.DEFINE_list(
    "zero_shot_coded_labels_csv",
    [],
    "Optional comma-separated coded_labels.csv files from :stance_coder run on"
    " the Zero-Shot (no_info) predictions.",
)
_ZERO_SHOT_RUN_DIR = flags.DEFINE_string(
    "zero_shot_run_dir",
    "",
    "Optional run directory of the Zero-Shot (no_info) twin baseline (adds"
    " zero_shot_baseline_skill.csv under `skill` and Zero-Shot RQ parity"
    " columns under `rq`).",
)
_ZERO_SHOT_PREDICTIONS_PARQUET = flags.DEFINE_string(
    "zero_shot_predictions_parquet",
    "",
    "Optional all_predictions.parquet of the Zero-Shot (no_info) baseline.",
)
_CONCL_THRESHOLD = flags.DEFINE_float(
    "conclusive_threshold",
    0.0,
    "Bootstrap stability threshold tau for 3-state conclusive calls (default"
    " 0.0 uses direct point-estimate grading per"
    " the evaluation spec).",
)
_NUM_RESAMPLES = flags.DEFINE_integer(
    "num_resamples", 500, "Persona-cluster bootstrap resamples."
)
_SEED = flags.DEFINE_integer("seed", 0, "Random seed for bootstrap resampling.")
_MIN_RQ_PERSONAS = flags.DEFINE_integer(
    "min_rq_personas",
    0,
    "RQs whose smallest check has fewer paired personas than this are reported"
    " as not_scored (insufficient_personas) instead of graded. 0 disables.",
)
_LEDGER_JSONL = flags.DEFINE_string(
    "ledger_jsonl",
    "",
    "Optional path to external append-only eval_run_ledger.jsonl for tracking"
    " spec hashes and pre-registration lock timestamps.",
)
_ENFORCE_SPEC_LOCK = flags.DEFINE_bool(
    "enforce_spec_lock",
    False,
    "If true, fail evaluation runs when the ledger has no prior `spec_lock`"
    " entry matching the current catalog and RQ specs or when post-evaluation"
    " spec modifications are detected.",
)
_ANALYSES = flags.DEFINE_list(
    "analyses",
    list(DEFAULT_ANALYSES),
    f"Comma-separated subset of {ALL_ANALYSES} to run (default:"
    f" {DEFAULT_ANALYSES}). Skipped analyses leave their output files unwritten"
    " and their result frames empty.",
)
_DISTRIBUTION_REFERENCE_CSV = flags.DEFINE_string(
    "distribution_reference_csv",
    "",
    "Optional consolidated full-panel CSV (User, Study id, Data type, Data"
    " description, Data point), e.g. the N=329 panel: adds *_fixed_ref crowd /"
    " spread fidelity against that fixed reference. Keep it off Piper.",
)
_PERSONA_WEIGHTS_CSV = flags.DEFINE_string(
    "persona_weights_csv",
    "",
    "Optional per-persona weights CSV (User or user_id, weight), e.g."
    " w1_specs/poststrat_weights.csv; applied to the distribution-fidelity"
    " metrics.",
)
_SLICE_MIN_PERSONAS = flags.DEFINE_integer(
    "slice_min_personas",
    10,
    "Attribute-slice levels with fewer held-out personas are pooled as"
    " 'other' (market / tier / vertical slices need --profile_csv).",
)
_ITEM_ORDER_CSV = flags.DEFINE_string(
    "item_order_csv",
    "",
    "Optional item-order CSV (study_id, question_key, survey_position, source)"
    " for persona lift by sequence position under `skill`.",
)
_FIDELITY_FIGURE_WORST_N = flags.DEFINE_integer(
    "fidelity_figure_worst_n",
    0,
    "Number of panels in the worst-TVD figure under `fidelity` (0 = none).",
)
_RQ_SELF_CHECK = flags.DEFINE_bool(
    "rq_self_check",
    False,
    "Replace twin answers with human answers when grading `rq` (writes"
    " *_self_check.csv sanity check outputs).",
)
_RQ_OUTPUT_DIR = flags.DEFINE_string(
    "rq_output_dir",
    "",
    "Optional explicit directory for `rq_level_{summary,rqs,checks}.csv`"
    " outputs (defaults to <output_dir>/rq_level).",
)
_HEADLINE_DROP_ROLES = flags.DEFINE_list(
    "headline_drop_roles",
    list(questions_catalog.HEADLINE_DROP_ROLES),
    "Catalog question roles kept out of headline metrics and reported as a"
    " separate bucket (default: profile_duplicate_target). Pass an empty"
    " value to reproduce the old pooled numbers.",
)
_ITERATION_POLICY = flags.DEFINE_enum(
    "iteration_policy",
    ITERATION_POLICY_FIRST,
    ITERATION_POLICIES,
    "How Monte Carlo iterations enter the report. 'first' (default) scores a"
    " single draw (the lowest iteration_id, or --iteration_ids) so a table row"
    " is never a hidden ensemble; 'pooled' pools every iteration (persona-mass"
    " averaging = an ensemble of draws) and labels the outputs"
    " `ensemble_pooled_<n>` in evaluation_summary.json.",
)
_ITERATION_IDS = flags.DEFINE_list(
    "iteration_ids",
    [],
    "Optional explicit iteration_id(s) to score (overrides"
    " --iteration_policy=first). More than one id is pooled and labelled as an"
    " ensemble.",
)
_HUMAN_CEILING_REF_CSV = flags.DEFINE_string(
    "human_ceiling_ref_csv",
    "",
    "Optional rq_level_rqs.csv of the cohort's reference run. Its per-RQ"
    " human_ceiling replaces this arm's own bootstrap ceiling so every arm of"
    " one cohort and RQ set shares one normalized-parity denominator.",
)
_HUMAN_CODED_LABELS_REF_CSV = flags.DEFINE_list(
    "human_coded_labels_ref_csv",
    [],
    "Optional coded_labels.csv file(s) of the cohort's reference run whose"
    " HUMAN codes replace this arm's human codes (twin codes untouched), so"
    " LLM re-coding noise cannot change the human verdict between arms.",
)
_DUPLICATE_ITEM_POLICY = flags.DEFINE_enum(
    "duplicate_item_policy",
    DUPLICATE_POLICY_KEEP_ALL,
    DUPLICATE_POLICIES,
    "Repeated (iteration, persona, study, question) rows, e.g. two survey"
    " waves of one persona stored under one study id (merchant bfcfab38):"
    " 'keep_all' (default, warns), 'keep_last' (latest data_id, i.e. the"
    " later wave) or 'drop_all'.",
)
_DISTRIBUTION_TWIN_MASS = flags.DEFINE_enum(
    "distribution_twin_mass",
    "sample",
    ["sample", "expected"],
    "Twin mass in the distribution-fidelity report: 'sample' (decoded"
    " answers, default) or 'expected' (each persona's smoothed V2"
    " predicted_distribution, i.e. the 'V2 expected' mode; other analyses"
    " still score the decoded answers).",
)
# `prev_marginals` flags:
_STUDY_TIMELINE_CSV = flags.DEFINE_string(
    "study_timeline_csv",
    "",
    "Study timeline CSV for `--analyses=prev_marginals` chronological rule.",
)
_PERSONA_RESPONSE_TIMESTAMPS_CSV = flags.DEFINE_string(
    "persona_response_timestamps_csv",
    "",
    "Per-persona response timestamps CSV for `prev_marginals` per_persona"
    " mode.",
)
_CHRONOLOGICAL_ORDERING = flags.DEFINE_enum(
    "chronological_ordering",
    "per_persona",
    ["per_persona", "study_window"],
    "ChronologyRule ordering for `--analyses=prev_marginals`.",
)
_PREV_CONTEXT_RULE = flags.DEFINE_enum(
    "prev_context_rule",
    "chronological",
    ["chronological", "all_other"],
    "Eligible context rule for `--analyses=prev_marginals`.",
)


def assert_safe_output_dir(output_dir: str) -> None:
  """Raises ValueError if output_dir points inside a protected source tree."""
  if not output_dir:
    return
  norm = os.path.abspath(output_dir)
  test_tmpdir = os.environ.get("TEST_TMPDIR", "")
  if test_tmpdir and norm.startswith(os.path.abspath(test_tmpdir)):
    return
  if "/src_repo/tmp/" in norm:
    return
  if "/.git/" in norm or norm.endswith("/.git"):
    raise ValueError(
        f"Refusing to write evaluation artifacts inside a git directory: {output_dir!r}."
    )

def _sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
  raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
  return _sha256_bytes(raw)


def _sha256_dataframe(df: Optional[pd.DataFrame]) -> str:
  if df is None or df.empty:
    return _sha256_bytes(b"")
  cols = sorted(df.columns)
  csv_bytes = df[cols].to_csv(index=False).encode("utf-8")
  return _sha256_bytes(csv_bytes)


def write_locked_spec_manifest_and_ledger(
    output_dir: str,
    *,
    catalog_df: pd.DataFrame,
    rq_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    coded_labels_dfs: Sequence[pd.DataFrame] = (),
    predictions: Optional[pd.DataFrame] = None,
    ledger_jsonl_path: str = "",
    rq_self_check: bool = False,
    predictions_parquet_path: str = "",
    catalog_only: bool = False,
    enforce_spec_lock: bool = False,
    coding_spec_sha256: str = "",
) -> dict[str, Any]:
  """Writes `00_locked_specs/eval_manifest.json` and updates the append-only ledger."""
  catalog_hash = _sha256_dataframe(catalog_df)
  rq_specs_hash = _sha256_json(list(rq_specs) if rq_specs else [])
  coded_hash = _sha256_json([_sha256_dataframe(df) for df in coded_labels_dfs])
  combined_payload: dict[str, str] = {
      "catalog_sha256": catalog_hash,
      "rq_specs_sha256": rq_specs_hash,
      "coded_labels_sha256": coded_hash,
  }
  if coding_spec_sha256:
    combined_payload["coding_spec_sha256"] = coding_spec_sha256
  combined_spec_hash = _sha256_json(combined_payload)
  predictions_hash = _sha256_dataframe(
      predictions[
          ["user_id", "study_id", "data_description", "predicted_response_text"]
      ]
      if predictions is not None
      and {
          "user_id",
          "study_id",
          "data_description",
          "predicted_response_text",
      }.issubset(predictions.columns)
      else predictions
  )
  now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

  existing_entries: list[dict[str, Any]] = []
  if ledger_jsonl_path and gfile.Exists(ledger_jsonl_path):
    with gfile.GFile(ledger_jsonl_path, "r") as f:
      for line in f:
        line = line.strip()
        if line:
          try:
            existing_entries.append(json.loads(line))
          except json.JSONDecodeError:
            continue

  if rq_self_check:
    event_type = "spec_lock"
  elif catalog_only:
    event_type = "catalog_draft"
  else:
    event_type = "eval_run"

  first_eval_idx = next(
      (
          i
          for i, e in enumerate(existing_entries)
          if e.get("event") == "eval_run"
      ),
      None,
  )
  entries_before_eval = (
      existing_entries
      if first_eval_idx is None
      else existing_entries[:first_eval_idx]
  )

  # A run is pre-locked only if a matching `spec_lock` entry (both rq_specs
  # and catalog hashes, plus coding_spec_sha256 when provided) predates the
  # first `eval_run` in the ledger, or if this run itself is a `spec_lock`
  # before any `eval_run` has occurred.
  pre_locked = (bool(rq_self_check) and first_eval_idx is None) or any(
      e.get("event") == "spec_lock"
      and e.get("rq_specs_sha256") == rq_specs_hash
      and e.get("catalog_sha256") == catalog_hash
      and (
          not coding_spec_sha256
          or e.get("coding_spec_sha256") == coding_spec_sha256
      )
      for e in entries_before_eval
  )
  distinct_specs_for_preds = {
      e.get("combined_spec_sha256")
      for e in existing_entries
      if e.get("event") in ("spec_lock", "eval_run")
      and e.get("predictions_sha256") == predictions_hash
      and e.get("combined_spec_sha256")
  }
  if event_type in ("spec_lock", "eval_run"):
    distinct_specs_for_preds.add(combined_spec_hash)

  prior_spec_entries = [
      e for e in existing_entries if e.get("event") in ("spec_lock", "eval_run")
  ]
  post_eval_spec_change = False
  if first_eval_idx is not None and event_type in ("spec_lock", "eval_run"):
    if prior_spec_entries:
      first_spec = prior_spec_entries[0]
      if (
          first_spec.get("rq_specs_sha256") != rq_specs_hash
          or first_spec.get("catalog_sha256") != catalog_hash
      ):
        post_eval_spec_change = True
    if len(distinct_specs_for_preds) > 1:
      post_eval_spec_change = True

  if post_eval_spec_change:
    msg = (
        "Post-evaluation specification change detected in ledger"
        f" {ledger_jsonl_path!r} (spec_versions_evaluated_on_predictions="
        f"{len(distinct_specs_for_preds)})."
    )
    if enforce_spec_lock:
      raise ValueError(msg)
    warnings.warn(msg, UserWarning, stacklevel=2)
  elif enforce_spec_lock and event_type == "eval_run" and not pre_locked:
    raise ValueError(
        "Evaluation refused by --enforce_spec_lock: no pre-evaluation"
        f" `spec_lock` entry matching catalog_sha256={catalog_hash!r} and"
        f" rq_specs_sha256={rq_specs_hash!r} found in {ledger_jsonl_path!r}."
    )

  manifest: dict[str, Any] = {
      "timestamp_utc": now_utc,
      "combined_spec_sha256": combined_spec_hash,
      "catalog_sha256": catalog_hash,
      "rq_specs_sha256": rq_specs_hash,
      "coded_labels_sha256": coded_hash,
      "predictions_sha256": predictions_hash,
      "locked_before_predictions": bool(pre_locked),
      "post_eval_spec_change_detected": bool(post_eval_spec_change),
      "spec_versions_evaluated_on_predictions": len(distinct_specs_for_preds),
  }
  if predictions_parquet_path:
    manifest["predictions_parquet_path"] = predictions_parquet_path
  if coding_spec_sha256:
    manifest["coding_spec_sha256"] = coding_spec_sha256

  if output_dir:
    locked_dir = os.path.join(output_dir, "00_locked_specs")
    gfile.MakeDirs(locked_dir)
    with gfile.GFile(os.path.join(locked_dir, "eval_manifest.json"), "w") as f:
      f.write(json.dumps(manifest, indent=2, sort_keys=True))
    with gfile.GFile(
        os.path.join(locked_dir, "questions_catalog.csv"), "w"
    ) as f:
      catalog_df.to_csv(f, index=False)
    if rq_specs is not None:
      with gfile.GFile(os.path.join(locked_dir, "rq_specs.json"), "w") as f:
        f.write(json.dumps({"specs": list(rq_specs)}, indent=2, sort_keys=True))

  if ledger_jsonl_path:
    ledger_dir = os.path.dirname(ledger_jsonl_path)
    if ledger_dir:
      gfile.MakeDirs(ledger_dir)
    entry = dict(manifest, event=event_type, output_dir=output_dir)
    existing_lines = ""
    if gfile.Exists(ledger_jsonl_path):
      with gfile.GFile(ledger_jsonl_path, "r") as f:
        raw_content = f.read()
        existing_lines = (
            raw_content.decode("utf-8")
            if isinstance(raw_content, bytes)
            else str(raw_content)
        )
        if existing_lines and not existing_lines.endswith("\n"):
          existing_lines += "\n"
    with gfile.GFile(ledger_jsonl_path, "w") as f:
      f.write(existing_lines + json.dumps(entry, sort_keys=True) + "\n")

  return manifest


refresh_closed_item_scores = baseline_skill_metrics.refresh_closed_item_scores
_normalize_byop_predictions_columns = (
    baseline_skill_metrics.normalize_byop_predictions_columns
)


def load_predictions_from_run(
    run_dir: str = "",
    predictions_parquet: str = "",
) -> pd.DataFrame:
  """Loads predictions from parquet or reconstructs from `iter_*/predictions.jsonl`."""
  parquet_path = predictions_parquet or (
      os.path.join(run_dir, "all_predictions.parquet") if run_dir else ""
  )
  if parquet_path and gfile.Exists(parquet_path):
    with gfile.GFile(parquet_path, "rb") as f:
      return refresh_closed_item_scores(pd.read_parquet(f))

  if not run_dir or not gfile.Exists(run_dir):
    raise FileNotFoundError(
        f"Neither predictions_parquet ({parquet_path!r}) nor run_dir"
        f" ({run_dir!r}) exists."
    )

  preds = prediction_persistence.load_predictions_from_directory(run_dir)
  if not preds:
    raise FileNotFoundError(
        "No all_predictions.parquet or iter_*/predictions.jsonl found in"
        f" {run_dir!r}."
    )
  rows: list[dict[str, Any]] = []
  for p in preds:
    row = p.__dict__.copy()
    row["is_dropped"] = p.is_dropped
    rows.append(row)
  return refresh_closed_item_scores(pd.DataFrame(rows))


def _safe_float(val: Any) -> Optional[float]:
  try:
    f = float(val)
    return None if np.isnan(f) or np.isinf(f) else f
  except (TypeError, ValueError):
    return None


def select_iterations(
    predictions: pd.DataFrame,
    policy: str = ITERATION_POLICY_FIRST,
    iteration_ids: Sequence[int] = (),
) -> tuple[pd.DataFrame, dict[str, Any]]:
  """Restricts predictions to the iteration(s) one report row stands for.

  Pooling Monte Carlo iterations averages the persona mass of several draws,
  which acts as an ensemble: pooled crowd fidelity was higher than either
  single draw (F7). Item-level tables therefore score one draw by default and
  a pooled report must be labelled as an ensemble.

  Args:
    predictions: all_predictions frame (with or without `iteration_id`).
    policy: ITERATION_POLICY_FIRST (lowest iteration_id) or
      ITERATION_POLICY_POOLED (all iterations).
    iteration_ids: Explicit ids; override `policy` when non-empty.

  Returns:
    (selected predictions, scope dict for evaluation_summary.json with
    `label` = "single_draw" or "ensemble_pooled_<n>").

  Raises:
    ValueError: On an unknown policy or iteration ids absent from the frame.
  """
  if policy not in ITERATION_POLICIES:
    raise ValueError(f"Unknown iteration policy {policy!r}.")
  if "iteration_id" not in predictions.columns or predictions.empty:
    return predictions, {
        "policy": policy,
        "iteration_ids": [],
        "n_iterations_available": 0,
        "label": "single_draw",
    }
  available = sorted(int(i) for i in predictions["iteration_id"].unique())
  if iteration_ids:
    chosen = sorted({int(i) for i in iteration_ids})
    unknown = sorted(set(chosen) - set(available))
    if unknown:
      raise ValueError(
          f"--iteration_ids {unknown} not in predictions (have {available})."
      )
  elif policy == ITERATION_POLICY_POOLED:
    chosen = available
  else:
    chosen = available[:1]
  out = predictions[predictions["iteration_id"].astype(int).isin(chosen)]
  label = (
      "single_draw" if len(chosen) == 1 else f"ensemble_pooled_{len(chosen)}"
  )
  if len(available) > 1:
    print(
        f"Iterations available {available}; scoring {chosen} ({label}). Use"
        " --iteration_policy=pooled for a separately labelled ensemble row."
    )
  return out, {
      "policy": "explicit" if iteration_ids else policy,
      "iteration_ids": chosen,
      "n_iterations_available": len(available),
      "label": label,
  }


def resolve_duplicate_items(
    predictions: pd.DataFrame, policy: str = DUPLICATE_POLICY_KEEP_ALL
) -> tuple[pd.DataFrame, int]:
  """Detects / resolves repeated (iteration, persona, study, question) rows.

  A persona answering the same question twice under one study id (e.g. two
  survey waves of merchant study bfcfab38) is scored twice against
  conflicting truths, which one prediction can never both match.

  Args:
    predictions: all_predictions frame.
    policy: One of DUPLICATE_POLICIES.

  Returns:
    (frame after `policy`, number of rows that belong to a repeated key).

  Raises:
    ValueError: On an unknown policy.
  """
  if policy not in DUPLICATE_POLICIES:
    raise ValueError(f"Unknown duplicate item policy {policy!r}.")
  key = [c for c in _ITEM_KEY if c in predictions.columns]
  if len(key) < len(_ITEM_KEY) - 1 or predictions.empty:
    return predictions, 0
  dup_mask = predictions.duplicated(key, keep=False)
  n_dup = int(dup_mask.sum())
  if not n_dup:
    return predictions, 0
  n_keys = predictions[dup_mask].groupby(key).ngroups
  print(
      f"WARNING: {n_dup} prediction rows share {n_keys} repeated"
      f" {tuple(key)} keys (e.g. two waves under one study id); policy"
      f" {policy!r}."
  )
  if policy == DUPLICATE_POLICY_KEEP_ALL:
    return predictions, n_dup
  if policy == DUPLICATE_POLICY_DROP_ALL:
    return predictions[~dup_mask], n_dup
  ordered = (
      predictions.sort_values("data_id", kind="stable")
      if "data_id" in predictions.columns
      else predictions
  )
  kept = ordered.drop_duplicates(key, keep="last")
  return kept.sort_index(kind="stable"), n_dup


def evaluate_run(
    predictions: pd.DataFrame,
    *,
    output_dir: str = "",
    consolidated_df: Optional[pd.DataFrame] = None,
    catalog: Optional[questions_catalog.QuestionsCatalog] = None,
    rq_specs: Optional[Sequence[Mapping[str, Any]]] = None,
    coded_labels_dfs: Sequence[pd.DataFrame] = (),
    zero_shot_coded_labels_dfs: Sequence[pd.DataFrame] = (),
    zero_shot_predictions: Optional[pd.DataFrame] = None,
    conclusive_threshold: float = 0.0,
    num_resamples: int = 500,
    seed: int = 0,
    ledger_jsonl_path: str = "",
    min_rq_personas: int = 0,
    analyses: Sequence[str] = DEFAULT_ANALYSES,
    slice_min_personas: int = 10,
    distribution_reference_df: Optional[pd.DataFrame] = None,
    persona_weights: Optional[Mapping[str, float]] = None,
    item_order_df: Optional[pd.DataFrame] = None,
    fidelity_figure_worst_n: int = 0,
    rq_self_check: bool = False,
    rq_output_dir: str = "",
    prev_precedes_fn: Optional[psm.PrecedesFn] = None,
    headline_drop_roles: Sequence[str] = questions_catalog.HEADLINE_DROP_ROLES,
    iteration_policy: str = ITERATION_POLICY_FIRST,
    iteration_ids: Sequence[int] = (),
    human_ceiling_ref: Optional[Mapping[tuple[str, str], float]] = None,
    human_coded_labels_ref_dfs: Sequence[pd.DataFrame] = (),
    duplicate_item_policy: str = DUPLICATE_POLICY_KEEP_ALL,
    distribution_twin_mass: str = dfm.TWIN_MASS_SAMPLE,
    predictions_parquet_path: str = "",
    enforce_spec_lock: bool = False,
    coding_spec_sha256: str = "",
) -> dict[str, Any]:
  """Runs the complete offline evaluation suite and optionally writes artifacts.

  Args:
    predictions: `all_predictions` DataFrame for the twin run.
    output_dir: Optional directory where CSV/JSON reports are written.
    consolidated_df: Optional long-format human dataset for study counts,
      segments, and RQ segment membership.
    catalog: Optional `QuestionsCatalog`; if omitted, auto-proposed from
      `predictions`.
    rq_specs: Optional list of RQ spec dicts.
    coded_labels_dfs: Optional stance-coder DataFrames for the *twin* run. They
      are used only for RQ-level grading (never for item-level metrics).
    zero_shot_coded_labels_dfs: Optional stance-coder DataFrames for the
      Zero-Shot run (coded from the Zero-Shot predictions). Without them the
      Zero-Shot arm simply has no coded RQs scored; the twin's codes are never
      reused for the baseline.
    zero_shot_predictions: Optional `all_predictions` DataFrame for the
      `no_info` Zero-Shot baseline run (item-level skill baseline and RQ parity
      columns only).
    conclusive_threshold: Bootstrap stability threshold for 3-state grading
      (default 0.0 uses direct point-estimate grading per
      the evaluation spec).
    num_resamples: Number of persona-cluster bootstrap resamples.
    seed: Random seed.
    ledger_jsonl_path: Optional path to append-only `eval_run_ledger.jsonl`.
    min_rq_personas: RQs whose smallest check has fewer paired personas are
      reported as not_scored.
    analyses: Subset of ALL_ANALYSES to run (default all). Skipped analyses
      return empty frames and write nothing.
    slice_min_personas: Attribute-slice levels with fewer held-out personas are
      pooled as "other" (`slices` + `consolidated_df`).
    distribution_reference_df: Optional consolidated full-panel frame (e.g. the
      N=329 panel); adds `*_fixed_ref` crowd / spread fidelity to the
      distribution-fidelity outputs (`dfm.run_report(reference=...)`).
    persona_weights: Optional {user_id: weight} (e.g. post-stratification) for
      the distribution-fidelity metrics only.
    headline_drop_roles: Catalog question roles kept out of the headline skill,
      distribution-fidelity, prev-marginals and RQ metrics (default:
      `profile_duplicate_target`). Their item-level skill / fidelity is written
      as a separate bucket (`baseline_skill_profile_duplicate.csv`,
      `distribution_fidelity/profile_duplicate/`) and RQs reading them are
      `not_scored` (`profile_duplicate_item`). Pass `()` to reproduce the
      pre-2026-10-21 pooled numbers.
    iteration_policy: `select_iterations` policy for the twin and Zero-Shot runs
      (default: one draw, the lowest iteration_id). Pooled reports are labelled
      `ensemble_pooled_<n>` in `summary_dict["iteration_scope"]`.
    iteration_ids: Explicit twin iteration ids (override `iteration_policy`).
    human_ceiling_ref: Optional per-RQ human ceiling of the cohort's reference
      run (`rqm.load_human_ceiling_ref`), shared by every arm.
    human_coded_labels_ref_dfs: Optional coded labels of the cohort's reference
      run; their human codes replace the human codes of `coded_labels_dfs` and
      `zero_shot_coded_labels_dfs`.
    duplicate_item_policy: `resolve_duplicate_items` policy for repeated
      (iteration, persona, study, question) rows.
    distribution_twin_mass: `dfm.run_report(twin_mass=...)` for the
      distribution-fidelity report (dfm.TWIN_MASS_EXPECTED scores V2 predicted
      distributions, "V2 expected").

  Returns:
    Dictionary containing DataFrames (`catalog`, `baseline_skill`,
    `distribution_fidelity`, `slices`, `rq_level_rqs`, `rq_level_summary`,
    `coded_stance_kappa`) and `summary_dict`.
  """
  assert_safe_output_dir(output_dir)
  unknown = set(analyses) - set(ALL_ANALYSES)
  if unknown:
    raise ValueError(f"Unknown analyses {sorted(unknown)}; use {ALL_ANALYSES}")
  want = set(analyses)
  questions_catalog.reject_survey_weights(predictions)
  if consolidated_df is not None and not consolidated_df.empty:
    questions_catalog.reject_survey_weights(consolidated_df)
  if output_dir:
    gfile.MakeDirs(output_dir)
  # One bootstrap configuration shared by every item-level module; the RQ
  # grader extends it with its own thresholds.
  boot_cfg = bootstrap_intervals.BootstrapConfig(
      num_resamples=num_resamples, seed=seed
  )

  predictions = refresh_closed_item_scores(predictions)

  # 0. One draw per report row (or an explicitly labelled ensemble), repeated
  # question rows, and a frozen human coding shared by the cohort.
  predictions, iteration_scope = select_iterations(
      predictions, iteration_policy, iteration_ids
  )
  predictions, n_duplicate_item_rows = resolve_duplicate_items(
      predictions, duplicate_item_policy
  )
  if zero_shot_predictions is not None and not zero_shot_predictions.empty:
    zero_shot_predictions, _ = select_iterations(
        zero_shot_predictions,
        ITERATION_POLICY_POOLED
        if iteration_scope["label"] != "single_draw"
        else ITERATION_POLICY_FIRST,
    )
    zero_shot_predictions, _ = resolve_duplicate_items(
        zero_shot_predictions, duplicate_item_policy
    )
  n_human_codes_without_ref = 0
  if human_coded_labels_ref_dfs:
    ref_codes = pd.concat(list(human_coded_labels_ref_dfs), ignore_index=True)
    frozen, frozen_zs = [], []
    for df in coded_labels_dfs:
      out, n_missing = rqm.freeze_human_codes(df, ref_codes)
      frozen.append(out)
      n_human_codes_without_ref += n_missing
    for df in zero_shot_coded_labels_dfs:
      frozen_zs.append(rqm.freeze_human_codes(df, ref_codes)[0])
    coded_labels_dfs, zero_shot_coded_labels_dfs = frozen, frozen_zs
    print(
        "Froze human codes from the reference coding"
        f" ({n_human_codes_without_ref} twin-run rows had no reference code)."
    )

  # 1. Questions Catalog & Pre-Registration Spec Manifest
  if catalog is None:
    catalog = questions_catalog.propose_questions_catalog(
        predictions, profile_df=consolidated_df
    )
  catalog_df = catalog.to_dataframe()
  if output_dir and ANALYSIS_CATALOG in want:
    catalog.to_csv(os.path.join(output_dir, "questions_catalog.csv"))

  # Item-level frames never contain stance-coded synthetic rows: those are
  # closed-item *proxies* for open-text RQs and would otherwise leak into
  # baseline skill, distribution fidelity and slice metrics. Questions tagged
  # `exclude` in the catalog are dropped everywhere. Questions in
  # `headline_drop_roles` (default: profile duplicates, i.e. survey items that
  # repeat a screener field the twin sees in context) are dropped from every
  # headline metric and reported as their own bucket; the diagnostic slices
  # (`slices/`) still see them.
  drop_roles = tuple(headline_drop_roles)
  item_preds = catalog.filter_excluded(predictions.copy())
  preds, dup_preds = catalog.split_headline(item_preds, drop_roles)
  dup_items = catalog.role_match_keys(drop_roles)
  if not dup_preds.empty:
    print(
        f"Headline metrics exclude {len(dup_preds)} prediction rows on"
        f" {dup_preds.groupby(['study_id', 'data_description']).ngroups}"
        f" questions with role(s) {list(drop_roles)} (reported separately)."
    )
  coded_stance_kappa_df = pd.DataFrame()
  if coded_labels_dfs and ANALYSIS_KAPPA in want:
    combined_coded = pd.concat(list(coded_labels_dfs), ignore_index=True)
    coded_stance_kappa_df = stance_coder.compute_cohens_kappa(combined_coded)
    if output_dir and not coded_stance_kappa_df.empty:
      with gfile.GFile(
          os.path.join(output_dir, "coded_stance_kappa.csv"), "w"
      ) as f:
        coded_stance_kappa_df.to_csv(f, index=False)
      # Per-study aggregate (cite this, not the first variable of a study).
      with gfile.GFile(
          os.path.join(output_dir, "coded_stance_kappa_by_study.csv"), "w"
      ) as f:
        stance_coder.summarize_kappa_by_study(coded_stance_kappa_df).to_csv(
            f, index=False
        )

  def _with_coded(
      frame: pd.DataFrame, coded: Sequence[pd.DataFrame]
  ) -> pd.DataFrame:
    out = frame
    for coded_df in coded:
      out = rqm.merge_coded_labels(out, coded_df)
    return out

  # RQ-level frames: closed items + stance-coded proxies for open-text RQs.
  # The Zero-Shot arm gets its *own* coded labels; the twin's codes are never
  # copied onto the baseline.
  rq_preds = _with_coded(preds, coded_labels_dfs)
  zs_item_preds: Optional[pd.DataFrame] = None
  zs_rq_preds: Optional[pd.DataFrame] = None
  if zero_shot_predictions is not None and not zero_shot_predictions.empty:
    questions_catalog.reject_survey_weights(zero_shot_predictions)
    zs_item_preds = catalog.split_headline(
        zero_shot_predictions.copy(), drop_roles
    )[0]
    zs_rq_preds = _with_coded(zs_item_preds, zero_shot_coded_labels_dfs)

  manifest = write_locked_spec_manifest_and_ledger(
      output_dir if (ANALYSIS_CATALOG in want or rq_self_check) else "",
      catalog_df=catalog_df,
      rq_specs=rq_specs,
      coded_labels_dfs=coded_labels_dfs,
      predictions=predictions,
      ledger_jsonl_path=ledger_jsonl_path,
      rq_self_check=rq_self_check,
      predictions_parquet_path=predictions_parquet_path,
      catalog_only=(want == {ANALYSIS_CATALOG} and not rq_self_check),
      enforce_spec_lock=enforce_spec_lock,
      coding_spec_sha256=coding_spec_sha256,
  )

  # 2. Study counts from consolidated human records if available
  study_counts = None
  segment_answers = None
  if consolidated_df is not None and not consolidated_df.empty:
    user_col = "User" if "User" in consolidated_df.columns else "user_id"
    study_col = (
        "Study id" if "Study id" in consolidated_df.columns else "study_id"
    )
    study_counts = baseline_skill_metrics.persona_study_counts_from_records(
        consolidated_df.astype(str), user_col=user_col, study_col=study_col
    )
    if {"User", "Study id", "Data description", "Data point"}.issubset(
        consolidated_df.columns
    ):
      segment_answers = rqm.segment_answers_from_long(consolidated_df)

  # 3. Baseline Skill Metrics (+ Zero-Shot item-level baseline when provided)
  skill_df = pd.DataFrame()
  skill_by_pos_df = pd.DataFrame()
  zs_skill_df = pd.DataFrame()
  scored_preds: Optional[pd.DataFrame] = None
  if want & {ANALYSIS_SKILL, ANALYSIS_SLICES}:
    scored_preds = baseline_skill_metrics.score_with_baselines(preds, seed=seed)
  # Slices are diagnostics over every non-excluded item (including the
  # profile-duplicate bucket), so they get their own scored frame.
  slice_scored: Optional[pd.DataFrame] = scored_preds
  if ANALYSIS_SLICES in want and not dup_preds.empty:
    slice_scored = baseline_skill_metrics.score_with_baselines(
        item_preds, seed=seed
    )
  dup_skill_df = pd.DataFrame()
  if ANALYSIS_SKILL in want:
    skill_df = baseline_skill_metrics.compute_skill_report(
        preds,
        persona_study_counts=study_counts,
        cfg=boot_cfg,
        scored=scored_preds,
    )
    if scored_preds is not None:
      skill_by_pos_df = baseline_skill_metrics.position_lift_report(
          scored_preds,
          baseline_skill_metrics.item_positions(preds, item_order_df),
          boot_cfg,
      )
    if output_dir:
      for skill_name in ("baseline_skill.csv", "baseline_skill_metrics.csv"):
        with gfile.GFile(os.path.join(output_dir, skill_name), "w") as f:
          skill_df.to_csv(f, index=False)
      if not skill_by_pos_df.empty:
        with gfile.GFile(
            os.path.join(output_dir, "baseline_skill_metrics_by_position.csv"),
            "w",
        ) as f:
          skill_by_pos_df.to_csv(f, index=False)
    if not dup_preds.empty:
      dup_skill_df = baseline_skill_metrics.compute_skill_report(
          dup_preds,
          persona_study_counts=study_counts,
          cfg=boot_cfg,
      )
      if output_dir:
        with gfile.GFile(
            os.path.join(output_dir, "baseline_skill_profile_duplicate.csv"),
            "w",
        ) as f:
          dup_skill_df.to_csv(f, index=False)
    if zs_item_preds is not None and not zs_item_preds.empty:
      zs_skill_df = baseline_skill_metrics.compute_skill_report(
          zs_item_preds,
          persona_study_counts=study_counts,
          cfg=boot_cfg,
      )
      if output_dir:
        with gfile.GFile(
            os.path.join(output_dir, "zero_shot_baseline_skill.csv"), "w"
        ) as f:
          zs_skill_df.to_csv(f, index=False)

  # 4. Distribution Fidelity Metrics
  dist_report: dict[str, Any] = {}
  dup_dist_report: dict[str, Any] = {}
  if ANALYSIS_FIDELITY in want:
    dist_report = dfm.run_report(
        preds,
        cfg=boot_cfg,
        reference=distribution_reference_df,
        persona_weights=persona_weights,
        twin_mass=distribution_twin_mass,
    )
    if not dup_preds.empty:
      dup_dist_report = dfm.run_report(
          dup_preds,
          cfg=boot_cfg,
          reference=distribution_reference_df,
          persona_weights=persona_weights,
          twin_mass=distribution_twin_mass,
      )
    if output_dir:
      dfm.write_report(
          dist_report,
          os.path.join(output_dir, "distribution_fidelity"),
          figure_worst_n=fidelity_figure_worst_n,
      )
      if dup_dist_report:
        dfm.write_report(
            dup_dist_report,
            os.path.join(
                output_dir, "distribution_fidelity", "profile_duplicate"
            ),
            figure_worst_n=0,
        )

  # 5. Slice Metrics (with explicit QuestionsCatalog); reuse the scored frame
  # and the per-question fidelity table instead of recomputing them.
  concept_df = pd.DataFrame()
  ab_df = pd.DataFrame()
  amb_buckets_df = pd.DataFrame()
  amb_corr_df = pd.DataFrame()
  cost_df = pd.DataFrame()
  attr_df = pd.DataFrame()
  if ANALYSIS_SLICES in want:
    # Item / A-B / cost slices cover every non-excluded item so that the
    # profile-duplicate bucket stays visible as a diagnostic slice.
    concept_df = sm.item_slice_report(
        item_preds, cfg=boot_cfg, catalog=catalog, scored=slice_scored
    )
    ab_df = sm.ab_variant_report(item_preds, boot_cfg, catalog=catalog)
    amb_buckets_df, amb_corr_df = sm.ambiguity_flag_report(
        preds,
        num_resamples=num_resamples,
        seed=seed,
        per_question=dist_report.get("per_question"),
    )
    cost_df = sm.cost_time_table(item_preds)
    if (
        consolidated_df is not None
        and not consolidated_df.empty
        and {"User", "Data type", "Data description", "Data point"}.issubset(
            consolidated_df.columns
        )
    ):
      # Market / tier / vertical slices from the profile rows of the
      # consolidated panel CSV (same baseline as the headline skill table).
      attr_names = [c for _, c in sm.SLICE_ATTRIBUTES]
      attrs = structure_subgroup_metrics.profile_attributes_from_consolidated(
          consolidated_df.astype(str), attr_names
      )
      slice_spec = list(sm.SLICE_ATTRIBUTES)
      if attrs.empty:
        prof_rows = consolidated_df[
            consolidated_df["Data type"].astype(str).str.lower() == "profile"
        ]
        dyn_attrs: list[tuple[str, str]] = []
        for desc, grp in prof_rows.groupby("Data description", sort=True):
          n_lvls = grp["Data point"].dropna().astype(str).nunique()
          if 2 <= n_lvls <= 15:
            col_name = str(desc).strip()
            slug = col_name.lower().replace(" ", "_")[:32]
            dyn_attrs.append((slug, col_name))
          if len(dyn_attrs) >= 5:
            break
        if dyn_attrs:
          attrs = (
              structure_subgroup_metrics.profile_attributes_from_consolidated(
                  consolidated_df.astype(str), [c for _, c in dyn_attrs]
              )
          )
          slice_spec = dyn_attrs
      attr_df = sm.attribute_slice_report(
          preds,
          attrs,
          slice_attributes=slice_spec,
          min_personas=slice_min_personas,
          cfg=boot_cfg,
          scored=scored_preds,
      )
    if output_dir:
      slices_dir = os.path.join(output_dir, "slices")
      gfile.MakeDirs(slices_dir)
      slice_outputs = [
          ("slice_items", concept_df),
          ("slice_concept_items", concept_df),
          ("ab_variant_recovery", ab_df),
          ("ambiguity_flag_per_question", amb_buckets_df),
          ("slice_ambiguity_buckets", amb_buckets_df),
          ("ambiguity_flag_summary", amb_corr_df),
          ("slice_ambiguity_correlations", amb_corr_df),
          ("cost_time", cost_df),
          ("slice_cost_time", cost_df),
      ]
      if not attr_df.empty:
        slice_outputs.append(("slice_attributes", attr_df))
      for name, frame in slice_outputs:
        with gfile.GFile(os.path.join(slices_dir, f"{name}.csv"), "w") as f:
          frame.to_csv(f, index=False)

  # 5b. Optional Non-LLM Previous-Study Marginals Baseline (`prev_marginals`)
  prev_baseline_tables: Mapping[str, pd.DataFrame] = {}
  if ANALYSIS_PREV_MARGINALS in want and consolidated_df is not None:
    assert_safe_output_dir(output_dir)
    precedes = prev_precedes_fn or psm.all_other_precedes
    records_frame = psm.records_frame_from_consolidated_csv(
        consolidated_df.astype(str)
    )
    prev_preds = psm.prev_predictions(
        preds, psm.PrevStudyIndex(records_frame), precedes
    )
    prev_scored = psm.score_prev_baseline(preds, prev_preds)
    prev_baseline_tables = psm.report_tables(prev_scored, boot_cfg)
    if output_dir:
      prev_dir = os.path.join(output_dir, "prev_study_baseline")
      gfile.MakeDirs(prev_dir)
      with gfile.GFile(
          os.path.join(prev_dir, "prev_predictions.parquet"), "wb"
      ) as f:
        prev_preds.to_parquet(f, index=False)
      for name, t in prev_baseline_tables.items():
        with gfile.GFile(
            os.path.join(prev_dir, f"prev_baseline_{name}.csv"), "w"
        ) as f:
          t.to_csv(f, index=False)
      with gfile.GFile(
          os.path.join(prev_dir, "prev_baseline_summary.json"), "w"
      ) as f:
        f.write(psm.to_json(prev_baseline_tables))

  # 6. Research Question (RQ) Level & 3-State Evaluation
  rq_frame = pd.DataFrame()
  check_frame = pd.DataFrame()
  rq_summary = pd.DataFrame()

  if rq_specs and ANALYSIS_RQ in want:
    assert_safe_output_dir(rq_output_dir)
    # RQs that read a profile-duplicate item are reported as not_scored
    # (`profile_duplicate_item`) rather than graded on copied context.
    rq_specs = rqm.mark_specs_reading_items(
        rq_specs, item_preds, dup_items, PROFILE_DUPLICATE_NOT_SCORED_REASON
    )
    rq_cfg = rqm.BootstrapConfig(
        **dataclasses.asdict(boot_cfg),
        conclusive_threshold=conclusive_threshold,
        min_personas=min_rq_personas,
    )
    rq_frame, check_frame = rqm.evaluate_specs(
        rq_preds,
        rq_specs,
        cfg=rq_cfg,
        segment_answers=segment_answers,
        self_check=rq_self_check,
        human_ceiling_ref=human_ceiling_ref,
    )
    if not rq_frame.empty and "status" in rq_frame.columns:
      err_rows = rq_frame[rq_frame["status"] == "error"]
      if not err_rows.empty:
        err_details = "; ".join(
            f"{r['study_id']}/{r['rq_id']}: {r.get('detail', '')}"
            for _, r in err_rows.iterrows()
        )
        err_msg = (
            f"{len(err_rows)} RQ specification(s) failed with status='error':"
            f" {err_details}"
        )
        if rq_self_check or enforce_spec_lock:
          raise ValueError(err_msg)
        warnings.warn(err_msg, UserWarning, stacklevel=2)

    zs_rq_frame: Optional[pd.DataFrame] = None
    if not rq_self_check and zs_rq_preds is not None and not zs_rq_preds.empty:
      zs_rq_frame, _ = rqm.evaluate_specs(
          zs_rq_preds,
          rq_specs,
          cfg=rq_cfg,
          segment_answers=segment_answers,
          human_ceiling_ref=human_ceiling_ref,
      )

    rq_summary = rqm.summarize(rq_frame, zero_shot_rq_frame=zs_rq_frame)
    target_rq_dir = rq_output_dir or (
        os.path.join(output_dir, "rq_level") if output_dir else ""
    )
    if target_rq_dir:
      gfile.MakeDirs(target_rq_dir)
      suffix = "_self_check" if rq_self_check else ""
      for name, frame in (
          ("rq_level_summary", rq_summary),
          ("rq_level_rqs", rq_frame),
          ("rq_level_checks", check_frame),
      ):
        with gfile.GFile(
            os.path.join(target_rq_dir, f"{name}{suffix}.csv"), "w"
        ) as f:
          frame.to_csv(f, index=False)

  # 7. Build Unified Scorecard & JSON Summary
  summary_dict: dict[str, Any] = {
      "n_predictions": int(len(preds)),
      "n_personas": (
          int(preds["user_id"].nunique()) if "user_id" in preds.columns else 0
      ),
      "n_studies": (
          int(preds["study_id"].nunique()) if "study_id" in preds.columns else 0
      ),
      "n_catalog_questions": int(len(catalog_df)),
      "n_eval_questions": catalog.n_eval_target_questions(),
      "n_excluded_questions": len(catalog.excluded_descriptions()),
      "headline_drop_roles": list(drop_roles),
      "n_headline_dropped_questions": (
          int(dup_preds.groupby(["study_id", "data_description"]).ngroups)
          if not dup_preds.empty
          else 0
      ),
      "n_headline_dropped_predictions": int(len(dup_preds)),
      "iteration_scope": iteration_scope,
      "duplicate_item_policy": duplicate_item_policy,
      "distribution_twin_mass": distribution_twin_mass,
      "n_duplicate_item_rows": n_duplicate_item_rows,
      "human_ceiling_reference": human_ceiling_ref is not None,
      "human_codes_frozen": bool(human_coded_labels_ref_dfs),
      "n_human_codes_without_ref": n_human_codes_without_ref,
      "spec_manifest": manifest,
      "baseline_skill": {},
      "zero_shot_baseline_skill": {},
      "distribution_fidelity": {},
      "rq_level": {},
      "coded_stance_kappa": {},
  }

  if not coded_stance_kappa_df.empty:
    all_kappa = coded_stance_kappa_df[
        coded_stance_kappa_df["study_id"] == "ALL"
    ]
    if not all_kappa.empty:
      k0 = all_kappa.iloc[0]
      summary_dict["coded_stance_kappa"] = {
          "n_pairs": int(k0.get("n_pairs", 0)),
          "raw_agreement": _safe_float(k0.get("raw_agreement")),
          "cohens_kappa": _safe_float(k0.get("cohens_kappa")),
          "cohens_kappa_excl_both_ne": _safe_float(
              k0.get("cohens_kappa_excl_both_ne")
          ),
          "n_vars_kappa": int(k0.get("n_vars_kappa", 0) or 0),
      }

  if not skill_df.empty and "segment" in skill_df.columns:
    overall_skill = skill_df[
        skill_df["segment"] == baseline_skill_metrics.SEGMENT_ALL
    ]
    for (qtype, metric), g in overall_skill.groupby(
        ["question_type", "metric"], sort=True
    ):
      r = g.iloc[0]
      summary_dict["baseline_skill"].setdefault(str(qtype), {})[str(metric)] = {
          "estimate": _safe_float(r.get("estimate")),
          "ci_low": _safe_float(r.get("ci_low")),
          "ci_high": _safe_float(r.get("ci_high")),
          "n_rows": int(r.get("n_rows", 0)),
      }

  if not zs_skill_df.empty and "segment" in zs_skill_df.columns:
    overall_zs_skill = zs_skill_df[
        zs_skill_df["segment"] == baseline_skill_metrics.SEGMENT_ALL
    ]
    for _, g in overall_zs_skill.groupby(
        ["question_type", "metric"], sort=True
    ):
      r = g.iloc[0]
      qtype = str(r.get("question_type", ""))
      metric = str(r.get("metric", ""))
      zs_est = _safe_float(r.get("estimate"))
      twin_entry = summary_dict["baseline_skill"].get(qtype, {}).get(metric, {})
      twin_est = twin_entry.get("estimate")
      lift = (
          twin_est - zs_est
          if twin_est is not None and zs_est is not None
          else None
      )
      summary_dict["zero_shot_baseline_skill"].setdefault(qtype, {})[metric] = {
          "zero_shot_estimate": zs_est,
          "twin_estimate": twin_est,
          "lift_over_zero_shot": lift,
      }

  dist_summary = dist_report.get("summary", pd.DataFrame())
  if not dist_summary.empty and "slice_type" in dist_summary.columns:
    all_dist = dist_summary[dist_summary["slice_type"].isin(("overall", "all"))]
    for _, r in all_dist.iterrows():
      key = f"{r.get('metric', '')}_{r.get('aggregation', 'mean')}"
      summary_dict["distribution_fidelity"][key] = {
          "estimate": _safe_float(r.get("estimate")),
          "ci_low": _safe_float(r.get("ci_low")),
          "ci_high": _safe_float(r.get("ci_high")),
          "n_questions": int(r.get("n_questions", 0)),
      }
  dup_dist_summary = dup_dist_report.get("summary", pd.DataFrame())
  if not dup_dist_summary.empty and "slice_type" in dup_dist_summary.columns:
    bucket = summary_dict.setdefault("profile_duplicate_bucket", {})
    all_dup = dup_dist_summary[
        dup_dist_summary["slice_type"].isin(("overall", "all"))
    ]
    for _, r in all_dup.iterrows():
      key = f"{r.get('metric', '')}_{r.get('aggregation', 'mean')}"
      bucket.setdefault("distribution_fidelity", {})[key] = {
          "estimate": _safe_float(r.get("estimate")),
          "n_questions": int(r.get("n_questions", 0)),
      }

  if not rq_summary.empty:
    all_rq = rq_summary[rq_summary["study_id"] == "ALL"]
    if not all_rq.empty:
      r0 = all_rq.iloc[0]
      n_error_rqs = (
          int((rq_frame["status"] == "error").sum())
          if not rq_frame.empty and "status" in rq_frame.columns
          else 0
      )
      summary_dict["rq_level"] = {
          "n_scored_rqs": int(r0.get("n_rqs_scored", 0)),
          "n_error_rqs": n_error_rqs,
          "n_decidable_rqs": int(r0.get("n_rqs_decidable", 0)),
          "n_human_inconclusive": int(r0.get("n_human_inconclusive", 0)),
          "point_pass_rate_all_scored": _safe_float(
              r0.get("rq_match_rate_all_scored")
          ),
          "normalized_boot_pass": _safe_float(r0.get("normalized_boot_pass")),
          "n_mode_mismatch": int(r0.get("n_mode_mismatch", 0)),
          "n_threshold_miss": int(r0.get("n_threshold_miss", 0)),
          "n_check_miss_same_verdict": int(
              r0.get("n_check_miss_same_verdict", 0)
          ),
          "n_near_miss": int(r0.get("n_near_miss", 0)),
          "point_pass_rate": _safe_float(r0.get("rq_match_rate")),
          "zero_shot_rq_match_rate": _safe_float(
              r0.get("zero_shot_rq_match_rate")
          ),
          "rq_lift_over_zero_shot": _safe_float(
              r0.get("parity_lift_over_zero_shot")
          ),
          "three_state_pass_rate": _safe_float(
              r0.get("three_state_match_rate")
          ),
          "conclusive_human_pass_rate": _safe_float(
              r0.get("conclusive_human_pass_rate")
          ),
          "n_sampling_risk_caveat": int(r0.get("n_sampling_risk_caveat", 0)),
          "n_directional_reversal": int(r0.get("n_directional_reversal", 0)),
          "n_missed_signal": int(r0.get("n_missed_signal", 0)),
          "n_false_certainty": int(r0.get("n_false_certainty", 0)),
          "n_matched_inconclusive": int(r0.get("n_matched_inconclusive", 0)),
          "mean_twin_boot_pass_rate": _safe_float(
              r0.get("mean_twin_boot_pass_rate")
          ),
          "mean_human_ceiling": _safe_float(r0.get("mean_human_ceiling")),
          "normalized_parity": _safe_float(r0.get("normalized_parity")),
          "n_ceiling_from_reference": int(
              r0.get("n_ceiling_from_reference", 0) or 0
          ),
      }

  if output_dir:
    summary_json_path = os.path.join(output_dir, "evaluation_summary.json")
    merged_summary = summary_dict
    if not set(DEFAULT_ANALYSES).issubset(want) and gfile.Exists(
        summary_json_path
    ):
      try:
        with gfile.GFile(summary_json_path, "r") as f:
          prior_summary = json.load(f)
        if isinstance(prior_summary, dict):
          merged_summary = dict(prior_summary)
          for k, v in summary_dict.items():
            if v not in ({}, None):
              merged_summary[k] = v
      except (OSError, json.JSONDecodeError):
        merged_summary = summary_dict
    with gfile.GFile(summary_json_path, "w") as f:
      f.write(json.dumps(merged_summary, indent=2, sort_keys=True))

  return {
      "catalog": catalog_df,
      "baseline_skill": skill_df,
      "baseline_skill_by_position": skill_by_pos_df,
      "zero_shot_baseline_skill": zs_skill_df,
      "profile_duplicate_baseline_skill": dup_skill_df,
      "profile_duplicate_distribution_fidelity": dup_dist_summary,
      "distribution_fidelity": dist_summary,
      "concept_items": concept_df,
      "attribute_slices": attr_df,
      "ambiguity_buckets": amb_buckets_df,
      "ambiguity_correlations": amb_corr_df,
      "cost_time": cost_df,
      "prev_study_baseline": prev_baseline_tables,
      "rq_level_rqs": rq_frame,
      "rq_level_checks": check_frame,
      "rq_level_summary": rq_summary,
      "coded_stance_kappa": coded_stance_kappa_df,
      "summary_dict": summary_dict,
  }


def _resolve_prev_precedes_fn() -> psm.PrecedesFn:
  if _PREV_CONTEXT_RULE.value == "all_other":
    return psm.all_other_precedes
  if not _STUDY_TIMELINE_CSV.value:
    raise app.UsageError(
        "--prev_context_rule=chronological requires --study_timeline_csv."
    )
  timeline = study_timeline.load_study_timeline_csv(_STUDY_TIMELINE_CSV.value)
  ts = None
  ordering = _CHRONOLOGICAL_ORDERING.value
  if ordering == "per_persona":
    if _PERSONA_RESPONSE_TIMESTAMPS_CSV.value:
      ts = study_timeline.load_persona_response_timestamps_csv(
          _PERSONA_RESPONSE_TIMESTAMPS_CSV.value
      )
    else:
      ordering = "study_window"
  rule = study_timeline.ChronologyRule(
      timeline=timeline,
      ordering=study_timeline.parse_chronological_ordering(ordering),
      response_timestamps=ts,
  )
  return rule.context_precedes_target


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  want = set(_ANALYSES.value)

  if not _RUN_DIR.value and not _PREDICTIONS_PARQUET.value:
    raise app.UsageError(
        "Either --run_dir or --predictions_parquet must be provided."
    )

  predictions = load_predictions_from_run(
      run_dir=_RUN_DIR.value,
      predictions_parquet=_PREDICTIONS_PARQUET.value,
  )
  output_dir = _OUTPUT_DIR.value or (
      os.path.join(_RUN_DIR.value, "eval") if _RUN_DIR.value else ""
  )

  consolidated_df = None
  if _PROFILE_CSV.value:
    with gfile.GFile(_PROFILE_CSV.value, "r") as f:
      consolidated_df = pd.read_csv(f)

  distribution_reference_df = None
  if _DISTRIBUTION_REFERENCE_CSV.value:
    with gfile.GFile(_DISTRIBUTION_REFERENCE_CSV.value, "r") as f:
      distribution_reference_df = pd.read_csv(
          f, dtype=str, keep_default_na=False
      )
  persona_weights = None
  if _PERSONA_WEIGHTS_CSV.value:
    with gfile.GFile(_PERSONA_WEIGHTS_CSV.value, "r") as f:
      persona_weights = dfm.load_persona_weights(pd.read_csv(f))

  item_order_df = None
  if _ITEM_ORDER_CSV.value and gfile.Exists(_ITEM_ORDER_CSV.value):
    with gfile.GFile(_ITEM_ORDER_CSV.value, "r") as f:
      item_order_df = pd.read_csv(f)

  catalog = None
  if _QUESTIONS_CATALOG_CSV.value:
    catalog = questions_catalog.QuestionsCatalog.from_csv(
        _QUESTIONS_CATALOG_CSV.value
    )

  rq_specs = None
  if _RQ_SPECS_JSON.value:
    with gfile.GFile(_RQ_SPECS_JSON.value, "rb") as f:
      rq_specs = rqm.load_specs(f.read().decode("utf-8"))

  coding_spec_sha256 = ""
  if _CODING_SPEC_JSON.value:
    with gfile.GFile(_CODING_SPEC_JSON.value, "rb") as f:
      coding_spec_sha256 = _sha256_bytes(f.read())

  coded_labels_dfs = []
  for path in _CODED_LABELS_CSV.value:
    with gfile.GFile(path, "r") as f:
      coded_labels_dfs.append(pd.read_csv(f))
  zero_shot_coded_labels_dfs = []
  for path in _ZERO_SHOT_CODED_LABELS_CSV.value:
    with gfile.GFile(path, "r") as f:
      zero_shot_coded_labels_dfs.append(pd.read_csv(f))

  human_ceiling_ref = None
  if _HUMAN_CEILING_REF_CSV.value:
    ceiling_path = _HUMAN_CEILING_REF_CSV.value
    if not gfile.Exists(ceiling_path):
      if ceiling_path.endswith("rq_level_rqs.csv"):
        alt_path = ceiling_path[:-4] + "_self_check.csv"
        if gfile.Exists(alt_path):
          ceiling_path = alt_path
      elif ceiling_path.endswith("rq_level_rqs_self_check.csv"):
        alt_path = ceiling_path[: -len("_self_check.csv")] + ".csv"
        if gfile.Exists(alt_path):
          ceiling_path = alt_path
    with gfile.GFile(ceiling_path, "r") as f:
      human_ceiling_ref = rqm.load_human_ceiling_ref(pd.read_csv(f))
  human_coded_labels_ref_dfs = []
  for path in _HUMAN_CODED_LABELS_REF_CSV.value:
    with gfile.GFile(path, "r") as f:
      human_coded_labels_ref_dfs.append(pd.read_csv(f))

  zero_shot_predictions = None
  if _ZERO_SHOT_RUN_DIR.value or _ZERO_SHOT_PREDICTIONS_PARQUET.value:
    zero_shot_predictions = load_predictions_from_run(
        run_dir=_ZERO_SHOT_RUN_DIR.value,
        predictions_parquet=_ZERO_SHOT_PREDICTIONS_PARQUET.value,
    )

  prev_precedes = (
      _resolve_prev_precedes_fn() if ANALYSIS_PREV_MARGINALS in want else None
  )

  results = evaluate_run(
      predictions,
      output_dir=output_dir,
      consolidated_df=consolidated_df,
      catalog=catalog,
      rq_specs=rq_specs,
      coded_labels_dfs=coded_labels_dfs,
      zero_shot_coded_labels_dfs=zero_shot_coded_labels_dfs,
      zero_shot_predictions=zero_shot_predictions,
      conclusive_threshold=_CONCL_THRESHOLD.value,
      num_resamples=_NUM_RESAMPLES.value,
      seed=_SEED.value,
      ledger_jsonl_path=_LEDGER_JSONL.value,
      min_rq_personas=_MIN_RQ_PERSONAS.value,
      analyses=_ANALYSES.value,
      slice_min_personas=_SLICE_MIN_PERSONAS.value,
      distribution_reference_df=distribution_reference_df,
      persona_weights=persona_weights,
      item_order_df=item_order_df,
      fidelity_figure_worst_n=_FIDELITY_FIGURE_WORST_N.value,
      rq_self_check=_RQ_SELF_CHECK.value,
      rq_output_dir=_RQ_OUTPUT_DIR.value,
      prev_precedes_fn=prev_precedes,
      headline_drop_roles=_HEADLINE_DROP_ROLES.value,
      iteration_policy=_ITERATION_POLICY.value,
      iteration_ids=[int(i) for i in _ITERATION_IDS.value],
      human_ceiling_ref=human_ceiling_ref,
      human_coded_labels_ref_dfs=human_coded_labels_ref_dfs,
      duplicate_item_policy=_DUPLICATE_ITEM_POLICY.value,
      distribution_twin_mass=_DISTRIBUTION_TWIN_MASS.value,
      predictions_parquet_path=_PREDICTIONS_PARQUET.value
      or (
          os.path.join(_RUN_DIR.value, "all_predictions.parquet")
          if _RUN_DIR.value
          else ""
      ),
      enforce_spec_lock=_ENFORCE_SPEC_LOCK.value,
      coding_spec_sha256=coding_spec_sha256,
  )
  print(json.dumps(results["summary_dict"], indent=2, sort_keys=True))
  if output_dir:
    print(f"Wrote evaluation artifacts to {output_dir}")


if __name__ == "__main__":
  app.run(main)


def main_cli() -> None:
  app.run(main)
