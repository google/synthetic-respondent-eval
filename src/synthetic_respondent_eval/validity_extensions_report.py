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

"""Validity-extension report for a finished pilot run (QuantCon 2026 ideas).

Computes, from `all_predictions.parquet`:
  * likert_bias:        signed error / optimism bias, dispersion ratio.
  * likert_calibration: golden-anchor recalibration (shift/linear/isotonic/
                        quantile), raw vs calibrated on non-anchor rows.
  * ppi:                empirical PPI++ coverage / width vs classical and
                        twin-only estimators at several human budgets.
  * structure:          inter-item correlation structure recovery (with
                        --structure_reference_csv: relationship fidelity vs.
                        the full-panel item-pair correlations).
  * subgroup:           subgroup-difference recovery (needs --profile_csv).
  * item_correlation:   mean per-estimand twin/human Pearson r (the r of the
                        PPI sample-boost formula 1 / (1 - r^2)).

Headline conventions match `evaluate_predictions`: one Monte Carlo iteration
by default (--iteration_policy=first; pooled iterations act as an ensemble),
and questions tagged `exclude` or with a role in --headline_drop_roles
(default: profile duplicates, i.e. items repeating a screener field the twin
sees in context) are dropped before any analysis.

Usage:
  synthetic-respondent-validity \
    --predictions_parquet=./data/runs/<exp>/all_predictions.parquet \
    --profile_csv=./data/creator_full_panel_consolidated_data.csv \
    --output_dir=./eval_out/<exp>/validity_extensions
"""

from collections.abc import Collection, Sequence
import json
import os
import time
from typing import Optional

from absl import app
from absl import flags
import pandas as pd

from synthetic_respondent_eval import baseline_skill_metrics
from synthetic_respondent_eval import likert_bias_calibration
from synthetic_respondent_eval import persona_level_frames
from synthetic_respondent_eval import prediction_powered_inference
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import structure_subgroup_metrics
from synthetic_respondent_eval import _io as gfile

ALL_ANALYSES = (
    "likert_bias",
    "likert_calibration",
    "ppi",
    "structure",
    "subgroup",
    "item_correlation",
)

# --iteration_policy values (same as evaluate_predictions).
ITERATION_POLICY_FIRST = "first"
ITERATION_POLICY_POOLED = "pooled"
ITERATION_POLICIES = (ITERATION_POLICY_FIRST, ITERATION_POLICY_POOLED)

_PREDICTIONS_PARQUET = flags.DEFINE_string(
    "predictions_parquet", "", "all_predictions.parquet (local)."
)
_RUN_DIR = flags.DEFINE_string(
    "run_dir",
    "",
    "Run directory containing all_predictions.parquet (fallback when"
    " --predictions_parquet is omitted).",
)
_OUTPUT_DIR = flags.DEFINE_string(
    "output_dir", "", "Directory for <analysis>.csv outputs (local)."
)
_ANALYSES = flags.DEFINE_list(
    "analyses", list(ALL_ANALYSES), f"Subset of {ALL_ANALYSES}."
)
_PROFILE_CSV = flags.DEFINE_string(
    "profile_csv",
    "",
    "Consolidated panel CSV (User, Data type, Data description, Data point)"
    " for subgroup attributes. Contains participant data: keep it off Piper.",
)
_PROFILE_ATTRIBUTES = flags.DEFINE_list(
    "profile_attributes",
    list(structure_subgroup_metrics.DEFAULT_PROFILE_ATTRIBUTES),
    "Profile `Data description` values used as subgroup attributes.",
)
_STRUCTURE_REFERENCE_CSV = flags.DEFINE_string(
    "structure_reference_csv",
    "",
    "Consolidated full-panel CSV (User, Study id, Data type, Data description,"
    " Data point) used as the external human reference for the structure"
    " analysis (relationship_fidelity, same-N human yardstick). Needed at"
    " small N. Contains participant data: keep it off Piper.",
)
_STRUCTURE_REFERENCE_MIN_OVERLAP = flags.DEFINE_integer(
    "structure_reference_min_overlap",
    30,
    "Minimum reference co-respondents per item pair.",
)
_STRUCTURE_REFERENCE_DRAWS = flags.DEFINE_integer(
    "structure_reference_draws",
    200,
    "Same-N human panels drawn per item pair from the reference.",
)
_STRUCTURE_COMMON_PAIRS_WITH = flags.DEFINE_list(
    "structure_common_pairs_with",
    [],
    "Run dirs (or structure_pairs.csv files) of other arms; the structure"
    " reference metrics are also reported on the intersection of their item"
    " pairs with this run's (pair_set=common). A dir is searched for"
    " structure_pairs.csv, validity_extensions/structure_pairs.csv and"
    " metrics_v3/validity_extensions/structure_pairs.csv.",
)
_ANCHOR_UNIT = flags.DEFINE_enum(
    "anchor_unit",
    "question",
    list(likert_bias_calibration.ANCHOR_UNITS),
    "Golden-anchor unit for calibration.",
)
_PPI_LABELED_SIZES = flags.DEFINE_list(
    "ppi_labeled_sizes", ["10", "20", "40"], "Human budgets n for PPI."
)
_N_REPEATS = flags.DEFINE_integer(
    "n_repeats", 50, "Random draws for calibration anchors and PPI."
)
_NUM_RESAMPLES = flags.DEFINE_integer(
    "num_resamples", 200, "Persona-cluster bootstrap resamples."
)
_SEED = flags.DEFINE_integer("seed", 0, "RNG seed.")
_ITERATION_POLICY = flags.DEFINE_enum(
    "iteration_policy",
    ITERATION_POLICY_FIRST,
    list(ITERATION_POLICIES),
    "first: score only the lowest iteration_id (one draw, the default, as in"
    " evaluate_predictions); pooled: average all iterations (an ensemble).",
)
_HEADLINE_DROP_ROLES = flags.DEFINE_list(
    "headline_drop_roles",
    list(questions_catalog.HEADLINE_DROP_ROLES),
    "Catalog question roles dropped before every analysis (default:"
    " profile_duplicate_target). Pass an empty value to keep them.",
)
_QUESTIONS_CATALOG_CSV = flags.DEFINE_string(
    "questions_catalog_csv",
    "",
    "Optional questions_catalog.csv (e.g. from evaluate_predictions); by"
    " default the catalog is proposed from the predictions.",
)


def _read_parquet(path: str) -> pd.DataFrame:
  with gfile.GFile(path, "rb") as f:
    return pd.read_parquet(f)


def _write_csv(frame: pd.DataFrame, name: str, output_dir: str) -> None:
  if not output_dir:
    return
  gfile.MakeDirs(output_dir)
  path = os.path.join(output_dir, f"{name}.csv")
  with gfile.GFile(path, "w") as f:
    frame.to_csv(f, index=False)
  print(f"Wrote {path}")


def _print(name: str, frame: pd.DataFrame) -> None:
  print(f"\n=== {name} ({len(frame)} rows) ===")
  if frame.empty:
    print("(no rows)")
    return
  view = frame.drop(columns=["analysis"], errors="ignore")
  with pd.option_context(
      "display.max_rows", 80, "display.width", 200, "display.precision", 3
  ):
    print(view.head(80).to_string(index=False))


_ESTIMAND_ANALYSES = frozenset(
    {"ppi", "structure", "subgroup", "item_correlation"}
)
STRUCTURE_PAIRS_CSV = "structure_pairs.csv"
_PAIRS_SUBDIRS = (
    "",
    "validity_extensions",
    os.path.join("metrics_v3", "validity_extensions"),
)


def resolve_structure_pairs_csv(path: str) -> str:
  """structure_pairs.csv for a file path or a run / output directory."""
  if path.endswith(".csv"):
    return path
  for sub in _PAIRS_SUBDIRS:
    candidate = os.path.join(path, sub, STRUCTURE_PAIRS_CSV)
    if gfile.Exists(candidate):
      return candidate
  raise FileNotFoundError(f"No {STRUCTURE_PAIRS_CSV} under {path}")


def load_common_pair_keys(paths: Sequence[str]) -> Optional[set[str]]:
  """Intersection of `pair_key`s over the given structure_pairs.csv sources."""
  common: Optional[set[str]] = None
  for path in paths:
    with gfile.GFile(resolve_structure_pairs_csv(path), "r") as f:
      keys = set(pd.read_csv(f)["pair_key"].astype(str))
    common = keys if common is None else common & keys
  return common


def prepare_predictions(
    predictions: pd.DataFrame,
    *,
    iteration_policy: str = ITERATION_POLICY_FIRST,
    headline_drop_roles: Sequence[str] = questions_catalog.HEADLINE_DROP_ROLES,
    catalog: Optional[questions_catalog.QuestionsCatalog] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
  """Applies the evaluate_predictions headline conventions to predictions.

  Args:
    predictions: all_predictions frame.
    iteration_policy: ITERATION_POLICY_FIRST keeps the lowest iteration_id;
      ITERATION_POLICY_POOLED keeps every iteration.
    headline_drop_roles: Catalog roles whose questions are dropped (`exclude`
      questions are always dropped).
    catalog: Questions catalog; proposed from `predictions` when None.

  Returns:
    (filtered predictions, counts: n_iterations_available, n_iterations_used,
    n_dropped_rows, n_dropped_questions).

  Raises:
    ValueError: On an unknown iteration policy.
  """
  if iteration_policy not in ITERATION_POLICIES:
    raise ValueError(f"Unknown iteration policy {iteration_policy!r}.")
  info = {"n_iterations_available": 0, "n_iterations_used": 0}
  out = baseline_skill_metrics.refresh_closed_item_scores(predictions)
  if "iteration_id" in out.columns and not out.empty:
    available = sorted(int(i) for i in out["iteration_id"].unique())
    chosen = (
        available
        if iteration_policy == ITERATION_POLICY_POOLED
        else available[:1]
    )
    out = out[out["iteration_id"].astype(int).isin(chosen)]
    info = {
        "n_iterations_available": len(available),
        "n_iterations_used": len(chosen),
    }
  if catalog is None:
    catalog = questions_catalog.propose_questions_catalog(out)
  kept, _ = catalog.split_headline(out, tuple(headline_drop_roles))
  dropped = out.drop(index=kept.index)
  info["n_dropped_rows"] = len(dropped)
  info["n_dropped_questions"] = (
      int(dropped.groupby(["study_id", "data_description"]).ngroups)
      if not dropped.empty
      else 0
  )
  return kept, info


def run_analyses(
    predictions: pd.DataFrame,
    analyses: Sequence[str],
    *,
    cfg: persona_level_frames.BootstrapConfig,
    consolidated: Optional[pd.DataFrame] = None,
    profile_attributes: Sequence[str] = (
        structure_subgroup_metrics.DEFAULT_PROFILE_ATTRIBUTES
    ),
    structure_reference: Optional[pd.DataFrame] = None,
    structure_reference_min_overlap: int = 30,
    structure_reference_draws: int = 200,
    structure_common_pairs: Optional[Collection[str]] = None,
    anchor_unit: str = "question",
    ppi_labeled_sizes: Sequence[int] = (10, 20, 40),
    n_repeats: int = 50,
    seed: int = 0,
    output_dir: str = "",
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
  """Runs the requested analyses; returns {analysis: tidy frame}.

  The persona-level estimand frame (`persona_level_frames.estimand_frame`) is
  shared by ppi / structure / subgroup and is built at most once.

  Args:
    predictions: all_predictions frame.
    analyses: Subset of ALL_ANALYSES, run in the given order.
    cfg: Persona-cluster bootstrap configuration.
    consolidated: Optional consolidated panel CSV frame (subgroup).
    profile_attributes: Profile `Data description` values for subgroups.
    structure_reference: Optional consolidated full-panel frame; its Likert
      answers become the external reference for the structure analysis.
    structure_reference_min_overlap: Minimum reference co-respondents per item
      pair.
    structure_reference_draws: Same-N human panels per item pair.
    structure_common_pairs: Optional pair keys of other arms (see
      `load_common_pair_keys`) for common-pair reference metrics. With a
      reference, the qualifying pairs are written to structure_pairs.csv.
    anchor_unit: Golden-anchor unit for calibration.
    ppi_labeled_sizes: Human budgets n for PPI.
    n_repeats: Random draws for calibration anchors and PPI.
    seed: RNG seed.
    output_dir: If set, every result is written as <analysis>.csv there.
    verbose: Print each result table and timing.

  Returns:
    Results of the analyses that ran (skipped ones are absent).
  """
  unknown = set(analyses) - set(ALL_ANALYSES)
  if unknown:
    raise ValueError(f"Unknown analyses: {sorted(unknown)}")
  results: dict[str, pd.DataFrame] = {}
  estimand: Optional[pd.DataFrame] = None
  if _ESTIMAND_ANALYSES & set(analyses):
    estimand = persona_level_frames.estimand_frame(predictions)
  for analysis in analyses:
    start = time.monotonic()
    if verbose:
      print(f"Running {analysis} ...", flush=True)
    if analysis == "likert_bias":
      results[analysis] = likert_bias_calibration.bias_report(predictions, cfg)
    elif analysis == "likert_calibration":
      results[analysis] = likert_bias_calibration.calibration_report(
          predictions,
          anchor_unit=anchor_unit,
          n_repeats=n_repeats,
          seed=seed,
      )
    elif analysis == "ppi":
      results[analysis] = prediction_powered_inference.ppi_report(
          predictions,
          labeled_sizes=list(ppi_labeled_sizes),
          n_repeats=n_repeats,
          seed=seed,
          estimand=estimand,
      )
    elif analysis == "structure":
      reference = None
      if structure_reference is not None and estimand is not None:
        likert_keys = estimand.loc[
            estimand["estimand_type"]
            == structure_subgroup_metrics.LIKERT_ESTIMAND,
            "question_key",
        ].unique()
        reference = (
            structure_subgroup_metrics.reference_estimand_from_consolidated(
                structure_reference, question_keys=likert_keys
            )
        )
      details: dict[str, pd.DataFrame] = {}
      results[analysis] = structure_subgroup_metrics.structure_report(
          predictions,
          cfg=cfg,
          estimand=estimand,
          reference_estimand=reference,
          reference_min_overlap=structure_reference_min_overlap,
          reference_n_draws=structure_reference_draws,
          reference_seed=seed,
          reference_common_pairs=structure_common_pairs,
          details=details,
      )
      if "reference_pairs" in details:
        _write_csv(
            details["reference_pairs"],
            os.path.splitext(STRUCTURE_PAIRS_CSV)[0],
            output_dir,
        )
    elif analysis == "item_correlation":
      assert estimand is not None
      results[analysis] = prediction_powered_inference.item_correlation_report(
          estimand
      )
    elif analysis == "subgroup":
      if consolidated is None:
        print("Skipping subgroup: --profile_csv not set.")
        continue
      attrs = structure_subgroup_metrics.profile_attributes_from_consolidated(
          consolidated, list(profile_attributes)
      )
      if attrs.empty and tuple(profile_attributes) == tuple(
          structure_subgroup_metrics.DEFAULT_PROFILE_ATTRIBUTES
      ):
        prof_rows = consolidated[
            consolidated["Data type"].astype(str) == "Profile"
        ]
        discovered = [
            str(desc)
            for desc, grp in prof_rows.groupby("Data description", sort=False)
            if 2 <= grp["Data point"].dropna().astype(str).nunique() <= 15
        ][:5]
        if discovered:
          attrs = (
              structure_subgroup_metrics.profile_attributes_from_consolidated(
                  consolidated, discovered
              )
          )
      results[analysis] = structure_subgroup_metrics.subgroup_report(
          predictions, attrs, cfg=cfg, estimand=estimand
      )
    if analysis in results:
      if verbose:
        print(f"  {analysis}: {time.monotonic() - start:.1f}s", flush=True)
        _print(analysis, results[analysis])
      _write_csv(results[analysis], analysis, output_dir)
  return results


def _resolve_predictions_parquet(run_dir: str) -> str:
  """Resolves all_predictions.parquet inside run_dir, manifest, or sibling run_*."""
  base = run_dir.rstrip("/")
  direct = os.path.join(base, "all_predictions.parquet")
  if gfile.Exists(direct):
    return direct
  manifest_path = os.path.join(base, "00_locked_specs", "eval_manifest.json")
  if gfile.Exists(manifest_path):
    try:
      with gfile.GFile(manifest_path, "r") as f:
        manifest = json.load(f)
      cand = str(manifest.get("predictions_parquet_path") or "").strip()
      if cand and gfile.Exists(cand):
        return cand
    except (ValueError, OSError):
      pass
  dirname = os.path.basename(base)
  if dirname.startswith("eval_"):
    sibling = os.path.join(
        os.path.dirname(base),
        "run_" + dirname[len("eval_") :],
        "all_predictions.parquet",
    )
    if gfile.Exists(sibling):
      return sibling
  return direct


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  parquet_path = _PREDICTIONS_PARQUET.value
  if not parquet_path and _RUN_DIR.value:
    parquet_path = _resolve_predictions_parquet(_RUN_DIR.value)
  if not parquet_path:
    raise app.UsageError("--predictions_parquet (or --run_dir) is required.")
  unknown = set(_ANALYSES.value) - set(ALL_ANALYSES)
  if unknown:
    raise app.UsageError(f"Unknown analyses: {sorted(unknown)}")
  catalog: Optional[questions_catalog.QuestionsCatalog] = None
  if _QUESTIONS_CATALOG_CSV.value:
    catalog = questions_catalog.QuestionsCatalog.from_csv(
        _QUESTIONS_CATALOG_CSV.value
    )
  predictions, info = prepare_predictions(
      _read_parquet(parquet_path),
      iteration_policy=_ITERATION_POLICY.value,
      headline_drop_roles=[r for r in _HEADLINE_DROP_ROLES.value if r],
      catalog=catalog,
  )
  print(
      f"Scoring {info['n_iterations_used']} of"
      f" {info['n_iterations_available']} iteration(s)"
      f" (--iteration_policy={_ITERATION_POLICY.value}); dropped"
      f" {info['n_dropped_rows']} rows on {info['n_dropped_questions']}"
      " excluded / headline-dropped questions."
  )
  cfg = persona_level_frames.BootstrapConfig(
      num_resamples=_NUM_RESAMPLES.value, seed=_SEED.value
  )
  consolidated: Optional[pd.DataFrame] = None
  if _PROFILE_CSV.value:
    with gfile.GFile(_PROFILE_CSV.value, "r") as f:
      consolidated = pd.read_csv(f)
  structure_reference: Optional[pd.DataFrame] = None
  if _STRUCTURE_REFERENCE_CSV.value and "structure" in _ANALYSES.value:
    with gfile.GFile(_STRUCTURE_REFERENCE_CSV.value, "r") as f:
      structure_reference = pd.read_csv(f, dtype=str, keep_default_na=False)
  run_analyses(
      predictions,
      _ANALYSES.value,
      cfg=cfg,
      consolidated=consolidated,
      profile_attributes=_PROFILE_ATTRIBUTES.value,
      structure_reference=structure_reference,
      structure_reference_min_overlap=_STRUCTURE_REFERENCE_MIN_OVERLAP.value,
      structure_reference_draws=_STRUCTURE_REFERENCE_DRAWS.value,
      structure_common_pairs=load_common_pair_keys(
          _STRUCTURE_COMMON_PAIRS_WITH.value
      ),
      anchor_unit=_ANCHOR_UNIT.value,
      ppi_labeled_sizes=[int(n) for n in _PPI_LABELED_SIZES.value],
      n_repeats=_N_REPEATS.value,
      seed=_SEED.value,
      output_dir=_OUTPUT_DIR.value,
  )


if __name__ == "__main__":
  app.run(main)


def main_cli() -> None:
  app.run(main)
