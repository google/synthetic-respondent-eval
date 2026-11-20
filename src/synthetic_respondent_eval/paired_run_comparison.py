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

"""Paired comparison of two or more pipeline runs (same personas/items/seeds).

Usage:
  synthetic-respondent-compare \
    --run_dirs=./eval_out/<full>,./eval_out/<demo_only> \
    --labels=full,demographics_only \
    --output_dir=./eval_out/paired/<name>

Each run dir needs `all_predictions.parquet`; `rq_level/rq_level_rqs.csv` and
`rq_level/rq_level_checks.csv` (from `:evaluate_predictions --analyses=rq`) enable the
RQ-level comparison. The first run is the reference; differences are
`run - reference` with a shared persona-cluster bootstrap (item level) or an RQ
bootstrap plus exact McNemar test (RQ level). Writes:
  paired_item_level.csv, paired_rq_level_summary.csv,
  paired_rq_level_per_rq.csv, paired_check_level.csv, paired_summary.md
"""

from collections.abc import Sequence
import json
import os

from absl import app
from absl import flags
import pandas as pd

from synthetic_respondent_eval import paired_run_comparison_lib as prc
from synthetic_respondent_eval import questions_catalog
from synthetic_respondent_eval import _io as gfile

_RUN_DIRS = flags.DEFINE_list(
    "run_dirs", [], "Run directories; the first one is the reference."
)
_LABELS = flags.DEFINE_list(
    "labels", [], "Optional labels (default: run dir basenames)."
)
_OUTPUT_DIR = flags.DEFINE_string("output_dir", "", "Output directory.")
_NUM_RESAMPLES = flags.DEFINE_integer(
    "num_resamples", 1000, "Bootstrap resamples."
)
_SEED = flags.DEFINE_integer("seed", 0, "Bootstrap seed.")
_CI_METHOD = flags.DEFINE_enum(
    "ci_method", "bca", ["bca", "bc", "basic", "percentile"], "CI method."
)
_ITERATION_POLICY = flags.DEFINE_enum(
    "iteration_policy",
    prc.ITERATION_POLICY_FIRST,
    list(prc.ITERATION_POLICIES),
    "Iteration selection policy: 'first' (default, single draw) or 'pooled'.",
)
_HEADLINE_DROP_ROLES = flags.DEFINE_list(
    "headline_drop_roles",
    list(questions_catalog.HEADLINE_DROP_ROLES),
    "Catalog question roles dropped from headline item-level paired metrics.",
)
_QUESTIONS_CATALOG_CSV = flags.DEFINE_string(
    "questions_catalog_csv",
    "",
    "Optional audited questions_catalog.csv path; if omitted, checks"
    " <run_dir>/00_locked_specs/questions_catalog.csv and"
    " <run_dir>/questions_catalog.csv before proposing from predictions.",
)


def _read_csv(path: str) -> pd.DataFrame | None:
  if not gfile.Exists(path):
    return None
  with gfile.GFile(path, "r") as f:
    return pd.read_csv(f)


def _write(df: pd.DataFrame, path: str) -> None:
  with gfile.GFile(path, "w") as f:
    df.to_csv(f, index=False)
  print(f"Wrote {path}")


def _resolve_predictions_parquet(run_dir: str) -> str:
  direct = f"{run_dir}/all_predictions.parquet"
  if gfile.Exists(direct):
    return direct
  manifest_path = f"{run_dir}/00_locked_specs/eval_manifest.json"
  if gfile.Exists(manifest_path):
    with gfile.GFile(manifest_path, "r") as f:
      manifest = json.load(f)
    candidate = str(manifest.get("predictions_parquet_path", "") or "")
    if candidate and gfile.Exists(candidate):
      return candidate
  return direct


def _resolve_questions_catalog(
    run_dir: str, explicit_csv: str = ""
) -> questions_catalog.QuestionsCatalog | None:
  """Loads an audited `QuestionsCatalog` from flag or run directory if present."""
  for candidate in (
      explicit_csv,
      f"{run_dir}/00_locked_specs/questions_catalog.csv",
      f"{run_dir}/questions_catalog.csv",
  ):
    if candidate and gfile.Exists(candidate):
      return questions_catalog.QuestionsCatalog.from_csv(candidate)
  return None


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")
  dirs = [d.rstrip("/") for d in _RUN_DIRS.value]
  if len(dirs) < 2:
    raise app.UsageError("--run_dirs needs at least two run directories.")
  labels = _LABELS.value or [os.path.basename(d) for d in dirs]
  if len(labels) != len(dirs) or len(set(labels)) != len(labels):
    raise app.UsageError("--labels must be unique, one per run dir.")
  if not _OUTPUT_DIR.value:
    raise app.UsageError("--output_dir is required.")
  gfile.MakeDirs(_OUTPUT_DIR.value)
  cfg = prc.PairedConfig(
      num_resamples=_NUM_RESAMPLES.value,
      seed=_SEED.value,
      ci_method=_CI_METHOD.value,
  )
  runs: dict[str, pd.DataFrame] = {}
  for label, d in zip(labels, dirs):
    parquet_path = _resolve_predictions_parquet(d)
    with gfile.GFile(parquet_path, "rb") as f:
      raw_df = pd.read_parquet(f)
    cat = _resolve_questions_catalog(d, _QUESTIONS_CATALOG_CSV.value)
    runs[label], _ = prc.prepare_predictions(
        raw_df,
        iteration_policy=_ITERATION_POLICY.value,
        headline_drop_roles=_HEADLINE_DROP_ROLES.value,
        catalog=cat,
    )
  pairs = prc.matched_pairs(list(runs.values()))
  print(f"Matched (persona, item) pairs held out in all runs: {len(pairs)}")
  item = prc.item_level_differences(runs, cfg)
  print(prc.format_item_differences(item))
  out = _OUTPUT_DIR.value
  _write(item, f"{out}/paired_item_level.csv")

  md = [
      "# Paired run comparison",
      "",
      "Reference: `"
      + labels[0]
      + "`. Differences are run - reference; "
      f"{cfg.ci_method} {int(cfg.confidence * 100)}% CIs from a shared "
      "persona-cluster bootstrap on the matched (persona, item) pairs "
      f"({len(pairs)} pairs).",
      "",
      "| run | metric | type | reference | run | diff [CI] | p_boot |",
      "|---|---|---|---|---|---|---|",
  ]
  for r in item.itertuples():
    md.append(
        f"| {r.run} | {r.metric} | {r.question_type} | "
        f"{r.estimate_reference:.3f} | {r.estimate_run:.3f} | "
        f"{r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] | "
        f"{r.p_boot:.3f} |"
    )

  rq_tables = {
      k: _read_csv(f"{d}/rq_level/rq_level_rqs.csv")
      for k, d in zip(labels, dirs)
  }
  if all(t is not None for t in rq_tables.values()):
    per_rq, summary = prc.rq_level_differences(
        {k: t for k, t in rq_tables.items() if t is not None}, cfg
    )
    _write(per_rq, f"{out}/paired_rq_level_per_rq.csv")
    _write(summary, f"{out}/paired_rq_level_summary.csv")
    print(summary.to_string(index=False))
    md += [
        "",
        "## RQ level (RQ bootstrap; McNemar on discordant RQs)",
        "",
        "| run | metric | reference | run | diff [CI] | n_rqs | McNemar p |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
      p = "" if pd.isna(r.mcnemar_p) else f"{r.mcnemar_p:.3f}"
      md.append(
          f"| {r.run} | {r.metric} | {r.estimate_reference:.3f} | "
          f"{r.estimate_run:.3f} | {r.difference:+.3f} "
          f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.n_rqs} | {p} |"
      )
    checks = {
        k: _read_csv(f"{d}/rq_level/rq_level_checks.csv")
        for k, d in zip(labels, dirs)
    }
    if all(t is not None for t in checks.values()):
      _write(
          prc.check_level_differences(
              {k: t for k, t in checks.items() if t is not None}
          ),
          f"{out}/paired_check_level.csv",
      )
  else:
    missing = [k for k, t in rq_tables.items() if t is None]
    print(f"Skipping RQ level: no rq_level/rq_level_rqs.csv for {missing}")
    md += ["", f"RQ level skipped (missing rq_level for {missing})."]
  with gfile.GFile(f"{out}/paired_summary.md", "w") as f:
    f.write("\n".join(md) + "\n")
  print(f"Wrote {out}/paired_summary.md")


if __name__ == "__main__":
  app.run(main)


def main_cli() -> None:
  app.run(main)
