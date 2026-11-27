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
"""Command-line interface: `synthetic-respondent-eval <command> [flags]` (SPEC 8)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from collections.abc import Sequence

import pandas as pd

from synthetic_respondent_eval import (
    __version__,
    catalog,
    coding,
    data,
    forecast,
    llm,
    metrics,
    parity,
    prereg,
    report,
    specs,
)

COMMANDS = ("adapt", "catalog", "check", "lock", "code", "forecast", "score", "status")


def _common(p: argparse.ArgumentParser, *, predictions: bool = True) -> None:
  if predictions:
    p.add_argument("--predictions", required=True,
                   help="Predictions table (CSV, TSV, JSONL, or Parquet).")
  p.add_argument("--out", required=True, help="Output folder (outside version control).")
  p.add_argument("--ledger", default="", help="Ledger path (default: <out>/../ledger.jsonl).")
  p.add_argument("--catalog", default="", help="questions_catalog.csv.")
  p.add_argument("--rq_specs", default="", help="rq_specs.json.")
  p.add_argument("--coding_spec", default="", help="stance_coding.json.")
  p.add_argument("--coded_labels", default="", help="coded_labels.csv from `code`.")
  p.add_argument("--profile", default="", help="Human profile table for segment checks.")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--resamples", type=int, default=500)
  p.add_argument("--min_personas", type=int, default=0)


def _llm_flags(p: argparse.ArgumentParser) -> None:
  p.add_argument("--llm", default="gemini",
                 help="gemini, openai, or package.module:factory for your own serving stack.")
  p.add_argument("--model", default=None)
  p.add_argument("--llm_cache", default="", help="JSONL cache of LLM responses.")


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="synthetic-respondent-eval",
      description="Evaluate synthetic survey respondents against human ground truth.")
  parser.add_argument("--version", action="version", version=__version__)
  sub = parser.add_subparsers(dest="command", required=True)

  p = sub.add_parser("adapt", help="Convert vendor or wide tables to the long format.")
  p.add_argument("--input", default="", help="Vendor long table to normalize.")
  p.add_argument("--human_wide", default="")
  p.add_argument("--twin_wide", default="")
  p.add_argument("--id_col", default="respondent_id")
  p.add_argument("--output", required=True)

  _common(sub.add_parser("catalog", help="Propose questions_catalog.csv (no synthetic results)."))
  _common(sub.add_parser("check", help="Validate inputs and specs; print the checklist."))
  p = sub.add_parser("lock", help="Human self-check, frozen ceilings and codes, spec lock.")
  _common(p)
  p.add_argument("--allow_relock", action="store_true")

  p = sub.add_parser("code", help="Side-blind open-ended coding and agreement.")
  _common(p)
  _llm_flags(p)
  p.add_argument("--human_codes", default="", help="Frozen human codes to reuse.")
  p.add_argument("--second_llm", default="", help="Optional second coder backend.")
  p.add_argument("--second_model", default=None)

  p = sub.add_parser("forecast", help="Zero-shot forecaster and its decision parity.")
  _common(p)
  _llm_flags(p)
  p.add_argument("--samples", type=int, default=20)
  p.add_argument("--panel_description", default="")
  p.add_argument("--study_directory", default="",
                 help="CSV with study_id, name, design_description.")
  p.add_argument("--allow_unlocked", action="store_true")
  p.add_argument("--allow_relock", action="store_true")
  p.add_argument("--lock_dir", default="", help="Override 00_locked_specs directory.")

  p = sub.add_parser("score", help="Key metrics, decision parity, scorecard.")
  _common(p)
  p.add_argument("--reference", default="", help="Fixed human reference panel (same format).")
  p.add_argument("--zero_shot", default="", help="Zero-shot predictions (same format).")
  p.add_argument("--forecast_dir", default="", help="Output folder of `forecast`.")
  p.add_argument("--allow_unlocked", action="store_true")
  p.add_argument("--allow_relock", action="store_true")
  p.add_argument("--lock_dir", default="", help="Override 00_locked_specs directory.")

  p = sub.add_parser("status", help="Pre-registration state and the next step.")
  p.add_argument("--out", required=True)
  p.add_argument("--ledger", default="")
  p.add_argument("--lock_dir", default="", help="Override 00_locked_specs directory.")
  p.add_argument("--catalog", default="", help="questions_catalog.csv.")
  p.add_argument("--rq_specs", default="", help="rq_specs.json.")
  p.add_argument("--coding_spec", default="", help="stance_coding.json.")
  p.add_argument("--coded_labels", default="", help="coded_labels.csv from `code`.")
  return parser


def ledger_path(args: argparse.Namespace) -> pathlib.Path:
  if getattr(args, "ledger", ""):
    return pathlib.Path(args.ledger)
  return pathlib.Path(args.out).resolve().parent / "ledger.jsonl"


def _load_frozen_ceilings(
    out_dir: pathlib.Path, ledger: prereg.Ledger, lock_dir: str | None = None,
) -> dict[tuple[str, str], float] | None:
  path = prereg.resolve_lock_dir(out_dir, ledger, lock_dir) / "frozen_ceilings.json"
  if not path.is_file():
    return None
  raw = json.loads(path.read_text(encoding="utf-8-sig"))
  if isinstance(raw, list):
    return {
        (str(item["study_id"]), str(item["rq_id"])): (
            math.nan if item.get("ceiling") is None else float(item["ceiling"])
        )
        for item in raw
    }
  return {
      tuple(k.split("/", 1)): (math.nan if v is None else float(v))  # type: ignore[misc]
      for k, v in raw.items()
  }


def _merge_coded_items(
    items: list[data.Item], coded_df: pd.DataFrame, coding_spec_path: str | None,
) -> list[data.Item]:
  if coded_df.empty:
    return items
  multi_map: dict[tuple[str, str, str], bool] = {}
  if coding_spec_path:
    for rq_cs in specs.load_coding_specs(pathlib.Path(coding_spec_path).read_text(encoding="utf-8-sig")):
      for var in rq_cs.variables:
        multi_map[(rq_cs.study_id, rq_cs.rq_id, var.name)] = var.multi

  rows = []
  for _, row in coded_df.iterrows():
    sid, rid, var = str(row["study_id"]), str(row["rq_id"]), str(row["coded_variable"])
    is_multi = multi_map.get((sid, rid, var), bool(row.get("multi", False)))
    rows.append({
        "user_id": str(row["user_id"]), "study_id": sid,
        "question_id": f"coded:{sid}:{rid}:{var}",
        "data_description": specs.coded_item_description(sid, rid, var, multi=is_multi),
        "options": str(row["options_json"]),
        "question_type": "multi_select" if is_multi else "categorical_nominal",
        "ground_truth_point": str(row["human_label"]) if bool(row["human_valid"]) else "",
        "predicted_response_text": str(row["twin_label"]) if bool(row["twin_valid"]) else "",
        "iteration_id": int(row["iteration_id"]), "is_dropped": False,
    })
  coded_preds = data.normalize_predictions(pd.DataFrame(rows))
  return list(items) + data.encode_items(coded_preds)


def _run_adapt(args: argparse.Namespace) -> int:
  if args.input:
    out_df = data.normalize_predictions(data.read_table(args.input))
  elif args.human_wide and args.twin_wide:
    out_df = data.melt_wide(
        data.read_table(args.human_wide), data.read_table(args.twin_wide), id_col=args.id_col)
  else:
    raise ValueError("adapt requires --input or both --human_wide and --twin_wide.")
  out_path = pathlib.Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_df.to_csv(out_path, index=False)
  print(f"Wrote {len(out_df)} rows to {out_path}")
  return 0


def _run_catalog(args: argparse.Namespace) -> int:
  out_dir = pathlib.Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  preds = data.normalize_predictions(data.read_table(args.predictions))
  profile = data.load_profile(args.profile) if args.profile else None
  cat = catalog.propose_catalog(preds, profile)
  cat_path = out_dir / "questions_catalog.csv"
  cat.to_csv(cat_path, index=False)
  prereg.Ledger(ledger_path(args)).append(
      "catalog_draft", catalog_sha256=prereg.table_sha256(cat), path=str(cat_path))
  print(f"Wrote catalog ({len(cat)} items) to {cat_path}")
  print("Next step: edit roles if needed, then run `synthetic-respondent-eval check`.")
  return 0


def _run_check(args: argparse.Namespace) -> int:
  preds = data.read_table(args.predictions)
  cat = data.read_table(args.catalog) if args.catalog else None
  if cat is not None:
    data.reject_weights(cat, "catalog")
  profile = data.load_profile(args.profile) if args.profile else None
  coded_df = data.load_coded_labels(args.coded_labels) if args.coded_labels else None
  rep = prereg.check_inputs(
      preds, catalog=cat, rq_specs_path=args.rq_specs or None,
      coding_spec_path=args.coding_spec or None, profile=profile,
      coded_labels=coded_df,
      min_personas=args.min_personas if args.min_personas > 0 else 8,
  )
  if args.catalog:
    try:
      cat_loaded = catalog.load_catalog(args.catalog, strict=False)
      catalog.split_by_role(data.normalize_predictions(preds), cat_loaded)
    except ValueError as exc:
      rep.errors.append(str(exc))
  for err in rep.errors:
    print(f"ERROR: {err}", file=sys.stderr)
  for warn in rep.warnings:
    print(f"WARNING: {warn}")
  print(f"Next step: {rep.next_step}")
  return 0 if rep.ok else 1


def _run_lock(args: argparse.Namespace) -> int:
  if not args.rq_specs:
    raise ValueError("lock requires --rq_specs.")
  ledger = prereg.Ledger(ledger_path(args))
  entries = ledger.entries()
  has_eval = any(e.get("event") == "eval_run" for e in entries)
  has_lock = any(e.get("event") == "spec_lock" for e in entries) or (
      pathlib.Path(args.out) / "00_locked_specs").is_dir()
  if has_eval and has_lock and not args.allow_relock:
    print("Refusing to re-lock: an eval_run already exists in the ledger. "
          "Pass --allow_relock to overwrite (marks future runs not pre-registered).",
          file=sys.stderr)
    return 1
  preds = data.normalize_predictions(data.read_table(args.predictions))
  if args.catalog:
    cat_loaded = catalog.load_catalog(args.catalog, strict=True)  # validates roles and duplicate rows
    catalog.split_by_role(preds, cat_loaded)
  profile = data.load_profile(args.profile) if args.profile else None
  coded_df = data.load_coded_labels(args.coded_labels) if args.coded_labels else None
  items = data.encode_items(preds)
  if coded_df is not None:
    items = _merge_coded_items(items, coded_df, args.coding_spec or None)
  rqs = specs.load_rq_specs(pathlib.Path(args.rq_specs).read_text(encoding="utf-8-sig"))
  res = parity.grade_rqs(
      rqs, items, profile=profile, n_resamples=args.resamples,
      seed=args.seed, min_personas=args.min_personas, self_check=True,
  )
  has_error = not res.rqs.empty and "status" in res.rqs.columns and (res.rqs["status"] == "error").any()
  raw_parity = res.summary.get("raw_parity")
  failed = (raw_parity is not None and not (isinstance(raw_parity, float) and math.isnan(raw_parity))
            and float(raw_parity) < 1.0)
  if has_error or failed:
    err_rows = (
        res.rqs[res.rqs["status"] == "error"]
        if not res.rqs.empty and "status" in res.rqs.columns else res.rqs
    )
    if has_error and not err_rows.empty and not failed:
      first_detail = str(err_rows.iloc[0].get("detail", "spec error"))
      print(f"Lock failed: {first_detail}", file=sys.stderr)
    else:
      print("Lock failed: human self-check did not pass on all conclusive RQs.", file=sys.stderr)
    min_map = {(r.study_id, r.rq_id): r.min_checks_pass for r in rqs}
    for _, row in res.rqs.iterrows():
      sid, rid = str(row.get("study_id", "")), str(row.get("rq_id", ""))
      is_err = row.get("status") == "error"
      is_fail = row.get("human_state") == "CONCLUSIVE" and not bool(row.get("pass"))
      if is_err or is_fail:
        needed = min_map.get((sid, rid), "")
        matched = row.get("checks_matched", 0)
        hv = row.get("human_verdict", row.get("human_state", ""))
        ov = row.get("other_verdict", "")
        detail = row.get("detail", "")
        print(f"  {sid}/{rid}: human={hv}, other={ov}, matched={matched}/{needed}, detail={detail}",
              file=sys.stderr)
    return 1

  # Hash and copy the catalog exactly as read (SPEC 2), like score and forecast do.
  raw_cat = _raw_catalog(args.catalog)
  hashes = prereg.spec_hashes(
      catalog=raw_cat, rq_specs_path=args.rq_specs,
      coding_spec_path=args.coding_spec or None, human_codes=coded_df)
  files: list[tuple[str, pathlib.Path | pd.DataFrame]] = [("rq_specs.json", pathlib.Path(args.rq_specs))]
  if raw_cat is not None:
    files.append(("questions_catalog.csv", raw_cat))
  if args.coding_spec:
    files.append(("stance_coding.json", pathlib.Path(args.coding_spec)))
  if coded_df is not None:
    files.append(("frozen_human_codes.csv", coded_df))

  manifest = prereg.write_lock(
      args.out, hashes=hashes, files=files, ceilings=res.ceilings,
      ledger=prereg.Ledger(ledger_path(args)))
  print(f"Locked specs in {manifest['lock_dir']}")
  return 0


def _run_code(args: argparse.Namespace) -> int:
  if not args.coding_spec:
    raise ValueError("code requires --coding_spec.")
  preds = data.normalize_predictions(data.read_table(args.predictions))
  coding_specs = specs.load_coding_specs(pathlib.Path(args.coding_spec).read_text(encoding="utf-8-sig"))
  human_codes = data.load_coded_labels(args.human_codes) if args.human_codes else None
  backend = llm.load_backend(
      args.llm, model=args.model, temperature=0.0, cache_path=args.llm_cache or None)
  second_backend = (
      llm.load_backend(args.second_llm, model=args.second_model, temperature=0.0,
                       cache_path=args.llm_cache or None)
      if args.second_llm else None
  )
  coded = coding.run_coding(
      preds, coding_specs, backend, human_codes=human_codes, second_backend=second_backend)
  ag = coding.agreement(coded)
  coding.write_outputs(args.out, coded, ag)
  n_err = int(coded.attrs.get("backend_errors", 0))
  n_tot = int(coded.attrs.get("texts_attempted", 0))
  if n_err > 0:
    print(f"{n_err} of {n_tot} texts hit backend errors (see coding_error column)")
  print(f"Wrote coded labels ({len(coded)} rows) to {args.out}")
  return 0


_FLAG_FOR_INPUT = {
    "catalog": "--catalog",
    "rq_specs": "--rq_specs",
    "coding_spec": "--coding_spec",
    "human_codes": "--coded_labels",
}


def _format_lock_problem(
    problem: str, ledger: prereg.Ledger, hashes: dict[str, str],
) -> str:
  lock_entry = ledger.last("spec_lock")
  locked_hashes = lock_entry.get("hashes", {}) if lock_entry else {}
  for key, flag in _FLAG_FOR_INPUT.items():
    if f"Current input {key!r} differs" in problem and locked_hashes.get(key) and not hashes.get(key):
      return f"lock includes {key!r}; pass {flag} <path>"
  return problem


def _check_lock(
    args: argparse.Namespace, ledger: prereg.Ledger,
    cat: pd.DataFrame | None, coded_df: pd.DataFrame | None,
) -> tuple[bool, dict[str, str], list[str]] | None:
  hashes = prereg.spec_hashes(
      catalog=cat, rq_specs_path=args.rq_specs or None,
      coding_spec_path=args.coding_spec or None, human_codes=coded_df)
  lock_dir = getattr(args, "lock_dir", "") or None
  fc_dir = getattr(args, "forecast_dir", "")
  manifests = (
      [pathlib.Path(fc_dir) / "forecast_manifest.json"]
      if fc_dir and (pathlib.Path(fc_dir).resolve().parent / "ledger.jsonl") == ledger.path.resolve()
      else ()
  )
  strict_problems = prereg.verify_lock(
      args.out, ledger, hashes, allow_relock=False, manifests=manifests, lock_dir=lock_dir)
  allow_relock = bool(getattr(args, "allow_relock", False))
  problems = (
      prereg.verify_lock(
          args.out, ledger, hashes, allow_relock=True, manifests=manifests, lock_dir=lock_dir)
      if allow_relock else strict_problems
  )
  if problems and not args.allow_unlocked:
    msg = _format_lock_problem(problems[0], ledger, hashes)
    print(f"Refusing to run {args.command}: {msg} Run `lock` or pass --allow_unlocked.",
          file=sys.stderr)
    if any("human_codes" in p for p in problems):
      resolved = prereg.resolve_lock_dir(args.out, ledger, lock_dir)
      print(f"Re-run `code` with --human_codes {resolved / 'frozen_human_codes.csv'} "
            "so every arm uses the frozen human codes.", file=sys.stderr)
    return None
  return (not strict_problems), hashes, problems


def _current_lock_id(
    out_dir: pathlib.Path, ledger: prereg.Ledger, lock_dir: str | None = None,
) -> str:
  le_path = prereg.resolve_lock_dir(out_dir, ledger, lock_dir) / "lock_entry.json"
  if not le_path.is_file():
    return ""
  raw_line = le_path.read_text(encoding="utf-8-sig").rstrip("\r\n")
  return hashlib.sha256(raw_line.encode("utf-8")).hexdigest() if raw_line else ""


def _write_run_manifest(
    out_dir: pathlib.Path, ledger: prereg.Ledger, args: argparse.Namespace,
    preds_sha: str, preregistered: bool, hashes: dict[str, str],
    counts: dict[str, object] | None = None,
    filename: str = "run_manifest.json",
) -> None:
  raw_lines = ledger._raw_lines()
  ledger_head = hashlib.sha256(raw_lines[-1].encode("utf-8")).hexdigest() if raw_lines else ""
  manifest: dict[str, object] = {
      "tool_version": __version__,
      "preregistered": preregistered,
      "hashes": {**hashes, "predictions": preds_sha},
      "flags": dict(vars(args)),
      "ledger_head_sha256": ledger_head,
  }
  if counts is not None:
    manifest["counts"] = counts
  (out_dir / filename).write_text(
      json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _raw_catalog(path: str) -> pd.DataFrame | None:
  if not path:
    return None
  raw = data.read_table(path)
  data.reject_weights(raw, "catalog")
  return raw


def _run_forecast(args: argparse.Namespace) -> int:
  if not args.rq_specs:
    raise ValueError("forecast requires --rq_specs.")
  out_dir = pathlib.Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  ledger = prereg.Ledger(ledger_path(args))
  raw_cat = _raw_catalog(args.catalog)
  coded_df = data.load_coded_labels(args.coded_labels) if args.coded_labels else None
  lock_state = _check_lock(args, ledger, raw_cat, coded_df)
  if lock_state is None:
    return 1
  preregistered, hashes, _ = lock_state
  if args.catalog:
    catalog.load_catalog(args.catalog, strict=not args.allow_unlocked)

  preds = data.normalize_predictions(data.read_table(args.predictions))
  items = data.encode_items(preds)
  if coded_df is not None:
    items = _merge_coded_items(items, coded_df, args.coding_spec or None)
  profile = data.load_profile(args.profile) if args.profile else None
  study_dir = data.read_table(args.study_directory) if args.study_directory else None
  rqs = specs.load_rq_specs(pathlib.Path(args.rq_specs).read_text(encoding="utf-8-sig"))
  backend = llm.load_backend(
      args.llm, model=args.model, temperature=1.0, cache_path=args.llm_cache or None)
  res = forecast.run_forecast(
      rqs, items, backend,
      ceilings=_load_frozen_ceilings(out_dir, ledger, args.lock_dir or None),
      profile=profile,
      k_samples=args.samples,
      panel_description=args.panel_description or forecast.DEFAULT_PANEL_DESCRIPTION,
      study_directory=study_dir,
  )
  forecast.write_outputs(out_dir, res, getattr(res, "prompts", ()))
  f_sum_path = out_dir / "forecast_summary.json"
  if f_sum_path.is_file():
    f_sum = json.loads(f_sum_path.read_text(encoding="utf-8-sig"))
    f_sum["preregistered"] = preregistered
    f_sum["lock_id"] = _current_lock_id(out_dir, ledger, args.lock_dir or None) if preregistered else ""
    f_sum["hashes"] = hashes
    f_sum_path.write_text(json.dumps(f_sum, sort_keys=True, indent=2) + "\n", encoding="utf-8")
  preds_sha = prereg.table_sha256(preds)
  ledger.append(
      "eval_run", command="forecast", predictions_sha256=preds_sha,
      preregistered=preregistered, hashes=hashes)
  _write_run_manifest(
      out_dir, ledger, args, preds_sha, preregistered, hashes, filename="forecast_manifest.json")
  print(f"Wrote forecast outputs to {out_dir}")
  return 0


def _run_score(args: argparse.Namespace) -> int:
  out_dir = pathlib.Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  ledger = prereg.Ledger(ledger_path(args))
  raw_cat = _raw_catalog(args.catalog)
  coded_df = data.load_coded_labels(args.coded_labels) if args.coded_labels else None
  lock_state = _check_lock(args, ledger, raw_cat, coded_df)
  if lock_state is None:
    return 1
  preregistered, hashes, problems = lock_state
  cat = catalog.load_catalog(args.catalog, strict=not args.allow_unlocked) if args.catalog else None

  preds = data.normalize_predictions(data.read_table(args.predictions))
  if cat is not None:
    headline_df, dup_df, role_counts = catalog.split_by_role(preds, cat)
  else:
    headline_df, dup_df, role_counts = preds, preds.iloc[0:0].copy(), {"standard_target": len(preds)}

  ref_items = (
      data.encode_items(data.normalize_predictions(data.read_table(args.reference)))
      if args.reference else None
  )
  headline_items = data.encode_items(headline_df)
  dup_items = data.encode_items(dup_df) if not dup_df.empty else []

  metric_frames = []
  if headline_items:
    metric_frames.append(metrics.compute_key_metrics(
        headline_items, reference=ref_items, bucket="headline",
        n_resamples=args.resamples, seed=args.seed))
  if dup_items:
    metric_frames.append(metrics.compute_key_metrics(
        dup_items, reference=ref_items, bucket="profile_duplicate",
        n_resamples=args.resamples, seed=args.seed))
  if args.zero_shot:
    zs_df = data.normalize_predictions(data.read_table(args.zero_shot))
    zs_items = data.encode_items(catalog.split_by_role(zs_df, cat)[0] if cat is not None else zs_df)
    if headline_items and zs_items:
      metric_frames.append(metrics.zero_shot_lift(
          headline_items, zs_items, n_resamples=args.resamples, seed=args.seed))

  metrics_df = (pd.concat(metric_frames, ignore_index=True)
                if metric_frames else pd.DataFrame(columns=list(metrics.METRIC_COLUMNS)))
  metrics_df.to_csv(out_dir / "metrics.csv", index=False)

  parity_summary: dict | None = None
  if args.rq_specs:
    all_items = data.encode_items(preds)
    if coded_df is not None:
      all_items = _merge_coded_items(all_items, coded_df, args.coding_spec or None)
    profile = data.load_profile(args.profile) if args.profile else None
    rqs = specs.load_rq_specs(pathlib.Path(args.rq_specs).read_text(encoding="utf-8-sig"))
    parity_res = parity.grade_rqs(
        rqs, all_items, profile=profile, n_resamples=args.resamples, seed=args.seed,
        min_personas=args.min_personas,
        frozen_ceilings=_load_frozen_ceilings(out_dir, ledger, args.lock_dir or None))
    parity_res.rqs.to_csv(out_dir / "parity_rqs.csv", index=False)
    parity_res.checks.to_csv(out_dir / "parity_checks.csv", index=False)
    parity_summary = parity_res.summary

  ag_df = coding.agreement(coded_df) if coded_df is not None else None
  if ag_df is not None:
    ag_df.to_csv(out_dir / "coding_agreement.csv", index=False)

  notes = []
  forecast_summary = None
  if args.forecast_dir:
    f_path = pathlib.Path(args.forecast_dir) / "forecast_summary.json"
    if not f_path.is_file():
      raise FileNotFoundError(f"Missing forecast_summary.json in {args.forecast_dir}")
    try:
      forecast_summary = json.loads(f_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
      raise ValueError("forecast_summary.json is corrupt") from exc
    if not isinstance(forecast_summary, dict):
      raise ValueError("forecast_summary.json is corrupt")
    fc_prereg = forecast_summary.get("preregistered") is True
    cur_lock_id = _current_lock_id(out_dir, ledger, args.lock_dir or None)
    same_lock = (
        bool(cur_lock_id)
        and forecast_summary.get("lock_id") == cur_lock_id
        and forecast_summary.get("hashes") == hashes
    )
    if not fc_prereg:
      preregistered = False
      forecast_summary["_lock_mismatch"] = True
      notes.append("Embedded forecast was not pre-registered.")
    elif not same_lock:
      preregistered = False
      forecast_summary["_lock_mismatch"] = True
      notes.append("Embedded forecast: not pre-registered (different lock).")

  preds_sha = prereg.table_sha256(preds)
  ledger.append(
      "eval_run", command="score", predictions_sha256=preds_sha,
      preregistered=preregistered, hashes=hashes)
  _write_run_manifest(
      out_dir, ledger, args, preds_sha, preregistered, hashes,
      counts={
          "predictions_rows": int(len(preds)),
          "headline_items": len(headline_items),
          "duplicate_items": len(dup_items),
          "role_counts": role_counts,
      },
  )

  if args.reference:
    notes.append("Crowd fidelity uses fixed reference panel.")
  if problems:
    notes.append(f"Ledger verification issues: {len(problems)}.")

  scorecard = report.write_scorecard(
      out_dir, metrics=metrics_df, parity_summary=parity_summary,
      coding_agreement=ag_df, forecast_summary=forecast_summary,
      preregistered=preregistered, notes=notes, n_resamples=args.resamples)
  print(f"Wrote scorecard to {scorecard}")
  return 0


def _run_status(args: argparse.Namespace) -> int:
  ledger = prereg.Ledger(ledger_path(args))
  current_hashes = None
  not_checked: list[str] = []
  passed = {
      "catalog": bool(args.catalog),
      "rq_specs": bool(args.rq_specs),
      "coding_spec": bool(args.coding_spec),
      "human_codes": bool(args.coded_labels),
  }
  if any(passed.values()):
    cat = data.read_table(args.catalog) if args.catalog else None
    coded_df = data.load_coded_labels(args.coded_labels) if args.coded_labels else None
    current_hashes = prereg.spec_hashes(
        catalog=cat,
        rq_specs_path=args.rq_specs or None,
        coding_spec_path=args.coding_spec or None,
        human_codes=coded_df,
    )
    lock_entry = ledger.last("spec_lock")
    locked_hashes = lock_entry.get("hashes", {}) if lock_entry else {}
    for key, is_passed in passed.items():
      if not is_passed and locked_hashes.get(key):
        current_hashes[key] = locked_hashes[key]
        not_checked.append(key)
  text = prereg.status_text(
      args.out,
      ledger,
      lock_dir=args.lock_dir or None,
      current_hashes=current_hashes,
  )
  if not_checked:
    text = f"{text}\nNot checked (omitted): {', '.join(not_checked)}"
  print(text)
  return 0


def run(args: argparse.Namespace) -> int:
  """Dispatches one command; returns the process exit code."""
  dispatch = {
      "adapt": _run_adapt, "catalog": _run_catalog, "check": _run_check,
      "lock": _run_lock, "code": _run_code, "forecast": _run_forecast,
      "score": _run_score, "status": _run_status,
  }
  fn = dispatch.get(args.command)
  if fn is None:
    raise ValueError(f"Unknown command {args.command!r}")
  return fn(args)


def main(argv: Sequence[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    return run(args)
  except (ValueError, FileNotFoundError, parity.NotScorable) as exc:
    msg = str(exc).splitlines()[0] if str(exc) else ""
    print(f"error: {type(exc).__name__}: {msg}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  sys.exit(main())


__all__ = ["COMMANDS", "build_parser", "ledger_path", "main", "run", "json"]
