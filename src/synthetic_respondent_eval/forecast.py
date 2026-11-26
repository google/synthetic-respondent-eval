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
"""Zero-shot forecaster: aggregate answer shares without personas (SPEC section 6)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from synthetic_respondent_eval import metrics as metrics_lib
from synthetic_respondent_eval import parity
from synthetic_respondent_eval import specs as specs_lib
from synthetic_respondent_eval.data import Item, likert_values
from synthetic_respondent_eval.llm import Backend

FORECASTER_SYSTEM_PROMPT = (
    "You are an expert survey forecaster. Estimate how a panel of respondents will answer. "
    "Give calibrated percentages and remember that respondents differ."
)
DEFAULT_PANEL_DESCRIPTION = "A panel of adult survey respondents."


@dataclasses.dataclass
class ForecastResult:
  rqs: pd.DataFrame
  checks: pd.DataFrame
  summary: dict
  raw: list[dict]  # one record per sample: rq, sample_index, shares, error, prompt_sha
  prompts: list[dict] = dataclasses.field(default_factory=list)


def _population_text(segment: specs_lib.SegmentSpec | None, group: str | None) -> str:
  if segment is None or group is None:
    return "Everyone in the panel."
  vals = segment.group_a if group == "A" else segment.group_b
  joined = ", ".join(vals)
  return f'Only respondents whose answer to "{segment.item}" is one of: {joined}.'


def _study_context(rq: specs_lib.RQSpec, study_directory: pd.DataFrame | None
                   ) -> tuple[str | None, str | None]:
  if study_directory is None or study_directory.empty or "study_id" not in study_directory.columns:
    return None, None
  rows = study_directory[study_directory["study_id"].astype(str) == rq.study_id]
  if rows.empty:
    return None, None
  row = rows.iloc[0]
  name = str(row["name"]).strip() if "name" in rows.columns and pd.notna(row["name"]) else None
  design = (str(row["design_description"]).strip()
            if "design_description" in rows.columns and pd.notna(row["design_description"]) else None)
  return (name or None), (design or None)


def build_prompt(rq: specs_lib.RQSpec, targets: Sequence[tuple], items: Mapping[str, Item], *,
                 panel_description: str = DEFAULT_PANEL_DESCRIPTION,
                 study_name: str | None = None, study_design: str | None = None) -> str:
  """Renders the SPEC 6 prompt for one RQ. Contains no respondent data.

  The prompt ends with `RESPONSE TEMPLATE:` followed by one JSON object that
  maps every target key to a list of {"option": <verbatim option>, "percent":
  null}; models fill in the percents (tests and fake models parse this block).
  """
  panel = panel_description.strip() if panel_description and panel_description.strip() else DEFAULT_PANEL_DESCRIPTION
  if study_name and study_design:
    survey_line = f"{study_name}: {study_design}"
  elif study_name:
    survey_line = study_name
  elif study_design:
    survey_line = f"Survey study {rq.study_id}. {study_design}"
  else:
    survey_line = f"Survey study {rq.study_id}."

  lines = [
      "PANEL",
      panel,
      "",
      "TARGET SURVEY",
      survey_line,
      "",
      "TASK",
      ("Estimate the percentage of respondents (0 to 100) in the specified population "
       "who would choose each option for every target below. Return valid JSON matching "
       "the RESPONSE TEMPLATE at the end, replacing every null with a number."),
      "",
  ]
  template: dict[str, list[dict[str, Any]]] = {}
  for idx, (t_key, item_key, segment, group) in enumerate(targets, start=1):
    item = items[item_key]
    instr = ("Multi-select: percentage selecting each option (0 to 100; need not sum to 100)."
             if item.qtype == "multi_select"
             else "Single answer: percentages for all options (0 to 100; must sum to 100).")
    lines.extend([
        f"Target {idx}:",
        f"  key: {t_key}",
        f"  instruction: {instr}",
        f"  population: {_population_text(segment, group)}",
        f"  question: {item.key}",
        "  options:",
    ])
    for opt in item.options:
      lines.append(f"    - {opt}")
    lines.append("")
    template[t_key] = [{"option": opt, "percent": None} for opt in item.options]

  lines.append("RESPONSE TEMPLATE:")
  lines.append(json.dumps(template, indent=2))
  return "\n".join(lines)


def parse_sample(response: dict, targets: Sequence[tuple], items: Mapping[str, Item]
                 ) -> dict[str, np.ndarray]:
  """Validates one sample and returns target key -> numpy shares (SPEC 6).
  Raises ValueError for invalid samples."""
  if not isinstance(response, Mapping):
    raise ValueError("Forecast response must be a JSON object.")
  parsed: dict[str, np.ndarray] = {}
  for t_key, item_key, _, _ in targets:
    if t_key not in response:
      raise ValueError(f"Missing target {t_key!r} in forecast response.")
    entries = response[t_key]
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, Mapping)):
      raise ValueError(f"Target {t_key!r} must map to a list of option-percent objects.")
    item = items[item_key]
    opt_set = set(item.options)
    by_opt: dict[str, float] = {}
    for entry in entries:
      if not isinstance(entry, Mapping) or "option" not in entry or "percent" not in entry:
        raise ValueError(f"Invalid entry in target {t_key!r}: expected 'option' and 'percent'.")
      opt = entry["option"]
      if not isinstance(opt, str) or opt not in opt_set:
        raise ValueError(f"Unknown option {opt!r} for target {t_key!r}.")
      if opt in by_opt:
        raise ValueError(f"Duplicate option {opt!r} for target {t_key!r}.")
      pct_raw = entry["percent"]
      if isinstance(pct_raw, bool) or not isinstance(pct_raw, (int, float)):
        raise ValueError(f"Non-numeric percent {pct_raw!r} for option {opt!r}.")
      pct = float(pct_raw)
      if not math.isfinite(pct) or pct < 0.0 or pct > 100.0:
        raise ValueError(f"Percent {pct} outside [0, 100] for option {opt!r}.")
      by_opt[opt] = pct
    if len(by_opt) != len(item.options):
      missing = [o for o in item.options if o not in by_opt]
      raise ValueError(f"Missing option(s) {missing} for target {t_key!r}.")
    arr = np.array([by_opt[o] for o in item.options], dtype=float)
    if item.qtype == "multi_select":
      parsed[t_key] = arr / 100.0
    else:
      total = float(arr.sum())
      if total < 50.0 or total > 150.0:
        raise ValueError(f"Single-answer percentages for {t_key!r} sum to {total:.2f}, outside [50, 150].")
      parsed[t_key] = arr / total
  return parsed


def _grade_rq_samples(
    rq: specs_lib.RQSpec,
    study_items: Sequence[Item],
    items_map: Mapping[str, Item],
    valid_shares: Sequence[dict[str, np.ndarray]],
    ceilings: Mapping[tuple[str, str], float],
    profile: pd.DataFrame | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
  views = [parity.DistributionView(s, items_map) for s in valid_shares]
  res = parity.grade_views([rq], study_items, views, ceilings=ceilings, profile=profile)
  return res.rqs.iloc[0].to_dict(), res.checks


def _forecast_crowd_fidelity(
    everyone_items: Sequence[tuple[Item, np.ndarray]],
    ceil_resamples: int = 200,
    seed: int = 0,
) -> tuple[float, int]:
  num, den, cnt = 0.0, 0.0, 0
  for item, p_f in everyone_items:
    pool_h = item.human[metrics_lib._valid_mask(item.human, item.qtype)]
    n_h = len(pool_h)
    if n_h == 0:
      continue
    sim_qt = (
        "categorical_nominal"
        if item.qtype == "likert_ordinal" and np.isnan(likert_values(item.options)).any()
        else item.qtype
    )
    p_h = pool_h.mean(axis=0)
    f_f = metrics_lib.similarity(p_f, p_h, sim_qt)
    uni = (np.full(item.k, float(np.mean(p_h)))
           if item.qtype == "multi_select" else np.full(item.k, 1.0 / item.k))
    f_uni = metrics_lib.similarity(uni, p_h, sim_qt)
    sorted_idx = sorted(range(item.k), key=lambda j: item.options[j])
    inv_idx = np.argsort(sorted_idx)
    rng = metrics_lib._seed_rng({
        "qtype": item.qtype,
        "options": [item.options[j] for j in sorted_idx],
        "counts": pool_h.sum(axis=0)[sorted_idx].astype(int).tolist(),
        "n_h": n_h,
        "n_t": n_h,
    }, seed)
    p_s = p_h[sorted_idx]
    b_c = max(ceil_resamples, 1)
    if item.qtype == "multi_select":
      c_a_s = rng.binomial(n_h, np.clip(p_s, 0.0, 1.0), size=(b_c, item.k)).astype(float)
      c_b_s = rng.binomial(n_h, np.clip(p_s, 0.0, 1.0), size=(b_c, item.k)).astype(float)
    else:
      probs = p_s / max(float(p_s.sum()), 1e-12)
      c_a_s = rng.multinomial(n_h, probs, size=b_c).astype(float)
      c_b_s = rng.multinomial(n_h, probs, size=b_c).astype(float)
    f_ceil = float(np.mean(metrics_lib._similarity_vec(
        c_a_s[:, inv_idx] / float(n_h), c_b_s[:, inv_idx] / float(n_h), sim_qt)))
    if math.isfinite(f_f) and math.isfinite(f_uni) and math.isfinite(f_ceil):
      num += f_f - f_uni
      den += f_ceil - f_uni
      cnt += 1
  if cnt == 0 or (den / cnt) < metrics_lib._MIN_ANCHOR_GAP:
    return float("nan"), cnt
  return float(num / den), cnt


def _summarize(rq_df: pd.DataFrame, invalid_samples: int, total_samples: int) -> dict[str, Any]:
  if rq_df.empty:
    return {
        "raw_parity": float("nan"), "normalized_parity": float("nan"),
        "normalized_pass_rate": float("nan"), "mean_pass_rate": float("nan"),
        "mean_ceiling": float("nan"), "mean_forecast_parity": float("nan"),
        "n_rqs": 0, "n_scored": 0, "n_not_scorable": 0, "n_rqs_error": 0,
        "n_human_conclusive": 0,
        "invalid_samples": invalid_samples, "total_samples": total_samples,
    }
  scored = rq_df[rq_df["status"] == "scored"]
  conclusive = scored[scored["human_state"].astype(str).str.upper() == "CONCLUSIVE"]
  dead = rq_df[rq_df["status"] == "error"]
  dead_conc = dead[dead["human_state"].astype(str).str.upper() == "CONCLUSIVE"]
  denom = pd.concat([conclusive, dead_conc], ignore_index=True)
  n_conc = len(conclusive)
  n_denom = len(denom)
  raw_parity = float(denom["pass"].astype(bool).mean()) if n_denom else float("nan")
  mean_pass_rate = float(denom["pass_rate"].mean()) if n_denom else float("nan")
  mean_fc_parity = float(denom["mean_forecast_pass"].astype(bool).mean()) if n_denom else float("nan")
  ceils = pd.to_numeric(denom["ceiling"], errors="coerce") if n_denom else pd.Series(dtype=float)
  has_ceil = np.isfinite(ceils) if n_denom else pd.Series(dtype=bool)
  with_ceil = denom[has_ceil] if n_denom else denom
  mean_ceil = float(ceils[has_ceil].mean()) if len(with_ceil) else float("nan")
  norm_parity = (
      float(with_ceil["pass"].astype(bool).mean()) / mean_ceil
      if (len(with_ceil) and mean_ceil > 0) else float("nan")
  )
  pr_ceil = (
      float(with_ceil["pass_rate"].mean())
      if (len(with_ceil) and with_ceil["pass_rate"].notna().any()) else float("nan")
  )
  norm_pass_rate = (
      pr_ceil / mean_ceil
      if (math.isfinite(pr_ceil) and math.isfinite(mean_ceil) and mean_ceil > 0) else float("nan")
  )
  return {
      "raw_parity": raw_parity,
      "normalized_parity": norm_parity,
      "normalized_pass_rate": norm_pass_rate,
      "mean_pass_rate": mean_pass_rate,
      "mean_ceiling": mean_ceil,
      "mean_forecast_parity": mean_fc_parity,
      "n_rqs": int(len(rq_df)),
      "n_scored": int(len(scored)),
      "n_not_scorable": int((rq_df["status"] == "not_scorable").sum()),
      "n_rqs_error": int(len(dead)),
      "n_human_conclusive": int(n_conc),
      "invalid_samples": invalid_samples,
      "total_samples": total_samples,
  }


def _status_row(rq: specs_lib.RQSpec, status: str, h_state: str, detail: str, *,
                human_verdict: str = "", ceiling: float = float("nan"),
                pass_rate: float = float("nan"), num_valid_samples: int = 0) -> dict[str, Any]:
  return {
      "study_id": rq.study_id, "rq_id": rq.rq_id,
      "research_question": rq.research_question, "status": status,
      "human_state": h_state, "human_verdict": human_verdict, "other_verdict": "",
      "pass": False, "checks_matched": 0, "n_checks": len(rq.checks),
      "min_checks_pass": rq.min_checks_pass, "ceiling": ceiling,
      "twin_boot_pass_rate": float("nan"), "stakes": rq.stakes,
      "stakes_weight": rq.stakes_weight, "detail": detail,
      "pass_rate": pass_rate, "modal_share": float("nan"),
      "mean_forecast_pass": False, "num_valid_samples": num_valid_samples,
  }


def run_forecast(rq_specs: Sequence[specs_lib.RQSpec], items: Sequence[Item], backend: Backend, *,
                 ceilings: Mapping[tuple[str, str], float] | None = None,
                 profile: pd.DataFrame | None = None, k_samples: int = 20,
                 panel_description: str = DEFAULT_PANEL_DESCRIPTION,
                 study_directory: pd.DataFrame | None = None,
                 max_invalid_share: float = 0.05) -> ForecastResult:
  """Samples K forecasts per RQ, grades them with parity.grade_views, and
  summarizes raw / normalized parity and pass rates."""
  if k_samples < 1:
    raise ValueError("k_samples must be >= 1.")
  ceilings_map = dict(ceilings) if ceilings is not None else {}
  rq_rows: list[dict[str, Any]] = []
  check_frames: list[pd.DataFrame] = []
  raw_records: list[dict[str, Any]] = []
  prompt_records: list[dict[str, Any]] = []
  total_samples = 0
  invalid_samples = 0
  everyone_shares: dict[tuple[str, str], tuple[Item, list[np.ndarray]]] = {}

  prepared: list[tuple[specs_lib.RQSpec, list[Item], dict[str, Item], list[tuple] | None, str]] = []
  for rq in rq_specs:
    study_items = [it for it in items if it.study_id == rq.study_id]
    items_map = {it.key: it for it in study_items}
    try:
      targets: list[tuple] | None = parity.forecast_targets(rq, items_map)
      ns_reason = ""
    except parity.NotScorable as exc:
      targets = None
      ns_reason = str(exc) or "Not scorable from aggregate shares."
    except KeyError as exc:
      ref = exc.args[0] if exc.args else str(exc)
      raise ValueError(f"RQ {rq.rq_id}: unknown item {ref}") from exc
    prepared.append((rq, study_items, items_map, targets, ns_reason))

  for rq, study_items, items_map, targets, ns_reason in prepared:
    if targets is None:
      rq_rows.append(_status_row(rq, "not_scorable", "NOT_SCORABLE", ns_reason))
      continue

    study_name, study_design = _study_context(rq, study_directory)
    prompt = build_prompt(rq, targets, items_map, panel_description=panel_description,
                          study_name=study_name, study_design=study_design)
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    prompt_records.append({
        "study_id": rq.study_id,
        "rq_id": rq.rq_id,
        "prompt_sha256": prompt_sha,
        "prompt": prompt,
        "system": FORECASTER_SYSTEM_PROMPT,
    })
    valid_shares: list[dict[str, np.ndarray]] = []
    for sample_idx in range(k_samples):
      total_samples += 1
      try:
        resp = backend.complete_json(prompt, system=FORECASTER_SYSTEM_PROMPT, sample=sample_idx)
        shares = parse_sample(resp, targets, items_map)
      except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        invalid_samples += 1
        raw_records.append({
            "study_id": rq.study_id, "rq_id": rq.rq_id, "sample_index": sample_idx,
            "shares": None, "error": str(exc), "prompt_sha": prompt_sha,
        })
        continue
      valid_shares.append(shares)
      raw_records.append({
          "study_id": rq.study_id, "rq_id": rq.rq_id, "sample_index": sample_idx,
          "shares": {k: v.tolist() for k, v in shares.items()},
          "error": None, "prompt_sha": prompt_sha,
      })

    if len(valid_shares) < k_samples / 2:
      print(
          f"WARNING: forecast RQ {rq.study_id}/{rq.rq_id} has "
          f"{len(valid_shares)}/{k_samples} valid samples (< {k_samples / 2:g}); marking status=error.",
          file=sys.stderr,
      )
      h_res = parity.grade_rqs(
          [rq], study_items, profile=profile, n_resamples=0,
          frozen_ceilings=ceilings_map, self_check=True,
      )
      h_row = h_res.rqs.iloc[0]
      rq_rows.append(_status_row(
          rq, "error", str(h_row["human_state"]),
          f"Only {len(valid_shares)}/{k_samples} valid forecast samples (< {k_samples / 2:g}).",
          human_verdict=str(h_row["human_verdict"]),
          ceiling=float(h_row["ceiling"]),
          pass_rate=0.0,
          num_valid_samples=len(valid_shares),
      ))
      continue

    rq_row, checks_df = _grade_rq_samples(
        rq, study_items, items_map, valid_shares, ceilings_map, profile)
    rq_rows.append(rq_row)
    if not checks_df.empty:
      check_frames.append(checks_df)
    for t_key, item_key, seg, grp in targets:
      if seg is None and grp is None:
        it = items_map[item_key]
        bucket = everyone_shares.setdefault((it.study_id, it.key), (it, []))[1]
        bucket.extend(s[t_key] for s in valid_shares)

  if total_samples > 0 and (invalid_samples / total_samples) > max_invalid_share:
    raise ValueError(
        f"Invalid forecast share {invalid_samples}/{total_samples} "
        f"({invalid_samples / total_samples:.1%}) exceeds max_invalid_share={max_invalid_share:.1%}.")

  rqs_df = pd.DataFrame(rq_rows)
  checks_df = pd.concat(check_frames, ignore_index=True) if check_frames else pd.DataFrame()
  summary = _summarize(rqs_df, invalid_samples, total_samples)
  cf_val, cf_n = _forecast_crowd_fidelity(
      [(it, np.mean(arrs, axis=0)) for it, arrs in everyone_shares.values()])
  summary["forecast_crowd_fidelity"] = cf_val
  summary["forecast_crowd_n_items"] = cf_n
  return ForecastResult(
      rqs=rqs_df, checks=checks_df, summary=summary,
      raw=raw_records, prompts=prompt_records,
  )


def write_outputs(out_dir: str | pathlib.Path, result: ForecastResult,
                  prompts: Sequence[dict] | None = None) -> None:
  """Writes prompts.jsonl, raw_forecasts.jsonl, forecast_rqs.csv,
  forecast_checks.csv, forecast_summary.json."""
  out = pathlib.Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  prompt_rows = result.prompts if prompts is None else prompts
  (out / "prompts.jsonl").write_text(
      "".join(json.dumps(p, sort_keys=True) + "\n" for p in prompt_rows), encoding="utf-8")
  (out / "raw_forecasts.jsonl").write_text(
      "".join(json.dumps(r, sort_keys=True) + "\n" for r in result.raw), encoding="utf-8")
  result.rqs.to_csv(out / "forecast_rqs.csv", index=False)
  result.checks.to_csv(out / "forecast_checks.csv", index=False)
  (out / "forecast_summary.json").write_text(
      json.dumps(result.summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
