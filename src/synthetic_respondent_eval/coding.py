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
"""Side-blind open-ended coding and agreement statistics (SPEC section 4)."""

from __future__ import annotations

import json
import math
import pathlib
import re
import warnings
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from synthetic_respondent_eval import data as data_lib
from synthetic_respondent_eval import specs as specs_lib
from synthetic_respondent_eval.llm import Backend

NOT_EXPRESSED = "Not expressed"
SIDE_WORDS_RE = re.compile(
    r"\b("
    r"human\s+(?:respondent|answer)s?|twins?|personas?"
    r"|synthetic\s+respondents?|simulated\s+respondents?"
    r"|ai[-\s]+generated|ai\s+models?|llms?|gpt|chatbots?"
    r"|ground[\s_]+truth|predicted[\s_]+response|real\s+respondents?"
    r"|people'?s\s+(?:side|answers?)|real\s+people(?:'?s)?(?:\s+answers?)?"
    r"|which\s+(?:respondent|side)\s+wrote"
    r"|model(?:'?s)?\s+answers?"
    r")\b",
    re.I,
)
_SIDE_LABEL_RE = SIDE_WORDS_RE
CODER_SYSTEM_PROMPT = (
    "You code one survey answer at a time into the given categories. Use only the answer "
    "text. If the answer does not state a position on the question, choose 'Not expressed'."
)
AGREEMENT_COLUMNS = [
    "study_id", "rq_id", "coded_variable", "multi", "n_pairs", "n_pairs_informative",
    "raw_agreement", "cohens_kappa", "kappa_excl_both_ne", "mean_jaccard", "coder_kappa",
    "n_backend_errors",
]
_CODED_COLUMNS = [
    "study_id", "rq_id", "user_id", "coded_variable", "human_label", "twin_label",
    "human_valid", "twin_valid", "options_json", "iteration_id", "multi",
    "human_evidence", "twin_evidence", "coding_error",
]


def _sanitize_answer_text(text: str) -> str:
  return re.sub(r"(?m)^ANSWER:$", "ANSWER :", text)


def _build_prompt_header(
    research_question: str, variable: specs_lib.CodingVariable, retry_note: str = "",
) -> str:
  cats_json = json.dumps(list(variable.categories))
  if variable.multi:
    schema = '{"labels": [<category>, ...], "evidence": "<short verbatim quote or empty>"}'
    if variable.max_selected is not None:
      schema += f" (select at most {variable.max_selected})"
  else:
    schema = '{"label": "<category>", "evidence": "<short verbatim quote or empty>"}'
  lines = []
  if research_question.strip():
    lines.append(f"Research question: {research_question.strip()}")
  lines.extend([
      f"Coding question: {variable.coding_question}",
      f"Categories: {cats_json}",
      f"Return JSON matching {schema}. Use an empty quote for 'Not expressed'.",
  ])
  if retry_note:
    lines.append(retry_note)
  lines.append("ANSWER:")
  return "\n".join(lines)


def build_prompt(research_question: str, variable: specs_lib.CodingVariable, text: str) -> str:
  """Prompt for coding ONE text (SPEC 4). Must never mention humans, twins,
  personas, AI, or the other side's answer. The text to code comes last, after
  a line that is exactly `ANSWER:` (tests and fake coders rely on this)."""
  return f"{_build_prompt_header(research_question, variable)}\n{_sanitize_answer_text(text)}"


def _match_category(raw: object, categories: Sequence[str]) -> str | None:
  if not isinstance(raw, str):
    return None
  s = raw.strip()
  if not s:
    return None
  for cat in categories:
    if s == cat:
      return cat
  low = s.lower()
  for cat in categories:
    if low == cat.lower():
      return cat
  return None


def parse_codes(response: dict, variable: specs_lib.CodingVariable) -> tuple[str, bool, str]:
  """Returns (label or ';'-joined labels, valid, evidence) from a coder response."""
  if not isinstance(response, dict):
    return "", False, ""
  ev_raw = response.get("evidence", "")
  evidence = str(ev_raw).strip() if ev_raw is not None else ""
  if not variable.multi:
    matched = _match_category(response.get("label"), variable.categories)
    return (matched, True, evidence) if matched is not None else ("", False, evidence)

  raw_labels = response.get("labels")
  if not isinstance(raw_labels, (list, tuple)):
    return "", False, evidence
  chosen: list[str] = []
  for item in raw_labels:
    matched = _match_category(item, variable.categories)
    if matched is None:
      return "", False, evidence
    if matched not in chosen:
      chosen.append(matched)
  if NOT_EXPRESSED in chosen and len(chosen) > 1:
    chosen = [c for c in chosen if c != NOT_EXPRESSED]
  if variable.max_selected is not None:
    chosen = chosen[: variable.max_selected]
  if not chosen:
    return "", False, evidence
  return ";".join(chosen), True, evidence


def _resolve_linked_items(study_df: pd.DataFrame, linked_items: Sequence[str]) -> list[str]:
  descs = [str(d) for d in study_df["data_description"].unique()]
  has_qid = "question_id" in study_df.columns
  resolved: list[str] = []
  for ref in linked_items:
    if has_qid and ref:
      q_rows = study_df[study_df["question_id"].astype(str) == ref]
      q_descs = [str(d) for d in q_rows["data_description"].unique()]
      if len(q_descs) == 1:
        resolved.append(q_descs[0])
        continue
      if len(q_descs) > 1:
        raise ValueError(f"Linked question_id {ref!r} matched {len(q_descs)} items in study.")
    exact = [d for d in descs if d == ref]
    if exact:
      resolved.append(exact[0])
      continue
    prefix = [d for d in descs if d.startswith(ref)]
    if len(prefix) != 1:
      raise ValueError(f"Linked item {ref!r} matched {len(prefix)} items in study.")
    resolved.append(prefix[0])
  return resolved


def _validate_coding_specs(coding_specs: Sequence[specs_lib.RQCodingSpec]) -> None:
  for spec in coding_specs:
    if m := _SIDE_LABEL_RE.search(spec.research_question):
      raise ValueError(
          f"Refusing to code {spec.study_id}/{spec.rq_id}: "
          f"research_question mentions side label {m.group(0)!r}."
      )
    for var in spec.variables:
      if m := _SIDE_LABEL_RE.search(var.coding_question):
        raise ValueError(
            f"Refusing to code {spec.study_id}/{spec.rq_id}/{var.name}: "
            f"coding_question mentions side label {m.group(0)!r}."
        )
      for cat in var.categories:
        if m := _SIDE_LABEL_RE.search(cat):
          warnings.warn(
              f"Coding category {cat!r} for {spec.study_id}/{spec.rq_id}/{var.name} "
              f"mentions side label {m.group(0)!r}.",
              stacklevel=2,
          )


def _code_text(
    text: str, research_question: str, variable: specs_lib.CodingVariable,
    backend: Backend, max_retries: int = 2, error_count: list[int] | None = None,
    attempted_count: list[int] | None = None,
) -> tuple[str, bool, str, str]:
  if not text.strip():
    return "", False, "", ""
  if attempted_count is not None:
    attempted_count[0] += 1
  safe_text = _sanitize_answer_text(text)
  last_err = ""
  for attempt in range(max_retries + 1):
    note = (
        "" if attempt == 0
        else f"Correction (retry {attempt}): previous output was invalid; return valid JSON using only the listed categories."
    )
    prompt = f"{_build_prompt_header(research_question, variable, retry_note=note)}\n{safe_text}"
    try:
      resp = backend.complete_json(prompt, system=CODER_SYSTEM_PROMPT)
      label, valid, evidence = parse_codes(resp, variable)
    except RuntimeError as exc:
      if error_count is not None:
        error_count[0] += 1
      return "", False, "", f"{type(exc).__name__}: {exc}"[:200]
    except Exception as exc:
      last_err = f"{type(exc).__name__}: {exc}"[:200]
      continue
    if valid:
      return label, True, evidence, ""
    last_err = ""
  if last_err and error_count is not None:
    error_count[0] += 1
  return "", False, "", last_err


def _index_frozen_human(
    human_codes: pd.DataFrame | None,
) -> dict[tuple[str, str, str, str], tuple[str, bool, str]]:
  if human_codes is None or human_codes.empty:
    return {}
  out: dict[tuple[str, str, str, str], tuple[str, bool, str]] = {}
  has_ev = "human_evidence" in human_codes.columns
  for _, row in human_codes.iterrows():
    key = (str(row["study_id"]), str(row["rq_id"]), str(row["coded_variable"]), str(row["user_id"]))
    out[key] = (
        str(row["human_label"]),
        data_lib._as_bool(row["human_valid"]),
        str(row["human_evidence"]) if has_ev else "",
    )
  return out


def run_coding(
    predictions: pd.DataFrame, coding_specs: Sequence[specs_lib.RQCodingSpec],
    backend: Backend, *, human_codes: pd.DataFrame | None = None,
    second_backend: Backend | None = None,
) -> pd.DataFrame:
  """Codes every linked open-ended text, each side independently, and returns
  coded labels in the label layout (SPEC 1.6). Frozen `human_codes` are reused
  instead of re-coding human texts. With `second_backend`, human texts are also
  coded by the second model into `human_label_coder2`."""
  _validate_coding_specs(coding_specs)
  preds = data_lib.normalize_predictions(predictions)
  frozen = _index_frozen_human(human_codes)
  rows: list[dict[str, Any]] = []
  error_count = [0]
  attempted_count = [0]

  for spec in coding_specs:
    s_df = preds[preds["study_id"] == spec.study_id]
    if s_df.empty:
      warnings.warn(
          f"Coding spec {spec.study_id}/{spec.rq_id}: study_id {spec.study_id!r} not found in predictions.",
          stacklevel=2,
      )
      continue
    resolved = _resolve_linked_items(s_df, spec.linked_items)
    for var in spec.variables:
      indices = var.items if var.items is not None else tuple(range(len(resolved)))
      if any(i < 0 or i >= len(resolved) for i in indices):
        raise ValueError(
            f"Coding variable {var.name!r} has out-of-range item index in {indices} "
            f"(linked_items has {len(resolved)} item(s))."
        )
      sel_descs = [resolved[i] for i in indices]
      opts_json = json.dumps(list(var.categories))
      sub = s_df[s_df["data_description"].isin(sel_descs)]
      order_rank = {desc: idx for idx, desc in enumerate(sel_descs)}

      for uid in sorted(sub["user_id"].unique()):
        u_rows = sub[sub["user_id"] == uid].copy()
        u_rows["_ord"] = u_rows["data_description"].map(order_rank)
        u_rows = u_rows.sort_values("_ord", kind="stable")
        h_text = "\n".join(str(x).strip() for x in u_rows["ground_truth_point"] if str(x).strip())
        t_text = "\n".join(str(x).strip() for x in u_rows["predicted_response_text"] if str(x).strip())

        fkey = (spec.study_id, spec.rq_id, var.name, str(uid))
        if fkey in frozen:
          h_label, h_valid, h_ev = frozen[fkey]
          h_err = ""
        else:
          h_label, h_valid, h_ev, h_err = _code_text(
              h_text, spec.research_question, var, backend,
              error_count=error_count, attempted_count=attempted_count,
          )

        t_label, t_valid, t_ev, t_err = _code_text(
            t_text, spec.research_question, var, backend,
            error_count=error_count, attempted_count=attempted_count,
        )
        err_parts = [e for e in (h_err, t_err) if e]
        row: dict[str, Any] = {
            "study_id": spec.study_id, "rq_id": spec.rq_id, "user_id": str(uid),
            "coded_variable": var.name, "human_label": h_label, "twin_label": t_label,
            "human_valid": h_valid, "twin_valid": t_valid, "options_json": opts_json,
            "iteration_id": int(u_rows["iteration_id"].iloc[0]), "multi": var.multi,
            "human_evidence": h_ev, "twin_evidence": t_ev,
            "coding_error": " | ".join(err_parts)[:200],
        }
        if second_backend is not None:
          h2_label, h2_valid, _, h2_err = _code_text(
              h_text, spec.research_question, var, second_backend,
              error_count=error_count, attempted_count=attempted_count,
          )
          row["human_label_coder2"] = h2_label
          row["human_valid_coder2"] = h2_valid
          if h2_err:
            row["coding_error"] = " | ".join([*err_parts, h2_err])[:200]
        rows.append(row)

  cols = list(_CODED_COLUMNS) + (["human_label_coder2", "human_valid_coder2"] if second_backend else [])
  out = pd.DataFrame(rows, columns=cols)
  out.attrs["backend_errors"] = error_count[0]
  out.attrs["texts_attempted"] = attempted_count[0]
  return out


def cohen_kappa(a: Sequence[str], b: Sequence[str], categories: Sequence[str]) -> float:
  """Cohen's kappa; NaN when chance agreement is 1."""
  n = len(a)
  if n == 0 or n != len(b):
    return math.nan
  po = sum(x == y for x, y in zip(a, b, strict=True)) / n
  all_cats = list(dict.fromkeys([*categories, *a, *b]))
  pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in all_cats)
  if pe >= 1.0 or math.isclose(pe, 1.0, rel_tol=0.0, abs_tol=1e-12):
    return math.nan
  return (po - pe) / (1.0 - pe)


def _split_multi(label: str) -> frozenset[str]:
  return frozenset(part.strip() for part in label.split(";") if part.strip())


def _is_only_ne(label: str, multi: bool) -> bool:
  return label.strip() == NOT_EXPRESSED if not multi else _split_multi(label) == {NOT_EXPRESSED}


def _multi_kappa(
    a_labels: Sequence[str], b_labels: Sequence[str], categories: Sequence[str], min_pairs: int,
) -> float:
  if len(a_labels) < min_pairs:
    return math.nan
  a_sets = [_split_multi(x) for x in a_labels]
  b_sets = [_split_multi(x) for x in b_labels]
  kappas = [
      k for cat in categories
      if math.isfinite(k := cohen_kappa(
          ["1" if cat in s else "0" for s in a_sets],
          ["1" if cat in s else "0" for s in b_sets],
          ("0", "1"),
      ))
  ]
  return float(np.mean(kappas)) if kappas else math.nan


def _pair_agreement_stats(
    a_labels: Sequence[str], b_labels: Sequence[str], categories: Sequence[str],
    multi: bool, min_pairs: int,
) -> tuple[float, float, float, float, int]:
  n = len(a_labels)
  if n == 0:
    return math.nan, math.nan, math.nan, math.nan, 0
  info_idx = [
      i for i, (a, b) in enumerate(zip(a_labels, b_labels, strict=True))
      if not (_is_only_ne(a, multi) and _is_only_ne(b, multi))
  ]
  a_info, b_info = [a_labels[i] for i in info_idx], [b_labels[i] for i in info_idx]
  if multi:
    a_sets, b_sets = [_split_multi(x) for x in a_labels], [_split_multi(x) for x in b_labels]
    raw_ag = float(np.mean([x == y for x, y in zip(a_sets, b_sets, strict=True)]))
    kap = _multi_kappa(a_labels, b_labels, categories, min_pairs)
    kap_ne = _multi_kappa(a_info, b_info, categories, min_pairs)
    jacc = float(np.mean([len(x & y) / len(x | y) if (x or y) else 1.0
                          for x, y in zip(a_sets, b_sets, strict=True)]))
  else:
    raw_ag = float(np.mean([x == y for x, y in zip(a_labels, b_labels, strict=True)]))
    kap = cohen_kappa(a_labels, b_labels, categories) if n >= min_pairs else math.nan
    kap_ne = cohen_kappa(a_info, b_info, categories) if len(info_idx) >= min_pairs else math.nan
    jacc = math.nan
  return raw_ag, kap, kap_ne, jacc, len(info_idx)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
  mask = values.notna() & (weights > 0)
  if not mask.any():
    return math.nan
  return float(np.average(values[mask].to_numpy(dtype=float), weights=weights[mask].to_numpy(dtype=float)))


def agreement(coded: pd.DataFrame, *, min_pairs: int = 5) -> pd.DataFrame:
  """Per-variable agreement plus a pooled ALL row (SPEC 4).

  Columns: study_id, rq_id, coded_variable, multi, n_pairs, n_pairs_informative,
  raw_agreement, cohens_kappa, kappa_excl_both_ne, mean_jaccard, coder_kappa.
  """
  if coded is None or coded.empty:
    return pd.DataFrame(columns=AGREEMENT_COLUMNS)

  rows: list[dict[str, Any]] = []
  coder_weights: list[int] = []
  for key, grp in coded.groupby(["study_id", "rq_id", "coded_variable"], sort=True):
    sid, rid, var = cast(tuple[Any, Any, Any], key)
    h_ok = grp["human_valid"].map(data_lib._as_bool) if "human_valid" in grp.columns else pd.Series(True, index=grp.index)
    t_ok = grp["twin_valid"].map(data_lib._as_bool) if "twin_valid" in grp.columns else pd.Series(True, index=grp.index)
    h_str = grp["human_label"].astype(str).str.strip()
    t_str = grp["twin_label"].astype(str).str.strip()
    sub = grp[h_ok & t_ok & h_str.ne("") & t_str.ne("")]

    is_multi = (
        data_lib._as_bool(grp["multi"].iloc[0]) if "multi" in grp.columns
        else str(grp.get("data_description", pd.Series([""])).iloc[0]).lstrip().lower().startswith("[multiple]")
    )
    cats = data_lib.parse_options(grp["options_json"].iloc[0]) if "options_json" in grp.columns else []
    h_vals = [str(x).strip() for x in sub["human_label"]]
    t_vals = [str(x).strip() for x in sub["twin_label"]]
    if not cats:
      obs = [p for v in (*h_vals, *t_vals) for p in (_split_multi(v) if is_multi else [v])]
      cats = list(dict.fromkeys(obs))

    raw_ag, kap, kap_ne, jacc, n_info = _pair_agreement_stats(h_vals, t_vals, cats, is_multi, min_pairs)
    c_kap, n_c_pairs = math.nan, 0
    if "human_label_coder2" in grp.columns:
      c2_ok = grp["human_valid_coder2"].map(data_lib._as_bool) if "human_valid_coder2" in grp.columns else pd.Series(True, index=grp.index)
      c2_str = grp["human_label_coder2"].astype(str).str.strip()
      c_sub = grp[h_ok & c2_ok & h_str.ne("") & c2_str.ne("")]
      n_c_pairs = len(c_sub)
      if n_c_pairs >= min_pairs:
        c1, c2 = [str(x).strip() for x in c_sub["human_label"]], [str(x).strip() for x in c_sub["human_label_coder2"]]
        c_kap = _multi_kappa(c1, c2, cats, min_pairs) if is_multi else cohen_kappa(c1, c2, cats)

    n_err = (
        int(grp["coding_error"].astype(str).str.strip().ne("").sum())
        if "coding_error" in grp.columns else 0
    )
    coder_weights.append(n_c_pairs)
    rows.append({
        "study_id": str(sid), "rq_id": str(rid), "coded_variable": str(var),
        "multi": bool(is_multi), "n_pairs": len(sub), "n_pairs_informative": n_info,
        "raw_agreement": raw_ag, "cohens_kappa": kap, "kappa_excl_both_ne": kap_ne,
        "mean_jaccard": jacc, "coder_kappa": c_kap, "n_backend_errors": n_err,
    })

  out = pd.DataFrame(rows, columns=AGREEMENT_COLUMNS)
  if out.empty:
    return out
  cw = pd.Series(coder_weights, index=out.index, dtype=float)
  pooled = {
      "study_id": "ALL", "rq_id": "ALL", "coded_variable": "ALL", "multi": False,
      "n_pairs": int(out["n_pairs"].sum()), "n_pairs_informative": int(out["n_pairs_informative"].sum()),
      "raw_agreement": _weighted_mean(out["raw_agreement"], out["n_pairs"]),
      "cohens_kappa": _weighted_mean(out["cohens_kappa"], out["n_pairs"]),
      "kappa_excl_both_ne": _weighted_mean(out["kappa_excl_both_ne"], out["n_pairs_informative"]),
      "mean_jaccard": _weighted_mean(out["mean_jaccard"], out["n_pairs"]),
      "coder_kappa": _weighted_mean(out["coder_kappa"], cw),
      "n_backend_errors": int(out["n_backend_errors"].sum()),
  }
  return pd.concat([out, pd.DataFrame([pooled], columns=AGREEMENT_COLUMNS)], ignore_index=True)


def write_outputs(
    out_dir: str | pathlib.Path, coded: pd.DataFrame, agreement_df: pd.DataFrame
) -> None:
  """Writes coded_labels.csv and coding_agreement.csv."""
  out_path = pathlib.Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)
  coded.to_csv(out_path / "coded_labels.csv", index=False)
  agreement_df.to_csv(out_path / "coding_agreement.csv", index=False)
