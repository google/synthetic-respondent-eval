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
"""Loading, normalizing, and encoding prediction tables (SPEC section 1).

Every other module consumes `normalize_predictions` output and `encode_items`
so answer parsing happens in exactly one place.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import re
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from synthetic_respondent_eval.specs import map_column_aliases

CLOSED_TYPES = ("likert_ordinal", "categorical_nominal", "multi_select")
QUESTION_TYPES = CLOSED_TYPES + ("numeric_continuous", "open_ended_text")
CANONICAL_COLUMNS = (
    "user_id", "study_id", "question_id", "data_description", "options", "question_type",
    "ground_truth_point", "predicted_response_text", "iteration_id", "twin_missing",
)


@dataclasses.dataclass(frozen=True)
class Item:
  """One closed item with both panels encoded as boolean option matrices.

  Rows are respondents with a valid human answer, sorted by `users`.
  `human[i, j]` is True when respondent i chose option j (one True per row for
  single-answer items; any number for multi-select). `twin` has the same shape;
  rows where `twin_valid[i]` is False carry no synthetic answer.
  """

  study_id: str
  key: str  # data_description, unique within the study
  question_id: str
  qtype: str
  options: tuple[str, ...]
  users: tuple[str, ...]
  human: np.ndarray
  twin: np.ndarray
  twin_valid: np.ndarray

  @property
  def k(self) -> int:
    return len(self.options)


_LIKERT_STEM_RE = re.compile(
    r"\b(?:strongly\s+agree|strongly\s+disagree|somewhat\s+agree|somewhat\s+disagree|"
    r"agree|disagree|neutral|neither|very\s+satisfied|very\s+dissatisfied|very\s+unsatisfied|"
    r"satisfied|dissatisfied|unsatisfied|very\s+likely|likely|unlikely|"
    r"extremely|not\s+at\s+all|very\s+interested|not\s+interested|interested|"
    r"always|never|often|sometimes|rarely|daily|weekly|monthly|yearly|once\s+a|times\s+a)\b",
    re.I,
)
_INLINE_PATTERNS = (
    (re.compile(r"(?:answer\s+)?(?:options|choices)\s+(?:were|are)\s*:\s*\u2022\s*(.+)$",
                re.I | re.S), "\u2022"),
    (re.compile(r"\[Options:\s*([^\]]+)\]\s*$", re.I), ";"),
    (re.compile(r"\[([^\[\]]+;[^\[\]]+)\]\s*$"), ";"),
    (re.compile(r"\s-\sOptions:\s*(.+)$", re.I), ","),
)
_QTYPE_ALIASES = {
    "open": "open_ended_text", "open_ended": "open_ended_text", "qualitative": "open_ended_text",
    "single": "categorical_nominal", "single_select": "categorical_nominal",
    "categorical": "categorical_nominal", "likert": "likert_ordinal",
    "ordinal": "likert_ordinal", "multi": "multi_select", "multiselect": "multi_select",
    "numeric": "numeric_continuous", "qualitative_open": "open_ended_text",
    "open_text": "open_ended_text", "text": "open_ended_text", "multiple": "multi_select",
    "multi_choice": "multi_select", "single_choice": "categorical_nominal",
}


def _text(value: object) -> str:
  if value is None or value is pd.NA or value is pd.NaT:
    return ""
  if isinstance(value, (float, np.floating)):
    fval = float(value)
    if math.isnan(fval):
      return ""
    if fval.is_integer() and not math.isinf(fval):
      return str(int(fval))
  return str(value).strip()


def _as_bool(value: object, *, col: str = "flag") -> bool:
  if value is None or value is pd.NA or value is pd.NaT:
    return False
  if isinstance(value, (bool, np.bool_)):
    return bool(value)
  if isinstance(value, (int, np.integer)):
    ival = int(value)
    if ival in (0, 1):
      return ival == 1
    raise ValueError(f"Invalid boolean value {value!r} in column {col!r}")
  if isinstance(value, (float, np.floating)):
    fval = float(value)
    if math.isnan(fval) or fval == 0.0:
      return False
    if fval == 1.0:
      return True
    raise ValueError(f"Invalid boolean value {value!r} in column {col!r}")
  s = str(value).strip().lower()
  if s in ("1", "1.0", "true", "yes", "y", "t", "x", "selected", "checked"):
    return True
  if s in ("0", "0.0", "false", "no", "n", "f", "", "nan", "none", "n/a", "na", "-", "null"):
    return False
  raise ValueError(f"Invalid boolean value {value!r} in column {col!r}")


def _parse_iteration_ids(values: Sequence[object]) -> list[int]:
  out: list[int] = []
  for v in values:
    s = _text(v)
    if not s:
      out.append(1)
      continue
    if s.lstrip("-").isascii() and s.lstrip("-").isdecimal():
      out.append(int(s))
      continue
    try:
      fval = float(s)
      if math.isfinite(fval) and fval.is_integer():
        out.append(int(fval))
        continue
    except ValueError:
      pass
    raise ValueError(f"Non-numeric iteration_id {v!r}")
  return out


def read_table(path: str | pathlib.Path) -> pd.DataFrame:
  """Reads CSV, TSV, JSONL, or Parquet with string dtypes (SPEC 1.1)."""
  path = pathlib.Path(path)
  suffix = path.suffix.lower()
  if suffix in (".csv", ".tsv"):
    return pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", dtype=str,
                       keep_default_na=False, encoding="utf-8-sig")
  if suffix in (".jsonl", ".ndjson"):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    return pd.DataFrame(rows)
  if suffix == ".parquet":
    return pd.read_parquet(path)
  raise ValueError(f"Unsupported table format: {path.name}")


def reject_weights(df: pd.DataFrame, what: str) -> None:
  """Raises ValueError when a survey weight column is present (SPEC 1.1)."""
  found = []
  for c in df.columns:
    norm = re.sub(r"[\s_\-]+", "", str(c).strip().lower())
    if "weight" in norm or norm in ("wt", "pweight"):
      found.append(c)
  if found:
    raise ValueError(f"{what} has survey weight column(s) {found}; metrics are unweighted. "
                     "Drop the column and report results as unweighted.")


def normalize_predictions(df: pd.DataFrame, *, iteration_policy: str = "first") -> pd.DataFrame:
  """Maps aliases to CANONICAL_COLUMNS, rejects weight columns, infers types,
  fills defaults, and keeps the earliest present draw per (user, item) (SPEC 1.1, 1.2).

  `twin_missing` is True when the synthetic answer is empty or `is_dropped`.
  """
  if iteration_policy == "pooled":
    warnings.warn("iteration_policy='pooled' is removed in v1; using 'first'.",
                  DeprecationWarning, stacklevel=2)
  elif iteration_policy != "first":
    raise ValueError(f"Unknown iteration_policy {iteration_policy!r}")
  reject_weights(df, "predictions")
  out = df.copy()
  for canonical, source in map_column_aliases(out.columns).items():
    out[canonical] = out[source]
  missing = [c for c in ("user_id", "data_description", "ground_truth_point",
                         "predicted_response_text") if c not in out.columns]
  if missing:
    raise ValueError(f"Predictions table is missing required columns {missing}.")
  if "study_id" not in out.columns:
    out["study_id"] = "study_1"
  if "question_id" not in out.columns:
    out["question_id"] = ""
  if "iteration_id" not in out.columns:
    out["iteration_id"] = out["iteration"] if "iteration" in out.columns else 1
  out["iteration_id"] = _parse_iteration_ids(out["iteration_id"])
  for col in ("user_id", "study_id", "question_id", "data_description", "ground_truth_point",
              "predicted_response_text"):
    out[col] = [_text(v) for v in out[col]]
  blank = ((out["user_id"] == "") & (out["data_description"] == "")
           & (out["ground_truth_point"] == "") & (out["predicted_response_text"] == ""))
  if blank.any():
    out = out.loc[~blank].copy()
  raw_opts = out["options"] if "options" in out.columns else [None] * len(out)
  raw_types = out["question_type"] if "question_type" in out.columns else [""] * len(out)
  opts_json, qtypes = [], []
  unknown_types: set[str] = set()
  for desc, opt_val, qt_val in zip(out["data_description"], raw_opts, raw_types, strict=True):
    opts = parse_options(opt_val) or extract_inline_options(desc)
    qt = _text(qt_val).lower()
    qt = _QTYPE_ALIASES.get(qt, qt) if qt else infer_question_type(desc, opts)
    if qt not in QUESTION_TYPES:
      unknown_types.add(qt)
      qt = infer_question_type(desc, opts)
    opts_json.append(json.dumps(opts))
    qtypes.append(qt)
  if unknown_types:
    warnings.warn(f"Unknown question_type value(s) {sorted(unknown_types)}; inferred from "
                  "the question text and options instead.", UserWarning, stacklevel=2)
  out["options"] = opts_json
  out["question_type"] = qtypes
  dropped = (out["is_dropped"].map(lambda v: _as_bool(v, col="is_dropped"))
             if "is_dropped" in out.columns else pd.Series(False, index=out.index))
  out["twin_missing"] = dropped.to_numpy() | (out["predicted_response_text"] == "").to_numpy()
  out.loc[out["twin_missing"], "predicted_response_text"] = ""
  out = out[list(CANONICAL_COLUMNS)]
  out = out.sort_values(["twin_missing", "iteration_id"], kind="stable")
  out = out.drop_duplicates(["user_id", "study_id", "data_description"], keep="first")
  return out.sort_values(["study_id", "data_description", "user_id", "iteration_id"],
                         kind="stable").reset_index(drop=True)


def load_predictions(path: str | pathlib.Path, *, iteration_policy: str = "first") -> pd.DataFrame:
  """`read_table` followed by `normalize_predictions`."""
  return normalize_predictions(read_table(path), iteration_policy=iteration_policy)


def parse_options(raw: object) -> list[str]:
  """Parses a JSON list or a `;` / `|` delimited option string."""
  if isinstance(raw, (list, tuple, np.ndarray)):
    return [str(x).strip() for x in raw if str(x).strip()]
  s = _text(raw)
  if not s:
    return []
  if s.startswith("[") and s.endswith("]"):
    try:
      parsed = json.loads(s)
      if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
      pass
  sep = "|" if ("|" in s and ";" not in s) else ";"
  return [part.strip() for part in s.split(sep) if part.strip()]


def extract_inline_options(description: str) -> list[str]:
  """Options listed inside the question text (bullets, `[a; b]`, `- a, b`)."""
  for pattern, sep in _INLINE_PATTERNS:
    m = pattern.search(description)
    if m:
      opts = [x.strip() for x in m.group(1).split(sep) if x.strip()]
      if len(opts) >= 2:
        return opts
  return []


def infer_question_type(description: str, options: Sequence[str]) -> str:
  """SPEC 1.2 type inference."""
  low = description.lstrip().lower()
  if low.startswith(("[open]", "[open_text]", "[open-ended]")) or not options:
    return "open_ended_text"
  if low.startswith("[multiple]"):
    return "multi_select"
  ranked = [o for o in options if not is_unranked_option(o)]
  if len(ranked) >= 3 and all(_LIKERT_STEM_RE.search(o) for o in ranked):
    return "likert_ordinal"
  if all(o.strip().lstrip("-").isascii() and o.strip().lstrip("-").isdecimal()
         for o in options) and 3 <= len(options) <= 11:
    return "likert_ordinal"
  return "categorical_nominal"


UNRANKED_OPTION_WORDS = frozenset({
    "don't know", "dont know", "do not know", "dk", "not sure", "unsure", "no opinion",
    "prefer not to say", "prefer not to answer", "prefer not", "none", "none of these",
    "none of the above", "other", "other (please specify)", "n/a", "na", "not applicable",
    "refuse", "refused", "skip",
})
_UNRANKED_PHRASE_RE = re.compile(r"^(?:prefer not to\b|other\s*\(|don'?t know\b|do not know\b)")


def is_unranked_option(option: str) -> bool:
  """True for options such as "Don't know" or "Other" that sit outside a scale."""
  low = option.strip().lower().replace("\u2019", "'").rstrip(".:")
  return low in UNRANKED_OPTION_WORDS or bool(_UNRANKED_PHRASE_RE.match(low))


_POS_POLARITY_RE = re.compile(
    r"\b(?:satisfied|agree|likely|often|always|excellent|good|better|important|interested|"
    r"frequent|frequently)\b",
    re.I,
)
_NEG_POLARITY_RE = re.compile(
    r"\b(?:dissatisfied|unsatisfied|disagree|unlikely|never|rarely|poor|bad|worse|"
    r"not\s+(?:at\s+all|(?:very\s+)?(?:satisfied|agree|likely|important|interested|good|often)))\b",
    re.I,
)


def _try_number(text: str) -> float | None:
  try:
    val = float(text.strip())
    return val if math.isfinite(val) else None
  except ValueError:
    return None


def likert_ranks(options: Sequence[str]) -> np.ndarray:
  """1-based rank per ranked option, NaN for unranked options (SPEC 1.2).

  Numeric scales rank by numeric value (higher number, higher rank); word
  scales follow display order, reversed when the list runs from a positive end
  (for example "Very satisfied") to a negative end.
  """
  ranked = [i for i, o in enumerate(options) if not is_unranked_option(o)]
  ranks = np.full(len(options), np.nan)
  if not ranked:
    return ranks
  nums = [_try_number(options[i]) for i in ranked]
  if all(v is not None for v in nums):
    ranked = [i for i, _ in sorted(zip(ranked, nums, strict=True), key=lambda p: (p[1], p[0]))]
  else:
    first, last = options[ranked[0]].lower(), options[ranked[-1]].lower()
    first_pos = bool(_POS_POLARITY_RE.search(first)) and not bool(_NEG_POLARITY_RE.search(first))
    last_neg = bool(_NEG_POLARITY_RE.search(last))
    if first_pos and last_neg:
      ranked = ranked[::-1]
  ranks[ranked] = np.arange(1, len(ranked) + 1)
  return ranks


def likert_values(options: Sequence[str]) -> np.ndarray:
  """Likert ranks rescaled to [0, 1]; NaN for unranked options (SPEC 1.2)."""
  ranks = likert_ranks(options)
  n_ranked = int(np.isfinite(ranks).sum())
  return (ranks - 1.0) / (n_ranked - 1.0) if n_ranked >= 2 else np.where(
      np.isfinite(ranks), 0.0, np.nan)


_INTEGRAL_FLOAT_RE = re.compile(r"^-?\d+\.0+$")


def answer_index(answer: object, options: Sequence[str]) -> int | None:
  """Exact, then case-insensitive, then 1-based integer index; else None."""
  ans = _text(answer)
  if not ans or not options:
    return None
  for i, opt in enumerate(options):
    if ans == opt:
      return i
  low = ans.lower()
  for i, opt in enumerate(options):
    if low == opt.lower():
      return i
  if _INTEGRAL_FLOAT_RE.match(ans):
    int_ans = ans.split(".", 1)[0]
    for i, opt in enumerate(options):
      if int_ans == opt:
        return i
    if int_ans.isascii() and int_ans.isdecimal() and 1 <= int(int_ans) <= len(options):
      return int(int_ans) - 1
  if ans.isascii() and ans.isdecimal() and 1 <= int(ans) <= len(options):
    return int(ans) - 1
  return None


def answer_set(answer: object, options: Sequence[str]) -> frozenset[int] | None:
  """Multi-select parsing (SPEC 1.2); None when the answer is missing."""
  if isinstance(answer, (list, tuple, np.ndarray)):
    parts = [str(x).strip() for x in answer if str(x).strip()]
  else:
    s = _text(answer)
    if not s:
      parts = []
    elif s.startswith("[") and s.endswith("]"):
      try:
        parsed = json.loads(s)
        parts = ([str(x).strip() for x in parsed if str(x).strip()]
                 if isinstance(parsed, list) else [p.strip() for p in s.split(";") if p.strip()])
      except json.JSONDecodeError:
        parts = [p.strip() for p in s.split(";") if p.strip()]
    else:
      parts = [p.strip() for p in s.split(";") if p.strip()]
  hits = {i for i in (answer_index(p, options) for p in parts) if i is not None}
  return frozenset(hits) if hits else None


def _encode_answer(answer: str, options: Sequence[str], qtype: str) -> np.ndarray | None:
  row = np.zeros(len(options), dtype=bool)
  if qtype == "multi_select":
    chosen = answer_set(answer, options)
    if chosen is None:
      return None
    row[list(chosen)] = True
    return row
  idx = answer_index(answer, options)
  if idx is None:
    return None
  row[idx] = True
  return row


def encode_items(df: pd.DataFrame, *, human_col: str = "ground_truth_point",
                 twin_col: str = "predicted_response_text") -> list[Item]:
  """Encodes every closed item of a normalized table (SPEC 1.2).

  Items without options or without any valid human answer are skipped.
  Output is sorted by (study_id, key) for determinism.
  """
  items = []
  closed = df[df["question_type"].isin(CLOSED_TYPES)]
  for (study_id, key), grp in closed.groupby(["study_id", "data_description"], sort=True):
    options = tuple(parse_options(grp["options"].iloc[0]))
    qtype = str(grp["question_type"].iloc[0])
    if len(options) < 2:
      continue
    grp = grp.sort_values(["user_id", "iteration_id"], kind="stable")
    users, human, twin, valid = [], [], [], []
    for uid, h_ans, t_ans in zip(grp["user_id"], grp[human_col], grp[twin_col], strict=True):
      h_row = _encode_answer(_text(h_ans), options, qtype)
      if h_row is None:
        continue
      t_row = _encode_answer(_text(t_ans), options, qtype)
      users.append(str(uid))
      human.append(h_row)
      twin.append(t_row if t_row is not None else np.zeros(len(options), dtype=bool))
      valid.append(t_row is not None)
    if not users:
      continue
    qid = str(grp["question_id"].iloc[0]) if "question_id" in grp.columns else ""
    items.append(Item(study_id=str(study_id), key=str(key), question_id=qid, qtype=qtype,
                      options=options, users=tuple(users), human=np.array(human, dtype=bool),
                      twin=np.array(twin, dtype=bool), twin_valid=np.array(valid, dtype=bool)))
  return items


def load_profile(path: str | pathlib.Path) -> pd.DataFrame:
  """Human profile table with columns User, Study id, Data description, Data point."""
  df = read_table(path)
  reject_weights(df, "profile")
  out = df.copy()
  aliases = (
      ("User", ("User", "user_id", "respondent_id", "persona_id", "participant_id")),
      ("Study id", ("Study id", "study_id")),
      ("Data description", ("Data description", "data_description", "question_text", "question")),
      ("Data point", ("Data point", "data_point", "ground_truth_point", "value", "answer")),
  )
  for target, source in map_column_aliases(out.columns, aliases).items():
    out[target] = out[source]
  if "Study id" not in out.columns:
    out["Study id"] = "Profile"
  req = ("User", "Study id", "Data description", "Data point")
  missing = [c for c in req if c not in out.columns]
  if missing:
    raise ValueError(f"Profile table is missing required columns {missing}.")
  for col in req:
    out[col] = [_text(v) for v in out[col]]
  blank = (out["User"] == "") & (out["Data description"] == "") & (out["Data point"] == "")
  if blank.any():
    out = out.loc[~blank].copy()
  return out[list(req)].reset_index(drop=True)


CODED_LABEL_COLUMNS = (
    "study_id", "rq_id", "user_id", "coded_variable", "human_label", "twin_label",
    "human_valid", "twin_valid", "options_json", "iteration_id", "multi",
)
_CODED_DESC_RE = re.compile(r"Coded label\s+([^/]+)/([^/]+)/([^\s.]+)")


def load_coded_labels(path: str | pathlib.Path) -> pd.DataFrame:
  """Coded labels in either layout of SPEC 1.6, returned in the label layout."""
  df = read_table(path)
  reject_weights(df, "coded_labels")
  if df.empty:
    return pd.DataFrame(columns=list(CODED_LABEL_COLUMNS))
  out = df.copy()
  if "user_id" not in out.columns:
    for cand in ("User", "respondent_id", "persona_id"):
      if cand in out.columns:
        out["user_id"] = out[cand]
        break
  if "study_id" not in out.columns and "Study id" in out.columns:
    out["study_id"] = out["Study id"]

  is_label_layout = {"human_label", "twin_label"}.issubset(out.columns)
  is_pred_layout = {"ground_truth_point", "predicted_response_text", "data_description"}.issubset(
      out.columns)
  if not is_label_layout and not is_pred_layout:
    raise ValueError("Coded labels must have (human_label, twin_label) or "
                     "(ground_truth_point, predicted_response_text, data_description).")
  if "user_id" not in out.columns:
    raise ValueError("Coded labels table is missing required column 'user_id'.")

  if not is_label_layout:
    out["human_label"] = out["ground_truth_point"]
    out["twin_label"] = out["predicted_response_text"]
    descs = [_text(v) for v in out["data_description"]]
    if "coded_variable" not in out.columns:
      sids, rqs, cvars = [], [], []
      has_sid, has_rq = "study_id" in out.columns, "rq_id" in out.columns
      for i, desc in enumerate(descs):
        m = _CODED_DESC_RE.search(desc)
        sids.append(_text(out["study_id"].iloc[i]) if has_sid else (m.group(1) if m else "study_1"))
        rqs.append(_text(out["rq_id"].iloc[i]) if has_rq else (m.group(2) if m else ""))
        cvars.append(m.group(3) if m else (_text(out["question_id"].iloc[i])
                     if "question_id" in out.columns and _text(out["question_id"].iloc[i]) else desc))
      out["study_id"], out["rq_id"], out["coded_variable"] = sids, rqs, cvars
    if "options_json" not in out.columns:
      raw_opts = out["options"] if "options" in out.columns else [None] * len(out)
      opts_json = []
      for desc, opt_val in zip(descs, raw_opts, strict=True):
        opts = parse_options(opt_val) or extract_inline_options(desc)
        if not opts and (desc.lstrip().startswith("[") or ";" in desc or "|" in desc):
          opts = parse_options(desc)
        opts_json.append(json.dumps(opts))
      out["options_json"] = opts_json
  else:
    if "options_json" not in out.columns:
      raw_opts = out["options"] if "options" in out.columns else [None] * len(out)
      out["options_json"] = [json.dumps(parse_options(v)) for v in raw_opts]

  if "study_id" not in out.columns:
    out["study_id"] = "study_1"
  if "rq_id" not in out.columns:
    out["rq_id"] = ""
  if "coded_variable" not in out.columns:
    raise ValueError("Coded labels table is missing 'coded_variable'.")

  for col in ("study_id", "rq_id", "user_id", "coded_variable", "human_label", "twin_label"):
    out[col] = [_text(v) for v in out[col]]
  out["options_json"] = [json.dumps(parse_options(v)) for v in out["options_json"]]
  out["human_valid"] = (
      [_as_bool(v, col="human_valid") for v in out["human_valid"]]
      if "human_valid" in out.columns else [h != "" for h in out["human_label"]]
  )
  out["twin_valid"] = (
      [_as_bool(v, col="twin_valid") for v in out["twin_valid"]]
      if "twin_valid" in out.columns else [t != "" for t in out["twin_label"]]
  )
  iter_raw = out["iteration_id"] if "iteration_id" in out.columns else pd.Series(1, index=out.index)
  out["iteration_id"] = _parse_iteration_ids(iter_raw.tolist())
  # Multi-select flag per variable: explicit column, else a "[multiple]" description,
  # else any ';'-joined label of that variable.
  if "multi" in out.columns:
    row_multi = [_as_bool(v, col="multi") for v in out["multi"]]
  elif "data_description" in out.columns:
    row_multi = [_text(d).lower().startswith("[multiple]") for d in out["data_description"]]
  else:
    row_multi = [";" in h or ";" in tl for h, tl in zip(out["human_label"], out["twin_label"],
                                                         strict=True)]
  out["multi"] = row_multi
  out["multi"] = out.groupby(["study_id", "rq_id", "coded_variable"])["multi"].transform("any")
  return out[list(CODED_LABEL_COLUMNS)].reset_index(drop=True)


def melt_wide(human_wide: pd.DataFrame, twin_wide: pd.DataFrame, *, id_col: str,
              study_id: str = "study_1") -> pd.DataFrame:
  """Converts paired wide tables (one column per question) to the long format."""
  reject_weights(human_wide, "human_wide")
  reject_weights(twin_wide, "twin_wide")
  if id_col not in human_wide.columns or id_col not in twin_wide.columns:
    raise ValueError(f"Both wide tables must contain id_col={id_col!r}.")
  twin_cols = set(twin_wide.columns)
  shared = [c for c in human_wide.columns if c != id_col and c in twin_cols]
  if not shared:
    raise ValueError("No shared question columns between wide tables.")
  h_long = human_wide[[id_col] + shared].melt(
      id_vars=[id_col], var_name="q", value_name="ground_truth_point")
  t_long = twin_wide[[id_col] + shared].melt(
      id_vars=[id_col], var_name="q", value_name="predicted_response_text")
  merged = h_long.merge(t_long, on=[id_col, "q"], how="inner").rename(columns={id_col: "user_id"})
  merged["study_id"] = study_id
  opt_lookup: dict[str, list[str]] = {}
  for q_name, grp in merged.groupby("q", sort=False):
    qs = str(q_name)
    inline = extract_inline_options(qs)
    if inline:
      opt_lookup[qs] = inline
      continue
    is_multi = qs.lstrip().lower().startswith("[multiple]")
    vals_set: set[str] = set()
    for v in grp["ground_truth_point"]:
      s = _text(v)
      if not s:
        continue
      if is_multi:
        vals_set.update(parse_options(s))
      else:
        vals_set.add(s)
    vals = sorted(vals_set)
    if 2 <= len(vals) <= 12 and all(len(v) <= 60 for v in vals):
      opt_lookup[qs] = vals
  descs, opts_col = [], []
  for q_name in merged["q"]:
    qs = str(q_name)
    opts = opt_lookup.get(qs, [])
    if qs.lstrip().lower().startswith(("[single]", "[multiple]", "[open]")):
      descs.append(qs)
    else:
      descs.append(f"[single] {qs}" if opts else f"[open] {qs}")
    opts_col.append(json.dumps(opts) if opts else "")
  merged["data_description"] = descs
  merged["options"] = opts_col
  return normalize_predictions(merged.drop(columns=["q"]))
