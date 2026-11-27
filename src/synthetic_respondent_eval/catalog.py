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
"""Question catalog: proposal, loading, and role filtering (SPEC 1.4)."""

from __future__ import annotations

import pathlib
import re
import warnings

import pandas as pd

from synthetic_respondent_eval.data import _text, read_table, reject_weights

ROLES = (
    "standard_target",
    "concept_or_ab_stimulus",
    "profile_duplicate_target",
    "grounding_or_slicing_attribute",
    "exclude",
)
HEADLINE_ROLES = ("standard_target", "concept_or_ab_stimulus")
DUPLICATE_ROLES = ("profile_duplicate_target",)
CATALOG_COLUMNS = ("study_id", "question_text", "question_id", "question_type",
                   "question_role", "notes")

_PREFIX_RE = re.compile(r"^\[(?:single|multiple|open|open_text|open-ended)\]\s*", re.I)
_CONCEPT_RE = re.compile(r"\b(concept|variant|stimulus|prototype|a/b)\b", re.I)


def _strip_prefix(text: str) -> str:
  return _PREFIX_RE.sub("", text.strip()).strip().lower()


def propose_catalog(predictions: pd.DataFrame, profile: pd.DataFrame | None = None) -> pd.DataFrame:
  """Drafts a catalog with one row per (study_id, item) and a suggested role.

  Heuristics: items whose text matches a profile attribute question are
  `profile_duplicate_target`; items naming a concept, variant, or stimulus are
  `concept_or_ab_stimulus`; open-ended items stay `standard_target` (they are
  scored through coded labels); everything else is `standard_target`. The
  `notes` column says why. Must not read synthetic answers.
  """
  if predictions.empty:
    return pd.DataFrame(columns=list(CATALOG_COLUMNS))

  profile_attrs: list[str] = []
  if profile is not None and not profile.empty:
    desc_col = next((c for c in ("Data description", "data_description", "question_text")
                     if c in profile.columns), None)
    if desc_col is not None:
      seen_attrs: set[str] = set()
      for val in profile[desc_col]:
        cleaned = _strip_prefix(_text(val))
        if len(cleaned) >= 2 and cleaned not in seen_attrs:
          seen_attrs.add(cleaned)
          profile_attrs.append(cleaned)

  has_qid = "question_id" in predictions.columns
  has_qtype = "question_type" in predictions.columns
  seen: set[tuple[str, str]] = set()
  rows: list[dict[str, str]] = []
  for idx in range(len(predictions)):
    sid = _text(predictions["study_id"].iloc[idx]) if "study_id" in predictions.columns else "study_1"
    desc = _text(predictions["data_description"].iloc[idx])
    if (sid, desc) in seen:
      continue
    seen.add((sid, desc))
    qid = _text(predictions["question_id"].iloc[idx]) if has_qid else ""
    qtype = _text(predictions["question_type"].iloc[idx]) if has_qtype else ""
    stripped = _strip_prefix(desc)

    matched_attr = next(
        (attr for attr in profile_attrs
         if stripped == attr or (len(attr) >= 3 and re.search(rf"\b{re.escape(attr)}\b", stripped))),
        None,
    )
    if matched_attr is not None:
      role, note = "profile_duplicate_target", f"matches profile attribute: {matched_attr}"
    elif _CONCEPT_RE.search(desc):
      role, note = "concept_or_ab_stimulus", "mentions concept/variant/stimulus"
    elif qtype == "open_ended_text":
      role, note = "standard_target", "open-ended (scored via coded labels)"
    else:
      role, note = "standard_target", "default"

    rows.append({
        "study_id": sid,
        "question_text": desc,
        "question_id": qid,
        "question_type": qtype,
        "question_role": role,
        "notes": note,
    })
  return pd.DataFrame(rows, columns=list(CATALOG_COLUMNS))


def _map_catalog_headers(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()
  by_lower = {str(c).strip().lower(): c for c in out.columns}
  aliases = {
      "study_id": ("study_id", "study id"),
      "question_text": ("question_text", "data_description", "data description"),
      "question_id": ("question_id",),
      "question_type": ("question_type",),
      "question_role": ("question_role", "role"),
      "notes": ("notes",),
  }
  for target, cands in aliases.items():
    if target not in out.columns:
      for cand in cands:
        if cand in by_lower:
          out[target] = out[by_lower[cand]]
          break
  return out


def load_catalog(path: str | pathlib.Path, *, strict: bool = False) -> pd.DataFrame:
  """Reads a catalog CSV; unknown roles raise when `strict`, else warn and
  fall back to `standard_target`."""
  df = read_table(path)
  reject_weights(df, "catalog")
  if df.empty:
    return pd.DataFrame(columns=list(CATALOG_COLUMNS))
  out = _map_catalog_headers(df)
  for col in CATALOG_COLUMNS:
    if col not in out.columns:
      out[col] = ""
    out[col] = [_text(v) for v in out[col]]
  non_blank = out[list(CATALOG_COLUMNS)].ne("").any(axis=1)
  out = out.loc[non_blank].reset_index(drop=True)
  if out.empty:
    return pd.DataFrame(columns=list(CATALOG_COLUMNS))
  roles: list[str] = []
  for i, raw_role in enumerate(out["question_role"]):
    role = _text(raw_role).lower()
    if not role:
      role = "standard_target"
    elif role not in ROLES:
      if strict:
        raise ValueError(f"Unknown question_role {raw_role!r} in column 'question_role' at row {i}.")
      warnings.warn(
          f"Row {i}: unknown question_role {raw_role!r} in column 'question_role'; "
          "falling back to 'standard_target'.",
          UserWarning,
          stacklevel=2,
      )
      role = "standard_target"
    roles.append(role)
  out["question_role"] = roles
  seen_ids: dict[tuple[str, str], int] = {}
  seen_texts: dict[tuple[str, str], int] = {}
  for i in range(len(out)):
    sid = out["study_id"].iloc[i]
    qid = out["question_id"].iloc[i]
    qtxt = out["question_text"].iloc[i]
    if qid:
      if (sid, qid) in seen_ids:
        raise ValueError(
            f"Duplicate catalog rows {seen_ids[(sid, qid)]} and {i} for ({sid!r}, question_id={qid!r}).")
      seen_ids[(sid, qid)] = i
    if qtxt:
      if (sid, qtxt) in seen_texts:
        raise ValueError(
            f"Duplicate catalog rows {seen_texts[(sid, qtxt)]} and {i} for ({sid!r}, {qtxt!r}).")
      seen_texts[(sid, qtxt)] = i
  return out[list(CATALOG_COLUMNS)].reset_index(drop=True)


def split_by_role(predictions: pd.DataFrame, catalog: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
  """Returns (headline rows, profile-duplicate rows, row counts per role).

  Rows match the catalog on (study_id, question_id) when both have ids, else on
  (study_id, trimmed question text). Rows absent from the catalog are headline.
  """
  by_id: dict[tuple[str, str], tuple[int, str]] = {}
  by_text: dict[tuple[str, str], tuple[int, str]] = {}
  if not catalog.empty:
    cat = _map_catalog_headers(catalog)
    sid_col = "study_id" if "study_id" in cat.columns else None
    has_cat_sid = sid_col is not None and any(_text(v) for v in cat[sid_col])
    default_sid = ""
    if not has_cat_sid:
      pred_studies = (
          sorted({_text(v) for v in predictions["study_id"] if _text(v)})
          if "study_id" in predictions.columns else ["study_1"]
      )
      if len(pred_studies) == 1:
        default_sid = pred_studies[0]
      else:
        raise ValueError(
            f"catalog has no study_id column but predictions have {len(pred_studies)} studies.")
    has_cat_qid = "question_id" in cat.columns
    for idx in range(len(cat)):
      sid = (_text(cat[sid_col].iloc[idx]) if sid_col is not None else "") or default_sid
      qtxt = _text(cat["question_text"].iloc[idx]) if "question_text" in cat.columns else ""
      qid = _text(cat["question_id"].iloc[idx]) if has_cat_qid else ""
      raw_role = _text(cat["question_role"].iloc[idx]) if "question_role" in cat.columns else ""
      role = raw_role.lower() or "standard_target"
      if role not in ROLES:
        role = "standard_target"
      if qid:
        if (sid, qid) in by_id:
          raise ValueError(
              f"Duplicate catalog rows {by_id[(sid, qid)][0]} and {idx} for ({sid!r}, question_id={qid!r}).")
        by_id[(sid, qid)] = (idx, role)
      if qtxt:
        if (sid, qtxt) in by_text:
          raise ValueError(
              f"Duplicate catalog rows {by_text[(sid, qtxt)][0]} and {idx} for ({sid!r}, {qtxt!r}).")
        by_text[(sid, qtxt)] = (idx, role)

  has_pred_qid = "question_id" in predictions.columns
  row_roles: list[str] = []
  for idx in range(len(predictions)):
    sid = _text(predictions["study_id"].iloc[idx]) if "study_id" in predictions.columns else "study_1"
    qid = _text(predictions["question_id"].iloc[idx]) if has_pred_qid else ""
    qtxt = _text(predictions["data_description"].iloc[idx])
    id_hit = by_id.get((sid, qid)) if qid else None
    text_hit = by_text.get((sid, qtxt)) if qtxt else None
    if id_hit is not None and text_hit is not None and id_hit[0] != text_hit[0]:
      raise ValueError(
          f"Duplicate catalog rows {id_hit[0]} and {text_hit[0]} match item "
          f"({sid!r}, question_id={qid!r}, {qtxt!r}).")
    if id_hit is not None:
      row_roles.append(id_hit[1])
    elif text_hit is not None:
      row_roles.append(text_hit[1])
    else:
      row_roles.append("standard_target")

  roles_ser = pd.Series(row_roles, index=predictions.index)
  headline = predictions[roles_ser.isin(HEADLINE_ROLES)].copy()
  duplicates = predictions[roles_ser.isin(DUPLICATE_ROLES)].copy()
  counts = {role: int((roles_ser == role).sum()) for role in ROLES}
  return headline, duplicates, counts
