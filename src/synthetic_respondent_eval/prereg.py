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
"""Pre-registration: canonical hashes, spec lock, ledger, checks, status (SPEC 2)."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import math
import os
import pathlib
import shutil
from collections.abc import Sequence
from typing import Any, cast

import pandas as pd

from synthetic_respondent_eval import __version__, coding, data, specs

_NON_NEUTRAL_RE = coding.SIDE_WORDS_RE


def _sha256_bytes(payload: bytes) -> str:
  return hashlib.sha256(payload).hexdigest()


def canonical_json_sha256(obj_or_path: object) -> str:
  """SHA-256 of canonical JSON (sorted keys, compact separators, UTF-8)."""
  obj = obj_or_path
  if isinstance(obj_or_path, pathlib.Path):
    obj = json.loads(obj_or_path.read_text(encoding="utf-8-sig"))
  elif isinstance(obj_or_path, str) and pathlib.Path(obj_or_path).is_file():
    obj = json.loads(pathlib.Path(obj_or_path).read_text(encoding="utf-8-sig"))
  text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
  return _sha256_bytes(text.encode("utf-8"))


def _cell_str(value: object) -> str:
  if value is None:
    return ""
  try:
    if pd.isna(value):
      return ""
  except (TypeError, ValueError):
    pass
  return str(value)


def table_sha256(df: pd.DataFrame | None) -> str:
  """SHA-256 of a table with sorted columns and rows (empty table hashes '')."""
  if df is None or (df.empty and len(df.columns) == 0):
    return ""
  cols = sorted(df.columns, key=str)
  norm = pd.DataFrame({c: [_cell_str(v) for v in df[c]] for c in cols})
  if not norm.empty:
    norm = norm.sort_values(by=cols, kind="mergesort").reset_index(drop=True)
  return _sha256_bytes(norm.to_csv(index=False).encode("utf-8"))


class Ledger:
  """Append-only JSONL ledger with a SHA-256 chain over lines (SPEC 2)."""

  def __init__(self, path: str | pathlib.Path):
    self.path = pathlib.Path(path)

  def _raw_lines(self) -> list[str]:
    if not self.path.exists():
      return []
    return self.path.read_text(encoding="utf-8-sig").splitlines()

  def append(self, event: str, **fields: object) -> dict:
    self.path.parent.mkdir(parents=True, exist_ok=True)
    lines = self._raw_lines()
    prev_hash = _sha256_bytes(lines[-1].encode("utf-8")) if lines else ""
    entry = {
        "event": event,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tool_version": __version__,
        **fields,
        "prev_line_sha256": prev_hash,
    }
    raw = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    with self.path.open("a", encoding="utf-8") as fh:
      fh.write(raw + "\n")
    return entry

  def entries(self) -> list[dict]:
    out: list[dict] = []
    for line in self._raw_lines():
      if not line.strip():
        continue
      try:
        obj = json.loads(line)
      except json.JSONDecodeError:
        continue
      if isinstance(obj, dict):
        out.append(obj)
    return out

  def verify(self) -> list[str]:
    """Problems found (edited, reordered, or deleted lines); empty when intact."""
    lines = self._raw_lines()
    problems: list[str] = []
    for idx, raw in enumerate(lines):
      lineno = idx + 1
      try:
        obj = json.loads(raw)
      except json.JSONDecodeError as exc:
        problems.append(f"line {lineno}: invalid JSON ({exc})")
        continue
      if not isinstance(obj, dict):
        problems.append(f"line {lineno}: expected JSON object")
        continue
      expected_prev = "" if idx == 0 else _sha256_bytes(lines[idx - 1].encode("utf-8"))
      actual_prev = obj.get("prev_line_sha256")
      if actual_prev != expected_prev:
        msg = "first entry has non-empty prev_line_sha256" if idx == 0 else "prev_line_sha256 mismatch"
        problems.append(f"line {lineno}: {msg} (edited, reordered, or deleted line)")
    return problems

  def last(self, event: str) -> dict | None:
    for entry in reversed(self.entries()):
      if entry.get("event") == event:
        return entry
    return None


@dataclasses.dataclass
class CheckReport:
  errors: list[str]
  warnings: list[str]
  next_step: str

  @property
  def ok(self) -> bool:
    return not self.errors


def _iter_check_item_refs(check: specs.CheckSpec) -> list[str]:
  refs: list[str] = []
  if check.item:
    refs.append(check.item)
  stat_objs = [check.stat, check.stat_a, check.stat_b, check.stat_c, check.stat_d, *check.stats]
  for st in stat_objs:
    if st is not None:
      if st.item:
        refs.append(st.item)
      if st.corr_item_y:
        refs.append(st.corr_item_y)
  return refs


def _resolve_item_ref(
    ref: str, study_items: list[tuple[str, str, list[str]]]
) -> tuple[str, list[str] | None]:
  """Resolves ref by exact question_id, exact text, then unique prefix."""
  candidates = (
      [opts for qid, _, opts in study_items if qid and qid == ref],
      [opts for _, desc, opts in study_items if desc == ref],
      [opts for _, desc, opts in study_items if desc.startswith(ref)],
  )
  for hits in candidates:
    if len(hits) == 1:
      return "ok", hits[0]
    if len(hits) > 1:
      return "ambiguous", None
  return "unknown", None


def _check_catalog(catalog: pd.DataFrame, errors: list[str]) -> None:
  if "question_role" not in catalog.columns:
    errors.append("Catalog is missing 'question_role' column.")
    return
  for idx, row in catalog.iterrows():
    role = _cell_str(row.get("question_role")).strip()
    if role not in specs.VALID_ROLES:
      q = _cell_str(row.get("question_text") or row.get("question_id") or idx)
      errors.append(f"Unknown catalog role {role!r} for {q!r}.")


def _check_coding_spec(
    coding_spec_path: str, errors: list[str], warnings: list[str]
) -> dict[tuple[str, str, str], tuple[bool, list[str]]]:
  cpath = pathlib.Path(coding_spec_path)
  try:
    raw = json.loads(cpath.read_text(encoding="utf-8-sig"))
  except json.JSONDecodeError as exc:
    errors.append(f"Invalid JSON in {cpath.name} (line {exc.lineno}): {exc.msg}.")
    return {}
  coding_vars: dict[tuple[str, str, str], tuple[bool, list[str]]] = {}
  body = raw.get("coding_spec", raw) if isinstance(raw, dict) else raw
  raw_rqs: list[dict] = []
  if isinstance(body, dict):
    if "rqs" in body and isinstance(body["rqs"], list):
      raw_rqs = [r for r in body["rqs"] if isinstance(r, dict)]
    elif "variables" in body and isinstance(body["variables"], list):
      grouped: dict[tuple[str, str], list[dict]] = {}
      for var in body["variables"]:
        if isinstance(var, dict):
          key = (str(var.get("study_id", "")).strip(), str(var.get("rq_id", "")).strip())
          grouped.setdefault(key, []).append(var)
      raw_rqs = [
          {"study_id": sid, "rq_id": rid, "research_question": "", "variables": vs}
          for (sid, rid), vs in grouped.items()
      ]
  for rq in raw_rqs:
    sid = str(rq.get("study_id", "")).strip()
    rid = str(rq.get("rq_id", "")).strip()
    rq_txt = str(rq.get("research_question", "")).strip()
    if m := _NON_NEUTRAL_RE.search(rq_txt):
      warnings.append(f"Research question for {sid}/{rid} may be non-neutral ({m.group(0)!r}).")
    raw_vars = rq.get("variables")
    for var in raw_vars if isinstance(raw_vars, list) else ():
      if not isinstance(var, dict):
        continue
      vname = str(var.get("name") or var.get("var_name") or "").strip()
      raw_cats = var.get("categories")
      cats = [str(c).strip() for c in (raw_cats if isinstance(raw_cats, list) else ())]
      if len(cats) < 2 or "Not expressed" not in cats:
        errors.append(f"Coding variable {sid}/{rid}/{vname!r} needs >=2 categories with 'Not expressed'.")
      cq = str(var.get("coding_question") or var.get("coding_prompt") or "").strip()
      if m := _NON_NEUTRAL_RE.search(cq):
        warnings.append(f"Coding question for {sid}/{rid}/{vname!r} may be non-neutral ({m.group(0)!r}).")
      for cat in cats:
        if m := _NON_NEUTRAL_RE.search(cat):
          warnings.append(
              f"Coding category {cat!r} for {sid}/{rid}/{vname!r} may be non-neutral ({m.group(0)!r})."
          )
  try:
    for rq_cs in specs.load_coding_specs(raw):
      for v in rq_cs.variables:
        coding_vars[(rq_cs.study_id, rq_cs.rq_id, v.name)] = (v.multi, list(v.categories))
  except ValueError as exc:
    errors.append(f"Invalid coding spec: {exc}")
  return coding_vars


def _coded_vars_from_labels(
    coded_labels: pd.DataFrame | None,
) -> dict[tuple[str, str, str], tuple[bool, list[str]]]:
  out: dict[tuple[str, str, str], tuple[bool, list[str]]] = {}
  if coded_labels is None or coded_labels.empty:
    return out
  req = {"study_id", "rq_id", "coded_variable"}
  if not req.issubset(coded_labels.columns):
    return out
  for key, grp in coded_labels.groupby(["study_id", "rq_id", "coded_variable"], sort=False):
    sid, rid, vname = cast(tuple[Any, Any, Any], key)
    opts = data.parse_options(grp["options_json"].iloc[0]) if "options_json" in grp.columns else []
    if not opts:
      opts = ["Not expressed", "Expressed"]
    multi = bool(grp["multi"].iloc[0]) if "multi" in grp.columns else False
    out[(str(sid), str(rid), str(vname))] = (multi, opts)
  return out


def _collapse_duplicates(messages: list[str]) -> list[str]:
  counts: dict[str, int] = {}
  for msg in messages:
    counts[msg] = counts.get(msg, 0) + 1
  return [f"{msg} ({n}x)" if n > 1 else msg for msg, n in counts.items()]


def _check_rq_specs(
    rq_specs_path: str,
    preds: pd.DataFrame,
    profile: pd.DataFrame | None,
    coding_vars: dict[tuple[str, str, str], tuple[bool, list[str]]] | None,
    min_personas: int,
    errors: list[str],
    warnings: list[str],
) -> None:
  rpath = pathlib.Path(rq_specs_path)
  try:
    raw = json.loads(rpath.read_text(encoding="utf-8-sig"))
  except json.JSONDecodeError as exc:
    errors.append(f"Invalid JSON in {rpath.name} (line {exc.lineno}): {exc.msg}.")
    return
  if isinstance(raw, dict):
    if not ("specs" in raw or "research_questions" in raw):
      try:
        specs.load_rq_specs(raw)
      except (ValueError, KeyError, TypeError) as exc:
        errors.append(f"Invalid RQ specs in {rpath.name}: {exc}")
        return
    else:
      if "specs" in raw and "research_questions" in raw:
        warnings.append(
            f"RQ specs in {rpath.name} contains both 'specs' and 'research_questions'; using 'specs'."
        )
      unknown_extra = [k for k in raw if k not in specs.RQ_ROOT_KEYS and k not in specs.RQ_METADATA_KEYS]
      if unknown_extra:
        warnings.append(f"RQ specs in {rpath.name} has unknown root key(s) {unknown_extra} (ignored).")
  raw_list = raw.get("specs") or raw.get("research_questions") or [] if isinstance(raw, dict) else raw
  valid_rqs: list[specs.RQSpec] = []
  for entry in raw_list if isinstance(raw_list, list) else []:
    if not isinstance(entry, dict):
      continue
    bad_type = False
    raw_chks = entry.get("checks")
    for chk in raw_chks if isinstance(raw_chks, list) else ():
      if isinstance(chk, dict):
        ctype = str(chk.get("type", "")).strip()
        if ctype not in specs.CHECK_TYPES:
          errors.append(f"RQ {entry.get('study_id')}/{entry.get('rq_id')}: unknown check type {ctype!r}.")
          bad_type = True
    if not bad_type:
      try:
        valid_rqs.extend(specs.load_rq_specs([entry]))
      except (ValueError, KeyError, TypeError) as exc:
        errors.append(f"Invalid RQ spec {entry.get('rq_id')!r}: {exc}")

  study_items_map: dict[str, list[tuple[str, str, list[str]]]] = {}
  for key, grp in preds.groupby(["study_id", "data_description"], sort=False):
    sid, desc = cast(tuple[Any, Any], key)
    qid = _cell_str(grp["question_id"].iloc[0])
    opts = data.parse_options(grp["options"].iloc[0])
    study_items_map.setdefault(str(sid), []).append((qid, str(desc), opts))
  if coding_vars:
    for (sid, rid, vname), (multi, opts) in coding_vars.items():
      cdesc = specs.coded_item_description(sid, rid, vname, multi=multi)
      study_items_map.setdefault(sid, []).append((f"coded:{sid}:{rid}:{vname}", cdesc, opts))

  has_profile = profile is not None and not profile.empty
  profile_attrs: set[str] = set()
  if has_profile and profile is not None:
    desc_col = "Data description" if "Data description" in profile.columns else (
        "data_description" if "data_description" in profile.columns else ""
    )
    if desc_col:
      profile_attrs = {_cell_str(v).strip() for v in profile[desc_col] if _cell_str(v).strip()}
    else:
      profile_attrs = set(map(str, profile.columns))
  study_humans = preds[preds["ground_truth_point"] != ""].groupby("study_id")["user_id"].nunique().to_dict()

  def _resolve_options(ref: str, items: list[tuple[str, str, list[str]]], rq: specs.RQSpec) -> list[str] | None:
    if ref.startswith("coded:"):
      parts = ref.split(":", 3)
      if len(parts) != 4:
        errors.append(f"RQ {rq.study_id}/{rq.rq_id}: malformed coded ref {ref!r}.")
        return None
      if coding_vars is None:
        errors.append(f"RQ {rq.study_id}/{rq.rq_id} uses {ref}; pass --coding_spec or --coded_labels.")
        return None
      key = (parts[1], parts[2], parts[3])
      if key not in coding_vars:
        errors.append(f"RQ {rq.study_id}/{rq.rq_id}: unknown coded ref {ref!r}.")
        return None
      return coding_vars[key][1]
    status, opts = _resolve_item_ref(ref, items)
    if status == "unknown":
      errors.append(f"RQ {rq.study_id}/{rq.rq_id}: unknown item ref {ref!r}.")
    elif status == "ambiguous":
      errors.append(f"RQ {rq.study_id}/{rq.rq_id}: ambiguous item ref {ref!r}.")
    elif not opts:
      errors.append(f"RQ {rq.study_id}/{rq.rq_id}: item {ref!r} has no options.")
    else:
      return opts
    return None

  def _check_opts(ref: str, chosen: Sequence[str], valid_opts: list[str], rq: specs.RQSpec) -> None:
    valid_low = {o.strip().lower() for o in valid_opts}
    for opt in chosen:
      if opt.strip().lower() not in valid_low:
        errors.append(
            f"RQ {rq.study_id}/{rq.rq_id}: option {opt!r} not in valid options for {ref!r}: {valid_opts}."
        )

  for rq in valid_rqs:
    n_resp = int(study_humans.get(rq.study_id, 0))
    if n_resp < min_personas:
      warnings.append(f"RQ {rq.study_id}/{rq.rq_id}: study has {n_resp} respondents (< min_personas={min_personas}).")
    items = study_items_map.get(rq.study_id, [])
    for chk in rq.checks:
      if chk.segment is not None:
        if not has_profile:
          errors.append(f"RQ {rq.study_id}/{rq.rq_id}: segment check {chk.check_id!r} requires a profile table.")
          warnings.append("segment refs not checked: pass --profile.")
        else:
          seg_ref = chk.segment.item
          if not any(a == seg_ref or a.startswith(seg_ref) for a in profile_attrs):
            errors.append(
                f"RQ {rq.study_id}/{rq.rq_id}: segment attribute {seg_ref!r} not found in profile."
            )
      if chk.item:
        opts = _resolve_options(chk.item, items, rq)
        if opts is not None:
          to_check = list(chk.exclude_options)
          if chk.target_option is not None:
            to_check.append(chk.target_option)
          _check_opts(chk.item, to_check, opts, rq)
      for st in (chk.stat, chk.stat_a, chk.stat_b, chk.stat_c, chk.stat_d, *chk.stats):
        if st is None:
          continue
        if st.item:
          opts = _resolve_options(st.item, items, rq)
          if opts is not None and st.options:
            _check_opts(st.item, st.options, opts, rq)
        if st.corr_item_y:
          _resolve_options(st.corr_item_y, items, rq)


def check_inputs(predictions: pd.DataFrame, *, catalog: pd.DataFrame | None = None,
                 rq_specs_path: str | None = None, coding_spec_path: str | None = None,
                 coded_labels: pd.DataFrame | None = None,
                 profile: pd.DataFrame | None = None, min_personas: int = 8) -> CheckReport:
  """Validates inputs and specs against the data (SPEC 2, step 2)."""
  preds = data.normalize_predictions(predictions)
  errors: list[str] = []
  warnings: list[str] = []

  for key, grp in preds.groupby(["study_id", "data_description"], sort=True):
    sid, desc = cast(tuple[Any, Any], key)
    qtype = str(grp["question_type"].iloc[0])
    opts = data.parse_options(grp["options"].iloc[0])
    if qtype in data.CLOSED_TYPES and not opts:
      errors.append(f"Item {sid}/{desc!r} ({qtype}) has no options.")
    n_human = int(grp.loc[grp["ground_truth_point"] != "", "user_id"].nunique())
    if qtype in data.CLOSED_TYPES and n_human < 5:
      warnings.append(f"Item {sid}/{desc!r} has {n_human} human answers (< 5).")

  if catalog is not None:
    _check_catalog(catalog, errors)

  coding_vars: dict[tuple[str, str, str], tuple[bool, list[str]]] | None = None
  if coding_spec_path is not None or coded_labels is not None:
    coding_vars = _coded_vars_from_labels(coded_labels)
    if coding_spec_path is not None:
      coding_vars.update(_check_coding_spec(coding_spec_path, errors, warnings))

  if rq_specs_path is not None:
    _check_rq_specs(
        rq_specs_path, preds, profile, coding_vars, min_personas, errors, warnings
    )

  errors = _collapse_duplicates(errors)
  warnings = _collapse_duplicates(warnings)

  if errors:
    next_step = "Fix the errors above and re-run `synthetic-respondent-eval check`."
  elif catalog is None:
    next_step = "Run `synthetic-respondent-eval catalog` to draft questions_catalog.csv."
  elif rq_specs_path is None:
    next_step = "Create rq_specs.json and re-run `synthetic-respondent-eval check`."
  else:
    next_step = "Run `synthetic-respondent-eval lock` to freeze specs and human ceilings."
  return CheckReport(errors=errors, warnings=warnings, next_step=next_step)


_TWIN_CODE_COLS = frozenset({"twin_label", "twin_valid", "twin_evidence", "coding_error"})
_LOCKED_COPY_KEYS = (
    ("questions_catalog.csv", "catalog"),
    ("rq_specs.json", "rq_specs"),
    ("stance_coding.json", "coding_spec"),
    ("frozen_human_codes.csv", "human_codes"),
    ("frozen_ceilings.json", "frozen_ceilings"),
)


def _is_twin_code_col(col: object) -> bool:
  name = str(col)
  return name in _TWIN_CODE_COLS or (name.startswith("twin") and name.endswith("_coder2"))


def _human_codes_sha256(human_codes: pd.DataFrame | None) -> str:
  if human_codes is None or human_codes.empty:
    return ""
  cols = sorted(c for c in human_codes.columns if not _is_twin_code_col(c))
  if not cols:
    return ""
  return table_sha256(human_codes[cols])


def spec_hashes(*, catalog: pd.DataFrame | None, rq_specs_path: str | None,
                coding_spec_path: str | None, human_codes: pd.DataFrame | None) -> dict[str, str]:
  """Hashes of every locked input, keyed by name."""
  return {
      "catalog": table_sha256(catalog),
      "rq_specs": canonical_json_sha256(pathlib.Path(rq_specs_path)) if rq_specs_path else "",
      "coding_spec": canonical_json_sha256(pathlib.Path(coding_spec_path)) if coding_spec_path else "",
      "human_codes": _human_codes_sha256(human_codes),
  }


def _safe_lock_name(name: str) -> str:
  p = pathlib.PurePosixPath(name)
  if (not name or name in (".", "..") or "/" in name or "\\" in name
      or pathlib.Path(name).is_absolute() or len(pathlib.Path(name).parts) != 1 or ".." in p.parts):
    raise ValueError(f"Invalid locked file name: {name!r}")
  return name


def write_lock(lock_dir: str | pathlib.Path, *, hashes: dict[str, str],
               files: Sequence[tuple[str, pathlib.Path | pd.DataFrame]],
               ceilings: dict[tuple[str, str], float], ledger: Ledger) -> dict:
  """Writes 00_locked_specs/ (copies, hashes, frozen ceilings, lock_entry.json)
  and a `spec_lock` ledger event; returns the manifest."""
  dest = pathlib.Path(lock_dir)
  if dest.name != "00_locked_specs":
    dest = dest / "00_locked_specs"
  dest.mkdir(parents=True, exist_ok=True)
  dest_resolved = dest.resolve()

  copied: list[str] = []
  for name, src in files:
    target_name = _safe_lock_name(name)
    target_path = dest / target_name
    if target_path.resolve().parent != dest_resolved:
      raise ValueError(f"Locked file escapes lock_dir: {name!r}")
    if isinstance(src, pd.DataFrame):
      src.to_csv(target_path, index=False)
    else:
      shutil.copy2(src, target_path)
    copied.append(target_name)

  ceilings_list = [
      {"study_id": sid, "rq_id": rid, "ceiling": None if math.isnan(val) else float(val)}
      for (sid, rid), val in sorted(ceilings.items())
  ]
  ceil_path = dest / "frozen_ceilings.json"
  ceil_path.write_text(json.dumps(ceilings_list, sort_keys=True, indent=2) + "\n", encoding="utf-8")
  full_hashes = {**hashes, "frozen_ceilings": canonical_json_sha256(ceil_path)}
  (dest / "hashes.json").write_text(
      json.dumps(full_hashes, sort_keys=True, indent=2) + "\n", encoding="utf-8"
  )

  ledger_dir = ledger.path.resolve().parent
  try:
    rel_lock = os.path.relpath(dest.resolve(), ledger_dir)
  except ValueError:
    rel_lock = str(dest.resolve())
  entry = ledger.append("spec_lock", hashes=full_hashes, lock_dir=rel_lock)
  raw_lines = ledger._raw_lines()
  raw_line = raw_lines[-1] if raw_lines else json.dumps(entry, sort_keys=True, separators=(",", ":"))
  lock_id = _sha256_bytes(raw_line.encode("utf-8"))
  (dest / "lock_entry.json").write_text(raw_line + "\n", encoding="utf-8")
  print(f"lock_id: {lock_id}")
  return {
      "lock_dir": str(dest),
      "lock_id": lock_id,
      "hashes": full_hashes,
      "files": copied,
      "ceilings": ceilings_list,
  }


def lock_differences(ledger: Ledger, current: dict[str, str]) -> list[str]:
  """Names of locked inputs whose hash differs from the last `spec_lock`
  (all names when there is no lock)."""
  lock_entry = ledger.last("spec_lock")
  if lock_entry is None:
    return sorted(current.keys())
  locked_hashes = lock_entry.get("hashes", {})
  all_keys = sorted((set(current) | set(locked_hashes)) - ({"frozen_ceilings"} - set(current)))
  return [k for k in all_keys if current.get(k, "") != locked_hashes.get(k, "")]


def _hash_locked_copy(path: pathlib.Path, key: str) -> str:
  if key in ("rq_specs", "coding_spec", "frozen_ceilings"):
    return canonical_json_sha256(path)
  df = data.read_table(path)
  return _human_codes_sha256(df) if key == "human_codes" else table_sha256(df)


def resolve_lock_dir(
    out_root: str | pathlib.Path,
    ledger: Ledger,
    lock_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
  """Resolves 00_locked_specs/ from explicit lock_dir, out_root, or last spec_lock entry."""
  if lock_dir:
    p = pathlib.Path(lock_dir)
    if p.name == "00_locked_specs" or (p / "hashes.json").is_file() or (p / "lock_entry.json").is_file():
      return p
    return p / "00_locked_specs"
  local = pathlib.Path(out_root) / "00_locked_specs"
  if local.is_dir():
    return local
  lock_entry = ledger.last("spec_lock")
  if lock_entry is not None and lock_entry.get("lock_dir"):
    raw_ld = pathlib.Path(str(lock_entry["lock_dir"]))
    if raw_ld.is_absolute():
      return raw_ld
    return (ledger.path.resolve().parent / raw_ld).resolve()
  return local


def verify_lock(
    out_root: str | pathlib.Path,
    ledger: Ledger,
    current_hashes: dict[str, str] | None = None,
    *,
    allow_relock: bool = False,
    manifests: Sequence[str | pathlib.Path] = (),
    lock_dir: str | pathlib.Path | None = None,
) -> list[str]:
  """Verifies ledger chain, lock_entry.json, hashes.json, locked copies,
  current inputs, re-lock ordering, and manifest ledger heads (SPEC 2)."""
  root = pathlib.Path(out_root)
  resolved_lock_dir = resolve_lock_dir(root, ledger, lock_dir)
  problems = list(ledger.verify())
  entries = ledger.entries()
  lock_entry = ledger.last("spec_lock")

  if lock_entry is None:
    problems.append("No spec_lock entry in ledger.")
  if not allow_relock:
    eval_idxs = [i for i, e in enumerate(entries) if e.get("event") == "eval_run"]
    lock_idxs = [i for i, e in enumerate(entries) if e.get("event") == "spec_lock"]
    if eval_idxs and lock_idxs and max(lock_idxs) > min(eval_idxs):
      problems.append("spec_lock follows an eval_run (re-lock after seeing results).")

  raw_lines = ledger._raw_lines()
  raw_hashes = {_sha256_bytes(ln.encode("utf-8")) for ln in raw_lines}
  manifest_paths: list[pathlib.Path] = []
  seen_manifests: set[pathlib.Path] = set()

  def _add_manifest(p: pathlib.Path) -> None:
    if p.is_file():
      rp = p.resolve()
      if rp not in seen_manifests:
        seen_manifests.add(rp)
        manifest_paths.append(p)

  for p in manifests:
    _add_manifest(pathlib.Path(p))
  for fname in ("run_manifest.json", "forecast_manifest.json"):
    _add_manifest(root / fname)
  for parent_dir in (ledger.path.resolve().parent, resolved_lock_dir.parent):
    if parent_dir.is_dir():
      for sub in sorted(parent_dir.iterdir()):
        if sub.is_dir():
          for fname in ("run_manifest.json", "forecast_manifest.json"):
            _add_manifest(sub / fname)

  for mpath in manifest_paths:
    try:
      mobj = json.loads(mpath.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
      problems.append(f"lock artifact {mpath.name} is corrupt.")
      continue
    if not isinstance(mobj, dict):
      problems.append(f"lock artifact {mpath.name} is corrupt.")
      continue
    head_sha = mobj.get("ledger_head_sha256")
    if head_sha and head_sha not in raw_hashes:
      problems.append(f"ledger truncated or edited after run {mpath.parent.name}")

  if lock_entry is not None:
    lock_entry_path = resolved_lock_dir / "lock_entry.json"
    if not lock_entry_path.is_file():
      problems.append("Missing 00_locked_specs/lock_entry.json.")
    else:
      try:
        disk_entry = json.loads(lock_entry_path.read_text(encoding="utf-8-sig"))
        if not isinstance(disk_entry, dict):
          problems.append("lock artifact lock_entry.json is corrupt.")
        elif disk_entry != lock_entry:
          problems.append("00_locked_specs/lock_entry.json differs from last spec_lock.")
      except (json.JSONDecodeError, OSError):
        problems.append("lock artifact lock_entry.json is corrupt.")

  hashes_path = resolved_lock_dir / "hashes.json"
  disk_hashes: dict[str, str] = {}
  if not hashes_path.is_file():
    problems.append("Missing 00_locked_specs/hashes.json.")
  else:
    try:
      loaded_hashes = json.loads(hashes_path.read_text(encoding="utf-8-sig"))
      if not isinstance(loaded_hashes, dict):
        problems.append("lock artifact hashes.json is corrupt.")
      else:
        disk_hashes = loaded_hashes
        if lock_entry is not None and disk_hashes != lock_entry.get("hashes", {}):
          problems.append("00_locked_specs/hashes.json differs from spec_lock hashes.")
    except (json.JSONDecodeError, OSError):
      problems.append("lock artifact hashes.json is corrupt.")

  for fname, key in _LOCKED_COPY_KEYS:
    expected = disk_hashes.get(key, "")
    fpath = resolved_lock_dir / fname
    if expected:
      if not fpath.is_file():
        problems.append(f"Missing locked copy 00_locked_specs/{fname}.")
      else:
        try:
          actual = _hash_locked_copy(fpath, key)
        except (json.JSONDecodeError, ValueError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
          problems.append(f"lock artifact {fname} is corrupt.")
          continue
        if actual != expected:
          problems.append(f"Locked copy 00_locked_specs/{fname} does not match hashes.json.")

  if current_hashes is not None and lock_entry is not None:
    for k in lock_differences(ledger, current_hashes):
      problems.append(f"Current input {k!r} differs from spec_lock.")

  return problems


def status_text(
    out_root: str | pathlib.Path,
    ledger: Ledger,
    *,
    lock_dir: str | pathlib.Path | None = None,
    current_hashes: dict[str, str] | None = None,
) -> str:
  """Human-readable pre-registration state and the next command (SPEC 2, step 5)."""
  root = pathlib.Path(out_root)
  ledger_problems = ledger.verify()
  entries = ledger.entries()
  events = {e.get("event") for e in entries}

  has_catalog = "catalog_draft" in events or (root / "questions_catalog.csv").is_file()
  lock_entry = ledger.last("spec_lock")
  resolved_lock_dir = resolve_lock_dir(root, ledger, lock_dir)
  has_lock = lock_entry is not None or (resolved_lock_dir / "hashes.json").is_file()
  has_score = "eval_run" in events or (root / "scorecard.md").is_file()

  lock_problems = (
      verify_lock(root, ledger, current_hashes=current_hashes, lock_dir=lock_dir)
      if has_lock
      else []
  )
  trunc_problems = [
      p for p in lock_problems
      if "missing from ledger" in p or "truncated or edited" in p or "line " in p
  ]
  all_ledger_problems = ledger_problems + [p for p in trunc_problems if p not in ledger_problems]
  relock_problems = [p for p in lock_problems if "follows an eval_run" in p]
  spec_problems = [
      p for p in lock_problems if p not in all_ledger_problems and p not in relock_problems
  ]

  if not has_lock:
    changed_msg = "n/a (not locked)"
  elif relock_problems and spec_problems:
    changed_msg = f"yes (not pre-registered (re-locked after an evaluation); {'; '.join(spec_problems)})"
  elif relock_problems:
    changed_msg = "not pre-registered (re-locked after an evaluation)"
  elif spec_problems:
    changed_msg = f"yes ({'; '.join(spec_problems)})"
  else:
    changed_msg = "no"

  if all_ledger_problems:
    ledger_msg = f"TAMPERED ({len(all_ledger_problems)} issue(s): {all_ledger_problems[0]})"
    next_cmd = "Inspect and repair the ledger before running `synthetic-respondent-eval`."
  else:
    ledger_msg = f"OK ({len(entries)} entries)"
    if spec_problems:
      next_cmd = "fix specs, then lock --allow_relock"
    elif has_score:
      next_cmd = "done (already scored)"
    elif has_lock:
      next_cmd = "synthetic-respondent-eval code / forecast / score"
    elif has_catalog:
      next_cmd = "synthetic-respondent-eval check (then lock)"
    else:
      next_cmd = "synthetic-respondent-eval catalog"

  return "\n".join([
      f"Ledger: {ledger_msg}",
      f"Steps done: catalog={has_catalog}, lock={has_lock}, score={has_score}",
      f"Specs changed since lock: {changed_msg}",
      f"Next command: {next_cmd}",
  ])
