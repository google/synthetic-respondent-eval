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

"""Explicit question catalog for profile-leakage, concept/A-B, and role tagging.

Replaces hardcoded Creator-panel regexes in `slice_metrics.py` and
`persona_prompt_formatter.py` with an inspectable, CSV-serializable
`QuestionsCatalog` while preserving the default Creator-panel heuristics when no
external CSV is supplied.

Workflow for a new panel or study wave:
1. Run `propose_questions_catalog(df)` on `consolidated_data.csv` or
   `all_predictions.parquet` and write `questions_catalog.csv`.
2. Review/edit `role`, `is_concept_or_ab`, `ab_variant_group`,
   `ab_variant_label`, `duplicate_profile_field`, and `duplicate_risk` in the
   CSV.
3. Pass `--questions_catalog_csv=/path/to/questions_catalog.csv` to
   `:evaluate_predictions`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import enum
import re
from typing import Any, Optional
import warnings

import numpy as np
import pandas as pd

from synthetic_respondent_eval import persona_prompt_formatter
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import _io as gfile


class QuestionRole(str, enum.Enum):
  """Internal granular role of a question or profile attribute."""

  EVAL_TARGET = "eval_target"
  CONTEXT_ONLY_PROFILE = "context_only_profile"
  SCREENER_PROFILE = "screener_profile"
  CONCEPT_OR_AB_TEST = "concept_or_ab_test"
  NEAR_DUPLICATE_HIGH = "near_duplicate_high"
  NEAR_DUPLICATE_MEDIUM = "near_duplicate_medium"
  EXCLUDED = "excluded"


class CanonicalQuestionRole(str, enum.Enum):
  """Canonical 5-role question catalog taxonomy."""

  GROUNDING_OR_SLICING_ATTRIBUTE = "grounding_or_slicing_attribute"
  PROFILE_DUPLICATE_TARGET = "profile_duplicate_target"
  CONCEPT_OR_AB_STIMULUS = "concept_or_ab_stimulus"
  STANDARD_TARGET = "standard_target"
  EXCLUDE = "exclude"


# Roles kept out of every headline metric (item skill / lift, distribution
# fidelity, RQ parity) and reported as their own bucket instead: a survey item
# that repeats a screener / profile field the twin already sees in context
# measures prompt copying, not prediction.
HEADLINE_DROP_ROLES: tuple[str, ...] = (
    CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value,
)


_ROLE_TO_CANONICAL: dict[str, str] = {
    QuestionRole.EVAL_TARGET.value: CanonicalQuestionRole.STANDARD_TARGET.value,
    QuestionRole.CONTEXT_ONLY_PROFILE.value: (
        CanonicalQuestionRole.GROUNDING_OR_SLICING_ATTRIBUTE.value
    ),
    QuestionRole.SCREENER_PROFILE.value: (
        CanonicalQuestionRole.GROUNDING_OR_SLICING_ATTRIBUTE.value
    ),
    QuestionRole.CONCEPT_OR_AB_TEST.value: (
        CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value
    ),
    QuestionRole.NEAR_DUPLICATE_HIGH.value: (
        CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value
    ),
    QuestionRole.NEAR_DUPLICATE_MEDIUM.value: (
        CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value
    ),
    QuestionRole.EXCLUDED.value: CanonicalQuestionRole.EXCLUDE.value,
    CanonicalQuestionRole.GROUNDING_OR_SLICING_ATTRIBUTE.value: (
        CanonicalQuestionRole.GROUNDING_OR_SLICING_ATTRIBUTE.value
    ),
    CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value: (
        CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value
    ),
    CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value: (
        CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value
    ),
    CanonicalQuestionRole.STANDARD_TARGET.value: (
        CanonicalQuestionRole.STANDARD_TARGET.value
    ),
    CanonicalQuestionRole.EXCLUDE.value: CanonicalQuestionRole.EXCLUDE.value,
    "exclude_admin_or_attention_check": CanonicalQuestionRole.EXCLUDE.value,
}

_FORBIDDEN_WEIGHT_COLUMNS: frozenset[str] = frozenset({
    "weight",
    "weights",
    "survey_weight",
    "survey_weights",
    "sample_weight",
    "sample_weights",
    "respondent_weight",
})


def to_canonical_question_role(role: str) -> str:
  """Maps an internal or spec role string to one of the 5 canonical roles."""
  norm = str(role or "").strip().lower()
  if not norm:
    return CanonicalQuestionRole.STANDARD_TARGET.value
  if norm not in _ROLE_TO_CANONICAL:
    warnings.warn(
        f"Unknown question catalog role {role!r}; falling back to"
        f" {CanonicalQuestionRole.STANDARD_TARGET.value!r}.",
        UserWarning,
        stacklevel=2,
    )
    return CanonicalQuestionRole.STANDARD_TARGET.value
  return _ROLE_TO_CANONICAL[norm]


def _reconcile_roles(
    raw_role: str, raw_qrole: str, context: str = ""
) -> tuple[str, str]:
  """Reconciles `role` and `question_role`, warning on missing or conflicting values."""
  if not raw_role and not raw_qrole:
    warnings.warn(
        f"Question catalog row {context} has empty role and question_role;"
        f" defaulting to {QuestionRole.EVAL_TARGET.value!r}.",
        UserWarning,
        stacklevel=3,
    )
    return (
        QuestionRole.EVAL_TARGET.value,
        CanonicalQuestionRole.STANDARD_TARGET.value,
    )
  if not raw_role:
    return raw_qrole, to_canonical_question_role(raw_qrole)
  if not raw_qrole:
    return raw_role, to_canonical_question_role(raw_role)
  c_role = to_canonical_question_role(raw_role)
  c_qrole = to_canonical_question_role(raw_qrole)
  if c_role != c_qrole:
    default_canonical = CanonicalQuestionRole.STANDARD_TARGET.value
    if c_qrole == default_canonical and c_role != default_canonical:
      chosen = c_role
    else:
      chosen = c_qrole
    warnings.warn(
        f"Question catalog row {context} has conflicting role={raw_role!r}"
        f" ({c_role!r}) and question_role={raw_qrole!r} ({c_qrole!r});"
        f" using {chosen!r}.",
        UserWarning,
        stacklevel=3,
    )
    return raw_role, chosen
  return raw_role, c_qrole


def canonical_question_type(question_type: str) -> str:
  """Normalizes `qualitative_open` to the spec's `open_ended_text`."""
  norm = str(question_type or "").strip()
  if norm == "qualitative_open":
    return "open_ended_text"
  return norm


def reject_survey_weights(df: pd.DataFrame) -> None:
  """Raises ValueError if survey weight columns are present (unsupported in v1)."""
  if df is None or df.empty:
    return
  bad_cols = [
      str(c)
      for c in df.columns
      if str(c).strip().lower() in _FORBIDDEN_WEIGHT_COLUMNS
  ]
  if bad_cols:
    raise ValueError(
        "Survey weights are not supported in v1 and must not be silently"
        f" ignored; found weight column(s): {bad_cols}."
    )


DEFAULT_CONCEPT_PATTERN = re.compile(
    r"UI Copy"
    r" Variant|\bconcept\b|\bprototype\b|\bmock-?up\b|\bvariant\s*[12AB]\b",
    re.IGNORECASE,
)

DEFAULT_VARIANT_PATTERN = re.compile(
    r"Variant\s*([12AB])\s*\(\s*'.*?'\s*\)", re.DOTALL
)

# Default Creator-panel near-duplicate rules from ground_truth_audit
# (2026-10-19): {duplicate_key: (risk, profile_field_name, regex)}.
DEFAULT_PROFILE_DUPLICATE_RULES: dict[str, tuple[str, str, re.Pattern[str]]] = {
    "partner_program_status": (
        "high",
        "Partner Program Status (Q16)",
        re.compile(
            r"best describes your experience with the partner program"
            r"|partnerships tab which includes a pricing card",
            re.IGNORECASE,
        ),
    ),
    "compensation_types": (
        "high",
        "Types of Compensation/Rewards Received (Q15)",
        re.compile(
            r"rewards have you received in exchange for a brand partnership"
            r"|brand deal types of compensation have you been offered",
            re.IGNORECASE,
        ),
    ),
    "deal_count_12m": (
        "high",
        "Brand Deals Completed in Past 12 Months (Q12)",
        re.compile(r"how many brand deals did you accept\?", re.IGNORECASE),
    ),
    "collaboration_formats": (
        "high",
        "Brand Collaboration / Content Formats (Q11)",
        re.compile(
            r"content formats have you successfully secured at least one brand"
            r"|branded video formats have you created for brand deals",
            re.IGNORECASE,
        ),
    ),
    "platform_deal_grid": (
        "medium",
        "Active Content Creation Platforms",
        re.compile(
            r"which deal type best describes your activity on each platform",
            re.IGNORECASE,
        ),
    ),
}

CATALOG_COLUMNS: tuple[str, ...] = (
    "question_id",
    "study_id",
    "question_text",
    "question_type",
    "canonical_question_type",
    "role",
    "question_role",
    "is_concept_or_ab",
    "ab_variant_group",
    "ab_variant_label",
    "duplicate_key",
    "duplicate_profile_field",
    "duplicate_risk",
    "notes",
)


@dataclasses.dataclass(frozen=True)
class QuestionCatalogEntry:
  """Metadata for one unique `(study_id, question_text)` item."""

  question_id: str
  study_id: str
  question_text: str
  question_type: str = ""
  role: str = QuestionRole.EVAL_TARGET.value
  question_role: str = ""
  is_concept_or_ab: bool = False
  ab_variant_group: str = ""
  ab_variant_label: str = ""
  duplicate_key: str = ""
  duplicate_profile_field: str = ""
  duplicate_risk: str = ""
  notes: str = ""

  @property
  def effective_question_role(self) -> str:
    if self.role and self.question_role:
      c_role = to_canonical_question_role(self.role)
      c_qrole = to_canonical_question_role(self.question_role)
      default_canonical = CanonicalQuestionRole.STANDARD_TARGET.value
      if c_qrole == default_canonical and c_role != default_canonical:
        return c_role
      return c_qrole
    if self.question_role:
      return to_canonical_question_role(self.question_role)
    return to_canonical_question_role(self.role)

  @property
  def effective_canonical_question_type(self) -> str:
    return canonical_question_type(self.question_type)

  def to_dict(self) -> dict[str, Any]:
    out = dataclasses.asdict(self)
    out["question_role"] = self.effective_question_role
    out["canonical_question_type"] = self.effective_canonical_question_type
    return out


def default_profile_duplicate_match(
    description: str, risks: Sequence[str] = ("high", "medium")
) -> Optional[tuple[str, str, str]]:
  """Returns `(duplicate_key, risk, profile_field)` if matched, else None."""
  text = str(description or "")
  for key, (
      risk,
      prof_field,
      pattern,
  ) in DEFAULT_PROFILE_DUPLICATE_RULES.items():
    if risk in risks and pattern.search(text):
      return key, risk, prof_field
  return None


def default_variant_key(description: str) -> Optional[tuple[str, str]]:
  """Returns `(masked_question_group, variant_label)` or None."""
  text = str(description or "")
  m = DEFAULT_VARIANT_PATTERN.search(text)
  if not m:
    return None
  return DEFAULT_VARIANT_PATTERN.sub("Variant X", text), m.group(1)


def default_is_concept_item(description: str) -> bool:
  """Returns True if `description` matches default concept / A-B patterns."""
  return bool(DEFAULT_CONCEPT_PATTERN.search(str(description or "")))


class QuestionsCatalog:
  """Lookup table mapping question descriptions to roles and tags."""

  def __init__(
      self,
      entries: Sequence[QuestionCatalogEntry] = (),
      *,
      fallback_to_defaults: bool = True,
  ) -> None:
    self._entries: tuple[QuestionCatalogEntry, ...] = tuple(entries)
    self._fallback_to_defaults = fallback_to_defaults
    self._by_text: dict[str, QuestionCatalogEntry] = {}
    self._by_study_and_text: dict[tuple[str, str], QuestionCatalogEntry] = {}
    for e in self._entries:
      sid = e.study_id.strip()
      for candidate in (e.question_id.strip(), e.question_text.strip()):
        if candidate:
          self._by_text[candidate] = e
          self._by_study_and_text[(sid, candidate)] = e

  @property
  def entries(self) -> tuple[QuestionCatalogEntry, ...]:
    return self._entries

  def lookup(
      self, description: str, study_id: Optional[str] = None
  ) -> Optional[QuestionCatalogEntry]:
    """Finds the catalog entry for `description` (and optional `study_id`)."""
    norm_text = str(description or "").strip()
    if study_id is not None:
      hit = self._by_study_and_text.get((str(study_id).strip(), norm_text))
      if hit is not None:
        return hit
    return self._by_text.get(norm_text)

  def is_screener_profile_field(self, description: str) -> bool:
    """Returns True if `description` is tagged as a screener profile field."""
    entry = self.lookup(description, study_id="Profile")
    if entry is not None:
      return entry.role == QuestionRole.SCREENER_PROFILE.value
    if self._fallback_to_defaults:
      return persona_prompt_formatter.is_screener_profile_field(description)
    return False

  def is_concept_item(
      self, description: str, study_id: Optional[str] = None
  ) -> bool:
    """Returns True if `description` is a concept or A/B test item."""
    entry = self.lookup(description, study_id=study_id)
    if entry is not None:
      return bool(
          entry.is_concept_or_ab
          or entry.role == QuestionRole.CONCEPT_OR_AB_TEST.value
          or entry.effective_question_role
          == CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value
      )
    if self._fallback_to_defaults:
      return default_is_concept_item(description)
    return False

  def profile_duplicate_item(
      self, description: str, risks: Sequence[str] = ("high",)
  ) -> Optional[str]:
    """Returns `duplicate_key` if `description` duplicates a profile field."""
    entry = self.lookup(description)
    if entry is not None:
      effective_risk = entry.duplicate_risk or (
          "high"
          if entry.effective_question_role
          == CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value
          else ""
      )
      if effective_risk in risks and (
          entry.duplicate_key
          or entry.duplicate_profile_field
          or entry.effective_question_role
          == CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value
      ):
        return (
            entry.duplicate_key
            or entry.duplicate_profile_field
            or entry.question_id
        )
      return None
    if self._fallback_to_defaults:
      matched = default_profile_duplicate_match(description, risks=risks)
      return matched[0] if matched is not None else None
    return None

  def variant_key(
      self, description: str, study_id: Optional[str] = None
  ) -> Optional[tuple[str, str]]:
    """Returns `(ab_variant_group, ab_variant_label)` if A/B variant item."""
    entry = self.lookup(description, study_id=study_id)
    if entry is not None:
      if entry.ab_variant_group and entry.ab_variant_label:
        return entry.ab_variant_group, entry.ab_variant_label
      return None
    if self._fallback_to_defaults:
      return default_variant_key(description)
    return None

  def to_dataframe(self) -> pd.DataFrame:
    if not self._entries:
      return pd.DataFrame(columns=list(CATALOG_COLUMNS))
    return pd.DataFrame(
        [e.to_dict() for e in self._entries], columns=list(CATALOG_COLUMNS)
    )

  def role_descriptions(
      self, roles: Sequence[str]
  ) -> frozenset[tuple[str, str]]:
    """`(study_id, question_text)` pairs whose canonical role is in `roles`."""
    wanted = {to_canonical_question_role(r) for r in roles}
    return frozenset(
        (e.study_id.strip(), e.question_text.strip())
        for e in self._entries
        if e.effective_question_role in wanted
    )

  def role_match_keys(self, roles: Sequence[str]) -> frozenset[tuple[str, str]]:
    """`(study_id, key)` pairs (both `question_text` and `question_id`) for `roles`."""
    wanted = {to_canonical_question_role(r) for r in roles}
    pairs: set[tuple[str, str]] = set()
    for e in self._entries:
      if e.effective_question_role in wanted:
        sid = e.study_id.strip()
        if e.question_text.strip():
          pairs.add((sid, e.question_text.strip()))
        if e.question_id.strip():
          pairs.add((sid, e.question_id.strip()))
    return frozenset(pairs)

  def excluded_descriptions(self) -> frozenset[tuple[str, str]]:
    """`(study_id, question_text)` pairs tagged with the canonical `exclude` role."""
    return self.role_descriptions((CanonicalQuestionRole.EXCLUDE.value,))

  def role_mask(
      self, predictions: pd.DataFrame, roles: Sequence[str]
  ) -> np.ndarray:
    """Boolean mask of prediction rows whose question has a role in `roles`.

    Rows are matched on `(study_id, data_description)` or `(study_id,
    question_id)`
    against both `question_text` and `question_id` in the catalog; without a
    `study_id` column the description/id alone is used.

    Args:
      predictions: Predictions frame with a `data_description` column.
      roles: Question roles (legacy or canonical names) to match.

    Returns:
      Boolean array aligned to `predictions` rows.
    """
    keys_wanted = self.role_match_keys(roles)
    n = len(predictions)
    has_desc = "data_description" in predictions.columns
    has_qid = "question_id" in predictions.columns
    if not keys_wanted or predictions.empty or (not has_desc and not has_qid):
      return np.zeros(n, dtype=bool)
    desc = (
        predictions["data_description"].fillna("").astype(str).str.strip()
        if has_desc
        else pd.Series("", index=predictions.index, dtype=str)
    )
    if "study_id" not in predictions.columns:
      texts = {t for _, t in keys_wanted}
      mask = desc.isin(texts).to_numpy(dtype=bool)
      if has_qid:
        qids = predictions["question_id"].fillna("").astype(str).str.strip()
        mask = mask | qids.isin(texts).to_numpy(dtype=bool)
      return mask
    sids = predictions["study_id"].fillna("").astype(str).str.strip()
    keys = zip(sids, desc)
    mask = np.fromiter((k in keys_wanted for k in keys), dtype=bool, count=n)
    if has_qid:
      qids = predictions["question_id"].fillna("").astype(str).str.strip()
      qkeys = zip(sids, qids)
      mask = mask | np.fromiter(
          (k in keys_wanted for k in qkeys), dtype=bool, count=n
      )
    return mask

  def filter_roles(
      self, predictions: pd.DataFrame, roles: Sequence[str]
  ) -> pd.DataFrame:
    """Drops prediction rows whose question has a role in `roles`."""
    mask = self.role_mask(predictions, roles)
    return predictions[~mask] if mask.any() else predictions

  def select_roles(
      self, predictions: pd.DataFrame, roles: Sequence[str]
  ) -> pd.DataFrame:
    """Keeps only prediction rows whose question has a role in `roles`."""
    return predictions[self.role_mask(predictions, roles)]

  def filter_excluded(self, predictions: pd.DataFrame) -> pd.DataFrame:
    """Drops prediction rows whose question is tagged `exclude` or `grounding_or_slicing_attribute`."""
    return self.filter_roles(
        predictions,
        (
            CanonicalQuestionRole.EXCLUDE.value,
            CanonicalQuestionRole.GROUNDING_OR_SLICING_ATTRIBUTE.value,
        ),
    )

  def split_headline(
      self,
      predictions: pd.DataFrame,
      drop_roles: Sequence[str] = HEADLINE_DROP_ROLES,
  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits predictions into (headline, separately-bucketed) frames.

    `exclude` questions are dropped from both. Questions with a role in
    `drop_roles` (default: `profile_duplicate_target`, i.e. survey items that
    repeat a screener/profile field the twin already sees in its context) go
    to the second frame so that prompt copying cannot inflate the headline
    item-level and RQ metrics; report them as their own bucket.

    Args:
      predictions: Raw predictions frame.
      drop_roles: Roles to move out of the headline frame.

    Returns:
      `(headline, bucket)` frames; `bucket` is empty when nothing matches.
    """
    kept = self.filter_excluded(predictions)
    if not drop_roles:
      return kept, kept.iloc[0:0]
    mask = self.role_mask(kept, drop_roles)
    return kept[~mask], kept[mask]

  def n_eval_target_questions(self) -> int:
    """Number of catalog questions that are evaluation targets (any kind)."""
    targets = {
        CanonicalQuestionRole.STANDARD_TARGET.value,
        CanonicalQuestionRole.CONCEPT_OR_AB_STIMULUS.value,
        CanonicalQuestionRole.PROFILE_DUPLICATE_TARGET.value,
    }
    return sum(1 for e in self._entries if e.effective_question_role in targets)

  def save_csv(self, path: str) -> None:
    df = self.to_dataframe()
    with gfile.GFile(path, "w") as f:
      df.to_csv(f, index=False)

  def to_csv(self, path: str) -> None:
    self.save_csv(path)

  @classmethod
  def from_dataframe(
      cls, df: pd.DataFrame, *, fallback_to_defaults: bool = False
  ) -> QuestionsCatalog:
    """Builds a `QuestionsCatalog` from a DataFrame."""
    reject_survey_weights(df)
    entries: list[QuestionCatalogEntry] = []
    for _, row in df.fillna("").iterrows():
      raw_concept = row.get("is_concept_or_ab", "")
      if not raw_concept:
        raw_concept = row.get("is_concept_item", False)
      if isinstance(raw_concept, str):
        is_concept = raw_concept.strip().lower() in ("true", "1", "yes")
      else:
        is_concept = bool(raw_concept)
      raw_role = str(row.get("role", "")).strip()
      raw_qrole = str(row.get("question_role", "")).strip()
      qid = str(row.get("question_id", "")).strip()
      sid = str(row.get("study_id", "") or row.get("Study id", "")).strip()
      raw_desc = str(
          row.get("Data description", "") or row.get("data_description", "")
      ).strip()
      raw_qtext = str(row.get("question_text", "")).strip()
      if raw_desc and raw_qtext and raw_desc != raw_qtext:
        if raw_desc.startswith("["):
          qtext = raw_desc
          if not qid:
            qid = raw_qtext
        else:
          qtext = raw_qtext
          if not qid:
            qid = raw_desc
      else:
        qtext = raw_qtext or raw_desc or qid
      raw_role, resolved_qrole = _reconcile_roles(
          raw_role, raw_qrole, context=f"({sid!r}, {qid or qtext!r})"
      )
      qtype = str(
          row.get("question_type", "") or row.get("canonical_question_type", "")
      ).strip()
      ab_group = str(
          row.get("ab_variant_group", "") or row.get("concept_type", "")
      ).strip()
      dup_prof = str(
          row.get("duplicate_profile_field", "")
          or row.get("profile_attribute_match", "")
      ).strip()
      dup_key = str(row.get("duplicate_key", "")).strip()
      if not dup_key and dup_prof:
        dup_key = dup_prof.lower().replace(" ", "_")
      entries.append(
          QuestionCatalogEntry(
              question_id=qid,
              study_id=sid,
              question_text=qtext,
              question_type=qtype,
              role=raw_role,
              question_role=resolved_qrole,
              is_concept_or_ab=is_concept,
              ab_variant_group=ab_group,
              ab_variant_label=str(row.get("ab_variant_label", "")).strip(),
              duplicate_key=dup_key,
              duplicate_profile_field=dup_prof,
              duplicate_risk=str(row.get("duplicate_risk", "")).strip(),
              notes=str(row.get("notes", "")).strip(),
          )
      )
    return cls(entries, fallback_to_defaults=fallback_to_defaults)

  @classmethod
  def from_csv(
      cls, path: str, *, fallback_to_defaults: bool = False
  ) -> QuestionsCatalog:
    with gfile.GFile(path, "r") as f:
      df = pd.read_csv(f)
    return cls.from_dataframe(df, fallback_to_defaults=fallback_to_defaults)


def propose_questions_catalog(
    df: pd.DataFrame,
    *,
    profile_df: Optional[pd.DataFrame] = None,
    fallback_to_defaults: bool = True,
) -> QuestionsCatalog:
  """Generates a `QuestionsCatalog` from `consolidated_data.csv` or predictions.

  Accepts either raw consolidated records (`Study id`, `Data description`,
  `Data type`, `Data point`) or `all_predictions.parquet` (`study_id`,
  `data_description`, `data_type`, `ground_truth_point`, `question_type`).

  Args:
    df: Input records or predictions DataFrame.
    profile_df: Optional consolidated human DataFrame containing static
      `Profile` rows for dynamic duplicate detection.
    fallback_to_defaults: Whether the returned catalog falls back to default
      heuristics for unseen questions.

  Returns:
    Populated `QuestionsCatalog`.
  """
  reject_survey_weights(df)
  if profile_df is not None and not profile_df.empty:
    reject_survey_weights(profile_df)
  if df.empty:
    return QuestionsCatalog((), fallback_to_defaults=fallback_to_defaults)

  study_col = "study_id" if "study_id" in df.columns else "Study id"
  if "data_description" in df.columns:
    desc_col = "data_description"
  elif "Data description" in df.columns:
    desc_col = "Data description"
  else:
    desc_col = "question_id"
  dtype_col = "data_type" if "data_type" in df.columns else "Data type"
  point_col = (
      "ground_truth_point"
      if "ground_truth_point" in df.columns
      else "Data point"
  )
  qtype_col = "question_type" if "question_type" in df.columns else None

  work = pd.DataFrame({
      "study_id": df[study_col].fillna("").astype(str).str.strip(),
      "question_text": df[desc_col].fillna("").astype(str).str.strip(),
      "data_type": (
          df[dtype_col].fillna("").astype(str).str.strip()
          if dtype_col in df.columns
          else ""
      ),
      "sample_point": (
          df[point_col].fillna("").astype(str).str.strip()
          if point_col in df.columns
          else ""
      ),
      "question_type": (
          df[qtype_col].fillna("").astype(str).str.strip()
          if qtype_col is not None
          else ""
      ),
  })
  work = work[work["question_text"] != ""]
  grouped = work.groupby(["study_id", "question_text"], sort=True).first()

  profile_fields: list[str] = []
  for src_df in (df, profile_df):
    if src_df is None or src_df.empty:
      continue
    scol = (
        "study_id"
        if "study_id" in src_df.columns
        else ("Study id" if "Study id" in src_df.columns else "")
    )
    tcol = (
        "data_type"
        if "data_type" in src_df.columns
        else ("Data type" if "Data type" in src_df.columns else "")
    )
    if "data_description" in src_df.columns:
      dcol = "data_description"
    elif "Data description" in src_df.columns:
      dcol = "Data description"
    else:
      dcol = ""
    if not dcol:
      continue
    is_prof = pd.Series(False, index=src_df.index)
    if scol:
      is_prof = is_prof | (
          src_df[scol].fillna("").astype(str).str.strip().str.lower()
          == "profile"
      )
    if tcol:
      is_prof = is_prof | (
          src_df[tcol].fillna("").astype(str).str.strip().str.lower()
          == "profile"
      )
    for pf in src_df.loc[is_prof, dcol].dropna().astype(str).unique():
      pf_clean = pf.strip()
      if len(pf_clean) >= 4 and pf_clean not in profile_fields:
        profile_fields.append(pf_clean)

  entries: list[QuestionCatalogEntry] = []
  for idx, ((study_id, q_text), row) in enumerate(grouped.iterrows(), start=1):
    q_type = str(row["question_type"] or "")
    if not q_type:
      inferred = question_type_classifier.infer_question_type(
          type(
              "_ItemStub",
              (),
              {
                  "data_description": q_text,
                  "data_type": str(row["data_type"] or ""),
                  "ground_truth_point": str(row["sample_point"] or ""),
              },
          )()
      )
      q_type = inferred.value

    is_profile = study_id.lower() == "profile" or (
        str(row["data_type"]).strip().lower() == "profile"
    )
    is_screener = is_profile and (
        persona_prompt_formatter.is_screener_profile_field(q_text)
    )
    is_concept = (not is_profile) and default_is_concept_item(q_text)
    var_info = None if is_profile else default_variant_key(q_text)
    dup_info = None if is_profile else default_profile_duplicate_match(q_text)
    if not is_profile and dup_info is None and profile_fields:
      q_norm = re.sub(r"[^a-z0-9]+", " ", q_text.lower()).strip()
      for pf in profile_fields:
        pf_clean = re.sub(
            r"^\[(?:single|multiple|open)\]\s*", "", pf, flags=re.IGNORECASE
        ).strip()
        pf_norm = re.sub(r"[^a-z0-9]+", " ", pf_clean.lower()).strip()
        if pf_norm and re.search(rf"\b{re.escape(pf_norm)}\b", q_norm):
          dup_key = re.sub(r"[^a-z0-9_\[\]]+", "_", pf.lower()).strip("_")
          dup_info = (dup_key, "high", pf)
          break
    is_attention_check = (not is_profile) and bool(
        re.search(
            r"\battention\s+check\b|\bplease\s+select\s+['\"].*['\"]\s+for\s+this\s+row\b",
            q_text,
            flags=re.IGNORECASE,
        )
    )

    if is_screener:
      role = QuestionRole.SCREENER_PROFILE.value
    elif is_profile:
      role = QuestionRole.CONTEXT_ONLY_PROFILE.value
    elif is_attention_check:
      role = QuestionRole.EXCLUDED.value
    elif dup_info is not None and dup_info[1] == "high":
      role = QuestionRole.NEAR_DUPLICATE_HIGH.value
    elif dup_info is not None and dup_info[1] == "medium":
      role = QuestionRole.NEAR_DUPLICATE_MEDIUM.value
    elif is_concept:
      role = QuestionRole.CONCEPT_OR_AB_TEST.value
    else:
      role = QuestionRole.EVAL_TARGET.value

    entries.append(
        QuestionCatalogEntry(
            question_id=f"Q{idx:03d}",
            study_id=study_id,
            question_text=q_text,
            question_type=q_type,
            role=role,
            question_role=to_canonical_question_role(role),
            is_concept_or_ab=is_concept,
            ab_variant_group=var_info[0] if var_info is not None else "",
            ab_variant_label=var_info[1] if var_info is not None else "",
            duplicate_key=dup_info[0] if dup_info is not None else "",
            duplicate_profile_field=dup_info[2] if dup_info is not None else "",
            duplicate_risk=dup_info[1] if dup_info is not None else "",
            notes="auto-proposed",
        )
    )

  return QuestionsCatalog(entries, fallback_to_defaults=fallback_to_defaults)
