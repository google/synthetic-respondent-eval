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

"""Resolution of model prediction text to numeric ratings and drop reason classification."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any, Optional, Union

from synthetic_respondent_eval.discrete_option_matcher import extract_discrete_options
from synthetic_respondent_eval.discrete_option_matcher import match_option_raw_index
from synthetic_respondent_eval.discrete_option_matcher import NON_SUBSTANTIVE_CHOICES
from synthetic_respondent_eval.discrete_option_matcher import strip_option_prefix
from synthetic_respondent_eval.scale_value_parser import get_explicit_scale_range_for_item
from synthetic_respondent_eval.scale_value_parser import map_likert_text_to_integer
from synthetic_respondent_eval.viability_taxonomy import DropReason
from synthetic_respondent_eval.viability_taxonomy import QuestionType


# Prose that names the bounds of a rating scale rather than the rating itself,
# e.g. "On a 1 to 5 scale, I rate this 4" or "I'd say 4 out of 5".
_SCALE_DESCRIPTOR_RE = re.compile(
    r"(?:"
    r"\bon\s+a\s+(?:scale\s+(?:of|from)\s+)?[0-9]+\s*(?:-|–|to)\s*[0-9]+"
    r"(?:\s*(?:-\s*)?point)?(?:\s+scale)?"
    r"|\b(?:scale\s+(?:of|from)\s+)[0-9]+\s*(?:-|–|to)\s*[0-9]+"
    r"|\b[0-9]+\s*(?:-|–|to)\s*[0-9]+\s*(?:-\s*)?(?:point\s+)?scale\b"
    r"|\b[0-9]+\s*-\s*point\s+scale\b"
    r"|\bout\s+of\s+[0-9]+(?:\.[0-9]+)?\b"
    r")",
    re.IGNORECASE,
)


def strip_scale_descriptors(text: str) -> str:
  """Removes scale-descriptor phrases so only the rating number remains."""
  return _SCALE_DESCRIPTOR_RE.sub(" ", text).strip()


def _parse_option_set(
    value: str, all_options: Sequence[str]
) -> set[int]:
  """Parses a multi-select response or ground-truth into a set of 0-based option indices."""
  if not value or not all_options:
    return set()

  val_str = str(value).strip()
  matched_indices: set[int] = set()

  cleaned_val = val_str
  if cleaned_val.startswith("[") and cleaned_val.endswith("]"):
    cleaned_val = cleaned_val[1:-1].strip()

  for i, opt in enumerate(all_options):
    opt_clean = strip_option_prefix(opt).strip().lower()
    if not opt_clean:
      continue
    pat = r"(?:\b|^)" + re.escape(opt_clean) + r"(?:\b|$)"
    if re.search(pat, cleaned_val.lower()):
      matched_indices.add(i)

  if matched_indices:
    return matched_indices

  parts = re.split(
      r"(?:\n|;|\band\b|,\s*(?![^()]*\)))", cleaned_val, flags=re.IGNORECASE
  )
  for part in parts:
    p_clean = part.strip().strip("'\"").strip()
    if not p_clean:
      continue
    raw_idx = match_option_raw_index(p_clean, all_options)
    if raw_idx is not None:
      matched_indices.add(raw_idx)

  return matched_indices


def compute_multiselect_jaccard(
    predicted_response_text: str,
    ground_truth_point: str,
    data_description: str = "",
) -> Optional[float]:
  """Jaccard similarity |pred ∩ gt| / |pred ∪ gt| of multi-select option sets.

  Options are canonicalized against the options in `data_description` when
  available; otherwise comma/semicolon/newline separated tokens are compared.

  Args:
    predicted_response_text: Twin's selected options (free text or list).
    ground_truth_point: Human's selected options (free text or list).
    data_description: Question text holding the option list.

  Returns:
    Jaccard in [0, 1], or None if both sets are empty.
  """
  pred_text = str(predicted_response_text or "").strip()
  gt_point_str = str(ground_truth_point or "").strip()
  options = (
      extract_discrete_options(data_description) if data_description else []
  )
  pred_set: set[Any] = set()
  gt_set: set[Any] = set()
  if options:
    pred_set = _parse_option_set(pred_text, options)
    gt_set = _parse_option_set(gt_point_str, options)

  if not options or (not pred_set and not gt_set):
    pred_set = {
        re.sub(r"[^\w\s]", "", s).strip().lower()
        for s in re.split(r"[,;\n]", pred_text)
        if s.strip()
    }
    gt_set = {
        re.sub(r"[^\w\s]", "", s).strip().lower()
        for s in re.split(r"[,;\n]", gt_point_str)
        if s.strip()
    }

  union = len(pred_set | gt_set)
  if union == 0:
    return None
  intersection = len(pred_set & gt_set)
  return float(intersection / union)


def resolve_prediction_numeric_with_reason(
    predicted_numeric: Optional[Union[float, int]],
    predicted_response_text: str,
    data_description: str = "",
    ground_truth_numeric: Optional[Union[float, int]] = None,
    question_type: Optional[Union[QuestionType, str]] = None,
    ground_truth_point: Optional[str] = None,
    ground_truth: Optional[str] = None,
) -> tuple[Optional[Union[int, float]], Optional[str]]:
  """Resolves predicted numeric value and returns diagnostic drop reason if unresolvable.

  The resolved value and drop decision never depend on the ground-truth answer:
  the allowed range comes only from the item definition (scale text and
  options in `data_description`, and `question_type`). `ground_truth_numeric`
  is only used as a presence gate (None marks a qualitative item).

  Multi-select and categorical (nominal) items have no meaningful numeric
  encoding, so they always resolve to None; they are scored on text
  (`compute_multiselect_jaccard`, exact match). A drop reason is still
  returned when the prediction is empty or matches no option.

  Args:
    predicted_numeric: Optional numeric rating output directly by the model.
    predicted_response_text: Verbatim response text output by the model.
    data_description: Question context, prompt, or options string.
    ground_truth_numeric: Ground truth numeric value (None for qualitative
      items). Only its presence is consulted.
    question_type: Optional question type enum or string.
    ground_truth_point: Unused for resolution; kept for API compatibility.
    ground_truth: Alias for ground_truth_point.

  Returns:
    A tuple of (resolved_rating, drop_reason). If resolved_rating is not None,
    drop_reason is None. Otherwise drop_reason indicates why the item could
    not be resolved (OUT_OF_RANGE, UNPARSEABLE_TEXT, NON_SUBSTANTIVE_CHOICE, or
    UNGROUNDED_OPTION), or is None for qualitative items and for parsed
    multi-select / categorical predictions.
  """
  del ground_truth_point, ground_truth  # Resolution must not see the answer.
  resolved_qt: Optional[QuestionType] = None
  if isinstance(question_type, QuestionType):
    resolved_qt = question_type
  elif isinstance(question_type, str) and question_type:
    try:
      resolved_qt = QuestionType(question_type)
    except ValueError:
      pass

  pred_text = str(predicted_response_text or "").strip()

  if resolved_qt == QuestionType.MULTI_SELECT:
    if not pred_text and predicted_numeric is None:
      return None, DropReason.UNPARSEABLE_TEXT.value
    return None, None

  if resolved_qt == QuestionType.CATEGORICAL_NOMINAL:
    options = (
        extract_discrete_options(data_description) if data_description else []
    )
    if not options:
      if pred_text:
        return None, None
      return None, DropReason.UNPARSEABLE_TEXT.value
    j = None
    if pred_text:
      j = match_option_raw_index(pred_text, options)
    if j is None and predicted_numeric is not None:
      try:
        p_int = int(round(float(predicted_numeric)))
        if 1 <= p_int <= len(options):
          j = p_int - 1
      except (ValueError, TypeError):
        pass
    if j is None:
      return None, DropReason.UNPARSEABLE_TEXT.value
    return None, None

  if ground_truth_numeric is None:
    return None, None

  options = (
      extract_discrete_options(data_description) if data_description else None
  )
  explicit_range: Optional[tuple[float, float]] = None
  if data_description:
    try:
      explicit_range = get_explicit_scale_range_for_item(
          data_description, options
      )
    except Exception:  # pylint: disable=broad-exception-caught
      explicit_range = None
  if explicit_range is not None:
    # The stated scale is the allowed range: a "0" on a 1-5 item is
    # OUT_OF_RANGE, not a scored rating.
    min_allowed = explicit_range[0]
    max_allowed = explicit_range[1]
  elif resolved_qt == QuestionType.NUMERIC_CONTINUOUS:
    # Continuous quantity without a stated scale: any non-negative value.
    min_allowed, max_allowed = 0.0, float("inf")
  else:
    # Rating item without a recognized scale: the default 1-5 scale.
    min_allowed, max_allowed = 0.0, 5.0

  def _is_in_range(v: Union[int, float]) -> bool:
    return min_allowed <= v <= max_allowed

  # 1. Deterministic text-to-integer mapping from response text and description
  # options. Scale descriptors ("on a 1 to 5 scale", "out of 5") name the
  # bounds, not the answer, so they are removed before any number is read.
  rating_text = strip_scale_descriptors(pred_text) or pred_text
  mapped_int = map_likert_text_to_integer(
      response_text=rating_text,
      options=options,
      data_description=data_description,
  )
  if mapped_int is not None:
    if not _is_in_range(mapped_int):
      return None, DropReason.OUT_OF_RANGE.value
    return mapped_int, None

  # Check if text matched an explicit non-substantive option
  norm_clean = re.sub(
      r"[^\w\s]", "", strip_option_prefix(pred_text).lower()
  ).strip()
  norm_clean = re.sub(r"\s+", " ", norm_clean)
  if norm_clean in NON_SUBSTANTIVE_CHOICES or any(
      p in NON_SUBSTANTIVE_CHOICES
      for p in [
          re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", part).strip())
          for part in re.split(
              r"[/,;]|\bor\b", strip_option_prefix(pred_text).lower()
          )
      ]
      if p
  ):
    return None, DropReason.NON_SUBSTANTIVE_CHOICE.value

  if pred_text and options:
    raw_idx = match_option_raw_index(pred_text, options)
    if raw_idx is not None:
      return None, DropReason.NON_SUBSTANTIVE_CHOICE.value

  # Check if item has explicit Likert/discrete rating scale indicators
  is_scale_item = False
  if options:
    is_scale_item = True
  elif data_description:
    is_scale_item = bool(
        re.search(
            r"\b(?:likert|1-5 scale|1 to 5 scale|\[1-5 scale\]|scale of 1 to"
            r" 5|1-7 scale|1 to 7 scale|5-point scale|7-point scale)\b",
            data_description,
            re.IGNORECASE,
        )
    )

  # 2. Use model's predicted_numeric if available and within valid range
  if predicted_numeric is not None:
    try:
      val = float(predicted_numeric)
      if val.is_integer() or is_scale_item:
        val = int(round(val))
      if _is_in_range(val):
        return val, None
      else:
        return None, DropReason.OUT_OF_RANGE.value
    except (ValueError, TypeError):
      pass

  # 3. A bare rating number as the whole response text
  if pred_text:
    cleaned_pred = re.sub(
        r"\b(?:option|choice|answer)\s*[0-9]+(?:\.[0-9]+)?\b",
        "",
        rating_text,
        flags=re.IGNORECASE,
    ).strip()
    # Only a bare number counts ("4", "4."): the first number anywhere in
    # prose ("I post 3 videos a week") is not a rating.
    m = re.fullmatch(r"[\s:=\-]*([0-9]+(?:\.[0-9]+)?)\s*\.?\s*", cleaned_pred)
    if m:
      try:
        val = float(m.group(1))
        if val.is_integer() or is_scale_item:
          val = int(round(val))
        if _is_in_range(val):
          return val, None
        else:
          return None, DropReason.OUT_OF_RANGE.value
      except (ValueError, TypeError):
        pass

  # 4. Check for ungrounded option
  if options and pred_text:
    opt_match = re.search(
        r"\b(?:option|choice|answer)\b\s*([A-Za-z0-9]+)\b",
        pred_text,
        re.IGNORECASE,
    )
    if opt_match:
      opt_id = opt_match.group(1)
      if opt_id.isdigit():
        opt_num = int(opt_id)
        if not _is_in_range(opt_num):
          return None, DropReason.OUT_OF_RANGE.value
      return None, DropReason.UNGROUNDED_OPTION.value
    if len(pred_text.split()) <= 4:
      return None, DropReason.UNGROUNDED_OPTION.value

  return None, DropReason.UNPARSEABLE_TEXT.value


def resolve_prediction_numeric(
    predicted_numeric: Optional[Union[float, int]],
    predicted_response_text: str,
    data_description: str = "",
    ground_truth_numeric: Optional[Union[float, int]] = None,
    return_reason: bool = False,
    question_type: Optional[Union[QuestionType, str]] = None,
    ground_truth_point: Optional[str] = None,
    ground_truth: Optional[str] = None,
) -> Union[
    Optional[Union[int, float]],
    tuple[Optional[Union[int, float]], Optional[str]],
]:
  """Resolves predicted numeric value by mapping response text to discrete integer scale/choice values.

  For Likert and scale items, human respondents select discrete integer ratings.
  This function deterministically maps LLM text responses or option choices to
  discrete integer ratings [1, 2, ..., N], guaranteeing no continuous/fractional
  floats.

  Args:
    predicted_numeric: Optional numeric rating output directly by the model.
    predicted_response_text: Verbatim response text output by the model.
    data_description: Question context, prompt, or options string.
    ground_truth_numeric: Ground truth numeric value (None for qualitative
      items).
    return_reason: If True, returns a tuple of (resolved_rating, drop_reason).
    question_type: Optional question type enum or string.
    ground_truth_point: Optional ground truth verbatim response point.
    ground_truth: Alias for ground_truth_point.

  Returns:
    An integer rating in [1, N], or None if qualitative, unmapped, or
    non-substantive. If return_reason is True, returns (resolved_rating,
    drop_reason).
  """
  val, reason = resolve_prediction_numeric_with_reason(
      predicted_numeric=predicted_numeric,
      predicted_response_text=predicted_response_text,
      data_description=data_description,
      ground_truth_numeric=ground_truth_numeric,
      question_type=question_type,
      ground_truth_point=ground_truth_point,
      ground_truth=ground_truth,
  )
  if return_reason:
    return val, reason
  return val


def determine_numeric_drop_reason(
    predicted_numeric: Optional[Union[float, int]],
    predicted_response_text: str,
    data_description: str = "",
    ground_truth_numeric: Optional[Union[float, int]] = None,
    question_type: Optional[Union[QuestionType, str]] = None,
    ground_truth_point: Optional[str] = None,
    ground_truth: Optional[str] = None,
) -> Optional[str]:
  """Determines diagnostic drop reason when a numeric prediction is unresolvable."""
  _, reason = resolve_prediction_numeric_with_reason(
      predicted_numeric=predicted_numeric,
      predicted_response_text=predicted_response_text,
      data_description=data_description,
      ground_truth_numeric=ground_truth_numeric,
      question_type=question_type,
      ground_truth_point=ground_truth_point,
      ground_truth=ground_truth,
  )
  return reason
