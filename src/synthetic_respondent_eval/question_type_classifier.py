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

"""Question type inference and multi-select detection across survey and interview items."""

from __future__ import annotations

import re
from typing import Any

from synthetic_respondent_eval.discrete_option_matcher import extract_discrete_options
from synthetic_respondent_eval.discrete_option_matcher import get_option_polarity_score
from synthetic_respondent_eval.discrete_option_matcher import NON_SUBSTANTIVE_CHOICES
from synthetic_respondent_eval.discrete_option_matcher import strip_option_prefix
from synthetic_respondent_eval.likert_scale_dictionary import STANDARD_LIKERT_SCALES
from synthetic_respondent_eval.viability_taxonomy import QuestionType


def is_multi_select_item(description: str) -> bool:
  """Detects whether a question or item requires multi-select responses."""
  if not description:
    return False
  return bool(
      re.search(
          r"\b(?:multi[\s-]?select|select all|choose all|check all|pick all|"
          r"tick all|mark all|select multiple|choose multiple|select any|"
          r"choose any|which of the following apply|select all that apply|"
          r"choose all that apply|check all that apply|select any that apply|"
          r"choose any that apply|select up to)\b",
          description,
          re.IGNORECASE,
      )
  )


def is_open_text_item(description: str) -> bool:
  """Detects whether a question or item requires open-text responses."""
  if not description:
    return False
  desc_lower = description.lower()
  if re.search(
      r"(?:\bquestion\s*type\s*:\s*open(?:[\s_-]*(?:text|ended))?\b"
      r"|\bopen[\s_-]*(?:text|ended)\s+response\b"
      r"|\[open(?:[\s_-]*(?:text|ended))?\]"
      r"|\(open(?:[\s_-]*(?:text|ended))?\))",
      desc_lower,
  ):
    return True
  if "open text" in desc_lower or "open-text" in desc_lower:
    if any(
        k in desc_lower
        for k in (
            "question type",
            "answer options",
            "answer choices",
            "options were",
            "choices were",
        )
    ):
      return True
  return False


def _is_scale_or_likert(
    desc: str,
    desc_lower: str,
    point_str: str,
    options: list[str],
) -> bool:
  """Detects whether an item has Likert or ordered numeric scale characteristics."""
  if options and len(options) >= 2:
    polarity_scores = [get_option_polarity_score(o) for o in options]
    cleaned_options_lower = [
        re.sub(r"[^\w\s]", "", strip_option_prefix(o).lower()).strip()
        for o in options
    ]
    valid_indices = [
        i
        for i, s in enumerate(polarity_scores)
        if s is not None
        and cleaned_options_lower[i] not in NON_SUBSTANTIVE_CHOICES
    ]
    has_polarity = (
        len(valid_indices) >= 2
        and len(set(polarity_scores[i] for i in valid_indices)) >= 2
    )

    first_clean = strip_option_prefix(options[0]).strip()
    last_clean = strip_option_prefix(options[-1]).strip()
    are_numeric_opts = (
        first_clean.isdigit()
        and last_clean.isdigit()
        and float(last_clean) > float(first_clean)
    )

    has_scale_text = bool(
        re.search(
            r"\b(?:scale\s+(?:of|from)\s+[0-9]+|[0-9]+\s*(?:-|to)\s*[0-9]+\s*(?:point\s+|likert\s+)?scale|\[1-[0-9]+\]|\(1-[0-9]+\)|[0-9]+-point"
            r" scale|likert|rate\b)\b",
            desc,
            re.IGNORECASE,
        )
    )

    if has_polarity or are_numeric_opts or has_scale_text:
      return True

  if re.search(
      r"\b(?:scale\s+(?:of|from)\s+[0-9]+|[0-9]+\s*(?:-|to)\s*[0-9]+\s*(?:point\s+|likert\s+)?scale|\[1-[0-9]+\]|\(1-[0-9]+\)|[0-9]+-point"
      r" scale)\b",
      desc,
      re.IGNORECASE,
  ):
    return True

  norm_point = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", point_str.lower()).strip()
  clean_point = strip_option_prefix(point_str)
  norm_clean = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", clean_point.lower()).strip()
  if (
      norm_point in STANDARD_LIKERT_SCALES
      or norm_clean in STANDARD_LIKERT_SCALES
  ):
    return True

  if any(
      re.search(pat, desc_lower)
      for pat in (
          r"\brate\b",
          r"\brating\b",
          r"\bsatisfaction\b",
          r"\brate\s+(?:your|the)\b",
          r"\brating\s+of\b",
          r"\bhow\s+satisfied\b",
          r"\bhow\s+likely\b",
          r"\bhow\s+important\b",
          r"\blevel\s+of\s+(?:agreement|satisfaction|trust)\b",
      )
  ):
    return True

  m_float = re.match(r"^([0-9]+(?:\.[0-9]+)?)$", point_str)
  if m_float:
    val_f = float(m_float.group(1))
    if val_f.is_integer() and 0.0 <= val_f <= 10.0:
      return True

  m_eq = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*=", point_str)
  if m_eq:
    return True

  return False


def infer_question_type(
    data_record: Any,
) -> QuestionType:
  """Infers the QuestionType for a data record or prediction item.

  Analyzes record data_type, data_description, discrete options list, and value
  formats to classify into one of the five evaluation categories:
  - LIKERT_ORDINAL: Ordered rating scales (1-5, 1-7, agreement, satisfaction).
  - MULTI_SELECT: Multi-option selection items (checkboxes, choose all).
  - CATEGORICAL_NOMINAL: Unordered discrete single-choice items (e.g.
  platforms).
  - QUALITATIVE_OPEN: Free-form text responses, feedback, and interview answers.
  - NUMERIC_CONTINUOUS: Continuous quantities (e.g. GMV, AOV, percentages).

  Args:
    data_record: The DataRecord, SingleItemPrediction, or duck-typed object.

  Returns:
    The classified QuestionType.
  """
  if not isinstance(
      getattr(type(data_record), "question_type", None), property
  ):
    existing_qt = getattr(data_record, "question_type", None)
    if isinstance(existing_qt, QuestionType):
      return existing_qt
    if isinstance(existing_qt, str) and existing_qt:
      try:
        return QuestionType(existing_qt)
      except ValueError:
        pass

  data_type = str(getattr(data_record, "data_type", "") or "").strip().upper()
  desc = str(getattr(data_record, "data_description", "") or "").strip()
  desc_lower = desc.lower()

  point = getattr(data_record, "ground_truth_point", None)
  if point is None:
    point = getattr(data_record, "data_point", None)
  point_str = str(point or "").strip()

  is_survey = "SURVEY" in data_type
  has_multiple_tag = "[multiple]" in desc_lower
  has_single_tag = "[single]" in desc_lower

  # 1. Explicit data_type overrides
  if data_type in ("MULTI_SELECT", "MULTISELECT", "CHECKBOX", "SELECT_ALL"):
    return QuestionType.MULTI_SELECT
  if data_type in ("INTERVIEW", "QUALITATIVE", "OPEN_ENDED", "TRANSCRIPT"):
    return QuestionType.QUALITATIVE_OPEN
  if data_type in (
      "CATEGORICAL",
      "NOMINAL",
      "SINGLE_SELECT",
      "SINGLE_CHOICE",
      "RADIO",
  ):
    return QuestionType.CATEGORICAL_NOMINAL
  if data_type in ("CONTINUOUS", "NUMERIC_CONTINUOUS", "METRIC"):
    return QuestionType.NUMERIC_CONTINUOUS
  if data_type in ("LIKERT", "ORDINAL", "RATING", "SCALE"):
    return QuestionType.LIKERT_ORDINAL

  is_point_bracketed_list = False
  if point_str.startswith("[") and point_str.endswith("]"):
    inner = point_str[1:-1].strip()
    if "," in inner or "'" in inner or '"' in inner:
      is_point_bracketed_list = True

  # 2. Open-text survey and interview classification
  # Items explicitly marked as open-text or open text response must be classified as
  # QUALITATIVE_OPEN even if prefixed with [single] or tagged as SURVEY, preventing
  # false CATEGORICAL_NOMINAL classification and downstream UNPARSEABLE_TEXT drops.
  if is_open_text_item(desc):
    return QuestionType.QUALITATIVE_OPEN

  options = extract_discrete_options(desc)

  # 3. Survey response classification (Option A: treat all survey responses as quantitative)
  if is_survey:
    if (
        has_multiple_tag
        or is_multi_select_item(desc)
        or is_point_bracketed_list
    ):
      return QuestionType.MULTI_SELECT
    if has_single_tag or options:
      if _is_scale_or_likert(desc, desc_lower, point_str, options):
        return QuestionType.LIKERT_ORDINAL
      return QuestionType.CATEGORICAL_NOMINAL

  if has_multiple_tag:
    return QuestionType.MULTI_SELECT
  if has_single_tag:
    if _is_scale_or_likert(desc, desc_lower, point_str, options):
      return QuestionType.LIKERT_ORDINAL
    return QuestionType.CATEGORICAL_NOMINAL

  # 3. Multi-Select Detection
  if is_multi_select_item(desc):
    return QuestionType.MULTI_SELECT
  if point_str.startswith("[") and point_str.endswith("]"):
    inner = point_str[1:-1].strip()
    if "," in inner or "'" in inner or '"' in inner:
      return QuestionType.MULTI_SELECT

  # 4. Check for Discrete Options in description (must precede keyword heuristics)
  if options and len(options) >= 2:
    if _is_scale_or_likert(desc, desc_lower, point_str, options):
      return QuestionType.LIKERT_ORDINAL
    return QuestionType.CATEGORICAL_NOMINAL

  # 4. Continuous Numeric Detection (Analytics, Currency, Percentages, GMV, AOV)
  if data_type == "ANALYTICS":
    return QuestionType.NUMERIC_CONTINUOUS
  if re.match(r"^[\$€£¥]?[0-9]+(?:\.[0-9]+)?\s*[\%kKmMbB]?$", point_str) and (
      "$" in point_str
      or "%" in point_str
      or re.search(r"\b[kKmMbB]\b", point_str)
  ):
    return QuestionType.NUMERIC_CONTINUOUS
  if any(
      re.search(pat, desc_lower)
      for pat in (
          r"\bannual gmv\b",
          r"\bmonthly gmv\b",
          r"\bgmv\b",
          r"\baov\b",
          r"\baverage order value\b",
          r"\border volume\b",
          r"\brevenue\b",
          r"\bspend\b",
          r"\bbudget\b",
          r"\bsalary\b",
          r"\bpercentage\b",
          r"\bpercent\b",
          r"\bduration\s*\((?:seconds|minutes|hours)\)",
      )
  ):
    return QuestionType.NUMERIC_CONTINUOUS

  # 5. Rating Scale / Likert Detection without explicit options list
  if re.search(
      r"\b(?:scale\s+(?:of|from)\s+[0-9]+|[0-9]+\s*(?:-|to)\s*[0-9]+\s*(?:point\s+|likert\s+)?scale|\[1-[0-9]+\]|\(1-[0-9]+\)|[0-9]+-point"
      r" scale)\b",
      desc,
      re.IGNORECASE,
  ):
    return QuestionType.LIKERT_ORDINAL

  norm_point = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", point_str.lower()).strip()
  clean_point = strip_option_prefix(point_str)
  norm_clean = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", clean_point.lower()).strip()
  if (
      norm_point in STANDARD_LIKERT_SCALES
      or norm_clean in STANDARD_LIKERT_SCALES
  ):
    return QuestionType.LIKERT_ORDINAL

  if any(
      re.search(pat, desc_lower)
      for pat in (
          r"\brate\s+(?:your|the)\b",
          r"\brating\s+of\b",
          r"\bhow\s+satisfied\b",
          r"\bhow\s+likely\b",
          r"\bhow\s+important\b",
          r"\blevel\s+of\s+(?:agreement|satisfaction|trust)\b",
      )
  ):
    return QuestionType.LIKERT_ORDINAL

  # 6. Qualitative Open-Ended Detection
  if not is_survey and any(
      re.search(pat, desc_lower)
      for pat in (
          r"\bdescribe\b",
          r"\bexplain\b",
          r"\bwhy\b",
          r"\bwhat\s+other\b",
          r"\bfeedback\b",
          r"\bcomments\b",
          r"\bwhat\s+challenges\b",
          r"\bwhat\s+improvements\b",
          r"\belaborate\b",
          r"\btell\s+us\b",
          r"\bplease\s+share\b",
      )
  ):
    return QuestionType.QUALITATIVE_OPEN

  # 7. Value format fallbacks
  m_float = re.match(r"^([0-9]+(?:\.[0-9]+)?)$", point_str)
  if m_float:
    val_f = float(m_float.group(1))
    if val_f.is_integer() and (
        (0.0 <= val_f <= 10.0 and data_type == "SURVEY")
        or (1.0 <= val_f <= 10.0)
    ):
      return QuestionType.LIKERT_ORDINAL
    return QuestionType.NUMERIC_CONTINUOUS

  if len(point_str.split()) >= 4 and not (
      is_survey or has_single_tag or has_multiple_tag
  ):
    return QuestionType.QUALITATIVE_OPEN

  return QuestionType.CATEGORICAL_NOMINAL
