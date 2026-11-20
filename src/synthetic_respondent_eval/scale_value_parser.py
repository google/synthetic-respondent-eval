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

"""Scale range bounds detection, scale value parsing, and discrete integer mapping."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any, Optional

from synthetic_respondent_eval.discrete_option_matcher import extract_discrete_options
from synthetic_respondent_eval.discrete_option_matcher import match_option_index
from synthetic_respondent_eval.discrete_option_matcher import match_option_raw_index
from synthetic_respondent_eval.discrete_option_matcher import NON_SUBSTANTIVE_CHOICES
from synthetic_respondent_eval.discrete_option_matcher import ordinal_rank_count
from synthetic_respondent_eval.discrete_option_matcher import strip_option_prefix
from synthetic_respondent_eval.likert_scale_dictionary import STANDARD_LIKERT_SCALES

_DEFAULT_SCALE_RANGE: tuple[float, float] = (1.0, 5.0)


def get_scale_range_for_item(
    description: str = "",
    options: Optional[Sequence[str]] = None,
) -> tuple[float, float]:
  """Determines the (scale_min, scale_max) rating bounds for a question.

  Falls back to (1.0, 5.0) when the item defines no scale; use
  `get_explicit_scale_range_for_item` to distinguish that case.

  Args:
    description: Question text / data description.
    options: Optional discrete options (extracted from description if None).

  Returns:
    (scale_min, scale_max).
  """
  explicit = get_explicit_scale_range_for_item(description, options)
  return explicit if explicit is not None else _DEFAULT_SCALE_RANGE


def get_explicit_scale_range_for_item(
    description: str = "",
    options: Optional[Sequence[str]] = None,
) -> Optional[tuple[float, float]]:
  """Scale bounds defined by the item itself, or None if it defines none.

  Derived only from the item definition (scale text in the description, or the
  discrete options). For text options the range is [1, K] where K is the
  number of options `match_option_index` ranks (substantive options, or the
  polarity-scored ones when a polarity order is recognized), so parsed values
  and the range share one denominator.

  Args:
    description: Question text / data description.
    options: Optional discrete options (extracted from description if None).

  Returns:
    (scale_min, scale_max), or None.
  """
  desc = description or ""
  if desc:
    m_range = re.search(
        r"\b(?:scale\s+(?:of|from)\s+([0-9]+)\s+(?:to|-)\s+([0-9]+)|([0-9]+)\s*(?:-|to)\s*([0-9]+)\s*(?:point\s+|likert\s+)?scale)\b",
        desc,
        re.IGNORECASE,
    )
    if m_range:
      g = [v for v in m_range.groups() if v is not None]
      if len(g) >= 2:
        try:
          low = float(g[0])
          high = float(g[1])
          if low > high:
            low, high = high, low
          return low, high
        except ValueError:
          pass

    if re.search(
        r"\b(?:1-7\s*(?:point\s+|likert\s+)?scale|1\s+to\s+7\s*(?:point\s+|likert\s+)?scale|\[1-7"
        r" scale\]|\(1-7 scale\)|7-point scale|\[1-7\]|\(1-7\))\b",
        desc,
        re.IGNORECASE,
    ):
      return 1.0, 7.0
    if re.search(
        r"\b(?:1-10\s*(?:point\s+|likert\s+)?scale|1\s+to\s+10\s*(?:point\s+|likert\s+)?scale|\[1-10"
        r" scale\]|\(1-10 scale\)|10-point scale|\[1-10\]|\(1-10\))\b",
        desc,
        re.IGNORECASE,
    ):
      return 1.0, 10.0
    if re.search(
        r"\b(?:0-10\s*(?:point\s+|likert\s+)?scale|0\s+to\s+10\s*(?:point\s+|likert\s+)?scale|\[0-10"
        r" scale\]|\(0-10 scale\)|11-point scale|\[0-10\]|\(0-10\)|nps)\b",
        desc,
        re.IGNORECASE,
    ):
      return 0.0, 10.0
    if re.search(
        r"\b(?:1-4\s*(?:point\s+|likert\s+)?scale|1\s+to\s+4\s*(?:point\s+|likert\s+)?scale|\[1-4"
        r" scale\]|\(1-4 scale\)|4-point scale|\[1-4\]|\(1-4\))\b",
        desc,
        re.IGNORECASE,
    ):
      return 1.0, 4.0
    if re.search(
        r"\b(?:1-5\s*(?:point\s+|likert\s+)?scale|1\s+to\s+5\s*(?:point\s+|likert\s+)?scale|\[1-5"
        r" scale\]|\(1-5 scale\)|5-point scale|\[1-5\]|\(1-5\))\b",
        desc,
        re.IGNORECASE,
    ):
      return 1.0, 5.0

  if options is None and desc:
    options = extract_discrete_options(desc)
  if options and len(options) >= 2:
    try:
      first_clean = strip_option_prefix(options[0]).strip()
      last_clean = strip_option_prefix(options[-1]).strip()
      if first_clean.isdigit() and last_clean.isdigit():
        low_opt = float(first_clean)
        high_opt = float(last_clean)
        if high_opt > low_opt:
          return low_opt, high_opt
    except Exception:  # pylint: disable=broad-exception-caught
      pass
    n_ranked = ordinal_rank_count(options)
    if n_ranked >= 2:
      return 1.0, float(n_ranked)

  return None


def parse_scale_value(
    value: Any,
    description: str = "",
    options: Optional[Sequence[str]] = None,
) -> Optional[float]:
  """Parses ground truth or predicted response into a numeric float or scale index."""
  if value is None:
    return None

  val = str(value).strip().strip("'").strip('"').strip()
  if not val:
    return None

  # 0. Number prefix with equals (e.g. "5=Always", "1=Never", "3=Sometimes (...)")
  m_eq = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*=", val)
  if m_eq:
    return float(m_eq.group(1))

  # 1. Standard float / integer match (e.g. "4", "4.5", "150000")
  m_num = re.match(r"^([0-9]+(?:\.[0-9]+)?)$", val)
  if m_num:
    return float(m_num.group(1))

  # 2. Fraction match (e.g. "4/5", "4 out of 5")
  m_frac = re.match(
      r"^([0-9]+(?:\.[0-9]+)?)\s*(?:out\s+of|\/)\s*([0-9]+(?:\.[0-9]+)?)$",
      val,
      re.IGNORECASE,
  )
  if m_frac:
    return float(m_frac.group(1))

  # 3. Discrete option rank from the item's own options. This takes priority
  # over the generic Likert dictionary so ground truth uses the same
  # rank/denominator as map_likert_text_to_integer and
  # get_scale_range_for_item (e.g. "Strongly agree" is 4 on a 4-point scale).
  desc_options = (
      list(options)
      if options
      else (extract_discrete_options(description) if description else [])
  )
  if desc_options and match_option_raw_index(val, desc_options) is not None:
    opt_rank = match_option_index(val, desc_options)
    return float(opt_rank) if opt_rank is not None else None

  # 3b. Standard Likert and ordinal range exact lookup
  val_clean = re.sub(
      r"^(?:(?:option|choice|answer|rating|response)\s*[a-zA-Z0-9]*\s*[:=\-\.]\s*|[\[\(][a-zA-Z0-9]+[\]\)]\s*[:=\-\.]?\s*|[a-zA-Z0-9]+\s*[:\.]\s+)",
      "",
      val,
      flags=re.IGNORECASE,
  ).strip()
  norm_val = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", val_clean.lower()).strip()
  norm_val = re.sub(r"\s+", " ", norm_val)

  if norm_val in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm_val]

  norm_val_hyphen = re.sub(r"\s*-\s*", "-", norm_val)
  if norm_val_hyphen in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm_val_hyphen]

  norm_val_space = norm_val.replace("-", " ")
  if norm_val_space in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm_val_space]

  # 4. Number prefix with label (e.g. "5 - Very satisfied",
  # "1. Strongly disagree", "Option 2: 3-6 months", "[1] Strongly disagree", "5=Always")
  m_pre = re.match(
      r"^(?:(?:option|choice)\s*)?(?:[\[\(]([0-9]+(?:\.[0-9]+)?)[\]\)]\s*(?:[\-\:\.=]\s*)?|([0-9]+(?:\.[0-9]+)?)\s*(?:[\-\:\)=]\s*|\.\s+))(.+)$",
      val,
      re.IGNORECASE,
  )
  if m_pre:
    num_val = float(m_pre.group(1) or m_pre.group(2))
    label = m_pre.group(3).strip().lower()
    norm_label = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", label).strip()
    norm_label = re.sub(r"\s+", " ", norm_label)
    if norm_label in STANDARD_LIKERT_SCALES:
      return STANDARD_LIKERT_SCALES[norm_label]
    if label in STANDARD_LIKERT_SCALES:
      return STANDARD_LIKERT_SCALES[label]
    norm_label_hyphen = re.sub(r"\s*-\s*", "-", norm_label)
    if norm_label_hyphen in STANDARD_LIKERT_SCALES:
      return STANDARD_LIKERT_SCALES[norm_label_hyphen]
    norm_label_space = norm_label.replace("-", " ")
    if norm_label_space in STANDARD_LIKERT_SCALES:
      return STANDARD_LIKERT_SCALES[norm_label_space]
    if desc_options:
      opt_idx = match_option_index(val, desc_options)
      if opt_idx is not None:
        return float(opt_idx)
      return num_val

  # 5. Discrete options extracted from description or explicit options
  if desc_options:
    opt_idx = match_option_index(val, desc_options)
    if opt_idx is not None:
      return float(opt_idx)

  return None


def map_likert_text_to_integer(
    response_text: str,
    options: Optional[Sequence[str]] = None,
    data_description: str = "",
) -> Optional[int]:
  """Deterministically maps LLM text response to discrete integer Likert rating [1, 2, ..., N].

  For scale and Likert items, human respondents select discrete integer ratings
  (e.g. 1-5). This post-processing maps model text outputs (such as selected
  choice strings, labeled options, or polarity anchors) deterministically to
  discrete integer ratings [1, 2, ..., N], eliminating continuous float
  predictions.

  Args:
    response_text: The verbatim model text output or selected option string.
    options: Optional sequence of discrete options for the question.
    data_description: Optional question context string to extract options if
      options is not provided.

  Returns:
    An integer rating in [1, N], or None if non-substantive or unmapped.
  """
  if not response_text:
    return None

  val = str(response_text).strip().strip("'").strip('"').strip()
  if not val:
    return None

  # 1. Non-substantive choices (e.g. "Don't know", "Not applicable") map to None
  norm_val = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", val.lower()).strip()
  norm_val = re.sub(r"\s+", " ", norm_val)
  if norm_val in NON_SUBSTANTIVE_CHOICES:
    return None

  # Fractional numbers (e.g. "4.5", "3.8") are continuous floats, not discrete Likert choices
  m_float = re.search(r"\b[0-9]+\.[0-9]+\b", val)
  if m_float:
    try:
      if not float(m_float.group(0)).is_integer():
        return None
    except (ValueError, TypeError):
      pass

  # 2. Match against discrete options if available (either explicit or from data_description)
  opts = list(options) if options else []
  if not opts and data_description:
    opts = extract_discrete_options(data_description)

  if opts:
    raw_idx = match_option_raw_index(val, opts)
    if raw_idx is not None:
      opt_idx = match_option_index(val, opts)
      if opt_idx is not None:
        return int(opt_idx)
      # Option matched non-substantive choice
      return None

  # 3. Option or rating number with explicit prefix or brackets (e.g. "Option 1", "Choice 3", "Rating 4", "[2]")
  m_opt_only = re.match(
      r"^(?:(?:option|choice|answer|rating)\s*[:=\-]?\s*[\[\(]?([0-9]+(?:\.[0-9]+)?)[\]\.\)]?|[\[\(]([0-9]+(?:\.[0-9]+)?)[\]\.\)])$",
      val,
      re.IGNORECASE,
  )
  if m_opt_only:
    num_str = m_opt_only.group(1) or m_opt_only.group(2)
    num_f = float(num_str)
    if num_f.is_integer():
      if opts:
        raw_idx = match_option_raw_index(val, opts)
        if raw_idx is not None:
          opt_idx = match_option_index(val, opts)
          if opt_idx is not None:
            return int(opt_idx)
      return int(round(num_f))

  # 4. Direct lookup in STANDARD_LIKERT_SCALES
  val_clean = re.sub(
      r"^(?:(?:option|choice|answer|rating|response)\s*[a-zA-Z0-9]*\s*[:=\-\.]\s*|[\[\(][a-zA-Z0-9]+[\]\)]\s*[:=\-\.]?\s*|[a-zA-Z0-9]+\s*[:\.]\s+)",
      "",
      val,
      flags=re.IGNORECASE,
  ).strip()
  norm_clean = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", val_clean.lower()).strip()
  norm_clean = re.sub(r"\s+", " ", norm_clean)

  if norm_clean in STANDARD_LIKERT_SCALES:
    return int(round(STANDARD_LIKERT_SCALES[norm_clean]))

  norm_clean_hyphen = re.sub(r"\s*-\s*", "-", norm_clean)
  if norm_clean_hyphen in STANDARD_LIKERT_SCALES:
    return int(round(STANDARD_LIKERT_SCALES[norm_clean_hyphen]))

  norm_clean_space = norm_clean.replace("-", " ")
  if norm_clean_space in STANDARD_LIKERT_SCALES:
    return int(round(STANDARD_LIKERT_SCALES[norm_clean_space]))

  # 5. Number prefix with label (e.g. "5 - Very satisfied", "1. Strongly disagree", "Option 4: Agree", "[3] Neutral")
  m_pre = re.match(
      r"^(?:(?:option|choice)\s*)?(?:[\[\(]([0-9]+(?:\.[0-9]+)?)[\]\)]\s*(?:[\-\:\.]\s*)?|([0-9]+(?:\.[0-9]+)?)\s*(?:[\-\:\)]\s*|\.\s+))(.+)$",
      val,
      re.IGNORECASE,
  )
  if m_pre:
    num_val = float(m_pre.group(1) or m_pre.group(2))
    label = m_pre.group(3).strip().lower()
    norm_label = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", label).strip()
    norm_label = re.sub(r"\s+", " ", norm_label)
    if norm_label in STANDARD_LIKERT_SCALES:
      return int(round(STANDARD_LIKERT_SCALES[norm_label]))
    if label in STANDARD_LIKERT_SCALES:
      return int(round(STANDARD_LIKERT_SCALES[label]))
    norm_label_hyphen = re.sub(r"\s*-\s*", "-", norm_label)
    if norm_label_hyphen in STANDARD_LIKERT_SCALES:
      return int(round(STANDARD_LIKERT_SCALES[norm_label_hyphen]))
    norm_label_space = norm_label.replace("-", " ")
    if norm_label_space in STANDARD_LIKERT_SCALES:
      return int(round(STANDARD_LIKERT_SCALES[norm_label_space]))
    if opts:
      opt_idx = match_option_index(val, opts)
      if opt_idx is not None:
        return int(opt_idx)
    if num_val.is_integer():
      return int(round(num_val))

  # (A former step scanned free prose for any Likert phrase and returned 2 on
  # negation; it invented values and no real prediction relied on it.)

  # 7. Parse fraction (e.g. "4/5", "4 out of 5")
  m_frac = re.match(
      r"^([0-9]+(?:\.[0-9]+)?)\s*(?:out\s+of|\/)\s*([0-9]+(?:\.[0-9]+)?)$",
      val,
      re.IGNORECASE,
  )
  if m_frac:
    num_val = float(m_frac.group(1))
    if num_val.is_integer():
      return int(round(num_val))

  # 8. Whole integer string alone (e.g. "1", "2", "3", "4", "5", "4.0")
  m_whole_int = re.match(r"^([0-9]+)(?:\.0+)?$", val)
  if m_whole_int:
    num_i = int(m_whole_int.group(1))
    if opts:
      opt_idx = match_option_index(val, opts)
      if opt_idx is not None:
        return int(opt_idx)
    return num_i

  return None
