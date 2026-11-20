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

"""Discrete option choice extraction and polarity-ranked option matching."""

from __future__ import annotations

from collections.abc import Sequence
import json
import re
from typing import Any, Optional

from synthetic_respondent_eval.likert_polarity_ordering import LIKERT_POLARITY_ORDER
from synthetic_respondent_eval.likert_scale_dictionary import STANDARD_LIKERT_SCALES


def strip_option_prefix(opt: str) -> str:
  """Strips numbering, letter prefix, quotes, or bullets from an option string.

  Handles '1.', 'A)', '1 -', '[1]', 'Option A:', '- Option', '• Option',
  '"Option"'.
  """
  if not opt:
    return ""
  raw = opt.strip().strip("'\"").strip()
  if not raw:
    return ""
  cleaned = raw
  # Strip bullet or dash marks: -, *, •, ~, >
  cleaned = re.sub(r"^[\s\-*•\>\~]+\s*", "", cleaned).strip()
  # 1. Bracketed or parenthesized prefix: [1], [A], (1), (A), [Option 1], etc.
  cleaned = re.sub(
      r"^(?:(?:option|choice|answer|rating)\s*)?[\[\(][a-zA-Z0-9]+[\]\)]\s*(?:[\.\:\-]\s*)?",
      "",
      cleaned,
      flags=re.IGNORECASE,
  ).strip()
  # 2. Unbracketed prefix with delimiter: 1., A), 1:, 1 -, 1=, Option 1:, Option A -
  cleaned = re.sub(
      r"^(?:(?:option|choice|answer|rating)\s*)?(?:[a-zA-Z0-9]{1,3}\s*[\.\:\)=]\s*|(?:\d{1,3}\s*-\s+(?!\d)|[a-zA-Z]\s*-\s+))",
      "",
      cleaned,
      flags=re.IGNORECASE,
  ).strip()
  # 3. Leading Option: / Choice: / Rating:
  cleaned = re.sub(
      r"^(?:(?:option|choice|answer|rating)\s*[:=\-]\s*)",
      "",
      cleaned,
      flags=re.IGNORECASE,
  ).strip()
  cleaned = cleaned.strip("'\"").strip()
  if not cleaned:
    # If stripping the prefix removed the entire string (e.g. 'A.', '[1]', '(A)', '1.', 'Option A:'),
    # the option WAS the prefix label. Extract and preserve the label without punctuation.
    m = re.match(
        r"^(?:(?:option|choice|answer|rating)\s*)?[\[\(]?([a-zA-Z0-9]+)[\]\.\)\:\-=]?$",
        raw,
        re.IGNORECASE,
    )
    if m:
      cleaned = m.group(1)
    else:
      cleaned = raw.strip(".,;:!?'\"()[]{}").strip()
  return cleaned


NON_SUBSTANTIVE_CHOICES: frozenset[str] = frozenset({
    "dont know",
    "don't know",
    "do not know",
    "not applicable",
    "na",
    "n/a",
    "no opinion",
    "unsure",
    "not sure",
    "cannot say",
    "can't say",
    "prefer not to say",
    "prefer not to answer",
    "prefer not to disclose",
    "decline to say",
    "decline to answer",
    "decline to state",
    "none of the above",
    "none",
    "other",
    "other please specify",
})


def get_option_polarity_score(opt: str) -> Optional[float]:
  """Computes monotonic sentiment polarity score for a discrete option choice."""
  if not opt:
    return None
  clean = strip_option_prefix(opt)
  norm = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", clean.lower()).strip()
  norm = re.sub(r"\s+", " ", norm)
  if not norm or norm in NON_SUBSTANTIVE_CHOICES:
    return None

  if norm in LIKERT_POLARITY_ORDER:
    return LIKERT_POLARITY_ORDER[norm]
  if norm in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm]

  norm_hyphen = re.sub(r"\s*-\s*", "-", norm)
  if norm_hyphen in LIKERT_POLARITY_ORDER:
    return LIKERT_POLARITY_ORDER[norm_hyphen]
  if norm_hyphen in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm_hyphen]

  norm_space = norm.replace("-", " ")
  if norm_space in LIKERT_POLARITY_ORDER:
    return LIKERT_POLARITY_ORDER[norm_space]
  if norm_space in STANDARD_LIKERT_SCALES:
    return STANDARD_LIKERT_SCALES[norm_space]

  return None


def parse_options_value(options: Any) -> list[str]:
  """Parses an explicit options column value into stripped option strings."""
  if options is None:
    return []
  if isinstance(options, str):
    text = options.strip()
    if not text or text.lower() == "nan":
      return []
    if text.startswith("[") and text.endswith("]"):
      try:
        loaded = json.loads(text)
        if isinstance(loaded, list):
          return [
              strip_option_prefix(str(x)).strip()
              for x in loaded
              if str(x).strip()
          ]
      except (ValueError, TypeError):
        pass
    extracted = extract_discrete_options(f"The answer options were: {text}")
    if extracted:
      return extracted
    if ";" in text:
      return [
          strip_option_prefix(p).strip() for p in text.split(";") if p.strip()
      ]
    return []
  if isinstance(options, Sequence) or hasattr(options, "__iter__"):
    try:
      return [
          strip_option_prefix(str(x)).strip()
          for x in options
          if x is not None
          and str(x).strip()
          and str(x).strip().lower() != "nan"
      ]
    except TypeError:
      return []
  return []


def extract_discrete_options(
    description: str, fallback_options: Any = None
) -> list[str]:
  """Extracts discrete option choices from a question/data description."""
  if not description:
    return parse_options_value(fallback_options)

  patterns = [
      re.compile(
          r"\[(?:the\s+)?(?:answer\s+|response\s+|available\s+|possible\s+)?(?:options|choices|answers)\s*(?:were|are)?\s*[:=]\s*([^\]]+)\]",
          re.IGNORECASE | re.DOTALL,
      ),
      re.compile(
          r"\((?:the\s+)?(?:answer\s+|response\s+|available\s+|possible\s+)?(?:options|choices|answers)\s*(?:were|are)?\s*[:=]\s*([^\)]+)\)",
          re.IGNORECASE | re.DOTALL,
      ),
      re.compile(
          r"(?:the\s+)?(?:answer\s+|response\s+|available\s+|possible\s+)?(?:options|choices|answers)\s*(?:were|are)?\s*[:=]\s*(.+)$",
          re.IGNORECASE | re.DOTALL,
      ),
      re.compile(
          r"\b(?:options|choices|scale)\s*[:=]\s*(.+)$",
          re.IGNORECASE | re.DOTALL,
      ),
      re.compile(
          r"\[([^\]]+)\]$",
          re.IGNORECASE | re.DOTALL,
      ),
  ]

  raw_opts = ""
  for pat in patterns:
    m = pat.search(description)
    if m:
      raw_opts = m.group(1).strip()
      break

  if not raw_opts:
    return parse_options_value(fallback_options)

  if (raw_opts.startswith("[") and raw_opts.endswith("]")) or (
      raw_opts.startswith("(") and raw_opts.endswith(")")
  ):
    if not re.match(r"^[\[\(][a-zA-Z0-9]{1,3}[\]\)]", raw_opts):
      raw_opts = raw_opts[1:-1].strip()
  raw_opts = raw_opts.rstrip(".").strip()
  while raw_opts.endswith(")") and raw_opts.count(")") > raw_opts.count("("):
    raw_opts = raw_opts[:-1].rstrip(".").strip()
  while raw_opts.endswith("]") and raw_opts.count("]") > raw_opts.count("["):
    raw_opts = raw_opts[:-1].rstrip(".").strip()

  # Bulleted list (e.g. "- Option A\n- Option B" or "• Option A • Option B" or "* Option A\n* Option B")
  bullet_parts = re.split(r"(?:(?:^|\n)\s*[-*•]|\s+[•])\s+", raw_opts)
  starts_with_bullet = bool(re.match(r"^\s*[-*•]", raw_opts))
  if not starts_with_bullet and len(bullet_parts) > 1:
    if "\n" in bullet_parts[0] or bullet_parts[0].strip().endswith(":"):
      bullet_parts = bullet_parts[1:]
  cleaned_bullets = [strip_option_prefix(p) for p in bullet_parts if p.strip()]
  if len(cleaned_bullets) >= 2:
    return cleaned_bullets

  # Numbered or lettered list (e.g. "1. Disagree, 2. Neutral" or
  # "1 - Disagree 2 - Neutral" or "A) Low B) Med C) High" or
  # "[A] Extremely important, [B] Not at all important")
  num_pattern = re.compile(
      r"(?:^|\s*,\s*|\s*;\s*|\s+)(?:(?:(?:option|choice|answer|rating)\s*)?(?:[\[\(][a-zA-Z0-9]{1,3}[\]\)]\s*(?:[\.\:\-]\s*)?|(?:[a-zA-Z0-9]{1,3}["
      r" \t]*[\.\:\)][ \t]*|(?:\d{1,3}[ \t]*-[ \t]+(?!\d)|[a-zA-Z][ \t]*-["
      r" \t]+))))",
      flags=re.IGNORECASE,
  )
  starts_with_num = bool(
      re.match(
          r"^\s*(?:(?:option|choice|answer|rating)\s*)?(?:[\[\(][a-zA-Z0-9]{1,3}[\]\)]|(?:[a-zA-Z0-9]{1,3}["
          r" \t]*[\.\:\)]|(?:\d{1,3}[ \t]*-[ \t]+(?!\d)|[a-zA-Z][ \t]*-["
          r" \t]+)))",
          raw_opts,
          flags=re.IGNORECASE,
      )
  )
  numbered_parts = num_pattern.split(raw_opts)
  if not starts_with_num and len(numbered_parts) > 1:
    if "\n" in numbered_parts[0] or numbered_parts[0].strip().endswith(":"):
      numbered_parts = numbered_parts[1:]
  cleaned_numbered = [
      strip_option_prefix(p) for p in numbered_parts if p.strip()
  ]
  if len(cleaned_numbered) >= 2:
    return cleaned_numbered

  if ";" in raw_opts:
    opts = [strip_option_prefix(p) for p in raw_opts.split(";") if p.strip()]
    opts = [o for o in opts if o]
    if len(opts) >= 2:
      return opts

  if "|" in raw_opts:
    opts = [strip_option_prefix(p) for p in raw_opts.split("|") if p.strip()]
    opts = [o for o in opts if o]
    if len(opts) >= 2:
      return opts

  if "\n" in raw_opts:
    lines = [strip_option_prefix(p) for p in raw_opts.split("\n") if p.strip()]
    lines = [o for o in lines if o]
    if len(lines) >= 2:
      if not any(line.count(",") >= 2 for line in lines):
        opts = [p.rstrip(",.;").strip() for p in lines]
        opts = [o for o in opts if o]
        if len(opts) >= 2:
          return opts

  if "," in raw_opts:
    comma_parts = re.split(r",\s*(?![^()]*\))", raw_opts)
    opts = [
        strip_option_prefix(re.sub(r"\s+", " ", p)).rstrip(".")
        for p in comma_parts
        if p.strip()
    ]
    opts = [o.strip() for o in opts if o.strip()]
    if len(opts) >= 2:
      return opts

  return parse_options_value(fallback_options)


def match_option_raw_index(value: str, options: Sequence[str]) -> Optional[int]:
  """Matches a response value against a discrete options list, returning 0-based raw index in options."""
  if not value or not options:
    return None

  val_clean = str(value).strip().strip("'").strip('"').strip()
  val_norm = val_clean.lower()

  # 1. Exact match against normalized option text. Label matches come
  # before positional reads so a bare number that IS an option label (e.g.
  # "50" in 0/25/50/75/100) scores as that label, not as option #50/#3.
  norm_options = [strip_option_prefix(o).strip().lower() for o in options]
  for i, opt in enumerate(norm_options):
    if val_norm == opt:
      return i

  # 2. Exact match with punctuation stripped
  val_sub = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", val_norm).strip()
  norm_options_sub = [
      re.sub(r"[^\w\s\%\<\>\+\-\/]", "", opt).strip() for opt in norm_options
  ]
  for i, opt in enumerate(norm_options_sub):
    if val_sub == opt:
      return i

  # 3. Number option match (e.g. "1", "1.", "[1]", "(1)", "Option 1", "Choice 2")
  m_opt_num = re.match(
      r"^(?:(?:option|choice|answer|rating)\s*)?[\[\(]?([0-9]+)[\]\.\)]?$",
      val_norm,
  )
  if m_opt_num:
    idx = int(m_opt_num.group(1))
    if 1 <= idx <= len(options):
      return idx - 1

  # 4. Letter option match (e.g. "A", "B", "Option A", "Choice B", "(A)", "A.", "[A]")
  m_opt_char = re.match(
      r"^(?:(?:option|choice)\s*)?[\[\(]?([a-z])[\]\.\)]?$", val_norm
  )
  if m_opt_char:
    char_code = ord(m_opt_char.group(1)) - ord("a") + 1
    if 1 <= char_code <= len(options):
      return char_code - 1

  # 5. Substring match for longer option text in sentence
  sorted_indices = sorted(
      range(len(norm_options_sub)),
      key=lambda i: len(norm_options_sub[i]),
      reverse=True,
  )
  for i in sorted_indices:
    opt = norm_options_sub[i]
    if len(opt) >= 2:
      pat = r"(?:\b|^)" + re.escape(opt) + r"(?:\b|$)"
      if re.search(pat, val_sub):
        return i

  # 6. Unique prefix match for quote-truncated option strings (e.g. "Ticking
  # the" truncated at inner quote of 'Ticking the "paid promotion" box').
  if len(val_sub) >= 10:
    prefix_hits = [
        i
        for i, opt in enumerate(norm_options_sub)
        if opt.startswith(val_sub)
        and (len(opt) == len(val_sub) or opt[len(val_sub)] == " ")
    ]
    if len(prefix_hits) == 1:
      return prefix_hits[0]

  return None


def _is_non_substantive_option(opt: str) -> bool:
  cleaned = re.sub(r"[^\w\s]", "", strip_option_prefix(opt).lower()).strip()
  return cleaned in NON_SUBSTANTIVE_CHOICES


def ordinal_rank_map(
    options: Sequence[str],
) -> tuple[dict[int, int], bool]:
  """Returns the {raw_index: 1-based rank} map used by match_option_index.

  When the options carry a recognized polarity order, only the polarity-scored
  substantive options are ranked (sorted by polarity). Otherwise the
  substantive options are ranked by presentation position. Non-substantive
  choices (e.g. "Don't know") are never ranked, so the rank range is always
  [1, len(rank_map)] and matches `get_scale_range_for_item`.

  Args:
    options: Discrete answer options in presentation order.

  Returns:
    (rank_map, polarity_active).
  """
  polarity_scores = [get_option_polarity_score(o) for o in options]
  valid_indices = [
      i
      for i, s in enumerate(polarity_scores)
      if s is not None and not _is_non_substantive_option(options[i])
  ]
  if (
      len(valid_indices) >= 2
      and len(set(polarity_scores[i] for i in valid_indices)) >= 2
      and len(valid_indices) >= len(options) * 0.5
  ):
    sorted_valid_indices = sorted(
        valid_indices,
        key=lambda i: (polarity_scores[i], i),
    )
    return {
        r_idx: rank for rank, r_idx in enumerate(sorted_valid_indices, start=1)
    }, True

  substantive = [
      i
      for i in range(len(options))
      if not _is_non_substantive_option(options[i])
  ]
  return {r_idx: rank for rank, r_idx in enumerate(substantive, start=1)}, False


def ordinal_rank_count(options: Sequence[str]) -> int:
  """Number of ranked options, i.e. the max value match_option_index returns."""
  if not options:
    return 0
  rank_map, _ = ordinal_rank_map(options)
  return len(rank_map)


def match_option_index(
    value: str,
    options: Sequence[str],
    allow_positional: bool = True,
) -> Optional[int]:
  """Matches a response value against a discrete options list, returning 1-based index.

  If options match recognized sentiment or ordinal scale anchors, the options
  are sorted monotonically by polarity so that positive ratings are always
  higher than negative ratings, regardless of presentation order in the
  question string. Non-substantive choices (e.g. "Don't know", "Not applicable")
  are excluded from ranking and map to None.

  Args:
    value: Response text to match.
    options: Discrete answer options in presentation order.
    allow_positional: If False and the options have no recognized polarity order
      (e.g. nominal items), returns None instead of a positional index.

  Returns:
    1-based rank in [1, ordinal_rank_count(options)], or None.
  """
  if not value or not options:
    return None

  raw_idx = match_option_raw_index(value, options)
  if raw_idx is None:
    return None

  rank_map, polarity_active = ordinal_rank_map(options)
  if not polarity_active and not allow_positional:
    return None
  return rank_map.get(raw_idx)
