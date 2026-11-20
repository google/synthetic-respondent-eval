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

"""Unified QuestionSpec and to_value answer-to-value resolution.

Replaces the ad-hoc parsing cascade (scale_value_parser +
discrete_option_matcher
+ numeric_prediction_resolver) with a single, frozen question specification
built once at ingestion and a unified to_value function shared across ground
truth and model predictions.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import re
from typing import Any, Optional, Union

from synthetic_respondent_eval import discrete_option_matcher
from synthetic_respondent_eval import likert_scale_dictionary
from synthetic_respondent_eval import scale_value_parser
from synthetic_respondent_eval import viability_taxonomy

QuestionType = viability_taxonomy.QuestionType
DropReason = viability_taxonomy.DropReason

NON_SUBSTANTIVE_CHOICES = discrete_option_matcher.NON_SUBSTANTIVE_CHOICES
STANDARD_LIKERT_SCALES = likert_scale_dictionary.STANDARD_LIKERT_SCALES


@dataclasses.dataclass(frozen=True)
class QuestionSpec:
  """Frozen specification of a survey question or data item.

  Built once per (study_id, data_description, data_type) at ingestion.

  Attributes:
    question_type: Inferred QuestionType taxonomy enum.
    options: Tuple of discrete answer options (prefix-stripped) in presentation
      order.
    rank_of: Mapping from normalized option text / index to 1-based ordinal rank
      [1..K]. Sorted by polarity when recognized, else presentation order.
      Non-substantive choices are excluded.
    scale: (lo, hi) bounding tuple for ordinal/continuous numeric items, or
      None.
    raw_options: Original discrete option strings before prefix stripping.
    data_description: Original question description.
  """

  question_type: QuestionType
  options: tuple[str, ...] = ()
  rank_of: dict[str, int] = dataclasses.field(default_factory=dict)
  scale: Optional[tuple[float, float]] = None
  raw_options: tuple[str, ...] = ()
  data_description: str = ""

  @classmethod
  def from_description(
      cls,
      data_description: str = "",
      data_type: str = "SURVEY",
      question_type: Optional[QuestionType] = None,
      sample_data_point: str = "",
  ) -> QuestionSpec:
    """Constructs a QuestionSpec from item description and type."""
    import types
    from synthetic_respondent_eval.question_type_classifier import infer_question_type  # pylint: disable=g-import-not-at-top

    desc = data_description or ""
    raw_opts = tuple(discrete_option_matcher.extract_discrete_options(desc))
    clean_opts = tuple(
        discrete_option_matcher.strip_option_prefix(o).strip() for o in raw_opts
    )

    if question_type is None:
      dummy_rec = types.SimpleNamespace(
          data_type=data_type,
          data_description=desc,
          data_point=sample_data_point,
      )
      q_type = infer_question_type(dummy_rec)
    else:
      q_type = question_type

    rank_map, _ = discrete_option_matcher.ordinal_rank_map(raw_opts)
    rank_of: dict[str, int] = {}
    for raw_idx, rank in rank_map.items():
      if 0 <= raw_idx < len(clean_opts):
        opt_clean = clean_opts[raw_idx].lower()
        rank_of[opt_clean] = rank
        opt_sub = re.sub(r"[^\w\s\%\<\>\+\-\/]", "", opt_clean).strip()
        if opt_sub and opt_sub not in rank_of:
          rank_of[opt_sub] = rank

    scale = scale_value_parser.get_explicit_scale_range_for_item(
        desc, list(raw_opts) if raw_opts else None
    )
    if scale is None and q_type == QuestionType.LIKERT_ORDINAL:
      scale = (1.0, 5.0)

    return cls(
        question_type=q_type,
        options=clean_opts,
        rank_of=rank_of,
        scale=scale,
        raw_options=raw_opts,
        data_description=desc,
    )


def to_value(
    text: Any,
    spec: QuestionSpec,
    predicted_numeric: Optional[Union[float, int]] = None,
    ground_truth_numeric: Optional[Union[float, int]] = None,
) -> tuple[Optional[Union[int, float]], Optional[str]]:
  """Resolves answer text or numeric rating into an integer/float value or drop reason.

  Unified answer-to-value function shared across human ground truth and model
  predictions.

  Args:
    text: Verbatim response text (or human ground-truth data_point).
    spec: Frozen QuestionSpec for the item.
    predicted_numeric: Optional numeric rating output directly by the model.
    ground_truth_numeric: Optional ground truth numeric rating.

  Returns:
    (value, drop_reason_str). If successfully parsed, drop_reason_str is None.
    If unresolvable or non-substantive, value is None and drop_reason_str is
    set.
  """
  from synthetic_respondent_eval.numeric_prediction_resolver import resolve_prediction_numeric_with_reason  # pylint: disable=g-import-not-at-top

  if spec.question_type == QuestionType.QUALITATIVE_OPEN:
    return None, None

  if spec.question_type in (
      QuestionType.CATEGORICAL_NOMINAL,
      QuestionType.MULTI_SELECT,
  ):
    return None, None

  gt_num = ground_truth_numeric
  if gt_num is None and spec.scale is not None:
    gt_num = spec.scale[0]

  val, reason = resolve_prediction_numeric_with_reason(
      predicted_numeric=predicted_numeric,
      predicted_response_text=str(text or ""),
      data_description=spec.data_description,
      ground_truth_numeric=gt_num,
      question_type=spec.question_type,
  )
  return val, reason
