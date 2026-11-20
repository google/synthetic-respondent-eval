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

"""Core DataRecord schema and computed question-type and numeric properties."""

from __future__ import annotations

import dataclasses
from typing import Optional

from synthetic_respondent_eval import question_spec
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import scale_value_parser
from synthetic_respondent_eval import viability_taxonomy

QuestionType = viability_taxonomy.QuestionType
QuestionSpec = question_spec.QuestionSpec


@dataclasses.dataclass(frozen=True)
class DataRecord:
  """Represents a single data item in the user research dataset.

  Attributes:
    user_id: Unique persona identifier.
    study_id: Associated study identifier.
    data_id: Unique row/record identifier.
    data_type: Record type (e.g. FIRMOGRAPHIC, ANALYTICS, SURVEY, INTERVIEW).
    data_description: Contextual question, metric label, or attribute name.
    data_point: Human ground-truth response or metric value.
    spec: Optional QuestionSpec defining item taxonomy, scale, and options.
  """

  user_id: str
  study_id: str
  data_id: str
  data_type: str
  data_description: str
  data_point: str
  spec: Optional[QuestionSpec] = None

  @property
  def is_context_only(self) -> bool:
    """Returns whether this record is a context-only profile attribute."""
    return self.data_type.upper() in ("FIRMOGRAPHIC", "ANALYTICS", "PROFILE")

  @property
  def is_study_item(self) -> bool:
    """Returns whether this record participates in train/test splitting."""
    return not self.is_context_only

  @property
  def question_type(self) -> QuestionType:
    """Returns the inferred QuestionType for this record."""
    if self.spec is not None:
      return self.spec.question_type
    return question_type_classifier.infer_question_type(self)

  @property
  def numeric_value(self) -> float | None:
    """Parses data_point into a numeric float when applicable.

    Only ordinal and continuous items have a numeric encoding. Multi-select
    and categorical (nominal) items return None: they are scored on their
    text (Jaccard / exact match), never through a synthetic number, so they
    cannot leak into RMSE, ICC, or Pearson r.

    Returns:
      Parsed float (e.g. Likert 1-5, ordinal option rank, or continuous
      metric), or None if the item is qualitative, multi-select, categorical,
      or unparseable.
    """
    if self.data_type.upper() == "INTERVIEW":
      return None
    if self.question_type in (
        QuestionType.QUALITATIVE_OPEN,
        QuestionType.MULTI_SELECT,
        QuestionType.CATEGORICAL_NOMINAL,
    ):
      return None

    if self.spec is not None:
      val, _ = question_spec.to_value(self.data_point, self.spec)
      if val is not None:
        return float(val)

    return scale_value_parser.parse_scale_value(
        self.data_point, self.data_description
    )
