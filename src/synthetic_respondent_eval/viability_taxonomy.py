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

"""Taxonomy enums, question types, and metrics mappings."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import enum
from typing import Optional, Union


@dataclasses.dataclass(frozen=True)
class Study:
  """Represents user research study metadata.

  Attributes:
    study_id: Unique study identifier.
    study_name: Human-readable study name.
    study_description: Research objective and methodology.
  """

  study_id: str
  study_name: str
  study_description: str


class QuestionType(str, enum.Enum):
  """Taxonomy of question and item types for digital twin viability evaluation."""

  LIKERT_ORDINAL = "likert_ordinal"
  MULTI_SELECT = "multi_select"
  CATEGORICAL_NOMINAL = "categorical_nominal"
  QUALITATIVE_OPEN = "qualitative_open"
  NUMERIC_CONTINUOUS = "numeric_continuous"


# Plain-string question-type constants used by the evaluation modules
# (`baseline_skill_metrics`, `research_question_metrics`, ... re-export them
# under the same names so existing imports keep working).
LIKERT: str = QuestionType.LIKERT_ORDINAL.value
CATEGORICAL: str = QuestionType.CATEGORICAL_NOMINAL.value
MULTI_SELECT: str = QuestionType.MULTI_SELECT.value
QUALITATIVE: str = QuestionType.QUALITATIVE_OPEN.value
# Spec-canonical alias accepted everywhere.
QUALITATIVE_CANONICAL: str = "open_ended_text"
QUALITATIVE_TYPES: tuple[str, ...] = (QUALITATIVE, QUALITATIVE_CANONICAL)
CLOSED_TYPES: tuple[str, ...] = (LIKERT, CATEGORICAL, MULTI_SELECT)


class DropReason(str, enum.Enum):
  """Taxonomy of drop reasons for items excluded from evaluation metrics."""

  OUT_OF_RANGE = "OUT_OF_RANGE"
  UNPARSEABLE_TEXT = "UNPARSEABLE_TEXT"
  RPC_ERROR = "RPC_ERROR"
  NON_SUBSTANTIVE_CHOICE = "NON_SUBSTANTIVE_CHOICE"
  UNGROUNDED_OPTION = "UNGROUNDED_OPTION"
  # V3 sequential mode: an earlier item of the same (persona, target study)
  # chain failed, so this item was never asked (v3_sequential_prediction.py).
  V3_CHAIN_ABORTED = "V3_CHAIN_ABORTED"


DROP_REASONS: frozenset[str] = frozenset({
    "OUT_OF_RANGE",
    "UNPARSEABLE_TEXT",
    "RPC_ERROR",
    "NON_SUBSTANTIVE_CHOICE",
    "UNGROUNDED_OPTION",
    "V3_CHAIN_ABORTED",
})


class SplitUnit(str, enum.Enum):
  """Taxonomy of randomization units for simulation train/test splitting.

  LOSO (the headline design) is a deterministic exhaustive
  leave-one-study-out split: every non-Profile study is held out once, and
  each persona who took it is predicted from Profile + ALL their other
  studies. Every study item is predicted exactly once per iteration;
  iterations are repeated model-sampling draws. Handled by
  `persona_cross_validation_splitter.split_persona_records_loso`.

  CHRONOLOGICAL is a deterministic rolling-origin split (predict each target
  study only from Profile records and studies that ended before it started);
  it requires a study timeline and is handled by
  `persona_cross_validation_splitter.split_persona_records_chronological`.

  QUESTION randomly holds out items within a study (optimistic upper bound:
  held-out items share a survey with in-context answers).

  STUDY is DEPRECATED: it randomly hides a single study per persona per
  iteration, which starves small studies of held-out personas. Kept only to
  reproduce pre-2026-10-19 runs.
  """

  QUESTION = "question"
  STUDY = "study"
  CHRONOLOGICAL = "chronological"
  LOSO = "loso"


class ContextLevel(str, enum.Enum):
  """Taxonomy of prompt grounding context levels for inference ablation."""

  NO_INFO = "no_info"
  # Profile + telemetry, no study answers. NOTE: the creator profile includes
  # 9 screener-survey answers, so this is effectively a "screener profile"
  # arm; kept unchanged for comparability with earlier runs.
  DEMOGRAPHICS_ONLY = "demographics_only"
  # Like DEMOGRAPHICS_ONLY minus the screener-answer profile fields
  # (persona_prompt_formatter.SCREENER_PROFILE_FIELDS).
  DEMOGRAPHICS_STRICT = "demographics_strict"
  DEMOGRAPHICS_AND_STUDIES = "demographics_and_studies"


def parse_context_level(
    val: Optional[Union[ContextLevel, str]] = None,
) -> ContextLevel:
  """Parses a ContextLevel enum from a string or ContextLevel instance."""
  if val is None:
    return ContextLevel.DEMOGRAPHICS_AND_STUDIES
  if isinstance(val, ContextLevel):
    return val
  if isinstance(val, str):
    val_clean = val.strip().lower()
    for cl in ContextLevel:
      if cl.value == val_clean or cl.name.lower() == val_clean:
        return cl
  raise ValueError(f"Unknown context level: {val}")


QUESTION_TYPE_METRICS: Mapping[QuestionType, tuple[str, ...]] = {
    QuestionType.LIKERT_ORDINAL: (
        "individual_accuracy",
        "icc_a1",
        "pearson_r",
        "rmse",
    ),
    QuestionType.MULTI_SELECT: ("individual_accuracy",),
    QuestionType.CATEGORICAL_NOMINAL: ("top1_exact_match",),
    QuestionType.QUALITATIVE_OPEN: (
        "cosine_similarity",
        "llm_agreement_score",
    ),
    QuestionType.NUMERIC_CONTINUOUS: (
        "normalized_mae",
        "pearson_r",
    ),
}


def get_metrics_for_question_type(
    question_type: Union[QuestionType, str],
) -> tuple[str, ...]:
  """Returns the sequence of valid evaluation metrics for a question type."""
  if isinstance(question_type, str):
    try:
      question_type = QuestionType(question_type)
    except ValueError:
      return ()
  return QUESTION_TYPE_METRICS.get(question_type, ())
