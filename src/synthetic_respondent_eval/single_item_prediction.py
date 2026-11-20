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

"""Single item prediction schema and serialization."""

from __future__ import annotations

import dataclasses
import enum
import importlib
import json
import time
from typing import Any, Optional, Union

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import item_accuracy_metrics
from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import question_type_classifier
from synthetic_respondent_eval import viability_taxonomy

DataRecord = data_record.DataRecord
QuestionType = viability_taxonomy.QuestionType
DropReason = viability_taxonomy.DropReason


@dataclasses.dataclass
class SingleItemPrediction:
  """Model prediction result for a single held-out test item."""

  iteration_id: int
  user_id: str
  study_id: str
  data_id: str
  data_type: str
  ground_truth_point: str
  ground_truth_numeric: Optional[float]
  predicted_rationale: str
  predicted_numeric: Optional[Union[int, float]]
  predicted_response_text: str
  raw_response_json: str
  data_description: str = ""
  cns_path: Optional[str] = None
  item_rmse: Optional[float] = None
  individual_accuracy: Optional[float] = None
  cosine_similarity: Optional[float] = None
  llm_agreement_score: Optional[int] = None
  llm_agreement_details: Optional[dict[str, Any]] = None
  question_type: Optional[str] = None
  top1_exact_match: Optional[float] = None
  drop_status: Optional[str] = None
  drop_reason: Optional[str] = None
  context_level: Optional[str] = None
  prompt_payload: Optional[dict[str, Any]] = None
  # Prediction V2 (distributional_prediction.py): elicitation mode and the
  # elicited {option: probability} map as a JSON string (None under V1 and for
  # open-ended items). predicted_response_text is the answer decoded from it.
  prediction_mode: Optional[str] = None
  predicted_distribution: Optional[str] = None
  # Chronological split only: the study being predicted for this fold (the
  # held-out item's own study); None under question / study splits.
  target_study_id: Optional[str] = None
  # Exact character count of (system_instruction + user_prompt) so Parquet
  # exports preserve prompt token telemetry without per-item JSONs.
  prompt_char_count: Optional[int] = None
  # V3 sequential mode only (v3_sequential_prediction.py): 1-based position of
  # the item in its (iteration, persona, target study) chain, number of earlier
  # twin answers shown in the prompt, and the chain id. None otherwise.
  sequence_position: Optional[int] = None
  conditioned_on_n: Optional[int] = None
  chain_id: Optional[str] = None
  # V3: earlier items of the chain dropped as UNPARSEABLE_TEXT, hence missing
  # from this prompt's earlier-answers block.
  skipped_in_context_n: Optional[int] = None

  def __post_init__(self):
    if self.context_level is not None:
      if isinstance(self.context_level, enum.Enum):
        self.context_level = self.context_level.value
      else:
        self.context_level = str(self.context_level)

    if self.prompt_char_count is None and isinstance(self.prompt_payload, dict):
      sys_inst = str(self.prompt_payload.get("system_instruction") or "")
      user_prompt = str(self.prompt_payload.get("user_prompt") or "")
      if sys_inst or user_prompt:
        self.prompt_char_count = len(sys_inst) + len(user_prompt)

    if self.question_type is not None:
      if isinstance(self.question_type, enum.Enum):
        self.question_type = self.question_type.value
      else:
        self.question_type = str(self.question_type)
    else:
      try:
        self.question_type = question_type_classifier.infer_question_type(
            self
        ).value
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    if self.predicted_numeric is not None:
      try:
        f_val = float(self.predicted_numeric)
        if f_val.is_integer():
          self.predicted_numeric = int(round(f_val))
      except (ValueError, TypeError):
        self.predicted_numeric = None

    if self.individual_accuracy is None:
      try:
        self.individual_accuracy = (
            item_accuracy_metrics.compute_item_individual_accuracy(self)
        )
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    if (
        self.top1_exact_match is None
        and self.question_type == QuestionType.CATEGORICAL_NOMINAL.value
    ):
      self.top1_exact_match = self.individual_accuracy

    if self.drop_reason is not None and self.drop_status is None:
      self.drop_status = "DROPPED"
    elif (
        self.drop_status is None
        and self.ground_truth_numeric is not None
        and self.predicted_numeric is None
    ):
      self.drop_status = "DROPPED"
      if self.drop_reason is None:
        try:
          self.drop_reason = (
              numeric_prediction_resolver.determine_numeric_drop_reason(
                  predicted_numeric=self.predicted_numeric,
                  predicted_response_text=self.predicted_response_text,
                  data_description=self.data_description,
                  ground_truth_numeric=self.ground_truth_numeric,
                  question_type=self.question_type,
                  ground_truth_point=self.ground_truth_point,
              )
          )
        except Exception:  # pylint: disable=broad-exception-caught
          pass

  @property
  def is_dropped(self) -> bool:
    """Returns whether this item was dropped from evaluation metrics."""
    return self.drop_status == "DROPPED" or bool(self.drop_reason)

  def to_dict(
      self, prompt_payload: Optional[dict[str, Any]] = None
  ) -> dict[str, Any]:
    """Converts the prediction to a serializable dictionary."""
    effective_payload = dict(self.prompt_payload or {})
    if prompt_payload:
      effective_payload.update(prompt_payload)
    return {
        "iteration_id": self.iteration_id,
        "user_id": self.user_id,
        "study_id": self.study_id,
        "data_id": self.data_id,
        "data_type": self.data_type,
        "data_description": self.data_description,
        "ground_truth": self.ground_truth_point,
        "ground_truth_point": self.ground_truth_point,
        "ground_truth_numeric": self.ground_truth_numeric,
        "predicted_rationale": self.predicted_rationale,
        "predicted_numeric": self.predicted_numeric,
        "predicted_response_text": self.predicted_response_text,
        "raw_model_response": self.raw_response_json,
        "raw_response_json": self.raw_response_json,
        "prompt_payload": effective_payload,
        "cns_path": self.cns_path,
        "item_rmse": self.item_rmse,
        "individual_accuracy": self.individual_accuracy,
        "top1_exact_match": self.top1_exact_match,
        "question_type": self.question_type,
        "context_level": self.context_level,
        "cosine_similarity": self.cosine_similarity,
        "llm_agreement_score": self.llm_agreement_score,
        "llm_agreement_details": self.llm_agreement_details,
        "drop_status": self.drop_status,
        "drop_reason": self.drop_reason,
        "is_dropped": self.is_dropped,
        "prediction_mode": self.prediction_mode,
        "predicted_distribution": self.predicted_distribution,
        "target_study_id": self.target_study_id,
        "prompt_char_count": self.prompt_char_count,
        "sequence_position": self.sequence_position,
        "conditioned_on_n": self.conditioned_on_n,
        "chain_id": self.chain_id,
        "skipped_in_context_n": self.skipped_in_context_n,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

  def to_json(
      self,
      prompt_payload: Optional[dict[str, Any]] = None,
      indent: Optional[int] = 2,
  ) -> str:
    """Serializes the prediction to a JSON formatted string."""

    def _default(o):
      if hasattr(o, "tolist"):
        return o.tolist()
      elif hasattr(o, "item"):
        return o.item()
      return str(o)

    return json.dumps(
        self.to_dict(prompt_payload), indent=indent, default=_default
    )

  @classmethod
  def from_json(
      cls,
      file_path_or_content: str,
      records_by_id: Optional[dict[str, DataRecord]] = None,
  ) -> SingleItemPrediction:
    """Deserializes a SingleItemPrediction from a JSON file path or string."""
    # Lazy import: prediction_persistence imports this module.
    mod = importlib.import_module(
        "synthetic_respondent_eval.prediction_persistence"
    )
    return mod.load_prediction_json(file_path_or_content, records_by_id)
