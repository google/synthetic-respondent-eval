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

"""File persistence, JSON serialization, and CNS I/O for item predictions."""

from __future__ import annotations

from collections.abc import Sequence
import glob
import json
import logging
import os
from typing import Any, Optional
import uuid

from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import item_accuracy_metrics
from synthetic_respondent_eval import model_json_response_parser
from synthetic_respondent_eval import numeric_prediction_resolver
from synthetic_respondent_eval import scale_value_parser
from synthetic_respondent_eval import single_item_prediction
from synthetic_respondent_eval import viability_taxonomy
from synthetic_respondent_eval import _io as gfile

DataRecord = data_record.DataRecord
SingleItemPrediction = single_item_prediction.SingleItemPrediction
parse_scale_value = scale_value_parser.parse_scale_value
parse_model_json_response = model_json_response_parser.parse_model_json_response
resolve_prediction_numeric_with_reason = numeric_prediction_resolver.resolve_prediction_numeric_with_reason
compute_item_individual_accuracy = item_accuracy_metrics.compute_item_individual_accuracy


class PredictionWriteError(OSError):
  """A prediction JSON could not be persisted."""


def _atomic_write_text(path: str, content: str, *, make_dirs: bool) -> None:
  """Writes `content` to `path` via a temp file + rename (CNS or local).

  A crash mid-write leaves the previous file (or none) in place, never a
  truncated one that a later resume would half-read.

  Args:
    path: Destination file.
    content: Full file content.
    make_dirs: Create the parent directory first.

  Raises:
    PredictionWriteError: The write or rename failed.
  """
  parent = os.path.dirname(path)
  tmp = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
  try:
    if gfile is not None and path.startswith("remote://"):
      if make_dirs and not gfile.Exists(parent):
        gfile.MakeDirs(parent)
      with gfile.GFile(tmp, "w") as f:
        f.write(content)
      gfile.Rename(tmp, path, overwrite=True)
    else:
      if make_dirs:
        os.makedirs(parent, exist_ok=True)
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
      os.replace(tmp, path)
  except Exception as e:  # pylint: disable=broad-exception-caught
    kind = "Remote write" if path.startswith("remote://") else "File write"
    logging.error("%s failed for %s: %s", kind, path, e)
    raise PredictionWriteError(f"{kind} failed for {path}: {e}") from e


def write_prediction_to_cns(
    cns_output_dir: str,
    experiment_id: str,
    iteration_id: int,
    prediction: SingleItemPrediction,
    prompt_payload: Optional[dict[str, Any]] = None,
    ensure_dir: bool = True,
) -> str:
  """Writes raw prediction JSON to CNS or local filesystem directory path.

  Args:
    cns_output_dir: Base output directory path.
    experiment_id: Unique experiment identifier string.
    iteration_id: Monte Carlo iteration integer.
    prediction: SingleItemPrediction instance to persist.
    prompt_payload: Optional prompt instruction and input mapping.
    ensure_dir: Whether to check/create target_dir before writing. Set False
      when caller has already created target_dir prior to a batch write loop.

  Returns:
    The full file path where the prediction was written.

  Raises:
    PredictionWriteError: The write failed (never returns an unwritten path).
  """
  target_dir = f"{cns_output_dir}/{experiment_id}/iter_{iteration_id:03d}"
  file_name = f"{prediction.user_id}_{prediction.data_id}.json"
  full_path = f"{target_dir}/{file_name}"

  effective_payload: dict[str, Any] = {}
  if prediction.prompt_payload:
    effective_payload.update(prediction.prompt_payload)
  if prompt_payload:
    effective_payload.update(prompt_payload)

  if not effective_payload or "user_prompt" not in effective_payload:
    existing_content = ""
    if gfile is not None and full_path.startswith("remote://"):
      try:
        if gfile.Exists(full_path):
          with gfile.GFile(full_path, "r") as f:
            existing_content = f.read()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    elif os.path.exists(full_path):
      try:
        with open(full_path, "r", encoding="utf-8") as f:
          existing_content = f.read()
      except Exception:  # pylint: disable=broad-exception-caught
        pass

    if existing_content:
      try:
        existing_data = json.loads(existing_content)
        existing_payload = existing_data.get("prompt_payload")
        if isinstance(existing_payload, dict):
          merged = dict(existing_payload)
          merged.update(effective_payload)
          effective_payload = merged
      except Exception:  # pylint: disable=broad-exception-caught
        pass

  if effective_payload and prediction.prompt_payload != effective_payload:
    prediction.prompt_payload = effective_payload

  content = prediction.to_json(prompt_payload=effective_payload, indent=2)
  _atomic_write_text(full_path, content, make_dirs=ensure_dir)
  return full_path


def load_prediction_json(
    file_path_or_content: str,
    records_by_id: Optional[dict[str, DataRecord]] = None,
) -> SingleItemPrediction:
  """Loads a JSON file or content into a SingleItemPrediction.

  If records_by_id is provided, maps data_type, data_description, and applies
  latest parse_scale_value / resolve_prediction_numeric to ensure accurate
  numeric ratings.

  Args:
    file_path_or_content: Path to the JSON file or a raw JSON string.
    records_by_id: Optional dictionary mapping data_id (or user_id_data_id) to
      DataRecord.

  Returns:
    A populated SingleItemPrediction dataclass.
  """
  data: Optional[dict[str, Any]] = None
  cns_path: Optional[str] = None
  stripped = file_path_or_content.strip()
  if stripped.startswith("{") and stripped.endswith("}"):
    try:
      data = json.loads(stripped)
    except json.JSONDecodeError:
      data = None

  if data is None:
    cns_path = file_path_or_content
    content = ""
    if gfile is not None and file_path_or_content.startswith("remote://"):
      with gfile.GFile(file_path_or_content, "r") as f:
        content = f.read()
    elif os.path.exists(file_path_or_content):
      with open(file_path_or_content, "r", encoding="utf-8") as f:
        content = f.read()

    if not content:
      try:
        data = json.loads(file_path_or_content)
        cns_path = None
      except Exception as err:
        raise FileNotFoundError(
            f"Could not load prediction JSON from: {file_path_or_content}"
        ) from err
    else:
      data = json.loads(content)

  iteration_id = int(data.get("iteration_id", 1))
  def _text(*keys: str) -> str:
    # A JSON null must stay empty, not become the string "None" (which the
    # resolver would then read as a NON_SUBSTANTIVE answer).
    for k in keys:
      if data.get(k) is not None:
        return str(data[k])
    return ""

  user_id = _text("user_id")
  study_id = _text("study_id")
  data_id = _text("data_id")
  data_type = _text("data_type")
  data_desc = _text("data_description")
  gt_point = _text("ground_truth", "ground_truth_point")
  pred_rationale = _text("predicted_rationale")
  pred_response_text = _text("predicted_response_text")
  raw_response = _text("raw_model_response", "raw_response_json")

  # Strict (user_id, data_id) join. Several personas answer the same data_id,
  # so a data_id-only fallback would attach another persona's ground truth.
  # On a miss the prediction keeps the values stored in its own JSON.
  matched_record: Optional[DataRecord] = None
  if records_by_id:
    matched_record = records_by_id.get(f"{user_id}_{data_id}")
    if matched_record is not None and (
        matched_record.user_id != user_id or matched_record.data_id != data_id
    ):
      raise ValueError(
          f"records_by_id[{user_id}_{data_id}] holds record"
          f" ({matched_record.user_id}, {matched_record.data_id})."
      )

  if matched_record is not None:
    data_type = matched_record.data_type
    data_desc = matched_record.data_description
    if not study_id:
      study_id = matched_record.study_id
    if not gt_point:
      gt_point = matched_record.data_point
    gt_numeric = matched_record.numeric_value
  else:
    if (
        "ground_truth_numeric" in data
        and data["ground_truth_numeric"] is not None
    ):
      try:
        gt_numeric = float(data["ground_truth_numeric"])
      except (ValueError, TypeError):
        gt_numeric = None
    elif data_type.upper() == "INTERVIEW":
      gt_numeric = None
    else:
      gt_numeric = parse_scale_value(gt_point, data_desc)

  raw_pred_num = data.get("predicted_numeric")
  if raw_pred_num is not None:
    try:
      raw_pred_num = float(raw_pred_num)
    except (ValueError, TypeError):
      raw_pred_num = None

  if raw_response and (
      raw_pred_num is None or not pred_response_text or not pred_rationale
  ):
    try:
      parsed_raw = parse_model_json_response(raw_response)
      if raw_pred_num is None and parsed_raw.get("numeric_rating") is not None:
        try:
          raw_pred_num = float(parsed_raw["numeric_rating"])
        except (ValueError, TypeError):
          pass
      if not pred_response_text and parsed_raw.get("response_text"):
        pred_response_text = str(parsed_raw["response_text"])
      if not pred_rationale and parsed_raw.get("rationale"):
        pred_rationale = str(parsed_raw["rationale"])
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  qt = (
      matched_record.question_type
      if matched_record is not None
      else data.get("question_type")
  )
  # Multi-select / categorical items have no numeric encoding. Older JSONs
  # may carry synthetic values (GT=5.0, 1+4*Jaccard, option codes); drop them.
  has_no_numeric_encoding = str(getattr(qt, "value", qt) or "") in (
      viability_taxonomy.QuestionType.MULTI_SELECT.value,
      viability_taxonomy.QuestionType.CATEGORICAL_NOMINAL.value,
  )
  if has_no_numeric_encoding:
    gt_numeric = None
  predicted_numeric, resolved_drop_reason = (
      resolve_prediction_numeric_with_reason(
          predicted_numeric=raw_pred_num,
          predicted_response_text=pred_response_text,
          data_description=data_desc,
          ground_truth_numeric=gt_numeric,
          question_type=qt,
          ground_truth_point=gt_point,
      )
  )

  # Derived metrics always follow the values resolved above, never a stale
  # stored copy (the resolver may have changed since the file was written).
  item_rmse = None
  if gt_numeric is not None and predicted_numeric is not None:
    item_rmse = float(abs(gt_numeric - predicted_numeric))

  indiv_acc = compute_item_individual_accuracy(
      data_description=data_desc,
      data_type=data_type,
      ground_truth_point=gt_point,
      predicted_response_text=pred_response_text,
      ground_truth_numeric=gt_numeric,
      predicted_numeric=predicted_numeric,
  )

  cosine_sim = None
  if "cosine_similarity" in data and data["cosine_similarity"] is not None:
    try:
      cosine_sim = float(data["cosine_similarity"])
    except (ValueError, TypeError):
      cosine_sim = None

  llm_score = None
  if "llm_agreement_score" in data and data["llm_agreement_score"] is not None:
    try:
      llm_score = int(data["llm_agreement_score"])
    except (ValueError, TypeError):
      llm_score = None

  llm_details = data.get("llm_agreement_details")
  saved_cns_path = data.get("cns_path") or cns_path
  drop_status = data.get("drop_status")
  drop_reason = data.get("drop_reason")
  context_level = data.get("context_level")
  prompt_payload = data.get("prompt_payload")
  if isinstance(prompt_payload, dict):
    prompt_payload = dict(prompt_payload)
  else:
    prompt_payload = None

  if context_level is None and prompt_payload:
    context_level = prompt_payload.get("context_level")
  if predicted_numeric is not None:
    drop_status = None
    drop_reason = None
  elif gt_numeric is not None:
    drop_status = "DROPPED"
    drop_reason = resolved_drop_reason or drop_reason

  return SingleItemPrediction(
      iteration_id=iteration_id,
      user_id=user_id,
      study_id=study_id,
      data_id=data_id,
      data_type=data_type,
      ground_truth_point=gt_point,
      ground_truth_numeric=gt_numeric,
      predicted_rationale=pred_rationale,
      predicted_numeric=predicted_numeric,
      predicted_response_text=pred_response_text,
      raw_response_json=raw_response,
      data_description=data_desc,
      cns_path=saved_cns_path,
      item_rmse=item_rmse,
      individual_accuracy=indiv_acc,
      cosine_similarity=cosine_sim,
      llm_agreement_score=llm_score,
      llm_agreement_details=llm_details,
      drop_status=drop_status,
      drop_reason=drop_reason,
      context_level=context_level,
      prompt_payload=prompt_payload,
      prediction_mode=(
          str(data["prediction_mode"]) if data.get("prediction_mode") else None
      ),
      predicted_distribution=(
          str(data["predicted_distribution"])
          if data.get("predicted_distribution")
          else None
      ),
      target_study_id=(
          str(data["target_study_id"]) if data.get("target_study_id") else None
      ),
      prompt_char_count=(
          int(data["prompt_char_count"])
          if data.get("prompt_char_count") is not None
          else None
      ),
      sequence_position=_optional_int(data.get("sequence_position")),
      conditioned_on_n=_optional_int(data.get("conditioned_on_n")),
      chain_id=str(data["chain_id"]) if data.get("chain_id") else None,
      skipped_in_context_n=_optional_int(data.get("skipped_in_context_n")),
  )


def _optional_int(value: Any) -> Optional[int]:
  """int(value), or None for missing / NaN / unparseable values."""
  if value is None:
    return None
  try:
    f = float(value)
  except (TypeError, ValueError):
    return None
  if f != f:  # NaN (e.g. a Parquet null).
    return None
  return int(f)


ITERATION_PREDICTIONS_JSONL = "predictions.jsonl"

# Drop reasons that record a failed call, not a model answer. A resumed run
# re-asks these items instead of reusing the failure from the cache.
_CALL_FAILURE_DROP_REASONS: frozenset[str] = frozenset({
    viability_taxonomy.DropReason.RPC_ERROR.value,
    viability_taxonomy.DropReason.V3_CHAIN_ABORTED.value,
})


def is_reusable_cached_prediction(
    pred: single_item_prediction.SingleItemPrediction,
) -> bool:
  """True unless the cached row records a call failure (re-ask on resume)."""
  return pred.drop_reason not in _CALL_FAILURE_DROP_REASONS


# item_key -> prompt char count, written next to batch_id.txt by the Beyond
# Batch staging step so the runner need not rebuild prompts to measure them.
PROMPT_CHAR_COUNTS_JSON = "prompt_char_counts.json"

# Sidecar JSON files that live in iter_NNN/ but are not per-item predictions.
NON_PREDICTION_JSON_FILENAMES: frozenset[str] = frozenset({
    "dropped_questions_diagnostic.json",
    PROMPT_CHAR_COUNTS_JSON,
})


def write_iteration_predictions_jsonl(
    cns_output_dir: str,
    experiment_id: str,
    iteration_id: int,
    predictions: Sequence[SingleItemPrediction],
) -> str:
  """Writes all predictions of one iteration into a single sharded JSONL file.

  Persisting one `predictions.jsonl` file per iteration avoids creating
  thousands of tiny per-item `.json` files on Colossus/CNS (each of which
  consumes a 1 MiB x 3 block allocation).

  Args:
    cns_output_dir: Base output directory.
    experiment_id: Experiment identifier.
    iteration_id: 1-based iteration index.
    predictions: Sequence of SingleItemPrediction objects for this iteration.

  Returns:
    Full path to the written `predictions.jsonl` file.

  Raises:
    PredictionWriteError: If the file cannot be written.
  """
  target_dir = f"{cns_output_dir}/{experiment_id}/iter_{iteration_id:03d}"
  full_path = f"{target_dir}/{ITERATION_PREDICTIONS_JSONL}"
  lines = [p.to_json(indent=None) for p in predictions]
  payload = "\n".join(lines) + ("\n" if lines else "")

  _atomic_write_text(full_path, payload, make_dirs=True)
  return full_path


def _resolve_iteration_predictions_jsonl_path(jsonl_path: str) -> str:
  if not jsonl_path.endswith(".jsonl"):
    return f"{jsonl_path.rstrip('/')}/{ITERATION_PREDICTIONS_JSONL}"
  return jsonl_path


def _read_iteration_predictions_jsonl_text(jsonl_path: str) -> str:
  """Returns the raw text of a predictions.jsonl ("" if it does not exist).

  Read errors propagate: an unreadable file must not look like an empty
  iteration (which would trigger a silent re-run or empty metrics).
  """
  content = ""
  if gfile is not None and jsonl_path.startswith("remote://"):
    if gfile.Exists(jsonl_path):
      with gfile.GFile(jsonl_path, "r") as f:
        raw = f.read()
      content = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
  elif os.path.exists(jsonl_path):
    with open(jsonl_path, "r", encoding="utf-8") as f:
      content = f.read()
  return content


def count_iteration_predictions_jsonl(jsonl_path: str) -> int:
  """Counts the non-blank lines of a `predictions.jsonl` without parsing them.

  One line is one persisted prediction, so this is the cheap counterpart of
  `len(load_iteration_predictions_jsonl(path))` for verification passes that
  never need the SingleItemPrediction objects.

  Args:
    jsonl_path: Path of the file or of the iter_NNN directory containing it.

  Returns:
    Number of non-blank lines (0 if the file is missing or unreadable).
  """
  content = _read_iteration_predictions_jsonl_text(
      _resolve_iteration_predictions_jsonl_path(jsonl_path)
  )
  if not content:
    return 0
  lines = [line for line in content.splitlines() if line.strip()]
  if lines:
    # Same rule as the loader: a truncated last line is not a prediction.
    try:
      json.loads(lines[-1])
    except json.JSONDecodeError:
      lines.pop()
  return len(lines)


def load_iteration_predictions_jsonl(
    jsonl_path: str,
    records_by_id: Optional[dict[str, DataRecord]] = None,
) -> list[SingleItemPrediction]:
  """Loads all SingleItemPrediction objects from a single `predictions.jsonl`."""
  jsonl_path = _resolve_iteration_predictions_jsonl_path(jsonl_path)
  content = _read_iteration_predictions_jsonl_text(jsonl_path)

  if not content:
    return []

  lines = [line.strip() for line in content.splitlines() if line.strip()]
  out: list[SingleItemPrediction] = []
  for i, line in enumerate(lines):
    try:
      parsed = json.loads(line)
    except json.JSONDecodeError as e:
      if i == len(lines) - 1:
        # A crash during a legacy non-atomic write can truncate the last line.
        logging.warning("Ignoring truncated last line of %s: %s", jsonl_path, e)
        break
      raise ValueError(f"Corrupt line {i + 1} in {jsonl_path}: {e}") from e
    if not isinstance(parsed, dict):
      raise ValueError(f"Line {i + 1} in {jsonl_path} is not a JSON object.")
    out.append(load_prediction_json(line, records_by_id=records_by_id))
  return out


def load_predictions_from_directory(
    experiment_dir: str,
    records: Optional[Sequence[DataRecord]] = None,
) -> list[SingleItemPrediction]:
  """Recursively or iteratively finds all predictions under experiment_dir.

  Prefers per-iteration `iter_*/predictions.jsonl` bundles when present and
  merges any per-item `iter_*/*.json` files (deduplicated by
  `(iteration_id, user_id, data_id)`).

  Args:
    experiment_dir: Directory containing iteration subdirectories (iter_001,
      etc.).
    records: Optional dataset records used for enriching metadata.

  Returns:
    List of SingleItemPrediction objects sorted by iteration_id, user_id,
    data_id.
  """
  records_by_id: Optional[dict[str, DataRecord]] = None
  if records:
    records_by_id = {}
    for r in records:
      records_by_id[f"{r.user_id}_{r.data_id}"] = r

  exp_dir_clean = experiment_dir.rstrip("/")
  # Listing errors propagate so an unreadable run never looks like an empty
  # one.
  glob_fn = (
      gfile.Glob if exp_dir_clean.startswith(("/cns", "/placer")) else glob.glob
  )
  found_jsonl = sorted(
      glob_fn(f"{exp_dir_clean}/iter_*/{ITERATION_PREDICTIONS_JSONL}")
  )
  found_files = sorted(
      f
      for f in glob_fn(f"{exp_dir_clean}/iter_*/*.json")
      if os.path.basename(f) not in NON_PREDICTION_JSON_FILENAMES
  )

  # Legacy per-item files first, then the per-iteration JSONL: the JSONL is
  # written last for an iteration, so it wins over a stale per-item file.
  by_key: dict[tuple[int, str, str], SingleItemPrediction] = {}
  for f_path in found_files:
    try:
      pred = load_prediction_json(f_path, records_by_id=records_by_id)
    except (ValueError, KeyError, TypeError) as e:
      logging.warning(
          "⚠️ Skipping unparseable prediction file %s: %s", f_path, e
      )
      continue
    by_key[(pred.iteration_id, pred.user_id, pred.data_id)] = pred
  for j_path in found_jsonl:
    for pred in load_iteration_predictions_jsonl(
        j_path, records_by_id=records_by_id
    ):
      by_key[(pred.iteration_id, pred.user_id, pred.data_id)] = pred

  predictions = list(by_key.values())
  predictions.sort(key=lambda p: (p.iteration_id, p.user_id, p.data_id))
  return predictions
