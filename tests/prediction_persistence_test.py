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

"""Unit tests for prediction_persistence."""

import json
import os
import tempfile
import unittest
from unittest import mock
import numpy as np
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import prediction_persistence
from synthetic_respondent_eval import single_item_prediction


class PredictionPersistenceTest(unittest.TestCase):
  """Tests for prediction_persistence."""

  def test_load_prediction_json_recovers_context_level_from_payload(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      json_path = os.path.join(tmp_dir, "test_pred.json")
      payload = {
          "iteration_id": 1,
          "user_id": "U1",
          "study_id": "S1",
          "data_id": "Q1",
          "data_type": "SURVEY",
          "ground_truth_point": "4",
          "ground_truth_numeric": 4.0,
          "predicted_numeric": 4.0,
          "predicted_response_text": "4",
          "raw_response_json": "{}",
          "data_description": "Question 1",
          "prompt_payload": {
              "context_level": "no_info",
          },
      }
      with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
      loaded = prediction_persistence.load_prediction_json(json_path)
      self.assertEqual(loaded.context_level, "no_info")

  def test_load_never_attaches_another_personas_ground_truth(self):
    """Regression: a (user_id, data_id) miss must not fall back to data_id."""
    rec_a = data_record.DataRecord(
        user_id="PersonaA",
        study_id="S1",
        data_id="Q_Shared",
        data_type="SURVEY",
        data_description="Satisfaction (1-5)",
        data_point="5",
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
      iter_dir = os.path.join(tmp_dir, "iter_001")
      os.makedirs(iter_dir)
      pred_b = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="PersonaB",
          study_id="S1",
          data_id="Q_Shared",
          data_type="SURVEY",
          ground_truth_point="1",
          ground_truth_numeric=1.0,
          predicted_rationale="",
          predicted_numeric=1.0,
          predicted_response_text="1",
          raw_response_json="{}",
          data_description="Satisfaction (1-5)",
      )
      with open(
          os.path.join(iter_dir, "PersonaB_Q_Shared.json"),
          "w",
          encoding="utf-8",
      ) as f:
        f.write(pred_b.to_json())

      # PersonaB is absent from the records: B keeps its own stored GT.
      loaded = prediction_persistence.load_predictions_from_directory(
          tmp_dir, records=[rec_a]
      )
      self.assertEqual(len(loaded), 1)
      self.assertEqual(loaded[0].user_id, "PersonaB")
      self.assertEqual(loaded[0].ground_truth_point, "1")
      self.assertEqual(loaded[0].ground_truth_numeric, 1.0)

    with self.assertRaises(ValueError):
      prediction_persistence.load_prediction_json(
          pred_b.to_json(), records_by_id={"PersonaB_Q_Shared": rec_a}
      )

  def test_jsonl_truncated_last_line_tolerated_corrupt_middle_raises(self):
    """Regression: corrupt lines were skipped silently but still counted."""
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="Q1",
        data_type="SURVEY",
        ground_truth_point="4",
        ground_truth_numeric=4.0,
        predicted_rationale="",
        predicted_numeric=4.0,
        predicted_response_text="4",
        raw_response_json="{}",
    )
    good = pred.to_json(indent=None)
    with tempfile.TemporaryDirectory() as tmp_dir:
      path = os.path.join(tmp_dir, "predictions.jsonl")
      with open(path, "w", encoding="utf-8") as f:
        f.write(good + "\n" + good[: len(good) // 2])
      self.assertEqual(
          len(prediction_persistence.load_iteration_predictions_jsonl(path)), 1
      )
      self.assertEqual(
          prediction_persistence.count_iteration_predictions_jsonl(path), 1
      )
      with open(path, "w", encoding="utf-8") as f:
        f.write(good[: len(good) // 2] + "\n" + good + "\n")
      with self.assertRaisesRegex(ValueError, "Corrupt line 1"):
        prediction_persistence.load_iteration_predictions_jsonl(path)

  def test_jsonl_write_is_atomic_and_leaves_no_temp_files(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      prediction_persistence.write_iteration_predictions_jsonl(
          tmp_dir, "exp", 1, []
      )
      self.assertEqual(
          os.listdir(os.path.join(tmp_dir, "exp", "iter_001")),
          ["predictions.jsonl"],
      )

  def test_json_null_text_fields_stay_empty(self):
    """Regression: str(None) turned a null answer into the string 'None'."""
    loaded = prediction_persistence.load_prediction_json(
        json.dumps({
            "iteration_id": 1,
            "user_id": "U1",
            "data_id": "Q1",
            "predicted_response_text": None,
            "ground_truth": None,
        })
    )
    self.assertEqual(loaded.predicted_response_text, "")
    self.assertEqual(loaded.ground_truth_point, "")

  def test_derived_metrics_follow_resolved_values_not_stored_copies(self):
    """Regression: a stale stored item_rmse/accuracy survived re-resolution."""
    loaded = prediction_persistence.load_prediction_json(
        json.dumps({
            "iteration_id": 1,
            "user_id": "U1",
            "data_id": "Q1",
            "data_type": "SURVEY",
            "data_description": "Satisfaction (1-5 scale)",
            "ground_truth_point": "5",
            "ground_truth_numeric": 5.0,
            "predicted_response_text": "0",
            "predicted_numeric": 0,
            "item_rmse": 5.0,
            "individual_accuracy": 0.0,
        })
    )
    self.assertIsNone(loaded.predicted_numeric)  # "0" is out of a 1-5 range.
    self.assertIsNone(loaded.item_rmse)

  def test_single_item_prediction_serialization_deserialization(self):
    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="D1",
        data_type="SURVEY",
        ground_truth_point="Very important",
        ground_truth_numeric=4.0,
        predicted_rationale="High priority feature.",
        predicted_numeric=4.0,
        predicted_response_text="Very important",
        raw_response_json=(
            '{"rationale": "High priority", "numeric_rating": 4.0}'
        ),
        data_description="Importance of speed (1-5 Likert)",
        item_rmse=0.0,
        cosine_similarity=0.92,
        llm_agreement_score=5,
        llm_agreement_details={"semantic_agreement_score": 5},
        context_level="demographics_only",
        prompt_payload={"sys": "test", "user": "prompt"},
    )

    # 1. Serialization to dict and JSON string
    pred_dict = pred.to_dict()
    self.assertEqual(pred_dict["iteration_id"], 1)
    self.assertEqual(pred_dict["user_id"], "U1")
    self.assertEqual(pred_dict["context_level"], "demographics_only")
    self.assertEqual(pred_dict["predicted_numeric"], 4.0)
    self.assertEqual(pred_dict["individual_accuracy"], 1.0)
    self.assertEqual(pred_dict["llm_agreement_score"], 5)
    self.assertEqual(pred_dict["prompt_payload"]["sys"], "test")

    pred_json_str = pred.to_json()
    self.assertIsInstance(pred_json_str, str)

    # 2. Deserialization from JSON string
    loaded = prediction_persistence.load_prediction_json(pred_json_str)
    self.assertEqual(loaded.iteration_id, 1)
    self.assertEqual(loaded.user_id, "U1")
    self.assertEqual(loaded.study_id, "S1")
    self.assertEqual(loaded.data_id, "D1")
    self.assertEqual(loaded.context_level, "demographics_only")
    self.assertEqual(loaded.ground_truth_numeric, 4.0)
    self.assertEqual(loaded.predicted_numeric, 4.0)
    self.assertEqual(loaded.item_rmse, 0.0)
    self.assertEqual(loaded.individual_accuracy, 1.0)
    self.assertEqual(loaded.cosine_similarity, 0.92)
    self.assertEqual(loaded.llm_agreement_score, 5)
    self.assertEqual(loaded.prompt_payload, {"sys": "test", "user": "prompt"})

    # 3. Serialization and Deserialization via file
    with tempfile.TemporaryDirectory() as tmp_dir:
      saved_path = prediction_persistence.write_prediction_to_cns(
          cns_output_dir=tmp_dir,
          experiment_id="exp_test",
          iteration_id=1,
          prediction=pred,
      )
      self.assertTrue(os.path.exists(saved_path))
      loaded_from_file = prediction_persistence.load_prediction_json(saved_path)
      self.assertEqual(loaded_from_file.user_id, "U1")
      self.assertEqual(loaded_from_file.cns_path, saved_path)
      self.assertEqual(loaded_from_file.individual_accuracy, 1.0)
      self.assertEqual(
          loaded_from_file.prompt_payload, {"sys": "test", "user": "prompt"}
      )

    # 4. Deserialization with records_by_id enrichment & scale re-parsing
    raw_json_no_numeric = json.dumps({
        "iteration_id": 2,
        "user_id": "U2",
        "study_id": "S2",
        "data_id": "D2",
        "ground_truth": "Extremely satisfied",
        "predicted_rationale": "Great experience",
        "predicted_numeric": None,
        "predicted_response_text": "Satisfied",
        "raw_model_response": "{}",
    })
    rec = data_record.DataRecord(
        user_id="U2",
        study_id="S2",
        data_id="D2",
        data_type="SURVEY",
        data_description="Satisfaction rating (1-5 Likert scale)",
        data_point="Extremely satisfied",
    )
    loaded_enriched = prediction_persistence.load_prediction_json(
        raw_json_no_numeric,
        records_by_id={"U2_D2": rec},
    )
    self.assertEqual(loaded_enriched.data_type, "SURVEY")
    self.assertEqual(loaded_enriched.data_description, rec.data_description)
    self.assertEqual(loaded_enriched.ground_truth_numeric, 5.0)
    self.assertEqual(
        loaded_enriched.predicted_numeric, 4.0
    )  # "Satisfied" resolved to 4.0
    self.assertEqual(loaded_enriched.item_rmse, 1.0)

  def test_load_predictions_from_directory(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      exp_dir = os.path.join(tmp_dir, "test_exp")
      # Create 3 iteration directories
      for k in [1, 2, 3]:
        iter_dir = os.path.join(exp_dir, f"iter_{k:03d}")
        os.makedirs(iter_dir, exist_ok=True)
        # Create 2 items per iteration
        for item_idx in [1, 2]:
          pred = single_item_prediction.SingleItemPrediction(
              iteration_id=k,
              user_id="Atoms",
              study_id="S1",
              data_id=f"Atoms_{k:02d}_{item_idx:02d}",
              data_type="SURVEY",
              ground_truth_point="Agree",
              ground_truth_numeric=4.0,
              predicted_rationale="Reasoning",
              predicted_numeric=4.0,
              predicted_response_text="Agree",
              raw_response_json="{}",
              data_description="Agreement scale",
              item_rmse=0.0,
          )
          prediction_persistence.write_prediction_to_cns(
              cns_output_dir=tmp_dir,
              experiment_id="test_exp",
              iteration_id=k,
              prediction=pred,
          )

      loaded_preds = prediction_persistence.load_predictions_from_directory(
          exp_dir
      )
      self.assertEqual(len(loaded_preds), 6)
      loaded_iter_ids = sorted(list(set(p.iteration_id for p in loaded_preds)))
      self.assertEqual(loaded_iter_ids, [1, 2, 3])

      # Verify sorting order: (iteration_id, user_id, data_id)
      for i in range(len(loaded_preds) - 1):
        p1 = loaded_preds[i]
        p2 = loaded_preds[i + 1]
        self.assertLessEqual(
            (p1.iteration_id, p1.user_id, p1.data_id),
            (p2.iteration_id, p2.user_id, p2.data_id),
        )

  def test_raw_model_response_fallback(self):
    """Verifies that numeric ratings and texts are parsed from raw_model_response if predicted_numeric is null."""
    raw_response_str = json.dumps({
        "rationale": "High quality response from model.",
        "numeric_rating": 4.5,
        "response_text": "Rated 4.5 for high quality service.",
    })
    json_payload = json.dumps({
        "iteration_id": 1,
        "user_id": "Atoms",
        "study_id": "STUDY_01",
        "data_id": "Atoms_0060",
        "ground_truth": "4.5",
        "predicted_rationale": "",
        "predicted_numeric": None,  # Null in json
        "predicted_response_text": "",  # Empty in json
        "raw_model_response": raw_response_str,
    })

    pred = prediction_persistence.load_prediction_json(json_payload)
    self.assertEqual(pred.predicted_numeric, 4.5)
    self.assertEqual(
        pred.predicted_response_text, "Rated 4.5 for high quality service."
    )
    self.assertEqual(
        pred.predicted_rationale, "High quality response from model."
    )
    self.assertEqual(pred.item_rmse, 0.0)

  def test_load_predictions_from_directory_logs_warning_on_corrupt_file(self):
    """Verifies load_predictions_from_directory logs a warning when encountering corrupted files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      iter_dir = os.path.join(tmp_dir, "iter_001")
      os.makedirs(iter_dir, exist_ok=True)
      corrupt_file = os.path.join(iter_dir, "corrupt_prediction.json")
      with open(corrupt_file, "w", encoding="utf-8") as f:
        f.write("{ corrupted json content ...")

      with self.assertLogs(level="WARNING") as cm:
        loaded = prediction_persistence.load_predictions_from_directory(tmp_dir)

      self.assertEqual(loaded, [])
      self.assertTrue(
          any(
              "Skipping unparseable prediction file" in output
              for output in cm.output
          ),
          f"Expected warning log for unparseable file, got: {cm.output}",
      )

  def test_write_prediction_to_cns_raises_on_write_failure(self):
    """Verifies write_prediction_to_cns logs and raises when the file cannot be written."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      # Create a regular file where the directory would need to be created
      file_path = os.path.join(tmp_dir, "blocker_file")
      with open(file_path, "w", encoding="utf-8") as f:
        f.write("I am a file, preventing mkdir")

      pred = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="U1",
          study_id="S1",
          data_id="D1",
          data_type="SURVEY",
          ground_truth_point="5",
          ground_truth_numeric=5.0,
          predicted_rationale="Test",
          predicted_numeric=5.0,
          predicted_response_text="5",
          raw_response_json="{}",
      )

      with self.assertLogs(level="WARNING") as cm:
        with self.assertRaises(prediction_persistence.PredictionWriteError):
          prediction_persistence.write_prediction_to_cns(
              cns_output_dir=file_path,
              experiment_id="exp_fail",
              iteration_id=1,
              prediction=pred,
          )

      self.assertTrue(
          any("File write failed" in output for output in cm.output),
          f"Expected error log for file write failure, got: {cm.output}",
      )

  def test_load_drops_legacy_synthetic_numerics_for_set_and_nominal_items(self):
    """Old JSONs with fabricated multi-select numerics no longer feed RMSE."""
    payload = json.dumps({
        "iteration_id": 1,
        "user_id": "U1",
        "study_id": "S1",
        "data_id": "M1",
        "data_type": "SURVEY",
        "data_description": "[multiple] Tools: [A, B, C]",
        "question_type": "multi_select",
        "ground_truth_point": "A, B",
        "ground_truth_numeric": 5.0,
        "predicted_numeric": 3.0,
        "predicted_response_text": "A",
        "item_rmse": 2.0,
        "raw_response_json": "{}",
    })
    loaded = prediction_persistence.load_prediction_json(payload)
    self.assertIsNone(loaded.ground_truth_numeric)
    self.assertIsNone(loaded.predicted_numeric)
    self.assertIsNone(loaded.item_rmse)
    self.assertFalse(loaded.is_dropped)

  def test_write_prediction_to_cns_raises_on_cns_failure(self):
    """A failed CNS write raises instead of returning the unwritten path."""

    class _FailingGfile:

      def Exists(self, path):  # pylint: disable=invalid-name
        del path
        return True

      def GFile(self, path, mode):  # pylint: disable=invalid-name
        raise OSError(f"permission denied: {path} ({mode})")

    pred = single_item_prediction.SingleItemPrediction(
        iteration_id=1,
        user_id="U1",
        study_id="S1",
        data_id="D1",
        data_type="SURVEY",
        ground_truth_point="5",
        ground_truth_numeric=5.0,
        predicted_rationale="Test",
        predicted_numeric=5.0,
        predicted_response_text="5",
        raw_response_json="{}",
        prompt_payload={"user_prompt": "p"},
    )
    with mock.patch.object(prediction_persistence, "gfile", _FailingGfile()):
      with self.assertRaisesRegex(
          prediction_persistence.PredictionWriteError, "Remote write failed"
      ):
        prediction_persistence.write_prediction_to_cns(
            cns_output_dir="remote://bucket/dt",
            experiment_id="exp_fail",
            iteration_id=1,
            prediction=pred,
        )

  def test_write_prediction_to_cns_persists_numpy_scalars(self):
    """Verifies a prediction carrying numpy scalars reaches disk intact.

    write_prediction_to_cns serializes through SingleItemPrediction.to_json,
    whose default hook unwraps numpy scalars. Only np.float64 subclasses
    Python float; np.float32 and np.int64 do not, so plain
    json.dumps(pred.to_dict()) raises TypeError on them. The notebook used to
    carry its own writer that did exactly that. Because open(path, "w")
    truncates before write() runs, that writer left a zero-byte file behind,
    swallowed the TypeError in a broad except, and still returned the target
    path, so the caller stamped cns_path onto an empty file that the cache
    reader later rejects. Every prediction the notebook persists now goes
    through this function, reached from
    monte_carlo_iteration_runner.run_monte_carlo_iteration, so that hole must
    stay closed.
    See b/561674740.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
      pred = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="Atoms",
          study_id="S1",
          data_id="D1",
          data_type="SURVEY",
          ground_truth_point="5",
          ground_truth_numeric=5.0,
          predicted_rationale="Numpy-typed metrics from an aggregation step.",
          predicted_numeric=4.0,
          predicted_response_text="4",
          raw_response_json="{}",
          # These three fields are annotated float | None and int | None, so
          # numpy scalars are off-contract by declaration. Feeding them anyway
          # is the point: annotations are not enforced at runtime, and pulling
          # a value out of a DataFrame hands you an np.float32 without asking.
          item_rmse=np.float32(1.0),  # pyrefly: ignore[bad-argument-type]
          cosine_similarity=np.float32(0.5),  # pyrefly: ignore[bad-argument-type]
          llm_agreement_score=np.int64(4),  # pyrefly: ignore[bad-argument-type]
      )

      written_path = prediction_persistence.write_prediction_to_cns(
          cns_output_dir=tmp_dir,
          experiment_id="exp_numpy",
          iteration_id=1,
          prediction=pred,
      )

      self.assertGreater(
          os.path.getsize(written_path),
          0,
          f"write_prediction_to_cns returned {written_path} but left it empty;"
          " the numpy scalars aborted serialization mid-write.",
      )
      with open(written_path, "r", encoding="utf-8") as f:
        persisted = json.load(f)

      self.assertEqual(persisted["item_rmse"], 1.0)
      self.assertEqual(persisted["cosine_similarity"], 0.5)
      self.assertEqual(persisted["llm_agreement_score"], 4)

      reloaded = prediction_persistence.load_prediction_json(written_path)
      self.assertEqual(reloaded.cosine_similarity, 0.5)
      self.assertEqual(reloaded.llm_agreement_score, 4)

  def test_write_prediction_to_cns_preserves_prompt_payload_on_rewrite(self):
    """Verifies write_prediction_to_cns preserves prompt_payload on subsequent writes."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      exp_id = "exp_prompt_payload_test"
      prompt_payload = {
          "system_instruction": "You are persona U1.",
          "user_prompt": "Question: How do you feel? Explain.",
          "response_schema": {"type": "STRING"},
          "response_mime_type": "application/json",
          "context_level": "demographics_and_studies",
      }
      pred = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="U1",
          study_id="S1",
          data_id="D_Qual",
          data_type="INTERVIEW",
          ground_truth_point="I feel enthusiastic and optimistic.",
          ground_truth_numeric=None,
          predicted_rationale="High enthusiasm detected in profile.",
          predicted_numeric=None,
          predicted_response_text="I feel very excited and positive.",
          raw_response_json="{}",
          data_description="How do you feel about the product?",
          prompt_payload=prompt_payload,
      )

      # 1. Initial write carries prompt_payload
      written_path = prediction_persistence.write_prediction_to_cns(
          cns_output_dir=tmp_dir,
          experiment_id=exp_id,
          iteration_id=1,
          prediction=pred,
          prompt_payload=prompt_payload,
      )
      with open(written_path, "r", encoding="utf-8") as f:
        data1 = json.load(f)
      self.assertEqual(data1["prompt_payload"], prompt_payload)
      self.assertIsNone(data1["cosine_similarity"])
      self.assertIsNone(data1["llm_agreement_score"])

      # 2. Rewrite with updated scores without passing prompt_payload explicitly
      pred.cosine_similarity = 0.94
      pred.llm_agreement_score = 5
      pred.llm_agreement_details = {"semantic_agreement_score": 5}

      rewritten_path = prediction_persistence.write_prediction_to_cns(
          cns_output_dir=tmp_dir,
          experiment_id=exp_id,
          iteration_id=1,
          prediction=pred,
      )
      self.assertEqual(rewritten_path, written_path)
      with open(rewritten_path, "r", encoding="utf-8") as f:
        data2 = json.load(f)
      self.assertEqual(data2["cosine_similarity"], 0.94)
      self.assertEqual(data2["llm_agreement_score"], 5)
      self.assertEqual(data2["prompt_payload"], prompt_payload)

      # 3. Reloading from disk carries prompt_payload
      reloaded = prediction_persistence.load_prediction_json(rewritten_path)
      self.assertEqual(reloaded.cosine_similarity, 0.94)
      self.assertEqual(reloaded.llm_agreement_score, 5)
      self.assertEqual(reloaded.prompt_payload, prompt_payload)

      # 4. Even if in-memory prediction.prompt_payload is None, rewrite preserves
      # existing prompt_payload from disk
      pred_no_payload = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="U1",
          study_id="S1",
          data_id="D_Qual",
          data_type="INTERVIEW",
          ground_truth_point="I feel enthusiastic and optimistic.",
          ground_truth_numeric=None,
          predicted_rationale="High enthusiasm detected in profile.",
          predicted_numeric=None,
          predicted_response_text="I feel very excited and positive.",
          raw_response_json="{}",
          data_description="How do you feel about the product?",
          cosine_similarity=0.99,
          llm_agreement_score=5,
          prompt_payload=None,
      )
      rewritten_path2 = prediction_persistence.write_prediction_to_cns(
          cns_output_dir=tmp_dir,
          experiment_id=exp_id,
          iteration_id=1,
          prediction=pred_no_payload,
      )
      with open(rewritten_path2, "r", encoding="utf-8") as f:
        data3 = json.load(f)
      self.assertEqual(data3["cosine_similarity"], 0.99)
      self.assertEqual(data3["prompt_payload"], prompt_payload)
      self.assertEqual(pred_no_payload.prompt_payload, prompt_payload)

  def test_load_predictions_from_directory_skips_dropped_questions_diagnostic(
      self,
  ):
    """Verifies load_predictions_from_directory ignores dropped_questions_diagnostic.json."""
    with tempfile.TemporaryDirectory() as tmpdir:
      iter_dir = os.path.join(tmpdir, "iter_001")
      os.makedirs(iter_dir)

      # Write a valid prediction JSON
      pred = single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id="BK Beauty",
          study_id="S1",
          data_id="Q1",
          data_type="SURVEY",
          ground_truth_point="4",
          ground_truth_numeric=4.0,
          predicted_rationale="",
          predicted_numeric=4,
          predicted_response_text="4",
          raw_response_json="{}",
          data_description="Rate 1 to 5",
      )
      with open(os.path.join(iter_dir, "BK Beauty_Q1.json"), "w") as f:
        f.write(pred.to_json())

      # Write dropped_questions_diagnostic.json in the same directory
      diag_path = os.path.join(iter_dir, "dropped_questions_diagnostic.json")
      with open(diag_path, "w") as f:
        json.dump({"total_predictions": 1, "num_dropped_items": 0}, f)

      loaded = prediction_persistence.load_predictions_from_directory(tmpdir)
      self.assertEqual(len(loaded), 1)
      self.assertEqual(loaded[0].data_id, "Q1")

  def test_count_and_nonempty_helpers_match_full_load_without_parsing(self):
    def _pred(i: int) -> single_item_prediction.SingleItemPrediction:
      return single_item_prediction.SingleItemPrediction(
          iteration_id=1,
          user_id=f"U{i}",
          study_id="S1",
          data_id="Q1",
          data_type="SURVEY",
          ground_truth_point="4",
          ground_truth_numeric=4.0,
          predicted_rationale="",
          predicted_numeric=4,
          predicted_response_text="4",
          raw_response_json="{}",
          data_description="Rate 1 to 5",
      )

    with tempfile.TemporaryDirectory() as tmpdir:
      iter_dir = os.path.join(tmpdir, "exp", "iter_001")
      # Missing file: 0 records (directory or file path form).
      self.assertEqual(
          prediction_persistence.count_iteration_predictions_jsonl(iter_dir), 0
      )
      path = prediction_persistence.write_iteration_predictions_jsonl(
          cns_output_dir=tmpdir,
          experiment_id="exp",
          iteration_id=1,
          predictions=[_pred(i) for i in range(3)],
      )
      with mock.patch.object(
          prediction_persistence,
          "load_prediction_json",
          side_effect=AssertionError("must not parse predictions"),
      ):
        self.assertEqual(
            prediction_persistence.count_iteration_predictions_jsonl(path), 3
        )
        self.assertEqual(
            prediction_persistence.count_iteration_predictions_jsonl(iter_dir),
            3,
        )
      self.assertEqual(
          len(prediction_persistence.load_iteration_predictions_jsonl(path)), 3
      )
      # Blank lines are not predictions; an empty file has 0 records.
      with open(path, "a", encoding="utf-8") as f:
        f.write("\n   \n")
      self.assertEqual(
          prediction_persistence.count_iteration_predictions_jsonl(path), 3
      )
      with open(path, "w", encoding="utf-8") as f:
        f.write("\n")
      self.assertEqual(
          prediction_persistence.count_iteration_predictions_jsonl(path), 0
      )


if __name__ == "__main__":
  unittest.main()
