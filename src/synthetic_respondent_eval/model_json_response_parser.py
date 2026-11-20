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

"""Model JSON output parsing with markdown fence stripping and LLM judge parsing."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_model_json_response(raw_text: str) -> dict[str, Any]:
  """Extracts and parses JSON object from model output with markdown fence stripping."""
  text = raw_text.strip()
  if text.startswith("```"):
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
  text = text.strip()

  try:
    data = json.loads(text)
    if isinstance(data, dict):
      return data
  except json.JSONDecodeError:
    pass

  match = re.search(r"(\{.*\})", text, re.DOTALL)
  if match:
    try:
      data = json.loads(match.group(1))
      if isinstance(data, dict):
        return data
    except json.JSONDecodeError:
      pass

  return {
      "rationale": text,
      "numeric_rating": None,
      "response_text": text,
  }


def parse_llm_judge_response(raw_text: str) -> dict[str, Any]:
  """Parses output from the LLM-as-a-judge pairwise semantic agreement evaluator."""
  data = parse_model_json_response(raw_text)
  score = data.get("semantic_agreement_score")
  if score is not None:
    try:
      score = int(round(float(score)))
      score = max(1, min(5, score))
    except (ValueError, TypeError):
      score = None

  return {
      "semantic_agreement_score": score,
      "shared_themes": data.get("shared_themes", []),
      "key_discrepancies": data.get("key_discrepancies", []),
      "brief_explanation": data.get("brief_explanation", ""),
  }
