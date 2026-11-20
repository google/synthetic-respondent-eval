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

"""Unit tests for model_json_response_parser."""

import unittest

from synthetic_respondent_eval import model_json_response_parser


class ModelJsonResponseParserTest(unittest.TestCase):
  """Tests for parse_model_json_response and parse_llm_judge_response."""

  def test_parse_model_json_response(self):
    # Standard clean JSON
    res1 = model_json_response_parser.parse_model_json_response(
        '{"rationale": "Good fit", "numeric_rating": 4.5, "response_text":'
        ' "Agreed"}'
    )
    self.assertEqual(res1["numeric_rating"], 4.5)
    self.assertEqual(res1["response_text"], "Agreed")

    # Code fence wrapped JSON
    res2 = model_json_response_parser.parse_model_json_response(
        '```json\n{"rationale": "High cost", "numeric_rating": 2.0,'
        ' "response_text": "Disagree"}\n```'
    )
    self.assertEqual(res2["numeric_rating"], 2.0)
    self.assertEqual(res2["response_text"], "Disagree")

    # Embedded in conversational output
    res3 = model_json_response_parser.parse_model_json_response(
        'Here is the persona choice:\n{"rationale": "Matches brand",'
        ' "numeric_rating": 5.0, "response_text": "Strongly Agree"}\nHope this'
        " helps."
    )
    self.assertEqual(res3["numeric_rating"], 5.0)

    # Malformed fallback
    res4 = model_json_response_parser.parse_model_json_response(
        "Unstructured answer text"
    )
    self.assertEqual(res4["response_text"], "Unstructured answer text")
    self.assertIsNone(res4["numeric_rating"])

  def test_parse_llm_judge_response(self):
    raw = (
        '```json\n{\n  "semantic_agreement_score": 4,\n  "shared_themes":'
        ' ["Brand safety", "Creator fees"],\n  "key_discrepancies": ["Pricing'
        ' nuance"],\n  "brief_explanation": "Strong alignment on core'
        ' risks"\n}\n```'
    )
    res = model_json_response_parser.parse_llm_judge_response(raw)
    self.assertEqual(res["semantic_agreement_score"], 4)
    self.assertEqual(len(res["shared_themes"]), 2)
    self.assertEqual(res["key_discrepancies"], ["Pricing nuance"])

    # Score clamping
    clamped_high = model_json_response_parser.parse_llm_judge_response(
        '{"semantic_agreement_score": 8}'
    )
    self.assertEqual(clamped_high["semantic_agreement_score"], 5)
    clamped_low = model_json_response_parser.parse_llm_judge_response(
        '{"semantic_agreement_score": -2}'
    )
    self.assertEqual(clamped_low["semantic_agreement_score"], 1)


if __name__ == "__main__":
  unittest.main()
