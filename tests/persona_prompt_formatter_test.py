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

"""Unit tests for persona_prompt_formatter."""

import unittest
from synthetic_respondent_eval import data_record
from synthetic_respondent_eval import persona_prompt_formatter
from synthetic_respondent_eval import viability_taxonomy


class PersonaPromptFormatterTest(unittest.TestCase):
  """Tests for persona_prompt_formatter."""

  def test_build_persona_context_xml_and_prompt(self):
    records = [
        data_record.DataRecord(
            "U1", "S1", "F1", "FIRMOGRAPHIC", "Revenue", "$10M"
        ),
        data_record.DataRecord("U1", "S1", "A1", "ANALYTICS", "GMV", "100k"),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Question 1", "4"),
    ]
    xml = persona_prompt_formatter.build_persona_context_xml("U1", records)
    self.assertIn('<persona_profile user_id="U1">', xml)
    self.assertIn('<attribute name="Revenue">$10M</attribute>', xml)
    self.assertIn('<metric name="GMV">100k</metric>', xml)
    self.assertIn('<record id="Q1" type="SURVEY" study_id="S1">', xml)

    study = viability_taxonomy.Study("S1", "Affiliate Study", "Explore ads")
    test_rec = data_record.DataRecord(
        "U1", "S1", "Q2", "SURVEY", "Question 2 rating", "5"
    )
    sys_inst, user_prompt = persona_prompt_formatter.build_single_item_prompt(
        xml, study, test_rec
    )
    self.assertIn("You are a UX research helper.", sys_inst)
    self.assertIn("cognitive limitations, uncertainty, and biases", sys_inst)
    self.assertIn("'User Profile'", sys_inst)
    self.assertIn("[GROUNDING CONTEXT]", user_prompt)
    self.assertIn("Question 2 rating", user_prompt)
    self.assertNotIn("numeric_rating", user_prompt)
    self.assertIn("response_text", user_prompt)

  def test_build_persona_context_xml_escapes_special_characters(self):
    records = [
        data_record.DataRecord(
            "U1", "S1", "F1", "FIRMOGRAPHIC", 'Size "bucket"', "<10 & >5"
        ),
        data_record.DataRecord(
            "U1", "S1", "A1", "ANALYTICS", "Views<Month>", "1 & 2"
        ),
        data_record.DataRecord(
            "U1", "S1", "Q<1>", "SURVEY", "Q: A & B?", 'I "prefer" A<B'
        ),
    ]
    xml = persona_prompt_formatter.build_persona_context_xml("U<1>&", records)
    self.assertIn('<persona_profile user_id="U&lt;1&gt;&amp;">', xml)
    self.assertIn(
        '<attribute name="Size &quot;bucket&quot;">&lt;10 &amp; &gt;5'
        "</attribute>",
        xml,
    )
    self.assertIn('<metric name="Views&lt;Month&gt;">1 &amp; 2</metric>', xml)
    self.assertIn('<record id="Q&lt;1&gt;" type="SURVEY" study_id="S1">', xml)
    self.assertIn("<context>Q: A &amp; B?</context>", xml)
    self.assertIn('<response>I "prefer" A&lt;B</response>', xml)
    # No raw markup from data survives inside the XML.
    self.assertNotIn("<10", xml)
    self.assertNotIn("A<B", xml)
    # Round trip restores the original values.
    self.assertIn("<10 & >5", persona_prompt_formatter.xml_unescape(xml))
    self.assertIn('Size "bucket"', persona_prompt_formatter.xml_unescape(xml))

  def test_build_persona_context_xml_three_context_levels(self):
    records = [
        data_record.DataRecord(
            "U1", "S1", "F1", "FIRMOGRAPHIC", "Revenue", "$10M"
        ),
        data_record.DataRecord("U1", "S1", "A1", "ANALYTICS", "GMV", "100k"),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Question 1", "4"),
    ]
    # 1. NO_INFO: Only <persona_profile user_id="{user_id}" />, no firmographics/telemetry/studies
    xml_no_info = persona_prompt_formatter.build_persona_context_xml(
        "U1", records, context_level=viability_taxonomy.ContextLevel.NO_INFO
    )
    self.assertEqual(xml_no_info, persona_prompt_formatter.NO_INFO_PERSONA_XML)
    self.assertNotIn("U1", xml_no_info)
    self.assertNotIn("<firmographics>", xml_no_info)
    self.assertNotIn("<telemetry>", xml_no_info)
    self.assertNotIn("<historical_study_data>", xml_no_info)

    # String parameter equivalent for NO_INFO
    xml_no_info_str = persona_prompt_formatter.build_persona_context_xml(
        "U1", records, context_level="no_info"
    )
    self.assertEqual(
        xml_no_info_str, persona_prompt_formatter.NO_INFO_PERSONA_XML
    )

    # 2. DEMOGRAPHICS_ONLY: Firmographics & telemetry present, historical_study_data omitted
    xml_demographics = persona_prompt_formatter.build_persona_context_xml(
        "U1",
        records,
        context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertIn('<persona_profile user_id="U1">', xml_demographics)
    self.assertIn("<firmographics>", xml_demographics)
    self.assertIn(
        '<attribute name="Revenue">$10M</attribute>', xml_demographics
    )
    self.assertIn("<telemetry>", xml_demographics)
    self.assertIn('<metric name="GMV">100k</metric>', xml_demographics)
    self.assertNotIn("<historical_study_data>", xml_demographics)
    self.assertNotIn("Question 1", xml_demographics)
    self.assertIn("</persona_profile>", xml_demographics)

    # 3. DEMOGRAPHICS_AND_STUDIES: Full context including historical_study_data
    xml_full = persona_prompt_formatter.build_persona_context_xml(
        "U1",
        records,
        context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_AND_STUDIES,
    )
    self.assertIn('<persona_profile user_id="U1">', xml_full)
    self.assertIn("<firmographics>", xml_full)
    self.assertIn("<telemetry>", xml_full)
    self.assertIn("<historical_study_data>", xml_full)
    self.assertIn('<record id="Q1" type="SURVEY" study_id="S1">', xml_full)
    self.assertIn("</persona_profile>", xml_full)

    # Default when context_level is omitted or None matches DEMOGRAPHICS_AND_STUDIES
    xml_default = persona_prompt_formatter.build_persona_context_xml(
        "U1", records
    )
    self.assertEqual(xml_default, xml_full)
    xml_none = persona_prompt_formatter.build_persona_context_xml(
        "U1", records, context_level=None
    )
    self.assertEqual(xml_none, xml_full)

    # Empty records list across all 3 levels
    self.assertEqual(
        persona_prompt_formatter.build_persona_context_xml(
            "U1", [], context_level=viability_taxonomy.ContextLevel.NO_INFO
        ),
        persona_prompt_formatter.NO_INFO_PERSONA_XML,
    )
    xml_dem_empty = persona_prompt_formatter.build_persona_context_xml(
        "U1",
        [],
        context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertIn("<firmographics>", xml_dem_empty)
    self.assertIn("<telemetry>", xml_dem_empty)
    self.assertNotIn("<historical_study_data>", xml_dem_empty)

  def test_build_persona_prompt_alias_and_context_level(self):
    study = viability_taxonomy.Study("S1", "Test Study", "Objective")
    test_rec = data_record.DataRecord(
        "U1", "S1", "Q2", "SURVEY", "Question 2", "5"
    )
    xml = '<persona_profile user_id="U1" />'
    sys_inst, user_prompt = persona_prompt_formatter.build_persona_prompt(
        xml,
        study,
        test_rec,
        context_level=viability_taxonomy.ContextLevel.NO_INFO,
    )
    self.assertIn("You are a UX research helper.", sys_inst)
    self.assertIn("cognitive limitations, uncertainty, and biases", sys_inst)
    self.assertIn(xml, user_prompt)
    self.assertIn("Question 2", user_prompt)

  def test_no_info_prompt_is_anonymous_and_identical_across_personas(self):
    study = viability_taxonomy.Study("S1", "Test Study", "Objective")
    prompts = set()
    for uid in ("Caraway", "StockX"):
      rec = data_record.DataRecord(uid, "S1", "Q2", "SURVEY", "Question 2", "5")
      ctx = persona_prompt_formatter.build_persona_context_xml(
          uid,
          [
              data_record.DataRecord(
                  uid, "Profile", "P1", "PROFILE", "Tier", "A"
              )
          ],
          context_level=viability_taxonomy.ContextLevel.NO_INFO,
      )
      sys_inst, user_prompt = persona_prompt_formatter.build_single_item_prompt(
          ctx, study, rec
      )
      self.assertNotIn(uid, user_prompt)
      self.assertNotIn("Tier", user_prompt)
      self.assertEqual(
          sys_inst, persona_prompt_formatter.NO_INFO_SYSTEM_INSTRUCTION
      )
      self.assertNotIn("previous study answers", sys_inst)
      prompts.add((sys_inst, user_prompt))
    self.assertEqual(len(prompts), 1)
    # An explicit override still wins.
    sys_inst, _ = persona_prompt_formatter.build_single_item_prompt(
        persona_prompt_formatter.NO_INFO_PERSONA_XML,
        study,
        data_record.DataRecord("U", "S1", "Q2", "SURVEY", "Question 2", "5"),
        system_instruction="custom",
    )
    self.assertEqual(sys_inst, "custom")

  def test_demographics_strict_drops_screener_answers_only(self):
    recs = [
        data_record.DataRecord(
            "U1", "Profile", "P1", "PROFILE", "Creator Age Range", "25-34"
        ),
        data_record.DataRecord(
            "U1",
            "Profile",
            "P2",
            "PROFILE",
            "Partner  Program status",
            "Active",
        ),
        data_record.DataRecord(
            "U1",
            "Profile",
            "P3",
            "PROFILE",
            "Brand Deals Completed in Past 12 Months",
            "3-5",
        ),
        data_record.DataRecord("U1", "S1", "Q1", "SURVEY", "Q", "4"),
    ]
    strict = persona_prompt_formatter.build_persona_context_xml(
        "U1", recs, context_level="demographics_strict"
    )
    self.assertIn("Creator Age Range", strict)
    self.assertNotIn("Partner Program", strict)
    self.assertNotIn("Brand Deals", strict)
    self.assertNotIn("<historical_study_data>", strict)
    # The existing demographics_only arm is unchanged (keeps screener fields).
    loose = persona_prompt_formatter.build_persona_context_xml(
        "U1",
        recs,
        context_level=viability_taxonomy.ContextLevel.DEMOGRAPHICS_ONLY,
    )
    self.assertIn("Partner  Program", loose)
    self.assertEqual(len(persona_prompt_formatter.SCREENER_PROFILE_FIELDS), 9)

  def test_build_single_item_prompt_likert_no_numeric_rating(self):
    study = viability_taxonomy.Study("S1", "Merchant Survey", "Assess features")
    test_rec = data_record.DataRecord(
        "U1",
        "S1",
        "Q_LIKERT",
        "SURVEY",
        "How satisfied are you with payout speed? [1-5 scale]",
        "5",
    )
    sys_inst, user_prompt = persona_prompt_formatter.build_single_item_prompt(
        "<persona_profile></persona_profile>", study, test_rec
    )
    # Must NOT ask for numeric_rating float
    self.assertNotIn("numeric_rating", user_prompt)
    self.assertIn("response_text", user_prompt)

  def test_default_system_instruction_exact_text_and_phrasing(self):
    """Verifies DEFAULT_SYSTEM_INSTRUCTION contains required UX research helper phrasing."""
    expected_text = (
        "You are a UX research helper. Your task is to answer research"
        " questions asked by UXRs as if you are the user described in the 'User"
        " Profile'. The 'User profile' contains demographic / firmographic"
        " information about the user, as well as their behavioral data for logs"
        " and their answers to previous questions from user research studies"
        " (qualitative studies and surveys). Remain consistent with the user's"
        " previous study answers and stated traits and behaviors. Simulate"
        " their responses to new research questions while accounting for human"
        " cognitive limitations, uncertainty, and biases. Follow all"
        " instructions provided for the new question carefully regarding the"
        " format of your answer."
    )
    self.assertEqual(
        persona_prompt_formatter.DEFAULT_SYSTEM_INSTRUCTION, expected_text
    )
    self.assertIn(
        "UX research helper",
        persona_prompt_formatter.DEFAULT_SYSTEM_INSTRUCTION,
    )
    self.assertIn(
        "cognitive limitations, uncertainty, and biases",
        persona_prompt_formatter.DEFAULT_SYSTEM_INSTRUCTION,
    )
    self.assertIn(
        "Remain consistent with the user's previous study answers",
        persona_prompt_formatter.DEFAULT_SYSTEM_INSTRUCTION,
    )

  def test_build_single_item_prompt_custom_system_instruction(self):
    """Verifies build_single_item_prompt respects custom system_instruction override."""
    study = viability_taxonomy.Study("S1", "Merchant Survey", "Feature testing")
    test_rec = data_record.DataRecord(
        "U1", "S1", "Q1", "SURVEY", "Rate satisfaction [1-5]", "4"
    )
    custom_instruction = "Custom system prompt for testing."
    sys_inst, user_prompt = persona_prompt_formatter.build_single_item_prompt(
        "<persona_profile user_id='U1' />",
        study,
        test_rec,
        system_instruction=custom_instruction,
    )
    self.assertEqual(sys_inst, custom_instruction)
    self.assertIn("[GROUNDING CONTEXT]", user_prompt)

  def test_interview_item_gets_interview_instruction_2(self):
    """IDI interview items get the free-text / scale-number instruction."""
    study = viability_taxonomy.Study("S1", "Creator IDI", "Explore workflows")
    test_rec = data_record.DataRecord(
        "U1", "S1", "Q_IDI", "Interview", "On a scale of 1 to 5, how hard?", "4"
    )
    _, user_prompt = persona_prompt_formatter.build_single_item_prompt(
        "<persona_profile></persona_profile>", study, test_rec
    )
    self.assertIn(
        "\n2. If the question asks for a number on a scale (for example 1 to"
        " 5), state the number in your answer and briefly explain why."
        " Otherwise answer in your own words.\n",
        user_prompt,
    )
    self.assertNotIn(
        persona_prompt_formatter.DEFAULT_INSTRUCTION_2, user_prompt
    )
    self.assertNotIn("Do not output numeric ratings", user_prompt)

  def test_survey_item_prompt_is_byte_identical_to_wave0(self):
    """Non-Interview prompts must not change (preserves Wave 0 prompt hashes)."""
    study = viability_taxonomy.Study("S1", "Merchant Survey", "Assess features")
    test_rec = data_record.DataRecord(
        "U1", "S1", "Q1", "Survey response", "Rate payout speed [1-5]", "4"
    )
    xml = "<persona_profile user_id='U1' />"
    _, user_prompt = persona_prompt_formatter.build_single_item_prompt(
        xml, study, test_rec
    )
    # Literal Wave 0 template; do not derive it from module constants.
    expected = (
        "[GROUNDING CONTEXT]\n"
        "<persona_profile user_id='U1' />\n"
        "\n"
        "[STIMULUS / RESEARCH QUESTION]\n"
        "Study: Merchant Survey\n"
        "Study Objective: Assess features\n"
        "Question / Prompt: Rate payout speed [1-5]\n"
        "\n"
        "[EVALUATION INSTRUCTIONS]\n"
        "1. Reason through your answer from your persona's operational"
        " constraints and viewpoint.\n"
        "2. For multiple-choice, rating scale, or Likert questions, select the"
        " exact option text that reflects your choice and provide it in"
        " response_text. Do not output numeric ratings or continuous floats.\n"
        "3. Provide your definitive answer, selected choice text, or"
        " qualitative response in response_text.\n"
        "\n"
        "Return ONLY a valid JSON object matching this schema:\n"
        "{\n"
        '  "rationale": "Detailed business rationale from persona'
        ' perspective...",\n'
        '  "response_text": "Verbatim response, selected choice text, or'
        ' qualitative answer"\n'
        "}"
    )
    self.assertEqual(user_prompt, expected)
    self.assertIn(persona_prompt_formatter.DEFAULT_INSTRUCTION_2, user_prompt)
    self.assertNotIn(
        persona_prompt_formatter.INTERVIEW_INSTRUCTION_2, user_prompt
    )


if __name__ == "__main__":
  unittest.main()
