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

"""Prompt construction and XML persona context grounding for digital twin inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Optional, Union
from xml.sax import saxutils

from synthetic_respondent_eval.data_record import DataRecord
from synthetic_respondent_eval.viability_taxonomy import ContextLevel
from synthetic_respondent_eval.viability_taxonomy import parse_context_level
from synthetic_respondent_eval.viability_taxonomy import Study


def xml_text(value: object) -> str:
  """Escapes ``&``, ``<`` and ``>`` for use as XML element text."""
  return saxutils.escape(str(value))


def xml_attr(value: object) -> str:
  """Escapes and double-quotes a value for use as an XML attribute."""
  return saxutils.quoteattr(str(value), {'"': "&quot;"})


def xml_unescape(text: str) -> str:
  """Reverses xml_text / xml_attr escaping (``&quot;`` included)."""
  return saxutils.unescape(text, {"&quot;": '"'})


# Grounding XML for the anonymous-respondent (no_info) arm.
NO_INFO_PERSONA_XML = '<persona_profile anonymous="true" />'

# Example profile fields that come from an onboarding screener survey rather
# than static demographics. Several near-duplicate target items (partner
# program status, compensation types, deals in the past 12 months,
# collaboration formats), so ContextLevel.DEMOGRAPHICS_STRICT drops them.
SCREENER_PROFILE_FIELDS: frozenset[str] = frozenset({
    "Active Content Creation Platforms",
    "Content Formats Created (Short-form / Long-form / Podcasts)",
    "Brand Collaboration Formats Worked On",
    "Brand Deals Completed in Past 12 Months",
    "Timing of Most Recent Brand Deal",
    "Videos Including a Brand Partnership in Past 12 Months",
    "Types of Compensation/Rewards Received for Brand Partnerships",
    "Partner Program Status",
    "Agreement: I intend to pursue more brand deals in the next 12 months",
})


def _normalize_field_name(name: str) -> str:
  return " ".join(str(name).split()).casefold()


_SCREENER_PROFILE_FIELDS_NORMALIZED: frozenset[str] = frozenset(
    _normalize_field_name(f) for f in SCREENER_PROFILE_FIELDS
)


def is_screener_profile_field(data_description: str) -> bool:
  """True if a profile record is a screener-survey answer."""
  return (
      _normalize_field_name(data_description)
      in _SCREENER_PROFILE_FIELDS_NORMALIZED
  )


# Separator for per-(persona, target study) context keys. The ASCII unit
# separator cannot occur in user or study ids loaded from CSV / Sheets.
_CONTEXT_KEY_SEPARATOR = "\x1f"


def persona_context_key(user_id: str, target_study_id: str) -> str:
  """Key for a context XML that is specific to one (persona, target study).

  Used by the chronological split, where a persona's grounding context depends
  on which study is being predicted. Question / study splits key contexts by
  plain user_id.

  Args:
    user_id: Persona id.
    target_study_id: Study whose items are being predicted.

  Returns:
    The composite lookup key.
  """
  return f"{user_id}{_CONTEXT_KEY_SEPARATOR}{target_study_id}"


def lookup_persona_context_xml(
    context_by_user: Mapping[str, str], test_record: DataRecord
) -> str:
  """Returns the grounding XML for a held-out record.

  Prefers the per-(persona, target study) key (chronological split) and falls
  back to the per-persona key (question / study splits).

  Args:
    context_by_user: Context XML keyed by user_id or persona_context_key().
    test_record: Held-out record being predicted.

  Returns:
    The context XML, or "" when the persona has no context entry.
  """
  key = persona_context_key(test_record.user_id, test_record.study_id)
  if key in context_by_user:
    return context_by_user[key]
  return context_by_user.get(test_record.user_id, "")


def chronological_target_study_id(
    context_by_user: Mapping[str, str], test_record: DataRecord
) -> Optional[str]:
  """Target study of a held-out record under the chronological split.

  The chronological split keys contexts per (persona, target study); its
  target is the held-out record's own study. Question / study splits key by
  plain user_id and have no target.

  Args:
    context_by_user: Context XML keyed by user_id or persona_context_key().
    test_record: Held-out record being predicted.

  Returns:
    test_record.study_id under the chronological split, else None.
  """
  key = persona_context_key(test_record.user_id, test_record.study_id)
  return test_record.study_id if key in context_by_user else None


def build_persona_context_xml(
    user_id: str,
    context_records: Sequence[DataRecord],
    context_level: Optional[
        Union[ContextLevel, str]
    ] = ContextLevel.DEMOGRAPHICS_AND_STUDIES,
) -> str:
  """Builds structured XML grounding context for a persona.

  Under ContextLevel.NO_INFO the respondent is anonymous: the XML carries no
  user id (ids can name the creator or brand), no profile and no study
  answers, so every persona gets the identical NO_INFO_PERSONA_XML.

  Args:
    user_id: Persona id (omitted from the XML under NO_INFO).
    context_records: Records available as grounding context.
    context_level: Grounding level.

  Returns:
    The context XML.
  """
  resolved_level = parse_context_level(context_level)
  if resolved_level == ContextLevel.NO_INFO:
    return NO_INFO_PERSONA_XML

  firmographics = [
      r
      for r in context_records
      if r.data_type.upper() in ("FIRMOGRAPHIC", "PROFILE")
  ]
  if resolved_level == ContextLevel.DEMOGRAPHICS_STRICT:
    firmographics = [
        r
        for r in firmographics
        if not is_screener_profile_field(r.data_description)
    ]
  analytics = [r for r in context_records if r.data_type.upper() == "ANALYTICS"]
  study_data = [r for r in context_records if r.is_study_item]

  lines = [f"<persona_profile user_id={xml_attr(user_id)}>"]

  lines.append("  <firmographics>")
  for r in firmographics:
    lines.append(
        f"    <attribute name={xml_attr(r.data_description)}>"
        f"{xml_text(r.data_point)}</attribute>"
    )
  lines.append("  </firmographics>")

  lines.append("  <telemetry>")
  for r in analytics:
    lines.append(
        f"    <metric name={xml_attr(r.data_description)}>"
        f"{xml_text(r.data_point)}</metric>"
    )
  lines.append("  </telemetry>")

  if resolved_level == ContextLevel.DEMOGRAPHICS_AND_STUDIES:
    lines.append("  <historical_study_data>")
    for r in study_data:
      lines.append(
          f"    <record id={xml_attr(r.data_id)} type={xml_attr(r.data_type)}"
          f" study_id={xml_attr(r.study_id)}>"
      )
      lines.append(f"      <context>{xml_text(r.data_description)}</context>")
      lines.append(f"      <response>{xml_text(r.data_point)}</response>")
      lines.append("    </record>")
    lines.append("  </historical_study_data>")

  lines.append("</persona_profile>")
  return "\n".join(lines)


DEFAULT_SYSTEM_INSTRUCTION: str = (
    "You are a UX research helper. Your task is to answer research questions"
    " asked by UXRs as if you are the user described in the 'User Profile'. The"
    " 'User profile' contains demographic / firmographic information about the"
    " user, as well as their behavioral data for logs and their answers to"
    " previous questions from user research studies (qualitative studies and"
    " surveys). Remain consistent with the user's previous study answers and"
    " stated traits and behaviors. Simulate their responses to new research"
    " questions while accounting for human cognitive limitations, uncertainty,"
    " and biases. Follow all instructions provided for the new question"
    " carefully regarding the format of your answer."
)


NO_INFO_SYSTEM_INSTRUCTION: str = (
    "You are a UX research helper. Your task is to answer research questions"
    " asked by UXRs as one typical respondent from the population this study"
    " recruited. Nothing is known about the specific respondent: no"
    " demographic or firmographic information, no behavioral data, and no"
    " answers to previous studies. Answer as a plausible individual member of"
    " that population would, accounting for human cognitive limitations,"
    " uncertainty, and biases. Follow all instructions provided for the new"
    " question carefully regarding the format of your answer."
)


# Instruction 2 of the [EVALUATION INSTRUCTIONS] block. Survey items (and every
# other non-Interview data_type) keep DEFAULT_INSTRUCTION_2 verbatim so their
# prompt text, and hence prompt hashes, stay identical to Wave 0. IDI interview
# items (data_type == INTERVIEW_DATA_TYPE) get INTERVIEW_INSTRUCTION_2, which
# lets the twin state a number on a scale and explain it in its own words.
INTERVIEW_DATA_TYPE = "Interview"
DEFAULT_INSTRUCTION_2 = (
    "2. For multiple-choice, rating scale, or Likert questions, select the"
    " exact option text that reflects your choice and provide it in"
    " response_text. Do not output numeric ratings or continuous floats."
)
INTERVIEW_INSTRUCTION_2 = (
    "2. If the question asks for a number on a scale (for example 1 to 5),"
    " state the number in your answer and briefly explain why. Otherwise"
    " answer in your own words."
)


def build_single_item_prompt(
    context_xml: str,
    study: Optional[Study],
    test_record: DataRecord,
    context_level: Optional[Union[ContextLevel, str]] = None,
    system_instruction: Optional[str] = None,
) -> tuple[str, str]:
  """Constructs (system_instruction, user_prompt) for a single held-out test item.

  The default system instruction follows the grounding: the anonymous no_info
  XML gets NO_INFO_SYSTEM_INSTRUCTION (it must not claim a 'User Profile' or
  previous answers exist); everything else gets DEFAULT_SYSTEM_INSTRUCTION. An
  explicit system_instruction always wins.

  Instruction 2 of the evaluation block depends on test_record.data_type:
  "Interview" (IDI) items get INTERVIEW_INSTRUCTION_2 (state a scale number if
  asked and explain, otherwise answer in your own words); every other data_type
  gets DEFAULT_INSTRUCTION_2 (select the exact option text), byte-identical to
  the Wave 0 prompt.

  Args:
    context_xml: Grounding XML from build_persona_context_xml.
    study: Study of the held-out item, if known.
    test_record: Held-out record.
    context_level: Unused; the grounding level is encoded in context_xml.
    system_instruction: Optional override.

  Returns:
    (system_instruction, user_prompt).
  """
  del context_level  # Context formatting is encapsulated in context_xml
  if system_instruction is None:
    system_instruction = (
        NO_INFO_SYSTEM_INSTRUCTION
        if context_xml.strip() == NO_INFO_PERSONA_XML
        else DEFAULT_SYSTEM_INSTRUCTION
    )

  instruction_2 = (
      INTERVIEW_INSTRUCTION_2
      if test_record.data_type == INTERVIEW_DATA_TYPE
      else DEFAULT_INSTRUCTION_2
  )

  study_context = ""
  if study:
    study_context = (
        f"Study: {study.study_name}\nStudy Objective:"
        f" {study.study_description}\n"
    )

  user_prompt = f"""[GROUNDING CONTEXT]
{context_xml}

[STIMULUS / RESEARCH QUESTION]
{study_context}Question / Prompt: {test_record.data_description}

[EVALUATION INSTRUCTIONS]
1. Reason through your answer from your persona's operational constraints and viewpoint.
{instruction_2}
3. Provide your definitive answer, selected choice text, or qualitative response in response_text.

Return ONLY a valid JSON object matching this schema:
{{
  "rationale": "Detailed business rationale from persona perspective...",
  "response_text": "Verbatim response, selected choice text, or qualitative answer"
}}"""
  return system_instruction, user_prompt


build_persona_prompt = build_single_item_prompt
