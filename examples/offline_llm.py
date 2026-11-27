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
"""Toy deterministic LLM backend for offline quickstart demos (no network calls).

Use `--llm examples.offline_llm:make_backend` as an offline stand-in for
`--llm gemini`. It inspects only the prompt text it receives, never data files.
"""

from __future__ import annotations

import json
from typing import Any

from synthetic_respondent_eval.llm import FunctionBackend


def make_backend(model: str | None = None, temperature: float = 0.0) -> FunctionBackend:
  """Returns a deterministic FunctionBackend for coding and forecast prompts."""
  del temperature

  def complete(prompt: str, system: str | None = None) -> dict[str, Any]:
    del system
    if "RESPONSE TEMPLATE:" in prompt:
      tmpl = json.loads(prompt.rsplit("RESPONSE TEMPLATE:", 1)[-1].strip())
      for entries in tmpl.values():
        pct = round(100.0 / len(entries), 4) if entries else 0.0
        for entry in entries:
          entry["percent"] = pct
      return tmpl

    text = prompt.rsplit("ANSWER:", 1)[-1].lower()
    if any(word in text for word in ("love", "great")):
      return {"label": "Positive", "evidence": "love"}
    if any(word in text for word in ("hate", "crash", "slow")):
      return {"label": "Negative", "evidence": "hate"}
    return {"label": "Not expressed", "evidence": ""}

  return FunctionBackend(complete, name="offline_demo", model=model or "offline-demo")
