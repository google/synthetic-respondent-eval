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
"""LLM backends: a tiny JSON-completion interface plus two public providers.

Only the `code` and `forecast` commands call an LLM (SPEC section 7). Users route
calls to their own serving stack with `--llm package.module:factory`.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable
from typing import Any, Protocol


class Backend(Protocol):
  """Anything that turns a prompt into a parsed JSON object."""

  name: str
  model: str

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    ...


def _call_backend(
    backend: Backend, prompt: str, *, system: str | None = None, sample: int = 0,
) -> dict[str, Any]:
  sig = inspect.signature(backend.complete_json)
  if "sample" in sig.parameters or any(
      p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
  ):
    return backend.complete_json(prompt, system=system, sample=sample)
  return backend.complete_json(prompt, system=system)


def parse_json_text(text: str) -> dict[str, Any]:
  """Parses a JSON object, tolerating Markdown code fences around it."""
  s = text.strip()
  if s.startswith("```"):
    s = s.split("\n", 1)[1] if "\n" in s else ""
    s = s.rsplit("```", 1)[0]
  obj = json.loads(s)
  if not isinstance(obj, dict):
    raise ValueError("LLM output is not a JSON object")
  return obj


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
  req = urllib.request.Request(
      url, data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json", **headers}, method="POST")
  with urllib.request.urlopen(req, timeout=120) as resp:
    return json.loads(resp.read().decode("utf-8"))


class GeminiBackend:
  """Public Gemini REST API (key in GEMINI_API_KEY)."""

  name = "gemini"

  def __init__(self, model: str = "gemini-2.5-flash", temperature: float = 0.0):
    self.model = model
    self.temperature = temperature
    self._key = os.environ.get("GEMINI_API_KEY", "")
    if not self._key:
      raise ValueError("Set GEMINI_API_KEY to use the gemini backend.")

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    del sample
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": self.temperature,
                             "responseMimeType": "application/json"},
    }
    if system:
      payload["systemInstruction"] = {"parts": [{"text": system}]}
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{self.model}:generateContent")
    body = _post_json(url, payload, {"x-goog-api-key": self._key})
    candidates = body.get("candidates") or []
    if not candidates:
      raise ValueError("Empty response from gemini: no candidates returned.")
    parts = candidates[0].get("content", {}).get("parts") or []
    if not parts or "text" not in parts[0]:
      raise ValueError("Empty response from gemini: missing text part.")
    return parse_json_text(parts[0]["text"])


class OpenAIBackend:
  """OpenAI-compatible chat completions (OPENAI_API_KEY, optional OPENAI_BASE_URL)."""

  name = "openai"

  def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
    self.model = model
    self.temperature = temperature
    self._key = os.environ.get("OPENAI_API_KEY", "")
    self._base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if not self._key:
      raise ValueError("Set OPENAI_API_KEY to use the openai backend.")

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    del sample
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}]
    payload = {"model": self.model, "temperature": self.temperature, "messages": messages,
               "response_format": {"type": "json_object"}}
    body = _post_json(f"{self._base}/chat/completions", payload,
                      {"Authorization": f"Bearer {self._key}"})
    choices = body.get("choices") or []
    if not choices:
      raise ValueError("Empty response from openai: no choices returned.")
    return parse_json_text(choices[0]["message"]["content"])


class FunctionBackend:
  """Wraps a Python callable; used by tests and by plug-in factories."""

  def __init__(self, fn: Callable[..., dict[str, Any] | str],
               name: str = "function", model: str = "function",
               temperature: float = 0.0):
    self._fn = fn
    self.name = name
    self.model = model
    self.temperature = temperature

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    sig = inspect.signature(self._fn)
    if "sample" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
      out = self._fn(prompt, system, sample=sample)
    else:
      out = self._fn(prompt, system)
    return parse_json_text(out) if isinstance(out, str) else out


class RetryingBackend:
  """Retries transient failures and invalid JSON with exponential backoff."""

  def __init__(self, inner: Backend, attempts: int = 3, base_delay_s: float = 1.0):
    self.inner = inner
    self.name = inner.name
    self.model = inner.model
    self.temperature = getattr(inner, "temperature", None)
    self.attempts = attempts
    self.base_delay_s = base_delay_s

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    last: Exception | None = None
    for i in range(self.attempts):
      try:
        return _call_backend(self.inner, prompt, system=system, sample=sample)
      except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code != 429:
          raise
        last = exc
        if i + 1 < self.attempts:
          time.sleep(self.base_delay_s * (2 ** i))
      except Exception as exc:
        last = exc
        if i + 1 < self.attempts:
          time.sleep(self.base_delay_s * (2 ** i))
    raise RuntimeError(f"LLM call failed after {self.attempts} attempts: {last}") from last


class CachingBackend:
  """Caches responses in a JSONL file keyed by SHA-256 of the full request."""

  def __init__(self, inner: Backend, path: str | pathlib.Path):
    self.inner = inner
    self.name = inner.name
    self.model = inner.model
    self.temperature = getattr(inner, "temperature", None)
    self.path = pathlib.Path(path)
    self._cache: dict[str, dict[str, Any]] = {}
    if self.path.is_file():
      skipped = 0
      for line in self.path.read_text(encoding="utf-8").splitlines():
        if line.strip():
          try:
            rec = json.loads(line)
            self._cache[rec["key"]] = rec["response"]
          except (json.JSONDecodeError, KeyError, TypeError):
            skipped += 1
      if skipped:
        warnings.warn(f"Skipped {skipped} corrupt cache line(s) in {self.path}", stacklevel=2)

  def key(self, prompt: str, system: str | None, sample: int = 0) -> str:
    raw = json.dumps([self.inner.name, self.inner.model,
                      getattr(self.inner, "temperature", None), system, prompt, sample])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

  def complete_json(self, prompt: str, *, system: str | None = None, sample: int = 0) -> dict[str, Any]:
    k = self.key(prompt, system, sample=sample)
    if k not in self._cache:
      self._cache[k] = _call_backend(self.inner, prompt, system=system, sample=sample)
      self.path.parent.mkdir(parents=True, exist_ok=True)
      with self.path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": k, "response": self._cache[k]}) + "\n")
    return self._cache[k]


def load_backend(spec: str, *, model: str | None = None, temperature: float = 0.0,
                 cache_path: str | None = None) -> Backend:
  """Builds a backend from `gemini`, `openai`, or `package.module:factory`."""
  if spec == "gemini":
    backend: Backend = GeminiBackend(model or "gemini-2.5-flash", temperature)
  elif spec == "openai":
    backend = OpenAIBackend(model or "gpt-4o-mini", temperature)
  elif ":" in spec:
    mod_name, attr = spec.split(":", 1)
    try:
      factory = getattr(importlib.import_module(mod_name), attr)
      backend = factory(model=model, temperature=temperature)
    except Exception as exc:
      raise ValueError(f"cannot load LLM backend {spec!r}: {exc}") from exc
  else:
    raise ValueError(f"Unknown LLM backend {spec!r}; use gemini, openai, or module:factory")
  backend = RetryingBackend(backend)
  if cache_path:
    backend = CachingBackend(backend, cache_path)
  return backend
