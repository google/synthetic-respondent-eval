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
"""Documentation tests: CLI examples and output dictionary match the code."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shlex

import pandas as pd

from synthetic_respondent_eval import cli
from tests import synth

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC_PATHS = (
    ROOT / "README.md",
    ROOT / "skills" / "synthetic-respondent-eval" / "SKILL.md",
)
DICT_PATH = ROOT / "skills" / "synthetic-respondent-eval" / "references" / "output_csv_dictionary.md"

_BASH_BLOCK_RE = re.compile(r"```bash\n(.*?)```", re.DOTALL)
_OUT_FILE_RE = re.compile(r"`([A-Za-z0-9_.-]+\.(?:csv|json|jsonl|md))`")
_CSV_SECTION_RE = re.compile(
    r"^\s*-\s+(?:\*\*)?`([A-Za-z0-9_.-]+\.csv)`(?:\*\*)?(?:\s*\([^)]*\))?:\s*\n?(.*?)(?=\n\s*-\s+|\n##|\Z)",
    re.DOTALL | re.MULTILINE,
)
_JSON_SECTION_RE = re.compile(
    r"^\s*-\s+(?:\*\*)?`([A-Za-z0-9_.-]+\.json)`(?:\*\*)?(?:\s*\([^)]*\))?:\s*\n?(.*?)(?=\n\s*-\s+|\n##|\Z)",
    re.DOTALL | re.MULTILINE,
)


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
  for action in parser._actions:
    if isinstance(action, argparse._SubParsersAction):
      return dict(action.choices)
  raise AssertionError("No subparsers found on cli.build_parser()")


def _extract_invocations(md_text: str) -> list[list[str]]:
  invocations: list[list[str]] = []
  for block in _BASH_BLOCK_RE.findall(md_text):
    joined = block.replace("\\\n", " ")
    for line in joined.splitlines():
      stripped = line.strip()
      if not stripped or stripped.startswith("#"):
        continue
      tokens = shlex.split(stripped, comments=True)
      if tokens and tokens[0] == "synthetic-respondent-eval":
        invocations.append(tokens[1:])
      elif len(tokens) >= 2 and tokens[0].startswith("PYTHONPATH=") and tokens[1] == "synthetic-respondent-eval":
        invocations.append(tokens[2:])
  return invocations


def test_doc_bash_invocations_match_cli_parser():
  parser = cli.build_parser()
  subs = _subparsers(parser)
  total_found = 0
  for doc in DOC_PATHS:
    invocations = _extract_invocations(doc.read_text(encoding="utf-8"))
    assert invocations, f"No synthetic-respondent-eval bash examples found in {doc}"
    for tokens in invocations:
      total_found += 1
      assert tokens, f"Missing command in {doc}"
      cmd = tokens[0]
      assert cmd in cli.COMMANDS, f"Unknown command {cmd!r} in {doc}"
      assert cmd in subs, f"Missing subparser for {cmd!r}"
      valid_flags = set(subs[cmd]._option_string_actions)
      for tok in tokens[1:]:
        if tok.startswith("--"):
          flag = tok.split("=", 1)[0]
          assert flag in valid_flags, f"Unknown flag {flag!r} for {cmd!r} in {doc}"
  assert total_found >= 6


def _parse_documented_csv_columns(dict_text: str) -> dict[str, set[str]]:
  cols_by_file: dict[str, set[str]] = {}
  for fname, body in _CSV_SECTION_RE.findall(dict_text):
    if "Same columns as" in body:
      continue
    # Only read the column list up to the first period (before optional/bucket notes).
    header_part = body.split(".", 1)[0]
    cols = set(re.findall(r"`([a-z0-9_]+)`", header_part))
    if cols:
      cols_by_file[fname] = cols
  return cols_by_file


def test_output_csv_dictionary_files_and_columns(tmp_path):
  dict_text = DICT_PATH.read_text(encoding="utf-8")
  mentioned_files = set(_OUT_FILE_RE.findall(dict_text))
  assert mentioned_files, "No output files parsed from output_csv_dictionary.md"
  doc_cols = _parse_documented_csv_columns(dict_text)

  ex = ROOT / "examples"
  out_dir = tmp_path / "eval_sub" / "eval_out"
  fc_dir = tmp_path / "fc_sub" / "fc_out"

  assert cli.main([
      "catalog", "--predictions", str(ex / "predictions.csv"),
      "--profile", str(ex / "profile.csv"), "--out", str(out_dir),
  ]) == 0
  assert cli.main([
      "code", "--predictions", str(ex / "predictions.csv"),
      "--coding_spec", str(ex / "stance_coding.json"),
      "--llm", "examples.offline_llm:make_backend", "--out", str(out_dir),
  ]) == 0
  assert cli.main([
      "lock", "--predictions", str(ex / "predictions.csv"),
      "--profile", str(ex / "profile.csv"),
      "--catalog", str(out_dir / "questions_catalog.csv"),
      "--rq_specs", str(ex / "rq_specs.json"),
      "--coding_spec", str(ex / "stance_coding.json"),
      "--coded_labels", str(out_dir / "coded_labels.csv"),
      "--resamples", "20", "--seed", "0", "--out", str(out_dir),
  ]) == 0

  fc_rq_path = tmp_path / "fc_rq_specs.json"
  fc_rq_path.write_text(
      json.dumps({"specs": [r for r in synth.rq_specs()["specs"] if r["rq_id"] == "rq1"]}),
      encoding="utf-8",
  )
  assert cli.main([
      "lock", "--predictions", str(ex / "predictions.csv"),
      "--profile", str(ex / "profile.csv"),
      "--rq_specs", str(fc_rq_path), "--resamples", "20", "--seed", "0",
      "--out", str(fc_dir),
  ]) == 0
  assert cli.main([
      "forecast", "--predictions", str(ex / "predictions.csv"),
      "--profile", str(ex / "profile.csv"),
      "--rq_specs", str(fc_rq_path), "--llm", "examples.offline_llm:make_backend",
      "--samples", "3", "--out", str(fc_dir),
  ]) == 0
  assert cli.main([
      "score", "--predictions", str(ex / "predictions.csv"),
      "--profile", str(ex / "profile.csv"),
      "--catalog", str(out_dir / "questions_catalog.csv"),
      "--rq_specs", str(ex / "rq_specs.json"),
      "--coding_spec", str(ex / "stance_coding.json"),
      "--coded_labels", str(out_dir / "coded_labels.csv"),
      "--forecast_dir", str(fc_dir),
      "--resamples", "20", "--seed", "0", "--out", str(out_dir),
  ]) == 0

  written_csvs = {p.name: p for p in tmp_path.rglob("*.csv") if p.is_file()}
  written_names = {p.name for p in tmp_path.rglob("*") if p.is_file()}
  missing_files = sorted(mentioned_files - written_names)
  assert not missing_files, f"Files in output_csv_dictionary.md not written: {missing_files}"

  for fname, csv_path in written_csvs.items():
    assert fname in doc_cols, f"Emitted CSV {fname!r} is not documented with columns"
    emitted = set(pd.read_csv(csv_path, nrows=1).columns)
    documented = doc_cols[fname]
    assert emitted == documented, (
        f"Column mismatch for {fname}: emitted-only={sorted(emitted - documented)}, "
        f"doc-only={sorted(documented - emitted)}"
    )

  json_sections = {fname: body for fname, body in _JSON_SECTION_RE.findall(dict_text)}
  assert "forecast_summary.json" in json_sections
  doc_fs_keys = set(re.findall(r"`([a-z0-9_]+)`", json_sections["forecast_summary.json"].split(".", 1)[0]))
  emitted_fs_keys = set(json.loads((fc_dir / "forecast_summary.json").read_text(encoding="utf-8")).keys())
  assert emitted_fs_keys == doc_fs_keys, (
      f"forecast_summary.json key mismatch: emitted-only={sorted(emitted_fs_keys - doc_fs_keys)}, "
      f"doc-only={sorted(doc_fs_keys - emitted_fs_keys)}"
  )
