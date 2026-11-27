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
"""End-to-end test that the README quickstart block runs in a clean repo copy."""

from __future__ import annotations

import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
_QS_RE = re.compile(
    r"<!--\s*quickstart:start\s*-->\s*```bash\n(.*?)```\s*<!--\s*quickstart:end\s*-->",
    re.DOTALL,
)


def test_readme_quickstart_runs_end_to_end(tmp_path):
  text = README.read_text(encoding="utf-8")
  match = _QS_RE.search(text)
  assert match, "README.md is missing <!-- quickstart:start --> ... <!-- quickstart:end -->"
  script = match.group(1)

  repo_copy = tmp_path / "repo"
  shutil.copytree(ROOT / "examples", repo_copy / "examples")
  shutil.copytree(ROOT / "src", repo_copy / "src")

  # Ensure `synthetic-respondent-eval` resolves to this repo's CLI even if not installed globally.
  bin_dir = tmp_path / "bin"
  bin_dir.mkdir()
  shim = bin_dir / "synthetic-respondent-eval"
  shim.write_text(
      "#!/usr/bin/env bash\n"
      f"PYTHONPATH=\"src:${{PYTHONPATH:-.}}\" exec {shlex.quote(sys.executable)} -m synthetic_respondent_eval.cli \"$@\"\n",
      encoding="utf-8",
  )
  shim.chmod(0o755)

  env = os.environ.copy()
  env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"

  proc = subprocess.run(
      ["bash", "-euo", "pipefail", "-c", script],
      cwd=repo_copy, env=env, capture_output=True, text=True, check=False,
  )
  assert proc.returncode == 0, f"Quickstart failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

  scorecard = (repo_copy / "eval_out" / "run1" / "scorecard.md").read_text(encoding="utf-8")
  assert "decision_raw_parity" in scorecard
  assert re.search(r"crowd_fidelity\s*\|\s*[^|]+\|\s*[^|]+\|\s*-?\d+\.\d+%", scorecard), scorecard
  assert ("forecast_crowd_fidelity" in scorecard or "forecast_raw_parity" in scorecard), scorecard
