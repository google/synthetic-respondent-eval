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
"""Fails if tracked files contain internal-looking references or data files.

Run from the repository root: `python3 tools/check_leaks.py .`
Keeps the public repository free of private links, hostnames, and raw survey
data. Patterns are deliberately generic; maintainers may run extra private
checks before pushing.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

PATTERNS = (
    r"\bgoogle3\b",
    r"googleplex\.com",
    r"\.corp\.google\.com",
    r"\bgo/[a-z0-9][a-z0-9_-]{2,}",
    r"\bb/\d{6,}",
    r"\bcl/\d{6,}",
    r"/cns/",
    r"[a-z0-9._%+-]+@google\.com",
    r"\.c\.googlers\.com\b",
    r"/google/src/(?:cloud|files)/",
    r"\binternal[- ]only\b",
    r"\bconfidential\b",
)
DATA_SUFFIXES = (".parquet", ".xlsx", ".xls", ".sav", ".feather", ".pkl")
MAX_TEXT_DATA_BYTES = 20_000  # .csv/.jsonl/.tsv/.json/.ndjson files above this are rejected
SELF = pathlib.Path(__file__).resolve()


def tracked_files(root: pathlib.Path) -> list[pathlib.Path]:
  out = subprocess.run(
      ["git", "ls-files", "-co", "--exclude-standard", "-z"],
      cwd=root, capture_output=True, text=True, check=True,
  ).stdout
  return [root / f for f in out.split("\0") if f and (root / f).is_file()]


def unpublished_commit_messages(root: pathlib.Path) -> str:
  """Messages of commits not yet on the remote default branch ('' if unknown)."""
  for base in ("origin/main", "origin/master"):
    probe = subprocess.run(["git", "rev-parse", "--verify", "--quiet", base],
                           cwd=root, capture_output=True, text=True)
    if probe.returncode == 0:
      return subprocess.run(["git", "log", "--format=%B", f"{base}..HEAD"],
                            cwd=root, capture_output=True, text=True).stdout
  print("warning: neither origin/main nor origin/master found; skipping commit message scan",
        file=sys.stderr)
  return ""


def main(root_arg: str) -> int:
  root = pathlib.Path(root_arg).resolve()
  regexes = [re.compile(p, re.IGNORECASE) for p in PATTERNS]
  problems = []
  for path in tracked_files(root):
    rel = path.relative_to(root)
    if path.suffix.lower() in DATA_SUFFIXES:
      problems.append(f"{rel}: binary data files are not allowed")
      continue
    is_text_data = path.suffix.lower() in (".csv", ".tsv", ".jsonl", ".json", ".ndjson")
    if is_text_data and path.stat().st_size > MAX_TEXT_DATA_BYTES:
      problems.append(f"{rel}: data file larger than {MAX_TEXT_DATA_BYTES} bytes")
    if path.resolve() == SELF or path.suffix.lower() == ".png":
      continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    for rx in regexes:
      m = rx.search(text)
      if m:
        problems.append(f"{rel}: matched {m.group(0)!r}")
  messages = unpublished_commit_messages(root)
  for rx in regexes:
    m = rx.search(messages)
    if m:
      problems.append(f"unpublished commit message: matched {m.group(0)!r}")
  for p in problems:
    print(p)
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
