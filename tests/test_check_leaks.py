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
"""tools/check_leaks.py catches leaks in files and unpublished commit messages."""

import importlib.util
import pathlib
import subprocess

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_leaks.py"
GO = "go" + "/"  # built at runtime so this file does not trip the scanner


def _load():
  spec = importlib.util.spec_from_file_location("check_leaks", TOOL)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _git(repo, *args):
  subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                 env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
                      "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org",
                      "HOME": str(repo), "PATH": "/usr/bin:/bin"})


def test_flags_file_content_and_spaces_in_names(tmp_path):
  _git(tmp_path, "init", "-q")
  (tmp_path / "a file.md").write_text(f"see {GO}some-internal-page for details\n")
  assert _load().main(str(tmp_path)) == 1


def test_flags_unpublished_commit_message_only(tmp_path):
  _git(tmp_path, "init", "-q", "-b", "main")
  (tmp_path / "ok.txt").write_text("clean\n")
  _git(tmp_path, "add", "-A")
  _git(tmp_path, "commit", "-q", "-m", f"published: see {GO}old-link")
  _git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
  mod = _load()
  assert mod.main(str(tmp_path)) == 0  # already published history is not re-flagged
  (tmp_path / "ok.txt").write_text("still clean\n")
  _git(tmp_path, "commit", "-q", "-am", f"new work, details at {GO}new-link")
  assert mod.main(str(tmp_path)) == 1
