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
"""Local filesystem I/O helpers (drop-in replacement for internal file APIs)."""

from __future__ import annotations

import glob as _glob
import os
import pathlib
import shutil
from typing import IO, Any


def Open(path: str | os.PathLike[str], mode: str = "r", **kwargs: Any) -> IO[Any]:
  """Opens a local file path."""
  if "b" not in mode and "encoding" not in kwargs:
    kwargs["encoding"] = "utf-8"
  return open(path, mode, **kwargs)


def Exists(path: str | os.PathLike[str]) -> bool:
  """Returns whether a path exists."""
  return os.path.exists(path)


def MakeDirs(path: str | os.PathLike[str]) -> None:
  """Creates directories recursively if they do not already exist."""
  os.makedirs(path, exist_ok=True)


def Glob(pattern: str) -> list[str]:
  """Returns sorted paths matching a glob pattern."""
  return sorted(_glob.glob(pattern))


def ListDir(path: str | os.PathLike[str]) -> list[str]:
  """Lists directory entries."""
  return sorted(os.listdir(path))


def IsDirectory(path: str | os.PathLike[str]) -> bool:
  """Returns whether path is a directory."""
  return os.path.isdir(path)


def Copy(src: str | os.PathLike[str], dst: str | os.PathLike[str], overwrite: bool = False) -> None:
  """Copies a file from src to dst."""
  if not overwrite and os.path.exists(dst):
    raise FileExistsError(f"Destination already exists: {dst}")
  shutil.copy2(src, dst)


def Remove(path: str | os.PathLike[str]) -> None:
  """Removes a file."""
  os.remove(path)


def DeleteRecursively(path: str | os.PathLike[str]) -> None:
  """Removes a directory tree."""
  shutil.rmtree(path)


def Stat(path: str | os.PathLike[str]) -> os.stat_result:
  """Returns os.stat for path."""
  return os.stat(path)


def ReadFileToString(path: str | os.PathLike[str]) -> str:
  """Reads a UTF-8 text file into a string."""
  return pathlib.Path(path).read_text(encoding="utf-8")


def WriteStringToFile(path: str | os.PathLike[str], content: str) -> None:
  """Writes a UTF-8 string to a file."""
  p = pathlib.Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(content, encoding="utf-8")


GFile = Open


def Rename(src: str | os.PathLike[str], dst: str | os.PathLike[str], overwrite: bool = False) -> None:
  """Renames src to dst."""
  if not overwrite and os.path.exists(dst):
    raise FileExistsError(f"Destination already exists: {dst}")
  os.replace(src, dst)
