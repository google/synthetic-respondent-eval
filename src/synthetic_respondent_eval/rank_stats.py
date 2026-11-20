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

"""Small rank statistics shared by the RQ-level evaluation modules."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def kendall_tau(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> float:
  """Kendall tau-b between two equal-length sequences (no scipy).

  Args:
    a: First sequence of values.
    b: Second sequence of values.

  Returns:
    tau-b in [-1, 1]; NaN when the lengths differ, fewer than two pairs exist
    or either side is constant.
  """
  xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
  n = len(xa)
  if n != len(xb) or n < 2:
    return float("nan")
  concordant = discordant = ties_a = ties_b = 0
  for i in range(n):
    for j in range(i + 1, n):
      da, db = np.sign(xa[i] - xa[j]), np.sign(xb[i] - xb[j])
      if da == 0 and db == 0:
        continue
      if da == 0:
        ties_a += 1
      elif db == 0:
        ties_b += 1
      elif da == db:
        concordant += 1
      else:
        discordant += 1
  denom = np.sqrt(
      (concordant + discordant + ties_a) * (concordant + discordant + ties_b)
  )
  return (
      float("nan") if denom == 0 else float((concordant - discordant) / denom)
  )
