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

"""Intraclass Correlation Coefficient (ICC(A,1)) absolute agreement metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np


def compute_icc_a1(
    ratings_matrix: np.ndarray,
) -> Optional[float]:
  """Computes Shrout & Fleiss / McGraw & Wong ICC(A,1) for 2 raters (Human vs Twin)."""
  valid_mask = ~np.isnan(ratings_matrix).any(axis=1)
  matrix = ratings_matrix[valid_mask]
  n = matrix.shape[0]
  k = matrix.shape[1]

  if n < 2 or k != 2:
    return None

  grand_mean = np.mean(matrix)
  row_means = np.mean(matrix, axis=1)
  col_means = np.mean(matrix, axis=0)

  ss_tot = np.sum((matrix - grand_mean) ** 2)
  ss_row = k * np.sum((row_means - grand_mean) ** 2)
  ss_col = n * np.sum((col_means - grand_mean) ** 2)
  ss_err = ss_tot - ss_row - ss_col

  df_row = n - 1
  df_col = k - 1
  df_err = (n - 1) * (k - 1)

  if df_err == 0:
    return None

  ms_row = ss_row / df_row
  ms_col = ss_col / df_col
  ms_err = max(ss_err / df_err, 0.0)

  denom = ms_row + (k - 1) * ms_err + (k / n) * (ms_col - ms_err)
  if denom <= 1e-12:
    if np.allclose(matrix[:, 0], matrix[:, 1]):
      return 1.0
    return 0.0

  icc = (ms_row - ms_err) / denom
  return float(np.clip(icc, -1.0, 1.0))
