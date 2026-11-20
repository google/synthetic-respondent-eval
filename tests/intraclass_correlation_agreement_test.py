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

"""Unit tests for intraclass_correlation_agreement."""

import unittest
import numpy as np
from synthetic_respondent_eval import intraclass_correlation_agreement


class IntraclassCorrelationAgreementTest(unittest.TestCase):
  """Tests for intraclass_correlation_agreement."""

  def test_compute_icc_a1(self):
    # Perfect agreement
    perfect_mat = np.array(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]
    )
    icc_perf = intraclass_correlation_agreement.compute_icc_a1(perfect_mat)
    self.assertIsNotNone(icc_perf)
    assert icc_perf is not None
    self.assertAlmostEqual(icc_perf, 1.0, places=4)

    # Constant ratings
    const_mat = np.array([[3.0, 3.0], [3.0, 3.0], [3.0, 3.0]])
    self.assertEqual(
        intraclass_correlation_agreement.compute_icc_a1(const_mat), 1.0
    )

    # High agreement with minor variance
    high_mat = np.array(
        [[1.0, 1.2], [2.0, 2.1], [3.0, 2.9], [4.0, 4.0], [5.0, 4.8]]
    )
    icc_high = intraclass_correlation_agreement.compute_icc_a1(high_mat)
    self.assertIsNotNone(icc_high)
    assert icc_high is not None
    self.assertGreater(icc_high, 0.90)

    # Insufficient targets (n < 2)
    single_mat = np.array([[4.0, 4.0]])
    self.assertIsNone(
        intraclass_correlation_agreement.compute_icc_a1(single_mat)
    )


if __name__ == "__main__":
  unittest.main()
