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

"""Unit tests for item_accuracy_metrics."""

import unittest
from synthetic_respondent_eval import item_accuracy_metrics


class ItemAccuracyMetricsTest(unittest.TestCase):
  """Tests for item_accuracy_metrics."""

  def test_compute_individual_accuracy_likert(self):
    # Standard 1-to-7 scale (from Mirrors paper and bug description)
    # Range = 7 - 1 = 6; human = 5, twin = 6 -> 1 - 1/6 = 0.8333...
    acc_1_7 = item_accuracy_metrics.compute_individual_accuracy_likert(
        5.0, 6.0, scale_min=1.0, scale_max=7.0
    )
    self.assertIsNotNone(acc_1_7)
    assert acc_1_7 is not None
    self.assertAlmostEqual(acc_1_7, 1.0 - (1.0 / 6.0), places=4)

    # Standard 1-to-5 scale: identical ratings -> 1.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            4.0, 4.0, scale_min=1.0, scale_max=5.0
        ),
        1.0,
    )

    # Maximum deviation on 1-to-5 scale: 1 vs 5 -> 0.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            1.0, 5.0, scale_min=1.0, scale_max=5.0
        ),
        0.0,
    )

    # Partial deviation on 1-to-5 scale: 2 vs 4 -> 1 - 2/4 = 0.5
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            2.0, 4.0, scale_min=1.0, scale_max=5.0
        ),
        0.5,
    )

    # Inverted scale min and max handles cleanly
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            2.0, 4.0, scale_min=5.0, scale_max=1.0
        ),
        0.5,
    )

    # Identical scale bounds
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            3.0, 3.0, scale_min=3.0, scale_max=3.0
        ),
        1.0,
    )
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            3.0, 4.0, scale_min=3.0, scale_max=3.0
        ),
        0.0,
    )

    # Missing or NaN ratings return None
    self.assertIsNone(
        item_accuracy_metrics.compute_individual_accuracy_likert(None, 4.0)
    )
    self.assertIsNone(
        item_accuracy_metrics.compute_individual_accuracy_likert(4.0, None)
    )
    self.assertIsNone(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            float("nan"), 4.0
        )
    )

    # Missing or None scale bounds default cleanly to 1.0 - 5.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            4.0, 5.0, scale_min=None, scale_max=None
        ),
        0.75,
    )
    # String scale bounds handled cleanly
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_likert(
            4.0, 5.0, scale_min="1.0", scale_max="5.0"
        ),
        0.75,
    )

  def test_compute_individual_accuracy_multiselect(self):
    # Example from Inna Tsirlin & bug description:
    # DT chose options {1, 2, 3}, human chose {1, 4, 5}, total options = 5.
    # Directed mismatch: |DT \ Human| = |{2, 3}| = 2.
    # Accuracy = 1 - 2/5 = 0.60 (60%).
    acc_directed = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options={"1", "4", "5"},
            twin_options={"1", "2", "3"},
            total_options=5,
            use_symmetric_difference=False,
        )
    )
    self.assertIsNotNone(acc_directed)
    assert acc_directed is not None
    self.assertAlmostEqual(acc_directed, 0.60, places=4)

    # Symmetric difference on the same:
    # |DT Δ Human| = |{2, 3, 4, 5}| = 4 -> 1 - 4/5 = 0.20
    acc_symm = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options={"1", "4", "5"},
        twin_options={"1", "2", "3"},
        total_options=5,
        use_symmetric_difference=True,
    )
    self.assertIsNotNone(acc_symm)
    assert acc_symm is not None
    self.assertAlmostEqual(acc_symm, 0.20, places=4)

    # Perfect match: DT {1, 4, 5} vs Human {1, 4, 5} -> 1.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options={"1", "4", "5"},
            twin_options={"1", "4", "5"},
            total_options=5,
        ),
        1.0,
    )

    # DT selects nothing: |{} \ {1, 4}| = 0 -> directed accuracy = 1.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options={"1", "4"},
            twin_options=set(),
            total_options=5,
            use_symmetric_difference=False,
        ),
        1.0,
    )

    # Both select nothing: 1.0
    self.assertEqual(
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options=set(),
            twin_options=set(),
            total_options=5,
        ),
        1.0,
    )

    # String input support (JSON array strings, comma-separated, semicolon)
    acc_str = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options='["Option A", "Option B"]',
        twin_options="Option A, Option C",
        total_options=4,
    )
    self.assertIsNotNone(acc_str)
    assert acc_str is not None
    self.assertAlmostEqual(acc_str, 0.50, places=4)

    # Single-quoted python list string representation support
    acc_single_quote = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options="['Option A', 'Option B']",
            twin_options="['Option A', 'Option C']",
            total_options=4,
        )
    )
    self.assertIsNotNone(acc_single_quote)
    assert acc_single_quote is not None
    self.assertAlmostEqual(acc_single_quote, 0.50, places=4)

    # Prefix-only labels preserve option identification (e.g. 1., 2., [A], (B))
    acc_prefix_labels = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options="1., 4., 5.",
            twin_options="1., 2., 3.",
            total_options=5,
        )
    )
    self.assertIsNotNone(acc_prefix_labels)
    assert acc_prefix_labels is not None
    self.assertAlmostEqual(acc_prefix_labels, 0.20, places=4)

    acc_bracket_labels = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options="(1), (2)",
            twin_options="[1], [2]",
            total_options=4,
        )
    )
    self.assertEqual(acc_bracket_labels, 1.0)

    # Canonical option matching via all_options
    all_candidates = [
        "Fast Shipping",
        "Low Price",
        "Great Support",
        "Free Gift",
    ]
    acc_canonical = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options="Fast Shipping, Great Support",
            twin_options="1, 3",
            all_options=all_candidates,
        )
    )
    self.assertEqual(acc_canonical, 1.0)

    acc_canonical_partial = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options="Fast Shipping, Great Support",
        twin_options="1, 2",  # Fast shipping (1) and Low price (2 - ungrounded)
        all_options=all_candidates,
    )
    # Total = 4, symmetric mismatch = 2 -> 1 - 2/4 = 0.50
    self.assertIsNotNone(acc_canonical_partial)
    assert acc_canonical_partial is not None
    self.assertAlmostEqual(acc_canonical_partial, 0.50, places=4)

    # Default symmetric difference penalizes empty or partial subset predictions
    acc_subset = item_accuracy_metrics.compute_individual_accuracy_multiselect(
        human_options=["Fast Shipping", "Low Price", "Great Support"],
        twin_options=["Fast Shipping"],
        all_options=all_candidates,
    )
    self.assertIsNotNone(acc_subset)
    assert acc_subset is not None
    self.assertAlmostEqual(acc_subset, 0.50, places=4)

    acc_empty_pred = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options=["Fast Shipping", "Low Price"],
            twin_options=[],
            all_options=all_candidates,
        )
    )
    self.assertIsNotNone(acc_empty_pred)
    assert acc_empty_pred is not None
    self.assertAlmostEqual(acc_empty_pred, 0.50, places=4)

    # Inferred total options when total_options is omitted
    acc_inferred = (
        item_accuracy_metrics.compute_individual_accuracy_multiselect(
            human_options=["Feature 1", "Feature 2"],
            twin_options=["Feature 1", "Feature 3"],
        )
    )
    # Union K = 3, symmetric mismatch = 2 -> 1 - 2/3 = 1/3
    self.assertIsNotNone(acc_inferred)
    assert acc_inferred is not None
    self.assertAlmostEqual(acc_inferred, 1.0 / 3.0, places=4)

  def test_compute_item_individual_accuracy(self):
    # Likert item
    acc_likert = item_accuracy_metrics.compute_item_individual_accuracy(
        data_description="Rate tool on a 1-7 scale",
        data_type="SURVEY",
        ground_truth_point="5",
        predicted_response_text="6",
        ground_truth_numeric=5.0,
        predicted_numeric=6.0,
    )
    self.assertIsNotNone(acc_likert)
    assert acc_likert is not None
    self.assertAlmostEqual(acc_likert, 1.0 - (1.0 / 6.0), places=4)

    # Multi-select item with letter choices
    acc_multi = item_accuracy_metrics.compute_item_individual_accuracy(
        data_description=(
            "Which features do you use? Select all that apply. The choices"
            " were: A, B, C, D, E"
        ),
        data_type="SURVEY",
        ground_truth_point="A, B, C",
        predicted_response_text='["A", "D"]',
    )
    # Total options = 5; symmetric mismatch = 3 -> 1 - 3/5 = 0.40
    self.assertIsNotNone(acc_multi)
    assert acc_multi is not None
    self.assertAlmostEqual(acc_multi, 0.40, places=4)

    # Multi-select with candidate label matching (e.g. twin outputs '["1", "3"]')
    acc_multi_canonical = item_accuracy_metrics.compute_item_individual_accuracy(
        data_description=(
            "Which benefits do you use? Options: 1. Medical, 2. Dental, 3."
            " Vision, 4. 401k. Pick all that apply."
        ),
        data_type="SURVEY",
        ground_truth_point="Medical, Vision",
        predicted_response_text='["1", "3"]',
    )
    self.assertEqual(acc_multi_canonical, 1.0)

    # Qualitative item returns None
    self.assertIsNone(
        item_accuracy_metrics.compute_item_individual_accuracy(
            data_description="Tell me about your business.",
            data_type="INTERVIEW",
            ground_truth_point="We sell ceramics.",
            predicted_response_text="We make pottery.",
        )
    )

  def test_compute_cosine_similarity(self):
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    cos1 = item_accuracy_metrics.compute_cosine_similarity(v1, v2)
    self.assertIsNotNone(cos1)
    assert cos1 is not None
    self.assertAlmostEqual(cos1, 1.0, places=5)

    v3 = [0.0, 1.0, 0.0]
    cos2 = item_accuracy_metrics.compute_cosine_similarity(v1, v3)
    self.assertIsNotNone(cos2)
    assert cos2 is not None
    self.assertAlmostEqual(cos2, 0.0, places=5)

    v4 = [-1.0, 0.0, 0.0]
    cos3 = item_accuracy_metrics.compute_cosine_similarity(v1, v4)
    self.assertIsNotNone(cos3)
    assert cos3 is not None
    self.assertAlmostEqual(cos3, -1.0, places=5)

    # Zero vector
    self.assertIsNone(
        item_accuracy_metrics.compute_cosine_similarity([0, 0], [1, 2])
    )

  def test_compute_categorical_exact_match(self):
    """Verifies compute_categorical_exact_match normalization and scoring."""
    self.assertEqual(
        item_accuracy_metrics.compute_categorical_exact_match(
            "1. Laptop", "Laptop"
        ),
        1.0,
    )
    self.assertEqual(
        item_accuracy_metrics.compute_categorical_exact_match(
            "Desktop", "Laptop"
        ),
        0.0,
    )
    opts = ["1. Laptop", "2. Desktop", "3. Mobile"]
    self.assertEqual(
        item_accuracy_metrics.compute_categorical_exact_match(
            "1", "Laptop", options=opts
        ),
        1.0,
    )
    self.assertEqual(
        item_accuracy_metrics.compute_categorical_exact_match(
            "2", "Laptop", options=opts
        ),
        0.0,
    )
    self.assertIsNone(
        item_accuracy_metrics.compute_categorical_exact_match("", "Laptop")
    )
    self.assertIsNone(
        item_accuracy_metrics.compute_categorical_exact_match("Laptop", "")
    )


if __name__ == "__main__":
  unittest.main()
