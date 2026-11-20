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

"""Unit tests for exponential_backoff_retry."""

import unittest

from synthetic_respondent_eval import exponential_backoff_retry


class ExponentialBackoffRetryTest(unittest.TestCase):
  """Tests for retry_call_with_backoff and PermanentRPCError."""

  def test_retry_call_with_backoff(self):
    attempts = [0]

    def flaky_func():
      attempts[0] += 1
      if attempts[0] < 3:
        raise ValueError("Transient error")
      return "SUCCESS"

    result = exponential_backoff_retry.retry_call_with_backoff(
        flaky_func, max_attempts=5, initial_delay=0.01, max_delay=0.05
    )
    self.assertEqual(result, "SUCCESS")
    self.assertEqual(attempts[0], 3)

    # Exceeding budget
    def broken_func():
      raise RuntimeError("Permanent failure")

    with self.assertRaises(RuntimeError):
      exponential_backoff_retry.retry_call_with_backoff(
          broken_func, max_attempts=3, initial_delay=0.01, max_delay=0.05
      )

  def test_retry_call_with_backoff_does_not_retry_permanent_rpc_error(self):
    """Verifies a permanent failure costs one attempt instead of the full budget."""
    attempts = []
    slept_for = []

    def missing_stub_func():
      attempts.append(1)
      raise exponential_backoff_retry.PermanentRPCError(
          "GenerateContent stub is unavailable, so no persona response can be"
          " generated."
      )

    with self.assertRaises(exponential_backoff_retry.PermanentRPCError) as ctx:
      exponential_backoff_retry.retry_call_with_backoff(
          missing_stub_func, sleep_fn=slept_for.append
      )

    self.assertEqual(len(attempts), 1)
    self.assertEqual(slept_for, [])
    self.assertIn("GenerateContent stub is unavailable", str(ctx.exception))

  def test_retry_call_with_backoff_fails_fast_on_overload_errors(self):
    """Verifies overload/preemption errors raise PermanentRPCError on 1st attempt without sleeping."""
    for error_msg in [
        "Extensible Stubs failed: OVERLOADED_TOO_MANY_RETRIES_PER_REQUEST",
        "Extensible Stubs queue preemption: DECODE_PREEMPTED",
        "UNABLE_TO_RETRY after 3 attempts",
        "RPC error: PREFILL_QUEUE_OVERLOADED",
        "PREFILL_QUEUE_PREEMPTED in communal gateway",
    ]:
      attempts = []
      slept_for = []

      def overloaded_func():
        attempts.append(1)
        raise RuntimeError(error_msg)

      with self.assertRaises(
          exponential_backoff_retry.PermanentRPCError
      ) as ctx:
        exponential_backoff_retry.retry_call_with_backoff(
            overloaded_func, sleep_fn=slept_for.append
        )

      self.assertEqual(len(attempts), 1, f"Failed for {error_msg}")
      self.assertEqual(slept_for, [], f"Slept for {error_msg}")
      self.assertIn(error_msg, str(ctx.exception))

  def test_programming_errors_are_never_retried(self):
    """Regression: a TypeError in our code was retried as if transient."""
    calls = []

    def buggy():
      calls.append(1)
      raise TypeError("bad call signature")

    with self.assertRaises(TypeError):
      exponential_backoff_retry.retry_call_with_backoff(
          buggy, max_attempts=5, sleep_fn=lambda _: None
      )
    self.assertEqual(len(calls), 1)

  def test_overload_retry_policy_is_opt_in(self):
    calls, sleeps = [], []

    def overloaded_then_ok():
      calls.append(1)
      if len(calls) < 3:
        raise RuntimeError("PREFILL_QUEUE_OVERLOADED")
      return "ok"

    # Default: fail fast on the first overload.
    with self.assertRaises(exponential_backoff_retry.PermanentRPCError):
      exponential_backoff_retry.retry_call_with_backoff(
          overloaded_then_ok, sleep_fn=sleeps.append
      )
    calls.clear()
    exponential_backoff_retry.set_overload_retry_policy(4, initial_delay=10.0)
    try:
      self.assertEqual(
          exponential_backoff_retry.retry_call_with_backoff(
              overloaded_then_ok, max_attempts=1, sleep_fn=sleeps.append
          ),
          "ok",
      )
    finally:
      exponential_backoff_retry.set_overload_retry_policy(1)
    self.assertEqual(len(calls), 3)
    self.assertEqual(len(sleeps), 2)
    self.assertGreaterEqual(sleeps[1], sleeps[0])

    # Exhausting an opt-in (>1) overload budget raises RuntimeError rather than
    # PermanentRPCError so callers with failure budgets count the dropped item.
    always_overloaded_calls = []

    def always_overloaded():
      always_overloaded_calls.append(1)
      raise RuntimeError("PREFILL_QUEUE_OVERLOADED")

    exponential_backoff_retry.set_overload_retry_policy(3, initial_delay=5.0)
    try:
      with self.assertRaises(RuntimeError) as ctx:
        exponential_backoff_retry.retry_call_with_backoff(
            always_overloaded, max_attempts=1, sleep_fn=lambda _: None
        )
      self.assertNotIsInstance(
          ctx.exception, exponential_backoff_retry.PermanentRPCError
      )
    finally:
      exponential_backoff_retry.set_overload_retry_policy(1)
    self.assertEqual(len(always_overloaded_calls), 3)


if __name__ == "__main__":
  unittest.main()
