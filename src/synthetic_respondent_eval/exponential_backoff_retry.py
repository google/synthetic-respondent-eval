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

"""Exponential backoff retry policy and overload exception handling."""

from __future__ import annotations

from collections.abc import Callable
import random
import time
from typing import Any, Union

NON_RETRYABLE_OVERLOAD_SUBSTRINGS: tuple[str, ...] = (
    "OVERLOADED_TOO_MANY_RETRIES_PER_REQUEST",
    "UNABLE_TO_RETRY",
    "PREFILL_QUEUE_OVERLOADED",
    "PREFILL_QUEUE_PREEMPTED",
    "DECODE_PREEMPTED",
)


def is_overload_error(error: Union[str, BaseException]) -> bool:
  """Returns True if error indicates server capacity exhaustion / Extensible Stubs overload."""
  msg = str(error)
  return any(sub in msg for sub in NON_RETRYABLE_OVERLOAD_SUBSTRINGS)


class PermanentRPCError(RuntimeError):
  """Failure that retrying can never repair, such as a missing stub."""


# Exceptions that signal a bug in our code (prompt building, parsing, wiring),
# never a flaky RPC. They are not retried, and callers that turn RPC failures
# into RPC_ERROR drops must re-raise them so a code bug crashes the run instead
# of hiding under --max_item_failure_pct.
PROGRAMMING_ERRORS: tuple[type[BaseException], ...] = (
    TypeError,
    KeyError,
    AttributeError,
    NameError,
    IndexError,
    AssertionError,
    NotImplementedError,
    ImportError,
)


# Overload / preemption retry policy (process-wide; set once by the binary).
# Default 1 attempt = fail fast with PermanentRPCError (the historical policy).
# Live cost-lever runs raise it (run_pipeline --overload_retry_attempts) so a
# shed request is retried after a long backoff instead of dropping a whole
# 20-item page.
_OVERLOAD_RETRY = {"attempts": 1, "initial_delay": 15.0, "max_delay": 120.0}


def set_overload_retry_policy(
    attempts: int, initial_delay: float = 15.0, max_delay: float = 120.0
) -> None:
  """Sets how many times an overload error is attempted (>= 1) and backoff."""
  if attempts < 1:
    raise ValueError(f"overload retry attempts must be >= 1, got {attempts}.")
  _OVERLOAD_RETRY.update(
      attempts=int(attempts),
      initial_delay=float(initial_delay),
      max_delay=float(max_delay),
  )


def retry_call_with_backoff(
    func: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> Any:
  """Executes a callable with randomized exponential backoff on exceptions.

  A PermanentRPCError propagates on the first attempt: retrying a permanently
  unavailable dependency only multiplies the wait. Non-retryable server capacity
  and overload exceptions (such as Extensible Stubs queue overload or
  preemption)
  immediately raise PermanentRPCError without retrying or sleeping.
  PROGRAMMING_ERRORS propagate unchanged on the first attempt. Every other
  exception is treated as transient.

  Args:
    func: The callable to invoke.
    *args: Positional arguments forwarded to func.
    max_attempts: Total attempts including the first. Defaults to 3.
    initial_delay: Seconds to wait after the first failure. Defaults to 1.0.
    max_delay: Ceiling on any single wait, in seconds. Defaults to 5.0.
    sleep_fn: How to wait between attempts. Injected so a test can exercise the
      real attempt budget without spending the real backoff.
    **kwargs: Keyword arguments forwarded to func.

  Returns:
    Whatever func returns on its first successful attempt.

  Raises:
    PermanentRPCError: Immediately, without retrying or sleeping.
  """
  delay = initial_delay
  overload_delay = _OVERLOAD_RETRY["initial_delay"]
  overload_failures = 0
  attempt = 0
  while True:
    attempt += 1
    try:
      return func(*args, **kwargs)
    except PermanentRPCError:
      raise
    except PROGRAMMING_ERRORS:
      raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      if is_overload_error(e):
        overload_failures += 1
        if overload_failures >= _OVERLOAD_RETRY["attempts"]:
          if _OVERLOAD_RETRY["attempts"] > 1:
            raise RuntimeError(str(e)) from e
          raise PermanentRPCError(str(e)) from e
        sleep_fn(
            min(
                overload_delay * random.uniform(0.8, 1.2),
                _OVERLOAD_RETRY["max_delay"],
            )
        )
        overload_delay = min(overload_delay * 2.0, _OVERLOAD_RETRY["max_delay"])
        attempt -= 1  # Overload retries have their own budget.
        continue
      if attempt >= max_attempts:
        raise e
      jitter = random.uniform(0.8, 1.2)
      sleep_time = min(delay * jitter, max_delay)
      sleep_fn(sleep_time)
      delay = min(delay * 2.0, max_delay)
