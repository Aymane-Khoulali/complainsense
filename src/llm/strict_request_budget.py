"""Rolling rate limit with a hard lifetime request-attempt cap.

The total cap does not reset when the rolling window expires.
This controls application-level Gemini attempts.
"""

import threading

from src.llm.request_budget import (
    RequestBudget,
    RequestBudgetAborted,
)


class StrictRequestBudget(RequestBudget):
    """Enforce rolling and lifetime request limits."""

    def __init__(
        self,
        *,
        max_total_attempts: int,
        max_requests: int = 8,
        window_seconds: float = 60.0,
    ) -> None:
        if (
            isinstance(max_total_attempts, bool)
            or not isinstance(max_total_attempts, int)
            or max_total_attempts < 1
        ):
            raise ValueError(
                "max_total_attempts must be a positive integer."
            )

        super().__init__(
            max_requests=max_requests,
            window_seconds=window_seconds,
        )

        self.max_total_attempts = max_total_attempts
        self._total_cap_lock = threading.Lock()

    @property
    def remaining_attempts(self) -> int:
        return max(
            0,
            self.max_total_attempts - self.attempts,
        )

    def acquire(self) -> None:
        """Reserve one attempt or permanently abort at the cap."""

        with self._total_cap_lock:
            if self.attempts >= self.max_total_attempts:
                self.abort()
                raise RequestBudgetAborted(
                    "Lifetime Gemini request cap reached."
                )

            super().acquire()
