"""Thread-safe rolling request budget for external API attempts."""

import threading
import time
from collections import deque
from collections.abc import Callable


class RequestBudgetAborted(RuntimeError):
    """Raised when further API attempts are forbidden."""


class RequestBudget:
    """Limit API attempts within a rolling time window.

    Every successful acquire reserves one request attempt.
    This component is independent of the Gemini SDK.
    """

    def __init__(
        self,
        max_requests: int = 8,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be positive.")

        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()
        self._aborted = False
        self._attempts = 0

    @property
    def attempts(self) -> int:
        with self._lock:
            return self._attempts

    @property
    def aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def abort(self) -> None:
        """Prevent subsequent API attempt reservations."""
        with self._lock:
            self._aborted = True

    def acquire(self) -> None:
        """Wait for capacity and reserve exactly one API attempt.

        The lock is deliberately held while waiting to prevent
        concurrent callers from exceeding the shared budget.
        This limiter is intended for synchronous experiments.
        """
        with self._lock:
            if self._aborted:
                raise RequestBudgetAborted(
                    "API request budget has been aborted."
                )

            while True:
                now = self._clock()

                while (
                    self._timestamps
                    and now - self._timestamps[0]
                    >= self.window_seconds
                ):
                    self._timestamps.popleft()

                if len(self._timestamps) < self.max_requests:
                    self._timestamps.append(now)
                    self._attempts += 1
                    return

                delay = max(
                    0.0,
                    self.window_seconds
                    - (now - self._timestamps[0]),
                )

                if delay > 0:
                    self._sleep(delay)
