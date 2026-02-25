"""Timing helper for limiting how often expensive operations run."""

import time


class TimeThrottle:
    """Allow an operation only once per configured interval.

    Why:
    RTSP inference on CPU is expensive. This class caps inference frequency so
    frame display remains responsive while still producing stable counts.
    """

    def __init__(self, interval_sec: float) -> None:
        """Store the minimum delay between allowed calls."""
        self.interval_sec = max(0.0, interval_sec)
        self._last_run = 0.0

    def ready(self) -> bool:
        """Return True only when enough time has passed since last success.

        Why:
        Returning a boolean lets callers decide whether to run inference or
        simply reuse previous detections on intermediate frames.
        """
        now = time.time()
        if now - self._last_run >= self.interval_sec:
            self._last_run = now
            return True
        return False

