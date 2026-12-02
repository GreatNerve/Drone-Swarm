"""Non-blocking Layer 3 worker with double-buffered verified directives."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
import threading
import time

from .heuristic_fallback import decide as heuristic_decide
from .verifier import SAFE_DEFAULTS, verify


@dataclass
class PlannerConfig:
    period_s: float = 1.5
    timeout_s: float = 0.8
    emergency_wind_mps: float = 7.0
    emergency_clearance_m: float = 1.0
    minimum_dwell_s: float = 3.0


class AsyncPlanner:
    """Backend-agnostic planner; the flight loop only reads the latest verified directive."""

    def __init__(self, backend=None, config=None, radius_m=0.18):
        self.backend = backend or heuristic_decide
        self.config = config or PlannerConfig()
        self.radius_m = radius_m
        self.current = SAFE_DEFAULTS
        self.pending = None
        self.last_run = 0.0
        self.last_started = None
        self.last_latency_s = None
        self.time_in_mode_s = 0.0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swarmv2-reasoner")
        self.lock = threading.Lock()
        self.future = None

    def _run(self, digest):
        try:
            return self.backend(digest)
        except Exception as error:  # An external model must never take down the flight loop.
            return {"fault": str(error)}

    def submit(self, digest, emergency=False):
        if self.future is not None and not self.future.done():
            return False
        self.last_started = time.monotonic()
        self.future = self.executor.submit(self._run, digest)
        self.last_run = self.last_started
        self._emergency = emergency
        return True

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        if self.future is None:
            return self.current
        if self.future.done():
            elapsed = now - self.last_started
            try:
                payload = self.future.result()
            except Exception as error:
                payload = {"fault": str(error)}
            self.last_latency_s = elapsed
            gate = verify(payload, self.radius_m, current=self.current,
                          time_in_mode_s=self.time_in_mode_s,
                          minimum_dwell_s=self.config.minimum_dwell_s,
                          emergency=bool(getattr(self, "_emergency", False)))
            with self.lock:
                self.current = gate.directive
            self.future = None
        elif now - self.last_started > self.config.timeout_s:
            with self.lock:
                self.current = SAFE_DEFAULTS
            self.future = None
        self.time_in_mode_s += 0.02
        return self.current

    def maybe_submit(self, digest, now=None, emergency=False):
        now = time.monotonic() if now is None else now
        due = now - self.last_run >= self.config.period_s
        if due or emergency:
            return self.submit(digest, emergency=emergency)
        return False

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
