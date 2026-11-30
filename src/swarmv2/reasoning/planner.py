"""Asynchronous Layer 3 planner: a non-blocking update() the 50 Hz loop can call every step.

update() only compares cheap signals and, when a periodic or event trigger fires, builds the digest and starts
the backend in a daemon thread (or inline with sync=True for deterministic benchmarks). Results older than
timeout_s are discarded as a timeout fault. Layer 2 reads `directive`, always the latest verified one.
"""
import json
import threading
import time
from collections import deque

from swarmv2.reasoning.heuristic_fallback import plan as heuristic_plan
from swarmv2.reasoning.verifier import Verifier

EVENT_THRESHOLDS = {"width_m": 6.0, "wind_mps": 6.0, "heading_deg": 35.0, "rmse_m": 0.6}


def detect_events(signals, previous):
    """signals: {"width_ahead_m", "wind_speed_mps", "heading_change_deg", "slot_rmse_m"} (any subset)."""
    th, events = EVENT_THRESHOLDS, []
    width, wind = signals.get("width_ahead_m"), signals.get("wind_speed_mps")
    if width is not None and width < th["width_m"] and (previous.get("width_ahead_m") or 1e9) >= th["width_m"]:
        events.append("canyon_bottleneck")
    if wind is not None and wind > th["wind_mps"] and (previous.get("wind_speed_mps") or 0.0) <= th["wind_mps"]:
        events.append("wind_spike")
    if abs(signals.get("heading_change_deg") or 0.0) > th["heading_deg"]:
        events.append("heading_change")
    rmse = signals.get("slot_rmse_m")
    if rmse is not None and rmse > th["rmse_m"] and (previous.get("slot_rmse_m") or 0.0) <= th["rmse_m"]:
        events.append("rmse_spike")
    return events


class AsyncPlanner:
    def __init__(self, backend=None, verifier=None, period_s=1.5, timeout_s=2.0, sync=False, min_gap_s=0.25,
                 clock=time.monotonic):
        """backend: callable digest -> dict or JSON string (default: the heuristic planner)."""
        self.backend = backend or heuristic_plan
        self.verifier = verifier or Verifier()
        self.period_s, self.timeout_s, self.sync, self.min_gap_s, self.clock = period_s, timeout_s, sync, min_gap_s, clock
        self.memory = deque(maxlen=3)
        self.history = []  # (t, trigger, directive) for the viewer's reasoning trace
        self.directive = self.verifier.default()
        self._lock = threading.Lock()
        self._pending = None  # (request id, started wall time, sim t, trigger)
        self._next_id = 0
        self._last_t = -1e9
        self._last_signals = {}
        self.stats = {"requests": 0, "completed": 0, "timeouts": 0, "faults": 0, "events": 0, "max_update_ms": 0.0}

    def _trigger(self, t, signals):
        events = detect_events(signals, self._last_signals) if signals else []
        self._last_signals = dict(signals or {})
        if events and t - self._last_t >= self.min_gap_s:
            self.stats["events"] += 1
            return "event:" + "+".join(events)
        if self._last_t < -1e8 or t - self._last_t >= self.directive["replan_trigger_sec"]:
            return "periodic"
        return None

    def update(self, t, make_digest, signals=None):
        """Non-blocking. make_digest: dict or zero-argument callable (called only when a request starts)."""
        start = time.perf_counter()
        with self._lock:
            pending = self._pending
            if pending and self.clock() - pending[1] > self.timeout_s:
                self._pending = None
                self.stats["timeouts"] += 1
                self._install(*self.verifier.verify(None, t), t, pending[3])
                pending = None
        trigger = self._trigger(t, signals)
        if trigger and pending is None:
            digest = make_digest() if callable(make_digest) else dict(make_digest)
            digest["memory"] = list(self.memory)
            self._last_t = t
            self._start(digest, t, trigger)
        self.stats["max_update_ms"] = max(self.stats["max_update_ms"], (time.perf_counter() - start) * 1e3)
        return self.directive

    def _start(self, digest, t, trigger):
        self.stats["requests"] += 1
        self._next_id += 1
        request_id = self._next_id
        with self._lock:
            self._pending = (request_id, self.clock(), t, trigger)
        if self.sync:
            self._run(request_id, digest, t, trigger)
        else:
            threading.Thread(target=self._run, args=(request_id, digest, t, trigger), daemon=True).start()

    def _run(self, request_id, digest, t, trigger):
        try:
            raw = self.backend(digest)
        except Exception as error:  # backend failure of any kind: log and hold STEADY defaults
            self.verifier.fault("backend", f"{type(error).__name__}: {error}", t)
            raw = None
            result = (self.verifier.default(), False)
        else:
            result = self.verifier.verify(raw, t)
        with self._lock:
            if self._pending is None or self._pending[0] != request_id:
                return  # timed out and already replaced
            self._pending = None
            self.stats["completed"] += 1
            self._install(*result, t, trigger)

    def _install(self, directive, ok, t, trigger):
        if not ok:
            self.stats["faults"] += 1
        self.directive = directive  # atomic reference swap
        self.memory.append({"t": round(t, 2), "trigger": trigger, "valid": ok, **{
            k: directive[k] for k in ("flight_mode", "agility_alpha", "formation_preset", "cruise_speed_cap_mps")}})
        self.history.append({"t": t, "trigger": trigger, "valid": ok, "directive": directive})

    def trace(self, n=5):
        """Most recent decisions as JSON-ready dicts (the viewer's reasoning panel)."""
        return json.loads(json.dumps(self.history[-n:]))

    @property
    def faults(self):
        return self.verifier.faults
