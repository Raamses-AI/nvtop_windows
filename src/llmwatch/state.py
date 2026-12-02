"""Time-series state: history, activity tracking and alerts.

Alerts use hysteresis (separate on/off thresholds) so a GPU parked next to the
threshold does not strobe red/green every frame, and the flash phase is driven
by the frame counter rather than wall-clock time, so it stays in sync with the
redraw rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

SPARK = "▁▂▃▄▅▆▇█"


class Series:
    """Fixed-length history for one metric of one GPU."""

    def __init__(self, maxlen: int) -> None:
        self.maxlen = max(2, int(maxlen))
        self._d: deque = deque(maxlen=self.maxlen)

    def push(self, value: Optional[float]) -> None:
        self._d.append(value)

    @property
    def values(self) -> List[float]:
        return [v for v in self._d if v is not None]

    def downsample(self, width: int) -> List[float]:
        """Max-pool to `width` buckets so a spike always survives shrinking."""
        vals = self.values
        width = max(1, int(width))
        if not vals:
            return []
        if len(vals) <= width:
            return list(vals)
        buckets: List[float] = []
        step = len(vals) / width
        for i in range(width):
            lo = int(i * step)
            hi = max(lo + 1, int((i + 1) * step))
            buckets.append(max(vals[lo:hi]))
        return buckets

    def sparkline(self, width: int, lo: float = 0.0, hi: float = 100.0) -> str:
        buckets = self.downsample(width)
        if not buckets:
            return ""
        span = (hi - lo) or 1.0
        out = []
        for v in buckets:
            t = (v - lo) / span
            out.append(SPARK[min(len(SPARK) - 1, max(0, int(t * (len(SPARK) - 1))))])
        return "".join(out)

    def last(self) -> Optional[float]:
        for v in reversed(list(self._d)):
            if v is not None:
                return v
        return None


@dataclass
class Activity:
    """Idle vs. working, the thing that tells you whether the rig is even busy."""

    threshold_util: float = 1.0
    threshold_power_w: float = 15.0
    active_since: float = 0.0
    idle_since: float = 0.0
    state: str = "idle"

    def update(self, ts: float, util_pct: Optional[float], power_w: Optional[float]) -> str:
        busy = (util_pct or 0.0) >= self.threshold_util or (power_w or 0.0) >= self.threshold_power_w
        now = "active" if busy else "idle"
        if now != self.state:
            if now == "active":
                self.active_since = ts
                self.idle_since = 0.0
            else:
                self.idle_since = ts
                self.active_since = 0.0
            self.state = now
        return now

    def elapsed(self, ts: float) -> Optional[float]:
        anchor = self.active_since if self.state == "active" else self.idle_since
        if not anchor:
            return None
        return max(0.0, ts - anchor)


@dataclass
class AlertRule:
    key: str
    label: str
    on_value: float
    unit: str = ""
    off_value: Optional[float] = None  # hysteresis: derived when None

    def resolved_off(self) -> float:
        if self.off_value is not None:
            return self.off_value
        margin = max(2.0, abs(self.on_value) * 0.05)
        return self.on_value - margin


@dataclass
class AlertEngine:
    rules: List[AlertRule] = field(default_factory=list)
    frame: int = 0
    on: bool = False
    reasons: List[str] = field(default_factory=list)
    armed: set = field(default_factory=set)
    peak_seen: Dict[str, float] = field(default_factory=dict)

    def evaluate(self, readings: Dict[str, Dict[str, float]]) -> List[str]:
        """readings: {gpu_label: {metric_key: value}} -> active reason strings.

        Arms when a value first reaches ``on_value``; stays armed until the value
        falls to ``off_value``, so a GPU parked at the boundary does not strobe.
        """
        self.frame += 1
        reasons: List[str] = []
        for label, metrics in readings.items():
            for rule in self.rules:
                value = metrics.get(rule.key)
                if value is None:
                    continue
                key = label + "/" + rule.key
                if value >= rule.on_value:
                    self.armed.add(key)
                if key in self.armed:
                    if value > rule.resolved_off():
                        reasons.append("%s %s %.0f%s >= %.0f%s" % (
                            label, rule.label, value, rule.unit, rule.on_value, rule.unit))
                        self.peak_seen[key] = max(self.peak_seen.get(key, value), value)
                    else:
                        self.armed.discard(key)
                        self.peak_seen.pop(key, None)
        return reasons

    def step(self, reasons: List[str]) -> bool:
        """Flip the latch and report whether we are in the alerting state."""
        self.reasons = reasons
        self.on = bool(reasons)
        return self.on

    def is_armed(self, label: str, key: str) -> bool:
        return (label + "/" + key) in self.armed

    def flashing(self) -> bool:
        """Alternate colour every other frame while alerting, steady otherwise."""
        return self.on and (self.frame % 2 == 0)


__all__ = ["Series", "Activity", "AlertRule", "AlertEngine", "SPARK"]
