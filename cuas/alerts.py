"""Alert logic: per-window confidence -> debounced alerts (N-of-M with hysteresis)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class AlertEngine:
    """Raise an alert when >= n of the last m windows exceed `threshold`; clear it once
    all of the last m windows are below threshold (hysteresis avoids flapping).

    States: 'clear' -> 'watch' (single hit) -> 'alert'."""
    threshold: float = 0.5
    n: int = 3
    m: int = 5
    hits: deque = field(default_factory=deque)
    active: bool = False
    current: dict | None = None

    def reset(self):
        self.hits.clear()
        self.active = False
        self.current = None

    def update(self, t: float, p: float, **info) -> dict:
        hit = p >= self.threshold
        self.hits.append(hit)
        while len(self.hits) > self.m:
            self.hits.popleft()
        k = sum(self.hits)
        event = None
        if not self.active and k >= self.n:
            self.active = True
            self.current = dict(start=t, end=t, peak=p, sum_p=p, count=1, **info)
            event = "alert_start"
        elif self.active:
            c = self.current
            c["end"] = t
            c["count"] += 1
            c["sum_p"] += p
            if p > c["peak"]:
                c["peak"] = p
                c.update(info)
            if k == 0:
                self.active = False
                event = "alert_end"
        state = "alert" if self.active else ("watch" if hit else "clear")
        return dict(state=state, event=event, hits=k, alert=dict(self.current) if self.current else None)


def run_alerts(times, probs, threshold=0.5, n=3, m=5):
    """Offline: list of alert intervals [(start, end, peak)] for a probability stream."""
    eng = AlertEngine(threshold, n, m)
    out = []
    for t, p in zip(times, probs):
        r = eng.update(float(t), float(p))
        if r["event"] == "alert_end":
            a = r["alert"]
            out.append((a["start"], a["end"], a["peak"]))
    if eng.active:
        a = eng.current
        out.append((a["start"], a["end"], a["peak"]))
    return out
