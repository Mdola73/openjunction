"""Turns a stream of congestion readings into alerts, without flicker.

A junction approach raises an alert only after it has stayed HEAVY for `raise_after`
seconds, and clears only after it has stayed below HEAVY for `clear_after` seconds.
A cooldown stops the same approach alerting again too soon.
"""
from dataclasses import dataclass, field

LEVELS = {"LIGHT": 0, "MEDIUM": 1, "HEAVY": 2}


@dataclass
class Event:
    kind: str          # "alert" or "clear"
    junction: str
    approach: str
    t: float
    level: str
    vehicles: int


@dataclass
class _State:
    heavy_since: float = None
    calm_since: float = None
    active: bool = False
    last_alert: float = -1e9


@dataclass
class AlertEngine:
    raise_after: float = 60.0
    clear_after: float = 120.0
    cooldown: float = 600.0
    _s: dict = field(default_factory=dict)

    def update(self, junction, approach, t, level, vehicles=0):
        """Feed one reading (t in seconds). Returns an Event or None."""
        if level not in LEVELS:
            raise ValueError(level)
        s = self._s.setdefault((junction, approach), _State())
        if level == "HEAVY":
            s.calm_since = None
            if s.heavy_since is None:
                s.heavy_since = t
            if not s.active and t - s.heavy_since >= self.raise_after and t - s.last_alert >= self.cooldown:
                s.active, s.last_alert = True, t
                return Event("alert", junction, approach, t, level, vehicles)
        else:
            s.heavy_since = None
            if s.active:
                if s.calm_since is None:
                    s.calm_since = t
                if t - s.calm_since >= self.clear_after:
                    s.active, s.calm_since = False, None
                    return Event("clear", junction, approach, t, level, vehicles)
        return None

    def active(self):
        return [k for k, s in self._s.items() if s.active]
