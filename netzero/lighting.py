"""Daily light: when the shade curtain is closed and when the grow light runs (steps 27 and 28).

simple    fixed rules on the readings of the moment. The curtain closes in strong sun and once the day
          has had enough light; the lamp runs in weak sun until the lower daily bound is reached
adaptive  expects the sunlight that yesterday brought from this time of day on, less if today has been
          duller so far. The curtain must close when even a closed curtain would bring the day to the
          upper bound, must stay open when the light is needed, and is free in between: there the
          controller uses it against heat. The lamp waits until the missing light needs the hours left

The thresholds, the photoperiod and the margin are assumptions. No later weather is read.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional, Tuple

PHOTOPERIOD_H = (5.0, 21.0)
MARGIN_MOL = 0.5         # for sensor error and the end of the photoperiod
WEAK_SUN = 0.25          # of the 800 W/m2 reference, i.e. 200 W/m2 outdoors
STRONG_SUN, REOPEN_SUN = 0.75, 0.5      # curtain closes at 600 W/m2 and reopens below 400 W/m2


def _local(timestamp: str) -> datetime:
    """Local clock time; "Z" is read as an offset of 0, as hydroponic_env does."""
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def simple_light(dli: Optional[float], dli_min: Optional[float], sun: float, timestamp: Optional[str]) -> bool:
    if dli is None or dli_min is None or timestamp is None:
        return False
    when = _local(timestamp)
    hour = when.hour + when.minute / 60.0
    return PHOTOPERIOD_H[0] <= hour < PHOTOPERIOD_H[1] and sun < WEAK_SUN and dli < dli_min


def simple_shade(dli: Optional[float], dli_min: Optional[float], sun: float, closed: bool,
                 levels: Tuple[float, float] = (STRONG_SUN, REOPEN_SUN)) -> bool:
    enough = dli is not None and dli_min is not None and dli >= dli_min
    return sun > 0 and (sun >= levels[1 if closed else 0] or enough)


class LightPlan:
    def __init__(self, ppfd_umol_m2_s: float = 0.0, shade_fraction: float = 0.0) -> None:
        self.mol_per_hour = ppfd_umol_m2_s * 3600e-6
        self.shade = shade_fraction
        self._day: Optional[str] = None
        self._dli = self._open = self._gain = self._lamp_step = self._closed = 0.0
        self._today: Dict[float, float] = {}          # hour -> sunlight so far, as if the curtain stayed open
        self._yesterday: Dict[float, float] = {}

    def note(self, lamp_on: bool, closed_share: float, step_h: float) -> None:
        """What was chosen for the step now starting; needed to read the next light value."""
        self._lamp_step = self.mol_per_hour * step_h if lamp_on else 0.0
        self._closed = closed_share

    def decide(self, dli: Optional[float], dli_min: Optional[float], dli_max: Optional[float], sun: float,
               timestamp: Optional[str], step_h: float) -> Tuple[bool, str, Dict[str, object]]:
        """(lamp on, curtain "open" | "free" | "closed", why)"""
        if dli is None or dli_min is None or timestamp is None:
            return False, "open", {"reason": "no light reading, time or bound"}
        when = _local(timestamp)
        hour, day = when.hour + when.minute / 60.0, when.date().isoformat()
        if day != self._day:
            whole = self._day is not None and 0.0 in self._today
            self._yesterday = self._today if whole else {}
            self._day, self._today, self._dli, self._open, self._gain = day, {}, 0.0, 0.0, 0.0
            if hour == 0.0:                           # the light of the last step belongs to yesterday
                self._dli = dli
        else:
            self._gain = (dli - self._dli - self._lamp_step) / (1.0 - self.shade * self._closed)
            self._open += self._gain
            self._dli = dli
        self._today[hour] = self._open
        lit = PHOTOPERIOD_H[0] <= hour < PHOTOPERIOD_H[1] and self.mol_per_hour > 0
        if not self._yesterday:
            closed = self.shade > 0 and simple_shade(dli, dli_min, sun, self._closed > 0)
            return (lit and not closed and simple_light(dli, dli_min, sun, timestamp), "closed" if closed else "open",
                    {"reason": "first day: simple rules"})
        total = max(self._yesterday.values())
        before = self._yesterday.get(hour, 0.0)
        expected = max(0.0, total - self._yesterday.get(hour, total))
        if before > MARGIN_MOL:                       # too little light so far says nothing about the day
            expected *= min(1.0, max(0.0, self._open) / before)
        least = dli + expected * (1.0 - self.shade)   # the day's light if the curtain stays closed from now on
        curtain = "open"
        if self.shade > 0 and sun > 0:
            # one more step with an open curtain adds about what the last step brought
            if dli_max is not None and least + self.shade * max(0.0, self._gain) >= dli_max - MARGIN_MOL:
                curtain = "closed"
            elif least >= dli_min + MARGIN_MOL:
                curtain = "free"
        missing = dli_min + MARGIN_MOL - dli - expected
        lamp = lit and curtain == "open" and missing > 0 and missing / self.mol_per_hour >= PHOTOPERIOD_H[1] - hour - step_h
        return lamp, curtain, {"expected_sunlight": round(expected, 2), "missing": round(missing, 2), "curtain": curtain}
