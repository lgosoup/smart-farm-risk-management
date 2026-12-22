"""When the grow light runs (step 27). Both controllers light only inside the same photoperiod and
only until the crop's lower daily light bound is reached; they differ in what they know.

simple    lights as soon as the sun is weak, like a timer with a light sensor
adaptive  waits: it expects the sunlight that yesterday brought from this time of day on, less if
          today has been duller than yesterday so far, and lights only when the missing light
          needs all the hours that are left

The photoperiod, the 0.5 mol/m2 the adaptive plan aims above the bound, and the weak-sun threshold are assumptions. No later weather is read.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional, Tuple

PHOTOPERIOD_H = (5.0, 21.0)
MARGIN_MOL = 0.5         # for sensor error and the end of the photoperiod
WEAK_SUN = 0.25          # of the 800 W/m2 reference, i.e. 200 W/m2 outdoors


def _local(timestamp: str) -> datetime:
    """Local clock time; "Z" is read as an offset of 0, as hydroponic_env does."""
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def simple_light(dli: Optional[float], dli_min: Optional[float], sun: float, timestamp: Optional[str]) -> bool:
    if dli is None or dli_min is None or timestamp is None:
        return False
    when = _local(timestamp)
    hour = when.hour + when.minute / 60.0
    return PHOTOPERIOD_H[0] <= hour < PHOTOPERIOD_H[1] and sun < WEAK_SUN and dli < dli_min


class LightPlan:
    def __init__(self, ppfd_umol_m2_s: float) -> None:
        self.mol_per_hour = ppfd_umol_m2_s * 3600e-6
        self._day: Optional[str] = None
        self._lamp = 0.0                              # mol/m2 given by the lamp today
        self._sun_today: Dict[float, float] = {}      # hour -> sunlight received so far today
        self._sun_yesterday: Dict[float, float] = {}

    def decide(self, dli: Optional[float], dli_min: Optional[float], sun: float, timestamp: Optional[str],
               step_h: float) -> Tuple[bool, Dict[str, object]]:
        if dli is None or dli_min is None or timestamp is None or self.mol_per_hour <= 0:
            return False, {"reason": "no light reading, time or bound"}
        when = _local(timestamp)
        hour, day = when.hour + when.minute / 60.0, when.date().isoformat()
        if day != self._day:
            whole = self._day is not None and 0.0 in self._sun_today
            self._sun_yesterday = self._sun_today if whole else {}
            self._day, self._sun_today, self._lamp = day, {}, 0.0
        self._sun_today[hour] = max(0.0, dli - self._lamp)
        if not self._sun_yesterday:
            on, info = simple_light(dli, dli_min, sun, timestamp), {"reason": "first day: simple rule"}
        else:
            total = max(self._sun_yesterday.values())
            expected = max(0.0, total - self._sun_yesterday.get(hour, total))
            before = self._sun_yesterday.get(hour, 0.0)
            if before > 0.0:
                expected *= min(1.0, self._sun_today[hour] / before)
            missing = dli_min + MARGIN_MOL - dli - expected
            left = PHOTOPERIOD_H[1] - hour
            on = PHOTOPERIOD_H[0] <= hour < PHOTOPERIOD_H[1] and missing > 0 and missing / self.mol_per_hour >= left - step_h
            info = {"reason": "missing light needs the hours left" if on else "waiting for sunlight",
                    "expected_sunlight": round(expected, 2), "missing": round(missing, 2)}
        if on:
            self._lamp += self.mol_per_hour * step_h
        return on, info
