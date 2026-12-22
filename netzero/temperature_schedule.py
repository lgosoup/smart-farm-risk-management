"""Time-of-day air temperature band given to every controller alike (step 25).

Four phases: warm-up before sunrise, day, dusk, night. The band is built from the crop's own
day and night ranges and never leaves them, so following it cannot break the safety criteria,
which stay as they are. A side the crop profile leaves open (lettuce has no lower bound) stays open.
The phase lengths and margins below are assumptions, not crop data.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from .criteria import Bounds, Criteria

WARMUP_HOURS = 2.0
DUSK_HOURS = 2.0
MARGIN_C = 0.5   # distance kept from the crop's range so sensor error does not cross it


@dataclass(frozen=True)
class AirBand:
    phase: str               # "warmup" | "day" | "dusk" | "night"
    lo: Optional[float]      # heat below this
    hi: Optional[float]      # ventilate or cool above this


def _mid(bounds: Bounds) -> Optional[float]:
    return None if bounds[0] is None or bounds[1] is None else (bounds[0] + bounds[1]) / 2


def _daylight_window(points: Sequence, step_minutes: int) -> Dict[str, Tuple[int, int]]:
    """Local date -> first and last+1 step with sun. Sunrise and sunset are known in advance."""
    out: Dict[str, Tuple[int, int]] = {}
    for i, p in enumerate(points):
        if p.solar_w_m2 > 0:
            day = datetime.fromisoformat(p.timestamp).date().isoformat()
            first = out.get(day, (i, i))[0]
            out[day] = (first, i + 1)
    return out


def air_schedule(points: Sequence, criteria: Criteria, step_minutes: int) -> Optional[List[AirBand]]:
    """One band per control step, or None when the times or the crop's ranges are unknown."""
    day, night = criteria.bounds.get("air_day"), criteria.bounds.get("air_night")
    if day is None or night is None or not points or any(not p.timestamp for p in points):
        return None
    windows = sorted(_daylight_window(points, step_minutes).values())
    warmup, dusk = (int(h * 60 / step_minutes) for h in (WARMUP_HOURS, DUSK_HOURS))

    def inside(value: Optional[float], sign: int) -> Optional[float]:
        return None if value is None else value + sign * MARGIN_C

    day_lo, day_hi = inside(day[0], +1), inside(day[1], -1)
    night_lo, night_mid, night_hi = inside(night[0], +1), _mid(night), inside(night[1], -1)
    cool_night = night_mid if night_mid is not None else night_hi   # lower half: less respiration
    out = []
    for i, p in enumerate(points):
        if p.solar_w_m2 > 0:
            out.append(AirBand("day", day_lo, day_hi))
            continue
        until = min((a - i for a, _ in windows if a > i), default=None)
        since = min((i - b for _, b in windows if b <= i), default=None)
        if until is not None and until <= warmup and night_lo is not None and day_lo is not None:
            # ramp from the night to the day heating point, capped by the night range
            share = 1.0 - (until - 1) / warmup
            lo = night_lo + share * (day_lo - night_lo)
            out.append(AirBand("warmup", min(lo, night_hi) if night_hi is not None else lo, night_hi))
        elif since is not None and since < dusk:
            out.append(AirBand("dusk", night_mid, night_hi))
        else:
            out.append(AirBand("night", night_lo, cool_night))
    return out
