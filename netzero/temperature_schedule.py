"""Time-of-day air temperature band given to every controller alike (step 25).

Four phases: warm-up before sunrise, day, dusk, night. The band is built from the crop's own
day and night ranges and never leaves them, so following it cannot break the safety criteria,
which stay as they are. The band of a step uses only the clock, the date, the place and the
sunlight at that step: sunrise and sunset are calculated, never read from later weather. A side the crop profile leaves open (lettuce has no lower bound) stays open.
The phase lengths and margins below are assumptions, not crop data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from .criteria import Bounds, Criteria

WARMUP_HOURS = 2.0
DUSK_HOURS = 2.0
DEFAULT_SUN_HOURS = (6.0, 18.0)   # clock hours used when neither place nor clock is given
MARGIN_C = 0.5   # distance kept from the crop's range so sensor error does not cross it


@dataclass(frozen=True)
class AirBand:
    phase: str               # "warmup" | "day" | "dusk" | "night"
    lo: Optional[float]      # heat below this
    hi: Optional[float]      # ventilate or cool above this


def _mid(bounds: Bounds) -> Optional[float]:
    return None if bounds[0] is None or bounds[1] is None else (bounds[0] + bounds[1]) / 2


def sun_hours(when: datetime, latitude_deg: float, longitude_deg: float) -> Tuple[float, float]:
    """Local clock hours of sunrise and sunset, from the date and the place alone.

    NOAA solar equations (first-order declination and equation of time, sun centre
    0.833 deg below the horizon); a few minutes of error."""
    g = 2 * math.pi / 365 * (when.timetuple().tm_yday - 1)
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    lat = math.radians(latitude_deg)
    x = math.cos(math.radians(90.833)) / (math.cos(lat) * math.cos(decl)) - math.tan(lat) * math.tan(decl)
    half_day = math.degrees(math.acos(max(-1.0, min(1.0, x)))) / 15.0
    noon = 12.0 + when.utcoffset().total_seconds() / 3600.0 - longitude_deg / 15.0 - eot / 60.0
    return noon - half_day, noon + half_day


def air_band(timestamp: str, solar_w_m2: float, criteria: Criteria,
             place: Optional[Tuple[float, float]] = None,
             clock_sun: Tuple[float, float] = DEFAULT_SUN_HOURS) -> AirBand:
    """The band of one step. `place` is (latitude, longitude); without it `clock_sun` is used."""
    day, night = criteria.bounds["air_day"], criteria.bounds["air_night"]

    def inside(value: Optional[float], sign: int) -> Optional[float]:
        return None if value is None else value + sign * MARGIN_C

    day_lo, day_hi = inside(day[0], +1), inside(day[1], -1)
    # sunlight now decides day or night, as in the safety criteria
    if solar_w_m2 > 0:
        return AirBand("day", day_lo, day_hi)
    night_lo, night_mid, night_hi = inside(night[0], +1), _mid(night), inside(night[1], -1)
    when = datetime.fromisoformat(timestamp)
    sunrise, sunset = sun_hours(when, *place) if place else clock_sun
    hour = when.hour + when.minute / 60.0
    noon = (sunrise + sunset) / 2.0
    if hour < noon and sunrise - hour <= WARMUP_HOURS and night_lo is not None and day_lo is not None:
        # ramp from the night to the day heating point, capped by the night range
        share = min(1.0, 1.0 - (sunrise - hour) / WARMUP_HOURS)
        lo = night_lo + share * (day_lo - night_lo)
        return AirBand("warmup", min(lo, night_hi) if night_hi is not None else lo, night_hi)
    if noon <= hour < sunset + DUSK_HOURS:
        return AirBand("dusk", night_mid, night_hi)
    # lower half of the night range: less respiration
    return AirBand("night", night_lo, night_mid if night_mid is not None else night_hi)


def air_schedule(points: Sequence, criteria: Criteria, place: Optional[Tuple[float, float]] = None,
                 clock_sun: Tuple[float, float] = DEFAULT_SUN_HOURS) -> Optional[List[AirBand]]:
    """One band per control step, or None when the times or the crop's ranges are unknown."""
    if any(criteria.bounds.get(name) is None for name in ("air_day", "air_night")):
        return None
    if not points or any(not p.timestamp or datetime.fromisoformat(p.timestamp).utcoffset() is None for p in points):
        return None
    return [air_band(p.timestamp, p.solar_w_m2, criteria, place, clock_sun) for p in points]
