"""Shared crop criteria: one reading of the safety bounds for the controller and
for the after-the-fact safety evaluation (netzero.safety).

Both sides use the same bounds, the same deviation (zero on the bound itself,
one-sided bounds with None), the same day/night air-temperature choice and the
same danger lines. Nothing here relaxes a bound or a danger line.

Which states the controller can predict, and how, is stated in PREDICTION_ROLES:
  learned         one-step RLS model with device effects (netzero.model)
  (air and humidity move to a learned model too once netzero.air_model has seen enough
  transitions; until then, or without outdoor air data, the roles below apply)
  direction_only  not predicted; only the sign of a running device is known
                  (air heating/cooling roles from step 03, aerators raise DO)
  observed_only   not predicted and no device with a known sign: judged on the
                  current observation (held as is over the horizon)
  daily           judged on the daily total (DLI) with the hours left in the day
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, FrozenSet, Mapping, Optional, Tuple

Bounds = Tuple[Optional[float], Optional[float]]

# criteria name -> observation key
OBSERVATION_KEYS: Dict[str, str] = {
    "water_temperature": "water_temperature",
    "flow_ratio": "flow_ratio",
    "EC": "EC",
    "turbidity": "turbidity",
    "pH": "pH",
    "do": "DO",
    "humidity": "RH",
    "air": "air_temperature",
}

PREDICTION_ROLES: Dict[str, str] = {
    "water_temperature": "learned",
    "flow_ratio": "learned",
    "EC": "learned",
    "turbidity": "learned",
    "air": "direction_only",
    "do": "direction_only",
    "humidity": "observed_only",
    "pH": "observed_only",
    "dli": "daily",
}

# device role -> (criteria name, sign of its effect)
CRITERIA_DIRECTIONS: Dict[str, Tuple[str, int]] = {
    "air_temp_up": ("air", +1),
    "air_temp_down": ("air", -1),
    "oxygen_supply": ("do", +1),
    "humidity_down": ("humidity", -1),
}


def deviation(x: float, bounds: Bounds) -> float:
    """Distance outside [lo, hi]; 0 on the bound itself; None means open on that side."""
    lo, hi = bounds
    return max(0, lo - x if lo is not None else 0, x - hi if hi is not None else 0)


def _scale(bounds: Bounds) -> float:
    lo, hi = bounds
    if lo is not None and hi is not None:
        return max(hi - lo, 1e-3)
    edge = lo if lo is not None else hi
    return max(abs(float(edge)), 1e-3) if edge is not None else 1.0


@dataclass(frozen=True)
class CriteriaResult:
    deviation: Dict[str, float]            # only names outside their bounds
    normalized: Dict[str, float]           # deviation / bound width (one-sided: / |bound|)
    dangers: FrozenSet[str]                # names past a danger line
    missing: FrozenSet[str]                # no valid reading: unknown, not "in range"

    @property
    def outside(self) -> FrozenSet[str]:
        return frozenset(self.deviation)


@dataclass(frozen=True)
class Criteria:
    bounds: Mapping[str, Bounds]
    limits: Mapping[str, object] = field(default_factory=dict)
    # width a deviation is divided by, where it is not the width of the bounds themselves
    scales: Mapping[str, float] = field(default_factory=dict)

    def scale(self, resolved: str) -> float:
        return self.scales.get(resolved) or _scale(self.bounds[resolved])

    @classmethod
    def from_crop(cls, crop) -> "Criteria":
        """Same bounds as the safety evaluation: crop optimal ranges, then the raw
        growth parameters, then the profile's danger limits (if any)."""
        raw = crop.profile.get("raw_growth_params", {})
        bounds: Dict[str, Bounds] = {k: tuple(v) for k, v in crop.optimal_ranges.items()}  # type: ignore[misc]
        for name, key in (
            ("air_day", "air_temp_optimal"),
            ("air_night", "air_temp_night"),
            ("humidity", "humidity_pct"),
            ("water_temperature", "water_temp_range"),
            ("do", "do_mg_l"),
            ("pH", "ph_optimal"),
            ("EC", "ec_vegetative"),
            ("dli", "dli"),
        ):
            if raw.get(key) is not None:
                bounds[name] = tuple(raw[key])  # type: ignore[assignment]
        return cls(bounds, dict(crop.profile.get("danger_limits") or {}))

    def with_air_band(self, lo: Optional[float], hi: Optional[float]) -> "Criteria":
        """The same criteria with the air bounds narrowed to a control band. For controllers
        only: the safety evaluation keeps the crop's own bounds. Danger lines are unchanged, and a
        deviation is still measured in widths of the crop's range (the band can be a single point)."""
        return Criteria({**self.bounds, "air_day": (lo, hi), "air_night": (lo, hi)}, self.limits,
                        {name: self.scale(name) for name in ("air_day", "air_night") if name in self.bounds})

    @staticmethod
    def air_name(daylight: bool) -> str:
        return "air_day" if daylight else "air_night"

    def resolve(self, name: str, daylight: bool) -> str:
        return self.air_name(daylight) if name == "air" else name

    def is_danger(self, name: str, value: float) -> bool:
        """Past a danger line. humidity uses `humidity_ge` (at or above)."""
        if name == "humidity":
            limit = self.limits.get("humidity_ge")
            return limit is not None and value >= float(limit)  # type: ignore[arg-type]
        bounds = self.limits.get(name)
        return bounds is not None and deviation(value, tuple(bounds)) > 0  # type: ignore[arg-type]

    def danger_excess(self, name: str, value: float, daylight: bool) -> float:
        """How far past the danger line, normalised by the line itself (one-sided:
        / |line|, two-sided: / line width). 0 when not past it. humidity: / its line."""
        resolved = self.resolve(name, daylight)
        if resolved == "humidity":
            limit = self.limits.get("humidity_ge")
            if limit is None or value < float(limit):  # type: ignore[arg-type]
                return 0.0
            return (value - float(limit)) / max(abs(float(limit)), 1e-3) + 1e-9  # type: ignore[arg-type]
        bounds = self.limits.get(resolved)
        if bounds is None:
            return 0.0
        return deviation(value, tuple(bounds)) / _scale(tuple(bounds))  # type: ignore[arg-type]

    def evaluate(self, readings: Mapping[str, Optional[float]], *, daylight: bool,
                 names: Optional[Tuple[str, ...]] = None) -> CriteriaResult:
        """readings use criteria names ("air" is resolved to air_day/air_night)."""
        dev: Dict[str, float] = {}
        norm: Dict[str, float] = {}
        dangers = set()
        missing = set()
        for name in names or tuple(OBSERVATION_KEYS):
            resolved = self.resolve(name, daylight)
            if resolved not in self.bounds and resolved not in self.limits and name != "humidity":
                continue
            value = readings.get(name)
            if value is None or not math.isfinite(float(value)):
                missing.add(name)
                continue
            if resolved in self.bounds:
                d = deviation(float(value), self.bounds[resolved])
                if d > 0:
                    dev[name] = d
                    norm[name] = d / self.scale(resolved)
            if self.is_danger(resolved, float(value)):
                dangers.add(name)
        return CriteriaResult(dev, norm, frozenset(dangers), frozenset(missing))


def readings_from_observation(obs: Mapping[str, float]) -> Dict[str, Optional[float]]:
    """Criteria readings from a controller observation. Invalid or absent
    signals become None (missing), never a default value."""
    valid = getattr(obs, "valid_mask", None)
    out: Dict[str, Optional[float]] = {}
    for name, key in OBSERVATION_KEYS.items():
        if valid is not None and not valid.get(key, False):
            out[name] = None
            continue
        try:
            value = obs[key]
        except KeyError:
            value = None
        out[name] = None if value is None else float(value)
    return out


# ---------------------------------------------------------------------------
# DLI: daily total against what is left of the local day
def _parse_local(timestamp: str) -> datetime:
    t = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        raise ValueError("timestamp needs a UTC offset to find local midnight")
    return t


def local_seconds_since_midnight(timestamp: str) -> float:
    t = _parse_local(timestamp)
    return t.hour * 3600.0 + t.minute * 60.0 + t.second + t.microsecond / 1e6


def local_date(timestamp: str) -> str:
    return _parse_local(timestamp).date().isoformat()


def local_hours_left(timestamp: str) -> float:
    """Hours until the next local midnight of an ISO-8601 time with an offset.
    Exactly at local midnight a whole day (24 h) is left."""
    return 24.0 - local_seconds_since_midnight(timestamp) / 3600.0


def dli_outlook(dli_so_far: float, bounds: Bounds, hours_left: Optional[float],
                max_rate_mol_m2_h: Optional[float], *, partial_day: bool = False) -> str:
    """Daily-light outlook from what has accumulated so far.

    above_upper  the total already exceeds the upper bound (accumulation alone decides)
    met          the lower bound is already reached
    partial_day  the run started after local midnight: the day cannot be judged as 24 h
    unknown      no light model (max rate) or no local time to say more
    reachable / unreachable  with a max rate and the hours left
    """
    lower, upper = bounds
    if upper is not None and dli_so_far > upper:
        return "above_upper"
    if lower is None or dli_so_far >= lower:
        return "met"
    if partial_day:
        return "partial_day"
    if max_rate_mol_m2_h is None or hours_left is None:
        return "unknown"
    return "reachable" if dli_so_far + max(0.0, hours_left) * max_rate_mol_m2_h >= lower else "unreachable"
