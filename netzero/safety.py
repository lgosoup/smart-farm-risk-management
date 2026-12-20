"""Numeric compliance at decision boundaries, separate from fuzzy membership."""

import math
from collections import defaultdict
from dataclasses import dataclass

from hydroponic_env.rootzone import relative_humidity_pct, vapor_pressure_deficit_kpa

from .criteria import Criteria, deviation  # noqa: F401  (deviation re-exported)


# per-bound statistics, present for every bound in every result row
STAT_SUFFIXES = ("_hours", "_outside_h", "_missing_h", "_max_deviation", "_longest_h", "_rate")


@dataclass(frozen=True)
class SafetyPolicy:
    minimum_rate: float = 1.0
    allowed_danger_h: float = 0.0
    unmet_scope: str = "all"

    def __post_init__(self):
        if not 0 <= self.minimum_rate <= 1:
            raise ValueError("minimum_rate must be in [0, 1]")
        if not math.isfinite(self.allowed_danger_h) or self.allowed_danger_h < 0:
            raise ValueError("allowed_danger_h must be finite and nonnegative")
        if self.unmet_scope not in {"all", "essential"}:
            raise ValueError("unmet_scope must be all or essential")

    @classmethod
    def from_args(cls, args):
        return cls(args.minimum_rate, args.allowed_danger_h, args.unmet_scope)


DEFAULT_POLICY = SafetyPolicy()


def add_safety_options(parser):
    parser.add_argument(
        "--minimum-rate",
        type=float,
        default=1.0,
        help="minimum fraction for each target",
    )
    parser.add_argument(
        "--allowed-danger-h",
        type=float,
        default=0.0,
        help="maximum hours with any crop hazard",
    )
    parser.add_argument(
        "--unmet-scope",
        choices=("all", "essential"),
        default="all",
        help="count all unmet loads or just circulation and aeration",
    )


class Safety:
    def __init__(self, crop, policy=DEFAULT_POLICY):
        self.policy = policy
        self.danger_h = self.today_danger_h = 0.0
        self.active = set()
        raw = crop.profile["raw_growth_params"]
        for key in ("air_temp_optimal", "air_temp_night", "humidity_pct", "water_temp_range",
                    "do_mg_l", "ph_optimal", "ec_vegetative", "dli"):
            raw[key]  # the evaluation needs every bound; a missing one is an error, not a pass
        # same bounds and danger lines as the controller (netzero.criteria)
        self.criteria = Criteria.from_crop(crop)
        self.bounds = dict(self.criteria.bounds)
        self.limits = dict(self.criteria.limits)
        self.stats = defaultdict(float)
        self.run = defaultdict(float)
        self.failures = set()
        self.wet = self.good = self.today = self.hours = 0
        self.day_hours = 0  # hours of the local day not closed yet
        # which criteria have a danger line (an undefined line is not "no danger")
        self.danger_lines = sorted(
            ("humidity" if k == "humidity_ge" else "wet" if k == "wet_hours_ge" else k)
            for k in self.limits)
        self.danger_lines_missing = sorted(k for k in self.bounds if k not in self.limits
                                           and not (k == "humidity" and "humidity_ge" in self.limits))
        self.diag = defaultdict(float)  # diagnostics without a numeric criterion
        self.diag["leaf_wet_longest_h"] = 0.0
        self.diag["humidity_max_pct"] = 0.0
        # every bound has the same columns in every row (CSV), missing or not
        for name in self.bounds:
            for suffix in STAT_SUFFIXES:
                self.stats[name + suffix] = 0.0

    def record(self, name, value, hours):
        if value is None or not math.isfinite(float(value)):
            # no value: unknown, neither inside nor outside the bounds; it breaks a
            # run of outside hours (the run is not known to continue)
            self.stats[name + "_missing_h"] += hours
            self.run[name] = 0
            return False
        delta = deviation(value, self.bounds[name])
        self.stats[name + "_hours"] += hours
        self.stats[name + "_outside_h"] += hours if delta else 0
        self.run[name] = self.run[name] + hours if delta else 0
        for suffix, x in [("_max_deviation", delta), ("_longest_h", self.run[name])]:
            self.stats[name + suffix] = max(self.stats[name + suffix], x)
        if name != "humidity" and self.criteria.is_danger(name, value):
            self.active.add(name)
            self.failures.add(name)
        return delta == 0

    def step(self, state, values, pressure, daylight, end_day, hours):
        self.active.clear()
        rh = relative_humidity_pct(
            state.air_temperature_c, state.air_humidity_ratio_kg_kg, pressure
        )
        wet = (
            vapor_pressure_deficit_kpa(
                state.canopy_temperature_c, state.air_humidity_ratio_kg_kg, pressure
            )
            == 0
        )
        self.wet = self.wet + hours if wet else 0
        # diagnostics kept for every crop; they fail the run only where a line exists
        self.diag["leaf_wet_longest_h"] = max(self.diag["leaf_wet_longest_h"], self.wet)
        self.diag["humidity_max_pct"] = max(self.diag["humidity_max_pct"], rh)
        if "humidity_ge" in self.limits and self.criteria.is_danger("humidity", rh):
            self.active.add("humidity")
            self.failures.add("humidity")
        if "wet_hours_ge" in self.limits and self.wet >= float(self.limits["wet_hours_ge"]):
            self.active.add("wet")
            self.failures.add("wet")
        air = "air_day" if daylight else "air_night"
        self.run["air_night" if daylight else "air_day"] = 0
        readings = dict(values, humidity=rh, do=state.dissolved_oxygen_mg_l)
        readings[air] = state.air_temperature_c
        ok = [self.record(k, v, hours) for k, v in readings.items()]
        self.today += hours if all(ok) else 0
        self.hours += hours
        self.day_hours += hours
        # Concurrent hazards count once. A failed daily light limit covers the day.
        if self.active:
            self.today_danger_h += hours
        if end_day:
            self.close_day(state.daily_dli_mol_m2, complete=True)

    def close_day(self, dli_total, complete=True):
        """Judge a finished local day on its daily light total.

        A day the run did not cover in full (it started after local midnight)
        is not judged as a 24 h day: its DLI is not recorded and the day is
        counted in dli_unjudged_days. Its other hours are judged as usual."""
        if complete:
            if self.record("dli", dli_total, 24):
                self.good += self.today
            self.danger_h += 24 if "dli" in self.active else self.today_danger_h
        else:
            self.stats["dli_unjudged_days"] += 1
            self.good += self.today
            self.danger_h += self.today_danger_h
        self.active.discard("dli")
        self.today = self.today_danger_h = 0
        self.day_hours = 0

    def metrics(self, unmet, essential=0.0):
        policy = self.policy
        failures = set()
        for k in self.bounds:
            hours = self.stats[k + "_hours"]
            rate = 1 - self.stats[k + "_outside_h"] / hours if hours else None
            self.stats[k + "_rate"] = rate
            if rate is not None and rate < policy.minimum_rate:
                failures.add("outside_" + k)
        danger = self.danger_h + self.today_danger_h
        # a day still open at the end is partial: its DLI is not judged, its other
        # hours count like those of a closed partial day (read only, no double count)
        open_day = self.day_hours > 0
        good = self.good + (self.today if open_day else 0)
        unjudged = self.stats["dli_unjudged_days"] + (1 if open_day else 0)
        if danger > policy.allowed_danger_h:
            failures.update(self.failures)
        if policy.unmet_scope == "essential":
            if essential > 1e-9:
                failures.add("essential_unmet")
        elif unmet > 1e-9:
            failures.add("unmet_load")
        lines = bool(self.danger_lines)
        # a needed value that was missing: the evaluation is incomplete, so the run
        # is not a pass and no saving may be recognised from it. Not the same as an
        # undefined danger line, a partial day's DLI or the inactive day/night bound.
        incomplete = sorted(k for k in self.bounds if self.stats[k + "_missing_h"] > 0)
        if incomplete:
            failures.add("evaluation_incomplete")
        return dict(
            self.stats,
            **{"diag_" + k: v for k, v in self.diag.items()},
            numeric_in_range_rate=good / self.hours,
            danger_lines="|".join(self.danger_lines),
            danger_lines_missing="|".join(self.danger_lines_missing),
            # None = no danger line defined for this crop (not "no danger")
            danger_evaluated=lines,
            evaluation_complete=not incomplete,
            evaluation_missing="|".join(incomplete),
            safety_scope="ranges and danger lines" if lines else "ranges only: no danger lines defined",
            dli_unjudged_days=unjudged,
            minimum_rate=policy.minimum_rate,
            allowed_danger_h=policy.allowed_danger_h,
            unmet_scope=policy.unmet_scope,
            essential_unmet_kwh=essential,
            crop_danger_h=danger if lines else None,
            crop_hazards="|".join(sorted(self.failures)),
            safety_pass=not failures,
            safety_failures="|".join(sorted(failures)),
        )
