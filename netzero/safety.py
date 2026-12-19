"""Numeric compliance at decision boundaries, separate from fuzzy membership."""

from collections import defaultdict

from hydroponic_env.rootzone import relative_humidity_pct, vapor_pressure_deficit_kpa


def deviation(x, bounds):
    lo, hi = bounds
    return max(0, lo - x if lo is not None else 0, x - hi if hi is not None else 0)


class Safety:
    def __init__(self, crop):
        raw = crop.profile["raw_growth_params"]
        self.bounds = dict(crop.optimal_ranges)
        self.bounds.update(
            air_day=raw["air_temp_optimal"],
            air_night=raw["air_temp_night"],
            humidity=raw["humidity_pct"],
            water_temperature=raw["water_temp_range"],
            do=raw["do_mg_l"],
            pH=raw["ph_optimal"],
            EC=raw["ec_vegetative"],
            dli=raw["dli"],
        )
        self.limits = crop.profile.get("danger_limits", {})
        self.stats = defaultdict(float)
        self.run = defaultdict(float)
        self.failures = set()
        self.wet = self.good = self.today = self.hours = 0

    def record(self, name, value, hours):
        delta = deviation(value, self.bounds[name])
        self.stats[name + "_hours"] += hours
        self.stats[name + "_outside_h"] += hours if delta else 0
        self.run[name] = self.run[name] + hours if delta else 0
        for suffix, x in [("_max_deviation", delta), ("_longest_h", self.run[name])]:
            self.stats[name + suffix] = max(self.stats[name + suffix], x)
        if name in self.limits and deviation(value, self.limits[name]):
            self.failures.add(name)
        return delta == 0

    def step(self, state, values, pressure, daylight, end_day, hours):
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
        if self.limits:
            if rh >= self.limits["humidity_ge"]:
                self.failures.add("humidity")
            if self.wet >= self.limits["wet_hours_ge"]:
                self.failures.add("wet")
        air = "air_day" if daylight else "air_night"
        self.run["air_night" if daylight else "air_day"] = 0
        readings = dict(values, humidity=rh, do=state.dissolved_oxygen_mg_l)
        readings[air] = state.air_temperature_c
        ok = [self.record(k, v, hours) for k, v in readings.items()]
        self.today += hours if all(ok) else 0
        self.hours += hours
        if end_day:
            if self.record("dli", state.daily_dli_mol_m2, 24):
                self.good += self.today
            self.today = 0

    def metrics(self, unmet):
        for k in self.bounds:
            h = self.stats[k + "_hours"]
            self.stats[k + "_rate"] = (
                1 - self.stats[k + "_outside_h"] / h if h else None
            )
        if self.good < self.hours:
            self.failures.add("outside_target")
        if unmet > 1e-9:
            self.failures.add("unmet_load")
        return dict(
            self.stats,
            numeric_in_range_rate=self.good / self.hours,
            safety_pass=not self.failures,
            safety_failures="|".join(sorted(self.failures)),
        )
