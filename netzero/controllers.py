"""Controllers compared in the experiments.

A 흔한 방식       ThresholdController      fixed thresholds + timers (common practice baseline)
B 경고 시에만 계산 FuzzyOptimizer(legacy)   optimise only on 경고+, fixed priors, flat Wh cost (reference only)
C 학습형           FuzzyOptimizer(learned)  optimise every step, learned dynamics, 3-step lookahead
D 탄소 반영        FuzzyOptimizer(carbon)   C + hourly carbon intensity and price in the energy term,
                            plus pre-cooling of the reservoir before dirtier/pricier hours
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .facility import Control, Facility, FUNCTIONS, shade_fractions
from .fuzzy import CropModel
from .grid import GridProfile
from .criteria import (
    CRITERIA_DIRECTIONS,
    OBSERVATION_KEYS,
    PREDICTION_ROLES,
    Criteria,
    dli_outlook,
    local_date,
    local_hours_left,
    local_seconds_since_midnight,
    readings_from_observation,
)
from .energy_estimate import CandidateEnergy, EnergyEstimator
from .air_model import AirModel, OutdoorAir
from .lighting import REOPEN_SUN, STRONG_SUN, LightPlan, simple_light, simple_shade
from .model import LearnedDynamics
from .temperature_schedule import AirBand

# lexicographic safety rank of a candidate, in this order (see FuzzyOptimizer._safety_key)
SAFETY_KEY = (
    "aggravated_observed_dangers",
    "predicted_dangers",
    "danger_deviation",
    "aggravated_observed",
    "crop_range_missed",
    "predicted_outside",
    "deviation",
    "learned_deviation",
    "unaddressed_observed",
    "uncertain_actions",
)

# simple controller: wait between heating and cooling, and the distance outside the band that ends it
CHANGEOVER_WAIT_H = 1.0
CLIMATE_KINDS = ("heat", "backup", "cool", "fan", "dry")
FAR_OUTSIDE_C = 3.0
# heat pump run time per interval: size of one step, and how far inside the band it steps down
STEP_SHARE = 1.0 / 3.0
STEP_DOWN_C = 1.0

# criteria predicted by the air model -> (its variables, all needed)
AIR_CRITERIA = {"air": ("air_temperature",), "humidity": ("air_temperature", "vapor_g_kg")}
# Every stage is strict except "deviation". It is reached with different values only when no
# candidate keeps the crop's own ranges, or among those that do (then only the narrower air band
# differs). There, sums closer than 0.1 count as equal: over the weights 1 + 0.5 + 0.5 that is 5 %
# of a range width, e.g. 0.25 degC of a 5 degC range (an assumption). The states of the older
# model (water temperature, flow, EC, turbidity) are compared strictly again after it, before energy.
# the dehumidifier joins the comparison from this far below the humidity limit; it only widens the
# choice (assumed value)
DRYER_MARGIN_PCT = 10.0
SHADE_MARGIN_C = 1.0
STAGE_TOLERANCE = {"danger_deviation": 1e-6, "deviation": 0.1, "learned_deviation": 1e-6}
# Saving mode (28), used when the air is predicted: the danger stages are unchanged and come first.
# After them a range miss is no longer avoided at any price: deviation and energy are added up.
# With water_first the water temperature is kept before that, whatever it costs.
SAVING_KEY = ("aggravated_observed_dangers", "predicted_dangers", "danger_deviation", "aggravated_observed",
              "water_quality_outside", "water_temperature_deviation", "deviation_and_energy", "unaddressed_observed", "uncertain_actions")
LEARNED_CRITERIA = tuple(name for name, role in PREDICTION_ROLES.items() if role == "learned")
from .simulator import Climate


@dataclass
class Context:
    """t: hour index (legacy 60-min path: the step itself).

    time_h / step_h put predictions on the control time axis: the k-th predicted
    state is at time_h + k * step_h hours (relative to the run start), so a
    15-minute run queries weather/grid at quarter hours, not at t + k hours.
    Without time_h the legacy behaviour is kept (time_h = t, step_h = 1)."""

    t: int
    climate: Climate
    grid: GridProfile
    time_h: Optional[float] = None
    step_h: float = 1.0
    # ISO-8601 time of this decision with its UTC offset (local day, DLI); None if unknown
    timestamp: Optional[str] = None
    # shared time-of-day air band (netzero.temperature_schedule); None on the legacy path
    air_band: Optional[AirBand] = None

    def at(self, k: int = 0) -> float:
        """Time (hours since run start) of the state k control steps ahead."""
        base = float(self.t) if self.time_h is None else float(self.time_h)
        return base + k * float(self.step_h)

    def steps_for_hours(self, hours: float) -> int:
        """Number of control steps covering an hour-based window (at least 1)."""
        return max(1, int(round(float(hours) / float(self.step_h))))


def _at(ctx, k: int = 0) -> float:
    """Context.at for any context object; duck-typed contexts with only t use t + k."""
    at = getattr(ctx, "at", None)
    return at(k) if callable(at) else float(ctx.t) + k


def _steps_for_hours(ctx, hours: float) -> int:
    step_h = float(getattr(ctx, "step_h", 1.0) or 1.0)
    return max(1, int(round(float(hours) / step_h)))


def _outdoor_air(ctx, hour: float) -> Optional[OutdoorAir]:
    """Outdoor air observed now or issued for `hour`; None on paths without weather points."""
    point_at = getattr(getattr(ctx, "climate", None), "point_at", None)
    return OutdoorAir.from_weather(point_at(hour)) if point_at is not None else None


def _valid(obs: Mapping[str, float]) -> Dict[str, float]:
    """The readings of an observation that are present and valid."""
    mask = getattr(obs, "valid_mask", None)
    return {k: float(obs[k]) for k in obs if mask is None or mask.get(k, False)}


class Controller:
    label = "?"
    name = "controller"
    model: Optional[LearnedDynamics] = None
    air: Optional[AirModel] = None
    # failed/unavailable devices reported by the capability set; never commanded
    unavailable: frozenset = frozenset()

    def set_unavailable(self, device_ids) -> None:
        self.unavailable = frozenset(device_ids)

    def _safe_idle(self) -> Control:
        """Idle control with unavailable devices at 0."""
        u = self.facility.idle_control()
        for device_id in self.unavailable:
            if device_id in u:
                u[device_id] = 0.0
        return u

    @staticmethod
    def _invalid_inputs(obs: Mapping[str, float], required: Sequence[str]) -> List[str]:
        valid_mask = getattr(obs, "valid_mask", None)
        if valid_mask is None:
            return []
        return [name for name in required if not valid_mask.get(name, False)]

    def decide(self, obs: Mapping[str, float], ctx: Context) -> Tuple[Control, Dict[str, object]]:
        raise NotImplementedError

    last_update: Optional[Dict[str, object]] = None

    def observe(self, obs: Mapping[str, float], control: Control, ctx: Context, obs_next: Mapping[str, float]) -> None:
        """Learn from one transition. `control` must be what the devices actually did
        over the interval, in device units (see LegacyControllerAdapter.observe).
        Transitions with an invalid observation before or after are skipped."""
        if self.model is None:
            self.last_update = {"updated": False, "reason": "학습 모델 없음"}
            return
        modeled = ("water_temperature", "flow_ratio", "EC", "turbidity")
        invalid = self._invalid_inputs(obs, modeled) + [f"next:{v}" for v in self._invalid_inputs(obs_next, modeled)]
        if invalid:
            self.last_update = {"updated": False, "reason": "관측 불량", "invalid_inputs": invalid}
            self.model.note_skipped("invalid_observation")
            return
        if not self.model.learn:
            self.last_update = {"updated": False, "reason": "학습 꺼짐"}
            return
        now = _at(ctx, 0)
        outdoor = _outdoor_air(ctx, now)
        if self.air is not None and outdoor is not None:
            self.air.learn_from(_valid(obs), control, outdoor, ctx.climate.sun(now), _valid(obs_next))
        results = self.model.update(obs, control, ctx.climate.outdoor_temp(now), ctx.climate.sun(now), obs_next)
        updated = sorted(var for var, r in results.items() if r.get("updated"))
        # updated only when at least one variable was actually updated
        self.last_update = {"updated": bool(updated), "time_h": now, "updated_vars": updated,
                            "variables": {var: {k: v for k, v in r.items() if k != "error"}
                                          for var, r in results.items()}}
        if not updated:
            self.last_update["reason"] = "모든 변수 제외"
            self.model.note_skipped("all_variables_excluded")

    def set_facility(self, facility: Facility) -> None:
        self.facility = facility
        if self.model is not None:
            self.model.rebuild(facility)
        if self.air is not None:
            self.air.rebuild(facility)


# ----------------------------------------------------------------------------
class ThresholdController(Controller):
    """Deadband thresholds around crop targets plus fixed circulation timer."""

    label = "A"
    name = "Fixed thresholds"
    # settings of the simple rules, tuned in netzero.carbon_tuning like the strength of the adaptive one
    slack_c = 0.0                              # heating and cooling start this far outside the shared band
    serve_water = True                         # the heat pump also runs for the water temperature
    water_effort = False                       # cool for warm water down to the band's lower edge, at rising output
    humid_early_pct = 0.0                      # the humidistat starts this far below the limit
    shade_sun = (STRONG_SUN, REOPEN_SUN)       # the curtain closes above / reopens below (of 800 W/m2)

    def __init__(self, facility: Facility, crop: CropModel, pump_timer_fraction: float = 0.67) -> None:
        self.facility = facility
        self.crop = crop
        self.pump_timer_fraction = pump_timer_fraction
        self.model = None
        self.criteria = Criteria.from_crop(crop)
        self._running: Dict[str, bool] = {}   # thermostat and humidistat contacts
        self._climate_before: Dict[str, bool] = dict.fromkeys(CLIMATE_KINDS, 0.0)
        self._heated_h = self._cooled_h = -math.inf

    def _contact(self, name: str, on: bool, off: bool) -> bool:
        """A switch with a dead band: closes on `on`, opens on `off`, else stays."""
        self._running[name] = on or (self._running.get(name, False) and not off)
        return self._running[name]

    def _low_fan(self) -> float:
        fans = [d for d in self.facility.devices if d.type == "ventilation_fan" and d.id not in self.unavailable]
        return min((min(v for v in d.levels if v > 0) / max(d.levels) for d in fans), default=1.0)

    def _climate_rules(self, obs: Mapping[str, float], outdoor: float, band: AirBand,
                       now_h: float) -> Dict[str, float]:
        """Share of the interval each device kind runs (0 to 1).

        One simple rule per device kind, each on its own reading (common practice):
        thermostat heating, ventilation before cooling, humidistat fan. The second stage
        (backup heater, cooling while the outdoor air is cooler) starts only when the first
        stage already ran in full and was not enough. Heating and cooling change over with a wait.
        The heat pump also serves the water when it leaves its range, if the air allows it."""
        readings = readings_from_observation(obs)
        air, rh, water = readings["air"], readings["humidity"], readings["water_temperature"]
        off = dict.fromkeys(CLIMATE_KINDS, 0.0)
        if air is None:
            self._running.clear()
            self._climate_before = off
            return off
        before = self._climate_before
        has_dryer = any(d.type == "dehumidifier" and d.id not in self.unavailable for d in self.facility.devices)
        lo = band.lo - self.slack_c if band.lo is not None else -math.inf
        hi = band.hi + self.slack_c if band.hi is not None else math.inf
        w_lo, w_hi = self.criteria.bounds["water_temperature"] if self.serve_water else (None, None)
        rh_hi = self.criteria.bounds.get("humidity", (None, None))[1]
        fresh = outdoor < air - 1.0
        heat = self._contact("heat", air < lo, air > lo + 2.0 * STEP_DOWN_C)
        backup = self._contact("backup", air < lo - 2.0 and before["heat"] >= 1.0, air > lo)
        vent = self._contact("vent", air > hi and fresh, air < hi - 1.0 or not fresh)
        cool = self._contact("cool", air > hi + 1.0 and before["fan"] >= 1.0 if fresh else air > hi, air < hi - 2.0 * STEP_DOWN_C)
        humid = rh is not None and rh_hi is not None and self._contact(
            "humid", rh > rh_hi - self.humid_early_pct, rh < rh_hi - self.humid_early_pct - 5.0)
        heat = heat or (w_lo is not None and water < w_lo and air < hi and not cool)
        warm_water = w_hi is not None and water > w_hi and air > lo + (0.0 if self.water_effort else 1.0)
        cool = not heat and (cool or warm_water)
        # changeover wait, given up when the air is far outside the band
        if heat and now_h - self._cooled_h < CHANGEOVER_WAIT_H and air > lo - FAR_OUTSIDE_C:
            heat = backup = False
        if now_h - self._heated_h < CHANGEOVER_WAIT_H and air < hi + FAR_OUTSIDE_C:
            cool = vent = False
        # step control of the heat pump: one step longer while the air is outside the band,
        # one step shorter once it is well inside, all the time when it is far outside
        def share(kind: str, on: bool, outside: float) -> float:
            if not on:
                return 0.0
            if outside > FAR_OUTSIDE_C:
                return 1.0
            step = 1 if outside > 0 else -1 if outside < -STEP_DOWN_C else 0
            return min(1.0, max(STEP_SHARE, before[kind] + step * STEP_SHARE))

        out = {"heat": share("heat", heat, lo - air), "backup": float(heat and backup),
               "cool": share("cool", cool, max(air - hi, water - w_hi) if warm_water and self.water_effort else air - hi),
               "fan": 0.0}
        # two-speed fan: low for humidity and as the first step against heat, then high
        if not heat and (vent or (humid and outdoor < air)):
            out["fan"] = 1.0 if vent and (air > hi + 1.0 or before["fan"] > 0) else self._low_fan()
        # a dehumidifier, where there is one, is the second stage of the humidistat: it runs when
        # airing is not possible or was not enough, and never together with the fan
        dry = has_dryer and humid and not vent and (not out["fan"] or before["fan"] > 0 or before["dry"] > 0)
        out["dry"] = float(dry)
        if dry:
            out["fan"] = 0.0
        if heat:
            self._heated_h = now_h
        if cool:
            self._cooled_h = now_h
        self._climate_before = out
        return out

    def decide(self, obs: Mapping[str, float], ctx: Context) -> Tuple[Control, Dict[str, object]]:
        invalid = self._invalid_inputs(obs, ("water_temperature", "flow_ratio", "EC", "turbidity"))
        if invalid:
            return self._safe_idle(), {"mode": "sensor_invalid", "invalid_inputs": invalid}
        tg = self.crop.targets
        wt, fr, ec = obs["water_temperature"], obs["flow_ratio"], obs["EC"]
        outdoor = ctx.climate.outdoor_temp(_at(ctx, 0))
        band = getattr(ctx, "air_band", None)
        climate = self._climate_rules(obs, outdoor, band, _at(ctx, 0)) if band is not None else None
        u = self._safe_idle()
        for d in self.facility.devices:
            if d.id in self.unavailable:
                continue
            top = max(d.levels)
            mid = d.levels[len(d.levels) // 2]
            if d.type == "shade_curtain":
                self._running["shade"] = simple_shade(
                    _valid(obs).get("DLI"), (self.criteria.bounds.get("dli") or (None, None))[0],
                    ctx.climate.sun(_at(ctx, 0)), self._running.get("shade", False), self.shade_sun)
                u[d.id] = top if self._running["shade"] else 0.0
                continue
            if d.type == "grow_light":
                if simple_light(_valid(obs).get("DLI"), (self.criteria.bounds.get("dli") or (None, None))[0],
                                ctx.climate.sun(_at(ctx, 0)), ctx.timestamp):
                    u[d.id] = top
                continue
            if climate is not None:
                kind = ("fan" if d.type == "ventilation_fan" else "dry" if d.type == "dehumidifier" else "backup" if d.type == "fuel_heater" else
                        "heat" if "air_temp_up" in d.functions else "cool" if "air_temp_down" in d.functions else None)
                if kind is not None:
                    if climate[kind] > 0:
                        u[d.id] = min((v for v in d.levels if v > 0), key=lambda v: abs(v - climate[kind] * top))
                    continue
            # air heaters/coolers serve the water roles indirectly (Device.serves)
            if d.serves("water_temp_down") and d.type != "ventilation_fan":
                if wt > tg["water_temperature"] + 1.0:
                    u[d.id] = top
                elif wt > tg["water_temperature"] + 0.3:
                    u[d.id] = mid
            elif d.type == "ventilation_fan":
                if outdoor < wt - 1.0 and wt > tg["water_temperature"] - 0.5:
                    u[d.id] = top
            if d.serves("water_temp_up"):
                # thermostat heating, mirrored from cooling; a fuel heater is backup only
                backup = d.type == "fuel_heater"
                if wt < tg["water_temperature"] - (1.5 if backup else 1.0):
                    u[d.id] = top
                elif not backup and wt < tg["water_temperature"] - 0.3:
                    u[d.id] = mid
            if "flow_up" in d.functions:
                timer = min(d.levels, key=lambda x: abs(x - top * self.pump_timer_fraction))
                u[d.id] = top if (fr < 0.95 or obs["turbidity"] > 0.7) else timer
            if "ec_up" in d.functions and ec < tg["EC"] - 0.1:
                u[d.id] = mid
            if "ec_down" in d.functions and ec > self.crop.optimal_ranges.get("EC", (tg["EC"], tg["EC"]))[1] + 0.05:
                u[d.id] = mid
        info: Dict[str, object] = {"mode": "threshold"}
        if climate is not None:
            info.update(air_phase=band.phase, climate_rules=climate)
        conflicts = self.facility.exclusive_conflicts(u)
        if conflicts:
            # same exclusive group (one outdoor unit) asked to heat and cool: run neither
            for ids in conflicts.values():
                for device_id in ids:
                    u[device_id] = 0.0 if 0.0 in self.facility.device(device_id).levels else self.facility.device(device_id).min_level
            info["exclusive_conflicts"] = conflicts
        return u, info


# ----------------------------------------------------------------------------
@dataclass
class OptimizerWeights:
    risk: float = 1.0
    energy: float = 6.0
    resource: float = 2.0
    change: float = 0.5
    over_control: float = 6.0
    comfort: float = 4.0
    # saving mode: deviation (range widths, summed over the horizon) that one kWh must remove to be worth it.
    # water_first: the water temperature is kept before that and not traded. None = keep the ranges first, whatever it costs
    # 2.0 without water_first: least CO2 that protects the crop like the standard controller, chosen on
    # Jeju January and Da Nang August only, three seeds (netzero.carbon_tuning)
    deviation_per_kwh: Optional[float] = 2.0
    water_first: bool = False
    range_margin: float = 0.75
    range_tolerance: float = 0.1
    energy_normalizer_kwh: float = 0.25
    resource_normalizer_ml: float = 40.0
    water_normalizer_l: float = 20.0
    # pre-cooling (D only): value cold stored now at the cost it avoids later
    precool_window_h: int = 8
    precool_floor_frac: float = 0.25  # do not pre-cool below lo + frac * width
    w_carbon: float = 0.7
    w_price: float = 0.3
    infeasible_penalty: float = 1000.0
    # load the PV, battery and grid cannot serve (outage): the device would not run
    unmet: float = 10.0


class FuzzyOptimizer(Controller):
    def __init__(
        self,
        facility: Facility,
        crop: CropModel,
        *,
        label: str,
        name: str,
        always: bool,
        learn: bool,
        carbon: bool,
        horizon: int,
        weights: Optional[OptimizerWeights] = None,
    ) -> None:
        self.facility = facility
        self.crop = crop
        self.label = label
        self.name = name
        self.always = always
        self.carbon = carbon
        self.precool = carbon
        self.energy_estimator: Optional[EnergyEstimator] = None
        self.horizon = max(1, int(horizon))
        self.w = weights or OptimizerWeights()
        self.model = LearnedDynamics(facility, learn=learn)
        self.air = AirModel(facility, learn=learn)
        self.prev: Control = facility.idle_control()
        # same bounds and danger lines as the after-the-fact safety evaluation
        self.crop_criteria = Criteria.from_crop(crop)
        self.criteria = self.crop_criteria

    # ------------------------------------------------------------------
    def needed_functions(self, obs: Mapping[str, float], daylight: Optional[bool] = None,
                         outdoor: Optional[float] = None) -> List[str]:
        """Which functions could help now. Devices outside these stay at minimum.

        With `daylight` known, states the model does not predict but whose device
        sign is known (air temperature, DO) also open their devices when the
        observation is outside the safety bounds."""
        rng = self.crop.optimal_ranges
        tg = self.crop.targets
        need = []
        wt_lo, wt_hi = rng.get("water_temperature", (tg["water_temperature"] - 2, tg["water_temperature"] + 2))
        if obs["water_temperature"] > wt_lo:
            need.append("water_temp_down")
        if obs["water_temperature"] < wt_hi:
            need.append("water_temp_up")
        if obs["flow_ratio"] < rng.get("flow_ratio", (0.9, 1.05))[1]:
            need.append("flow_up")
        if obs["EC"] < tg["EC"]:
            need.append("ec_up")
        if obs["EC"] > tg["EC"]:
            need.append("ec_down")
        if obs["turbidity"] > 0.3:
            need.append("turbidity_down")
        if daylight is not None:
            readings = readings_from_observation(obs)
            for name in ("air", "do", "humidity"):
                needed_sign = self._needed_sign(name, readings.get(name), daylight)
                for role, (target, sign) in CRITERIA_DIRECTIONS.items():
                    if target == name and sign == needed_sign and role not in need:
                        need.append(role)
            # a fan moves the air toward the outdoor air: open it when that is the needed way
            air_sign = self._needed_sign("air", readings.get("air"), daylight)
            if (air_sign != 0 and "air_exchange" not in need and outdoor is not None
                    and readings.get("air") is not None
                    and (float(outdoor) - float(readings["air"])) * air_sign > 0):
                need.append("air_exchange")
        return need

    _first_timestamp: Optional[str] = None

    def _observed_safety(self, obs, ctx, observed, daylight: bool) -> Dict[str, object]:
        """What the observation says against the shared criteria, on every return path."""
        ts = getattr(ctx, "timestamp", None)
        if ts and self._first_timestamp is None:
            self._first_timestamp = ts
        hours_left = local_hours_left(ts) if ts else None
        # the day the run started in is partial unless the run started at local midnight
        partial = bool(ts and self._first_timestamp and local_date(ts) == local_date(self._first_timestamp)
                       and local_seconds_since_midnight(self._first_timestamp) > 0)
        try:
            dli_value = obs["DLI"] if (getattr(obs, "valid_mask", None) or {}).get("DLI", True) else None
        except (KeyError, TypeError, ValueError):
            dli_value = None
        dli_bounds = self.criteria.bounds.get("dli") or (None, None)
        return {
            "daylight": daylight,
            "observed_outside": sorted(observed.outside),
            "observed_dangers": sorted(observed.dangers),
            # no danger line for a crop (e.g. lettuce) means "not judged", not "safe"
            "danger_lines": sorted(self.criteria.limits),
            "uncertain": {
                "missing": sorted(observed.missing),
                "not_predicted": sorted(n for n in observed.outside if PREDICTION_ROLES.get(n) != "learned"),
                "local_time": None if ts else "no timestamp: day boundary unknown",
            },
            "dli": {
                "value": dli_value,
                "hours_left": hours_left,
                "partial_day": partial,
                "outlook": dli_outlook(float(dli_value), dli_bounds, hours_left, None, partial_day=partial)
                if dli_value is not None else "unknown",
            },
        }

    def _needed_sign(self, name: str, value: Optional[float], daylight: bool) -> int:
        """+1 below the safety bounds, -1 above, 0 inside or unknown."""
        bounds = self.criteria.bounds.get(self.criteria.resolve(name, daylight))
        if value is None or bounds is None:
            return 0
        lo, hi = bounds
        if lo is not None and value < lo:
            return +1
        if hi is not None and value > hi:
            return -1
        return 0

    def _direct_signs(self, control: Control, name: str, readings, outdoor: Optional[float]) -> List[int]:
        """Signs of the direct effect each running device has on an unpredicted state.

        +1/-1 from the device roles (CRITERIA_DIRECTIONS). A ventilation fan moves
        indoor air toward the outdoor air: its sign on "air" is sign(outdoor - air)
        when both are known, and 0 (direction unknown) otherwise."""
        signs: List[int] = []
        for d in self.facility.devices:
            if d.id in self.unavailable or control.get(d.id, 0.0) <= d.min_level:
                continue
            for role in d.functions:
                target = CRITERIA_DIRECTIONS.get(role)
                if target is not None and target[0] == name:
                    signs.append(target[1])
            if name == "air" and d.type == "ventilation_fan":
                air = readings.get("air")
                if air is None or outdoor is None or not math.isfinite(float(outdoor)):
                    signs.append(0)
                elif abs(float(outdoor) - float(air)) > 1e-9:
                    signs.append(1 if float(outdoor) > float(air) else -1)
        return signs

    def _pushes_toward(self, control: Control, name: str, value: Optional[float], daylight: bool,
                       readings=None, outdoor: Optional[float] = None) -> bool:
        """A running device moves the state back toward its bounds and none moves it away."""
        needed = self._needed_sign(name, value, daylight)
        if needed == 0:
            return False
        signs = self._direct_signs(control, name, readings or {name: value}, outdoor)
        return needed in signs and -needed not in signs

    def _observed_actions(self, control: Control, readings, observed, daylight: bool,
                          outdoor: Optional[float]) -> Dict[str, List[str]]:
        """Direct actions on observed, unpredicted states (step 11).

        aggravated  observed outside its bounds and a running device pushes it further
                    out (also when another device pushes it back: opposite commands)
        uncertain   a running device acts on it but its reading is missing or the
                    direction is unknown: never counted as safe (a state can be both
                    aggravated and uncertain; the confirmed aggravation ranks first)"""
        aggravated, uncertain = [], []
        for name in sorted(set(t for t, _ in CRITERIA_DIRECTIONS.values()) | {"air"}):
            if PREDICTION_ROLES.get(name) == "learned":
                continue
            signs = self._direct_signs(control, name, readings, outdoor)
            if not signs:
                continue
            value = readings.get(name)
            if value is None or 0 in signs:
                uncertain.append(name)
            if value is None:
                continue
            # a device with a confirmed wrong sign is aggravation even when another
            # device's direction is unknown
            needed = self._needed_sign(name, value, daylight)
            if needed != 0 and name in observed.outside and -needed in signs:
                aggravated.append(name)
        return {"aggravated": aggravated, "uncertain": uncertain}

    def _light(self, obs, ctx) -> Tuple[Control, str, Optional[Dict[str, object]]]:
        """Fixed levels of the grow light and the curtain, whether the curtain is free, and why.
        The daily light plan decides before the other devices are compared."""
        def device(kind: str):
            return next((d for d in self.facility.devices if d.type == kind and d.id not in self.unavailable), None)

        lamp, curtain = device("grow_light"), device("shade_curtain")
        if lamp is None and curtain is None:
            return {}, "open", None
        if self._light_plan is None:
            raw = {d["id"]: d for d in self.facility.raw["devices"]}
            self._light_plan = LightPlan(
                raw[lamp.id]["physical"]["effects_per_hour_at_full_output"]["led_ppfd_umol_m2_s"] if lamp else 0.0,
                shade_fractions(self.facility)[curtain.id] if curtain else 0.0)
        step_h, last = float(getattr(ctx, "step_h", 1.0)), self.prev or {}
        self._light_plan.note(lamp is not None and last.get(lamp.id, 0.0) > 0,
                              last.get(curtain.id, 0.0) / max(curtain.levels) if curtain is not None else 0.0, step_h)
        dli_min, dli_max = self.criteria.bounds.get("dli") or (None, None)
        on, position, info = self._light_plan.decide(
            _valid(obs).get("DLI"), dli_min, dli_max, ctx.climate.sun(_at(ctx, 0)), getattr(ctx, "timestamp", None), step_h)
        fixed: Control = {}
        if lamp is not None:
            fixed[lamp.id] = max(lamp.levels) if on else lamp.min_level
        if curtain is not None:
            fixed[curtain.id] = max(curtain.levels) if position == "closed" else 0.0
        return fixed, position, info

    _light_plan: Optional[LightPlan] = None

    def _allowed(self, control: Control) -> bool:
        """Operating rules shared with the simple controller: never heat and cool the air at the
        same time, never dry the air while airing the house, and burn fuel only when every available electric air heater runs in full."""
        on = [d for d in self.facility.devices if control.get(d.id, 0.0) > d.min_level]
        roles = {f for d in on for f in d.functions}
        if {"air_temp_up", "air_temp_down"} <= roles:
            return False
        if {"dehumidifier", "ventilation_fan"} <= {d.type for d in on}:
            return False
        if any(d.type == "fuel_heater" for d in on):
            return all(control.get(d.id, 0.0) >= max(d.levels) for d in self.facility.devices
                       if d.type != "fuel_heater" and "air_temp_up" in d.functions and d.id not in self.unavailable)
        return True

    def _predicted_criteria(self, readings, outdoor_air: Optional[OutdoorAir]) -> Tuple[str, ...]:
        """Criteria judged on a prediction now: the air ones only with outdoor air data, a
        valid reading and a model that has learned from enough transitions."""
        if outdoor_air is None or readings.get("air") is None or readings.get("water_temperature") is None:
            return LEARNED_CRITERIA
        return LEARNED_CRITERIA + tuple(
            name for name, needs in AIR_CRITERIA.items()
            if readings.get(name) is not None and all(self.air.ready(v) for v in needs))

    def _safety_key(self, states, control: Control, readings, observed, daylight: bool,
                    outdoor: Optional[float] = None, predicted: Tuple[str, ...] = LEARNED_CRITERIA):
        """Lexicographic safety rank of one candidate (smaller is safer), see SAFETY_KEY:
        0 observed danger states this candidate pushes further out,
        1 predicted danger lines crossed + observed danger states left unaddressed,
        2 normalised deviation of the predicted states past a danger line,
        3 observed outside states it pushes further out,
        4 whether any predicted state leaves the crop's own range (not the narrower air band),
        5 predicted water, flow, EC and turbidity outside their bounds (count),
        6 normalised deviation of all predicted states (later steps weigh 0.5), with a tolerance,
        7 the part of water, flow, EC and turbidity in it, strict,
        8 observed violations of unpredicted states it does not push back,
        9 direct actions on states whose reading or direction is unknown."""
        dangers, outside, dev, danger_dev = set(), set(), 0.0, 0.0
        learned_dev, water_dev, crop_missed = 0.0, 0.0, False
        for k, x in enumerate(states):
            r = dict(readings)
            for name in predicted:
                if r.get(name) is not None:
                    r[name] = float(x[OBSERVATION_KEYS[name]])
            res = self.criteria.evaluate(r, daylight=daylight, names=predicted)
            dangers |= res.dangers
            outside |= res.outside
            weight = 1.0 if k == 0 else 0.5
            dev += weight * sum(res.normalized.values())
            learned_dev += weight * sum(v for n, v in res.normalized.items() if n in LEARNED_CRITERIA)
            water_dev += weight * res.normalized.get("water_temperature", 0.0)
            crop_missed |= bool(self.crop_criteria.evaluate(r, daylight=daylight, names=predicted).outside)
            # size past the danger line itself, not past the optimal range
            danger_dev += (1.0 if k == 0 else 0.5) * sum(
                self.criteria.danger_excess(n, float(r[n]), daylight) for n in res.dangers)
        unaddressed = sorted(
            name for name in observed.outside - set(predicted)
            if not (PREDICTION_ROLES.get(name) == "direction_only"
                    and self._pushes_toward(control, name, readings.get(name), daylight, readings, outdoor))
        )
        # an observed danger nobody can act on (e.g. pH) weighs the same on every candidate
        unaddressed_dangers = sorted(n for n in unaddressed if n in observed.dangers
                                     and self._can_address(n, readings, daylight, outdoor))
        actions = self._observed_actions(control, readings, observed, daylight, outdoor)
        # the size of the effect is known for a predicted state, so its direction alone no longer
        # ranks a candidate - except in observed danger, which nothing may push further out
        aggravated = [n for n in actions["aggravated"] if n not in AIR_CRITERIA or n not in predicted or n in observed.dangers]
        key = (
            sum(1 for n in aggravated if n in observed.dangers),
            len(dangers) + len(unaddressed_dangers),
            round(danger_dev, 4),
            len(aggravated),
            int(crop_missed),
            len(outside & set(LEARNED_CRITERIA)),
            round(dev, 4),
            round(learned_dev, 4),
            len(unaddressed),
            len(actions["uncertain"]),
        )
        return key, {"dangers": sorted(dangers), "outside": sorted(outside), "unaddressed": unaddressed,
                     "unaddressed_dangers": unaddressed_dangers, "aggravated": aggravated,
                     "uncertain_actions": actions["uncertain"], "water_deviation": round(water_dev, 4)}

    def _can_address(self, name: str, readings, daylight: bool, outdoor: Optional[float]) -> bool:
        """Some available device could push this observed state back (all at full output)."""
        full = {d.id: max(d.levels) for d in self.facility.devices}
        needed = self._needed_sign(name, readings.get(name), daylight)
        if needed == 0:
            return False
        for d in self.facility.devices:
            if d.id in self.unavailable:
                continue
            if needed in self._direct_signs({d.id: full[d.id]}, name, readings, outdoor):
                return True
        return False

    def set_energy_estimator(self, estimator: Optional[EnergyEstimator]) -> None:
        """Cost candidates by estimated purchase and fuel instead of rated power."""
        self.energy_estimator = estimator

    def _estimate_energy(self, control: Control, obs: Mapping[str, float], ctx: Context) -> Optional[CandidateEnergy]:
        """Purchase, fuel and carbon of this candidate over the next interval, from the
        public specification, the observed SOC and temperatures and the issued data.
        None when there is no estimator or no issued weather point (legacy runs)."""
        est = self.energy_estimator
        weather_at = getattr(ctx.climate, "point_at", None)
        if est is None or weather_at is None:
            return None
        weather = weather_at(_at(ctx, 0))
        grid_at = getattr(ctx.grid, "point_at", None)
        grid_point = grid_at(_at(ctx, 0)) if grid_at else None
        valid = getattr(obs, "valid_mask", None) or {}

        def reading(key):
            try:
                value = float(obs[key])
            except (KeyError, TypeError, ValueError):
                return None
            return value if valid.get(key, True) and math.isfinite(value) else None

        air = reading("air_temperature")
        return est.estimate(control, weather=weather, grid=grid_point, soc=reading("battery_soc"),
                            air_c=weather.outdoor_temperature_c if air is None else air,
                            water_c=float(obs["water_temperature"]), unavailable=self.unavailable)

    def _settled_energy_term(self, e: CandidateEnergy, grid) -> float:
        """Objective energy term from an estimated settlement.

        B/C: purchased energy (grid electricity + fuel).
        D: weighted carbon and price, each in kWh at the daily mean factor, so
        the same purchase at an hour with the mean factor costs the same as
        before. Carbon = electricity CO2 + fuel CO2, computed separately. With a
        constant (annual) grid factor, moving the same purchase in time changes
        nothing in the carbon part."""
        if not self.carbon:
            return e.purchased_kwh / self.w.energy_normalizer_kwh
        ef_ref = float(grid.ef_mean)
        price_ref = float(grid.price_mean)
        carbon_part = e.co2_kg / ef_ref if ef_ref > 0 else e.purchased_kwh
        # fuel has no price data: counted at the mean electricity price
        price_part = (e.cost / price_ref if price_ref > 0 else e.grid_import_kwh) + e.fuel_kwh
        return (self.w.w_carbon * carbon_part + self.w.w_price * price_part) / self.w.energy_normalizer_kwh

    def _energy_term(self, kwh: float, hour: int, grid: GridProfile) -> float:
        if self.carbon:
            kwh = kwh * grid.weighted_cost_factor(hour, self.w.w_carbon, self.w.w_price)
        return kwh / self.w.energy_normalizer_kwh

    def _over_control(self, control: Control, pred: Mapping[str, float]) -> float:
        pen = 0.0
        for d in self.facility.devices:
            if control.get(d.id, 0.0) <= d.min_level:
                continue
            for var, sign in d.directions().items():
                lo, hi = self.crop.optimal_ranges.get(var, (None, None))
                if lo is None:
                    continue
                width = max(hi - lo, 1e-3)
                x = float(pred.get(var, 0.0))
                if sign < 0 and x < lo:
                    pen += (lo - x) / width
                elif sign > 0 and x > hi:
                    pen += (x - hi) / width
        return pen

    def _discomfort(self, ev) -> float:
        """Continuous distance from the stable sets: sum of (1 - mu_stable).

        Mamdani centroid output is flat inside each label region, so this term
        gives the optimizer a gradient toward the optimal range."""
        tot = 0.0
        for var in ("water_temperature", "flow_ratio", "EC", "turbidity"):
            lbl = self.crop.stable_label(var)
            if lbl is not None:
                tot += 1.0 - float(ev.memberships.get(var, {}).get(lbl, 0.0))
        return tot

    def _violation(self, ev) -> float:
        """Predicted range violation used as the first-priority criterion.

        A variable counts as satisfied when its stable-set membership is at
        least `range_margin` (above the 0.5 used for scoring, to absorb
        prediction error)."""
        v = 0.0
        for var in ("water_temperature", "flow_ratio", "EC", "turbidity"):
            lbl = self.crop.stable_label(var)
            if lbl is None:
                continue
            mu = float(ev.memberships.get(var, {}).get(lbl, 0.0))
            v += max(0.0, self.w.range_margin - mu)
        return round(v, 3)

    def _change(self, control: Control) -> float:
        tot = 0.0
        for d in self.facility.devices:
            span = max(max(d.levels) - d.min_level, 1e-6)
            tot += abs(control.get(d.id, 0.0) - self.prev.get(d.id, d.min_level)) / span
        return tot / max(len(self.facility.devices), 1)

    _last_obs: Optional[Mapping[str, float]] = None
    _last_ctx: Optional[Context] = None

    def _device_kw(self, d) -> float:
        """Electric kW of a device at full output: estimated (COP at the observed and
        issued temperatures) when an estimator is set, otherwise the rated power."""
        est, obs, ctx = self.energy_estimator, self._last_obs, self._last_ctx
        weather_at = getattr(getattr(ctx, "climate", None), "point_at", None)
        if est is None or obs is None or weather_at is None or d.id not in est.equipment:
            return d.power_w / 1000.0
        item = est.equipment[d.id]
        try:
            air = float(obs["air_temperature"])
        except (KeyError, TypeError, ValueError):
            air = float(obs["water_temperature"])
        power = est.device_power({d.id: item.max_level}, air_c=air,
                                 water_c=float(obs["water_temperature"]),
                                 outdoor_c=weather_at(_at(ctx, 0)).outdoor_temperature_c)
        return power[d.id]["electric_w"] / 1000.0

    def _kwh_per_degree(self) -> Optional[float]:
        """Cheapest learned cooling cost (kWh per 1 degC removed) among direct coolers."""
        best = None
        for d in self.facility.devices:
            if not d.serves("water_temp_down") or d.unit != "min" or d.power_w <= 0 or d.id in self.unavailable:
                continue
            eff = self.model.device_effect("water_temperature", d.id)
            if eff is None or eff >= -1e-5 or any(e.model == "exchange" for e in d.effects):
                continue
            kwh = (self._device_kw(d) / 60.0) / (-eff)
            best = kwh if best is None else min(best, kwh)
        return best

    def _precool_plan(self, obs: Mapping[str, float], ctx: Context) -> Optional[Tuple[float, float, float]]:
        """Value of cold stored in the reservoir now.

        Cooling now at cost factor f_now replaces cooling later at f_future,
        minus what leaks back through the walls. Returns (value per degC in
        objective units, floor temperature, upper bound) when cooling will be
        needed within the window, else None."""
        rng = self.crop.optimal_ranges.get("water_temperature")
        if not rng:
            return None
        lo, hi = rng
        width = max(hi - lo, 1e-3)
        # the window is in hours; the model steps once per control interval
        # (8 h = 8 steps at 60 min, 32 steps at 15 min)
        n_steps = _steps_for_hours(ctx, max(1, int(self.w.precool_window_h)))
        clim, grid = ctx.climate, ctx.grid
        # will the water need cooling soon if we do nothing?
        idle = self.facility.idle_control()
        x = dict(obs)
        need_hours = []
        for k in range(n_steps):
            x = self.model.predict(x, idle, clim.outdoor_temp(_at(ctx, k)), clim.sun(_at(ctx, k)))
            if float(x["water_temperature"]) >= hi - 0.25 * width:
                need_hours.append(_at(ctx, k + 1))
        if not need_hours:
            return None
        kwh_per_c = self._kwh_per_degree()
        if kwh_per_c is None:
            return None
        # cost of the hours in which the cooling would otherwise happen
        f_future = sum(grid.weighted_cost_factor(h, self.w.w_carbon, self.w.w_price) for h in need_hours) / len(need_hours)
        coupling = (self.model.coefficients().get("water_temperature") or {}).get("ambient", 0.1)
        # the learned coupling is per control step, so the exponent counts steps
        retention = max(0.0, 1.0 - max(float(coupling), 0.0)) ** (n_steps / 2.0)
        value = self.w.energy * retention * f_future * kwh_per_c / self.w.energy_normalizer_kwh
        return value, lo + self.w.precool_floor_frac * width, hi

    # ------------------------------------------------------------------
    def decide(self, obs: Mapping[str, float], ctx: Context) -> Tuple[Control, Dict[str, object]]:
        daylight = ctx.climate.sun(_at(ctx, 0)) > 0
        # the shared time-of-day band lies inside the crop's range: steering to it is stricter, never looser
        band = getattr(ctx, "air_band", None)
        self.criteria = self.crop_criteria if band is None else self.crop_criteria.with_air_band(band.lo, band.hi)
        readings = readings_from_observation(obs)
        observed = self.criteria.evaluate(readings, daylight=daylight)
        observed_info = self._observed_safety(obs, ctx, observed, daylight)
        observed_info["predicted_criteria"] = sorted(self._predicted_criteria(readings, _outdoor_air(ctx, _at(ctx, 0))))
        observed_info["uncertain"]["not_predicted"] = sorted(observed.outside - set(observed_info["predicted_criteria"]))
        invalid = self._invalid_inputs(obs, ("water_temperature", "pH", "EC", "flow_ratio", "turbidity"))
        if invalid:
            u = self._safe_idle()
            self.prev = u
            return u, {"mode": "sensor_invalid", "invalid_inputs": invalid, "safety": observed_info}
        ev_now = self.crop.evaluate(obs)
        if not self.always and not ev_now.is_alert:
            u = self._safe_idle()
            self.prev = u
            return u, {"mode": "monitor", "risk_now": ev_now.risk_score, "safety": observed_info,
                       "pred_next": self.model.predict(obs, u, ctx.climate.outdoor_temp(_at(ctx, 0)), ctx.climate.sun(_at(ctx, 0)))}

        # horizon counts control steps; the k-th prediction uses inputs at _at(ctx, k)
        t, clim, grid = _at(ctx, 0), ctx.climate, ctx.grid
        idle = self._safe_idle()
        outdoor_air = [_outdoor_air(ctx, _at(ctx, k)) for k in range(self.horizon)]
        predicted = self._predicted_criteria(readings, outdoor_air[0])
        needed = self.needed_functions(obs, daylight, clim.outdoor_temp(t))
        if "air" in predicted:   # its effect is predicted: every air device is worth comparing
            needed += [f for f in ("air_temp_up", "air_temp_down", "air_exchange") if f not in needed]
        humidity, humid_hi = readings.get("humidity"), (self.criteria.bounds.get("humidity") or (None, None))[1]
        if "humidity" in predicted and humid_hi is not None and humidity > humid_hi - DRYER_MARGIN_PCT:
            needed.append("humidity_down")
        light_level, position, light_info = self._light(obs, ctx)
        air_hi = self.criteria.bounds[self.criteria.resolve("air", daylight)][1]
        if position == "free" and air_hi is not None and readings.get("air") is not None \
                and readings["air"] > air_hi - SHADE_MARGIN_C:
            needed.append("shading")   # light to spare on a warm day: compare with and without shade
            light_level = {k: v for k, v in light_level.items() if self.facility.device(k).type != "shade_curtain"}
        candidates = [{**c, **light_level} for c in self.facility.candidates(needed, self.unavailable) if self._allowed(c)]
        valid_now = _valid(obs)
        report = dict(self.facility.last_candidate_report)
        if not candidates:
            self.prev = idle
            return idle, {"mode": "no_candidate", "risk_now": ev_now.risk_score, "candidates": report,
                          "reason": report.get("reason", "후보 없음")}
        self._last_obs, self._last_ctx = obs, ctx
        plan = self._precool_plan(obs, ctx) if self.precool else None
        x_idle = self.model.predict(obs, idle, clim.outdoor_temp(t), clim.sun(t))["water_temperature"] if plan else None
        # the safety rank needs only the predicted states; the costlier fuzzy score is
        # computed below for the candidates that pass it (the choice is the same)
        pool = []
        for c in candidates:
            # the settlement first: in an outage a device runs only at the output the
            # supply can serve, and that output is what the plant will see
            settled = self._estimate_energy(c, obs, ctx)
            run = c if settled is None else {k: settled.served_control.get(k, v) for k, v in c.items()}
            # lookahead: assume this control is held for the next steps
            # (constant-input rollout), so pre-cooling before a hot hour pays off
            rollout, x, air = [], obs, valid_now
            for k in range(self.horizon):
                x = self.model.predict(x, run, clim.outdoor_temp(_at(ctx, k)), clim.sun(_at(ctx, k)))
                if "air" in predicted:
                    air = {**air, **self.air.predict_air(air, run, outdoor_air[k], clim.sun(_at(ctx, k))),
                           "water_temperature": x["water_temperature"]}
                    x.update({key: air[key] for key in ("air_temperature", "RH", "CO2") if key in air})
                rollout.append(x)
            safety_key, safety_detail = self._safety_key(rollout, run, readings, observed, daylight,
                                                         clim.outdoor_temp(t), predicted)
            pool.append((c, run, rollout, safety_key, safety_detail, settled))
        saving = self.w.deviation_per_kwh is not None and "air" in predicted
        if saving:
            order = {n: i for i, n in enumerate(SAFETY_KEY)}
            ranks = {}
            for row in pool:
                key, settled = row[3], row[5]
                kwh = (self.facility.energy_wh(row[0]) / 1000.0 if settled is None
                       else settled.requested_electric_kwh + settled.fuel_kwh)
                ranks[id(row)] = {
                    **{n: key[i] for n, i in order.items()},
                    "water_quality_outside": len(set(row[4]["outside"]) & set(LEARNED_CRITERIA) - {"water_temperature"}),
                    "water_temperature_deviation": row[4]["water_deviation"],
                    "deviation_and_energy": key[order["deviation"]] + self.w.deviation_per_kwh * kwh}
            names = tuple(n for n in SAVING_KEY if self.w.water_first or n != "water_temperature_deviation")
            rank = lambda row, i: ranks[id(row)][names[i]]      # noqa: E731
        else:
            names = SAFETY_KEY
            rank = lambda row, i: row[3][i]                     # noqa: E731
        # 0) the shared safety criteria come first: a safe candidate wins however
        #    much it costs; if none is safe, the least violating one is taken
        stages = []
        for i, stage in enumerate(names):
            best = min(rank(row, i) for row in pool)
            kept = [row for row in pool if rank(row, i) <= best + STAGE_TOLERANCE.get(stage, 0) + 1e-12]
            if len(kept) < len(pool):
                stages.append({"stage": stage, "removed": len(pool) - len(kept), "kept": len(kept)})
            pool = kept
        scored = []
        for c, run, rollout, safety_key, safety_detail, settled in pool:
            x1 = rollout[0]
            ev1 = self.crop.evaluate(x1)
            risks = [ev1.risk_score]
            infeasible = bool(self.crop.danger_vars(ev1))
            violation = self._violation(ev1)
            for x in rollout[1:]:
                evk = self.crop.evaluate(x)
                risks.append(evk.risk_score)
                violation += 0.5 * self._violation(evk)
            weights = [1.0] + [0.5] * (len(risks) - 1)
            risk = sum(w * r for w, r in zip(weights, risks)) / sum(weights)
            comfort = self._discomfort(ev1)
            kwh = self.facility.energy_wh(c) / 1000.0
            energy_term = (self._energy_term(kwh, t, grid) if settled is None
                           else self._settled_energy_term(settled, grid))
            unmet_term = 0.0 if settled is None else settled.unmet_kwh / self.w.energy_normalizer_kwh
            res = self.facility.resources(run)
            nutrient = res.get("nutrient_ml", 0.0)
            water = res.get("water_l", 0.0)
            stored = 0.0
            if plan:
                value, floor, hi = plan
                stored = max(0.0, min(x_idle, hi) - max(float(x1["water_temperature"]), floor))
            J = (
                self.w.risk * risk
                + self.w.energy * energy_term
                + self.w.unmet * unmet_term
                + self.w.resource * (nutrient / self.w.resource_normalizer_ml + water / self.w.water_normalizer_l)
                + self.w.change * self._change(c)
                + self.w.over_control * self._over_control(run, x1)
                + self.w.comfort * comfort
                + (self.w.infeasible_penalty if infeasible else 0.0)
                - (plan[0] * stored if plan else 0.0)
            )
            scored.append((round(violation, 3), J, c, x1, ev1, safety_key, safety_detail, settled))
        # 1) keep the crop in its optimal range (lexicographic, with tolerance),
        # 2) then minimise energy/carbon, risk and wear among those candidates
        v_min = min(row[0] for row in scored)
        feasible = [row for row in scored if row[0] <= v_min + self.w.range_tolerance + 1e-9]
        # equal objectives: the order the candidates were listed in must not decide
        _, J, u, x1, ev1, safety_key, safety_detail, settled = min(
            feasible, key=lambda row: (round(row[1], 9), _control_key(row[2])))
        reasons = []
        if safety_key[0] > 0:
            reasons.append("모든 후보가 관측된 위험 상태를 더 악화시킴: 악화가 가장 적은 후보 선택 ("
                           + ", ".join(n for n in safety_detail["aggravated"] if n in observed.dangers) + ")")
        if safety_key[1] > 0:
            names = safety_detail["dangers"] + safety_detail["unaddressed_dangers"]
            reasons.append("모든 후보가 위험선을 넘는다고 예측되거나 관측된 위험에 대응하지 못함: "
                           "위반이 가장 작은 후보 선택 (" + ", ".join(names) + ")")
        if safety_key[3] > safety_key[0]:
            reasons.append("모든 후보가 관측된 범위 이탈을 키움: 악화가 가장 적은 후보 선택 ("
                           + ", ".join(safety_detail["aggravated"]) + ")")
        if safety_detail["outside"]:
            reasons.append("모든 후보가 기준 범위 밖으로 예측됨: 이탈이 가장 작은 후보 선택 ("
                           + ", ".join(safety_detail["outside"]) + ")")
        if safety_detail["uncertain_actions"]:
            reasons.append("측정값 없음 또는 방향 불명 상태에 작용함 (안전으로 보지 않음): "
                           + ", ".join(safety_detail["uncertain_actions"]))
        # several observed/predicted risks pull in different directions: say which were traded
        conflicts = sorted(set(observed.outside) & set(safety_detail["outside"]) | set(safety_detail["unaddressed"]))
        if len(observed.outside) > 1 and conflicts:
            reasons.append("복수 위험 충돌: 관측 이탈 " + ", ".join(sorted(observed.outside))
                           + " 중 해소되지 않는 것 " + ", ".join(conflicts))
        safety_info = {
            **observed_info,
            "key": dict(zip(SAFETY_KEY, safety_key)),
            "predicted": safety_detail,
            "stages": stages,
            "saving": saving,
            "tie_break": "objective, then sorted control values",
            "reason": "; ".join(reasons) if reasons else None,
        }
        self.prev = dict(u)
        return dict(u), {
            "mode": "optimize",
            "risk_now": ev_now.risk_score,
            "pred_next": x1,
            "pred_risk": ev1.risk_score,
            "objective": J,
            "n_candidates": len(candidates),
            "candidates": report,
            "precool": bool(plan),
            "safety": safety_info,
            "light": light_info,
            "energy": _energy_info(settled, self.facility.energy_wh(u) / 1000.0),
        }


def _control_key(control: Mapping[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple(sorted((str(k), float(v)) for k, v in control.items()))


def _energy_info(e: Optional[CandidateEnergy], rated_kwh: float) -> Dict[str, object]:
    if e is None:
        return {"source": "rated power (no estimator or issued weather point)", "rated_kwh": rated_kwh}
    return {
        "source": "estimate: public specification, observed SOC, issued weather and grid",
        "rated_kwh": rated_kwh,
        "device_electric_kwh": e.device_electric_kwh,
        "requested_electric_kwh": e.requested_electric_kwh,
        "served_control": dict(e.served_control),
        "grid_import_kwh": e.grid_import_kwh,
        "pv_kwh": e.pv_kwh,
        "battery_charge_kwh": e.battery_charge_kwh,
        "battery_discharge_kwh": e.battery_discharge_kwh,
        "unmet_kwh": e.unmet_kwh,
        "fuel_kwh": e.fuel_kwh,
        "electricity_co2_kg": e.electricity_co2_kg,
        "fuel_co2_kg": e.fuel_co2_kg,
        "co2_kg": e.co2_kg,
        "cost": e.cost,
        "soc_before": e.soc_before,
        "soc_after_estimate": e.soc_after,
        "soc_source": e.soc_source,
    }


# ----------------------------------------------------------------------------
CONTROLLER_LABELS = {
    "A": "Threshold baseline",
    "B": "Alert-triggered optimizer",
    "C": "Adaptive optimizer",
    "D": "Carbon-aware optimizer",
}
CONTROLLER_DESCRIPTIONS = {
    "A": "Turns devices on at fixed temperature thresholds; used as the comparison baseline.",
    "B": "Optimizes only when an alert is raised and does not learn device effects; reference controller.",
    "C": "Optimizes every hour and learns device effects to maintain target ranges while reducing energy use.",
    "D": "Adds hourly carbon and price signals plus reservoir pre-cooling to the adaptive optimizer.",
}
DEFAULT_CONTROLLERS = ("A", "C", "D")
_ALIASES = {
    "A": "A", "흔한방식": "A", "baseline": "A", "threshold": "A",
    "B": "B", "경고시에만계산": "B", "legacy": "B",
    "C": "C", "학습형": "C", "learned": "C",
    "D": "D", "탄소반영": "D", "carbon": "D",
}


def resolve_controller(name: str) -> str:
    """'A' / '흔한 방식' / 'baseline' ... -> internal letter."""
    key = str(name).strip().replace(" ", "")
    code = _ALIASES.get(key) or _ALIASES.get(key.upper()) or _ALIASES.get(key.lower())
    if code is None:
        raise ValueError(f"unknown controller {name!r} (use one of: {', '.join(CONTROLLER_LABELS.values())})")
    return code


def make_controller(label: str, facility: Facility, crop: CropModel, weights: Optional[OptimizerWeights] = None) -> Controller:
    label = resolve_controller(label)
    if label == "A":
        return ThresholdController(facility, crop)
    if label == "B":
        return FuzzyOptimizer(facility, crop, label="B", name=CONTROLLER_LABELS["B"], always=False, learn=False, carbon=False, horizon=1, weights=weights)
    if label == "C":
        return FuzzyOptimizer(facility, crop, label="C", name=CONTROLLER_LABELS["C"], always=True, learn=True, carbon=False, horizon=3, weights=weights)
    if label == "D":
        return FuzzyOptimizer(facility, crop, label="D", name=CONTROLLER_LABELS["D"], always=True, learn=True, carbon=True, horizon=3, weights=weights)
    raise ValueError(f"unknown controller {label}")
