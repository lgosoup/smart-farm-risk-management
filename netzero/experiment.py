"""Scenario runner and metrics.

Example
-------
python -m netzero.experiment --facility small_rack mid_greenhouse leaky_greenhouse \
    --crop basil --climate summer_south --days 7
python -m netzero.experiment --facility mid_greenhouse --event degrade:chiller_a:0.5@3
python -m netzero.experiment --facility small_rack --event remove:vent_fan@2
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from .controllers import CONTROLLER_DESCRIPTIONS, CONTROLLER_LABELS, DEFAULT_CONTROLLERS, Context, OptimizerWeights, make_controller, resolve_controller
from .facility import available_facilities, load_facility, simulator_truth
from .fuzzy import get_crop_model
from .grid import load_grid
from .simulator import VirtualFarm, available_climates, load_climate
from hydroponic_env import ControllerRunInfo, CropConfig, NetZeroAdapter, ParameterValue
from hydroponic_env.controller_adapters import (
    HydroponicEnvironmentContractAdapter,
    LegacyControllerAdapter,
    VirtualFarmContractAdapter,
    forecast_bundle_at,
    legacy_observation_values,
    make_decision_context,
)
from hydroponic_env.config import EnergyConfig, WeatherPoint, apply_sensor_stress, config_from_netzero_facility, config_to_dict
from hydroponic_env.equipment_data import (
    DO_MIN_MG_L,
    DO_TARGET_SATURATION_FRACTION,
    HP_CURVE_SCALE,
    SENSOR_STRESS,
    WATER_TEMP_LIMIT_C,
    do_saturation_mg_l,
)
from hydroponic_env.metrics import paired_seed_differences, summarize_samples
from .energy_estimate import EnergyEstimator
from .run_info import run_info
from .criteria import Criteria
from .power import SITES
from .temperature_schedule import DEFAULT_SUN_HOURS, air_schedule
from .safety import DEFAULT_POLICY, Safety, SafetyPolicy, add_safety_options
from hydroponic_env.scenarios import ScenarioEvent, WeatherGridScenario, build_climate_scenario

RESULTS_DIR = Path(__file__).resolve().parent / "results"


class _IssuedWeatherView:
    """Controller-facing weather forecast restricted to records issued now."""

    def __init__(
        self, scenario: WeatherGridScenario, step: int, solar_peak_w_m2: float,
        decision_interval_minutes: int = 15,
    ):
        self.step = step
        self.current = scenario.weather_at(step)
        self.solar_peak_w_m2 = solar_peak_w_m2
        self.steps_per_hour = 60 // decision_interval_minutes
        self.forecasts = {
            row.valid_at_step: row.weather
            for row in scenario.forecasts_issued_at(step)
        }

    def _at_hour(self, hour: float):
        # hour = hours since run start on the control time axis (Context.at(k));
        # 15-minute steps give quarter hours, which map back to exact step indices
        target_step = int(round(float(hour) * self.steps_per_hour))
        if target_step <= self.step:
            return self.current
        return self.forecasts.get(target_step, self.current)

    def outdoor_temp(self, hour: float) -> float:
        return self._at_hour(hour).outdoor_temperature_c

    def point_at(self, hour: float):
        """Issued weather point (now or forecast) for the energy estimate."""
        return self._at_hour(hour)

    def sun(self, hour: int) -> float:
        if self.solar_peak_w_m2 <= 0:
            return 0.0
        return min(1.0, self._at_hour(hour).solar_w_m2 / self.solar_peak_w_m2)


class _IssuedGridView:
    """Controller-facing tariff/carbon data restricted to forecasts issued now."""

    def __init__(self, scenario: WeatherGridScenario, step: int, decision_interval_minutes: int = 15,
                 current: Optional[GridPoint] = None):
        """`current` is the grid as observed now (an outage or supply limit that is
        already happening). Outages that start later are not in the issued
        forecasts and stay hidden."""
        self.step = step
        self.current = current if current is not None else scenario.grid_at(step)
        self.steps_per_hour = 60 // decision_interval_minutes
        self.forecasts = {
            row.valid_at_step: row.grid
            for row in scenario.forecasts_issued_at(step)
            if row.grid is not None
        }

    def _at_hour(self, hour: float):
        target_step = int(round(float(hour) * self.steps_per_hour))
        if target_step <= self.step or self.current is None:
            return self.current
        return self.forecasts.get(target_step, self.current)

    def point_at(self, hour: float):
        """Issued grid point (now or forecast) for the energy estimate."""
        return self._at_hour(hour)

    def ef(self, hour: int) -> float:
        point = self._at_hour(hour)
        return point.carbon_kg_per_kwh if point else 0.0

    def price_at(self, hour: int) -> float:
        point = self._at_hour(hour)
        return point.tariff_per_kwh if point else 0.0

    @property
    def ef_mean(self) -> float:
        base_hour = self.step / self.steps_per_hour
        return sum(self.ef(base_hour + offset) for offset in range(24)) / 24.0

    @property
    def price_mean(self) -> float:
        base_hour = self.step / self.steps_per_hour
        return sum(self.price_at(base_hour + offset) for offset in range(24)) / 24.0

    def weighted_cost_factor(self, hour: int, w_carbon: float = 0.5, w_price: float = 0.5) -> float:
        ef_mean = self.ef_mean
        price_mean = self.price_mean
        ef_factor = self.ef(hour) / ef_mean if ef_mean > 0 else 1.0
        price_factor = self.price_at(hour) / price_mean if price_mean > 0 else 1.0
        return w_carbon * ef_factor + w_price * price_factor


@dataclass
class Event:
    day: int
    type: str  # "degrade" | "remove"
    device: str
    factor: float = 1.0

    @classmethod
    def parse(cls, s: str) -> "Event":
        """'degrade:chiller_a:0.5@3' or 'remove:vent_fan@2'"""
        body, _, day = s.partition("@")
        parts = body.split(":")
        if parts[0] == "degrade":
            return cls(int(day or 0), "degrade", parts[1], float(parts[2]))
        if parts[0] == "remove":
            return cls(int(day or 0), "remove", parts[1])
        raise ValueError(f"unknown event: {s}")


LEGACY_STEPS_PER_DAY = 24 * (60 // 15)
DEVICE_FAULT_KINDS = ("degrade_device", "remove_device")


def legacy_events_to_scenario(events: Sequence["Event"]) -> List[ScenarioEvent]:
    """Day-level --event faults as physical scenario events (the CLI conversion; also
    the form both environments record, so their faults can be compared)."""
    return [
        ScenarioEvent(
            event.day * LEGACY_STEPS_PER_DAY,
            "degrade_device" if event.type == "degrade" else "remove_device",
            target=event.device,
            value=event.factor,
            duration_steps=1,
        )
        for event in events
    ]


@dataclass
class EpisodeResult:
    facility: str
    controller: str
    controller_name: str
    crop: str
    climate: str
    days: int
    seed: int
    metrics: Dict[str, Optional[float]]
    series: Dict[str, List[float]] = field(default_factory=dict)
    learned_coefficients: Optional[Dict[str, Dict[str, float]]] = None
    runtime_sec: float = 0.0
    environment: str = "legacy"
    episode_config: Optional[Dict[str, object]] = None
    environment_trace: Optional[List[Dict[str, object]]] = None

    def to_dict(self, with_series: bool = True) -> Dict[str, object]:
        d = {
            "facility": self.facility,
            "controller": self.controller,
            "controller_name": self.controller_name,
            "crop": self.crop,
            "climate": self.climate,
            "days": self.days,
            "seed": self.seed,
            "metrics": self.metrics,
            "learned_coefficients": self.learned_coefficients,
            "runtime_sec": round(self.runtime_sec, 2),
            "environment": self.environment,
            "episode_config": self.episode_config,
        }
        if with_series:
            d["series"] = self.series
            d["environment_trace"] = self.environment_trace
        return d


def _grid_info(grid_p) -> Dict[str, object]:
    return {"grid_id": grid_p.grid_id, "kind": grid_p.kind, "source": grid_p.source,
            "price_available": grid_p.price_available}


def _scope_and_kpi(
    carbon_electricity_kg: float,
    *,
    energy_kwh: float,
    renewable_kwh: Optional[float],
    total_load_kwh: Optional[float],
    nutrient_ml: Optional[float],
    drain_water_l: Optional[float],
    heating_fuel_kg: Optional[float] = None,
) -> Dict[str, object]:
    """Scope items and KPIs from 협업/계약.md 1.4. None means "제외" (not modeled)."""
    out: Dict[str, object] = {
        "co2e_electricity_kg": round(carbon_electricity_kg, 4),
        "co2e_heating_fuel_kg": round(heating_fuel_kg, 4) if heating_fuel_kg is not None else None,
        "co2e_total_kg": round(carbon_electricity_kg + (heating_fuel_kg or 0.0), 4),
        "co2e_fertilizer_kg": None,
        "co2e_embodied_kg": None,
        "kpi_carbon_per_kg_produce": None,
        "kpi_energy_kwh_per_kg_produce": None,
        "kpi_renewable_share": (
            round(renewable_kwh / total_load_kwh, 4)
            if renewable_kwh is not None and total_load_kwh else None
        ),
        "kpi_nutrient_ml": round(nutrient_ml, 1) if nutrient_ml is not None else None,
        "kpi_drain_water_l": round(drain_water_l, 3) if drain_water_l is not None else None,
    }
    out["excluded"] = [k for k, v in out.items() if v is None]
    return out


# criteria name -> growth-stress state name (rootzone.GROWTH_STRESS_STATES)
_CRITERIA_TO_GROWTH = {"water_temperature": "water_temperature", "humidity": "RH", "do": "DO",
                       "EC": "EC", "pH": "pH"}


def growth_proxy_interpretation(crop_config: CropConfig, crop_model) -> Dict[str, object]:
    """What the biomass proxy uses, per variable, and what it does not (step 15).

    The proxy is photosynthesis (light, CO2, temperature) x exp(-sum of stress
    severities) less respiration, from a published lettuce model: a relative
    indicator of growth conditions, not a yield. Its stress ranges are the crop's
    fuzzy stable cores (crop_model.optimal_ranges), not the safety criteria; no
    growth coefficient, danger line or one-sided bound is added here."""
    from hydroponic_env.rootzone import GROWTH_STRESS_STATES

    from .criteria import Criteria

    criteria = Criteria.from_crop(crop_model)
    ranges = dict(crop_config.target_ranges)
    growth_to_criteria = {v: k for k, v in _CRITERIA_TO_GROWTH.items()}
    used = {}
    for name, r in ranges.items():
        if name not in GROWTH_STRESS_STATES:
            continue
        bounds = criteria.bounds.get(growth_to_criteria.get(name, ""))
        used[name] = {"range": list(r), "source": "fuzzy stable core of the crop profile",
                      "criteria_bounds": list(bounds) if bounds is not None else None}
    in_growth = {k for k, v in _CRITERIA_TO_GROWTH.items() if v in used}
    return {
        "proxy": "biomass_proxy = photosynthesis(light, CO2, air temperature) x exp(-sum stress) - respiration; relative indicator, not yield",
        "light": "absorbed PAR (DLI enters through light, not through a stress range)",
        "air_temperature": "through photosynthesis and respiration, not through a stress range",
        "stress_variables": used,
        "targets_without_growth_effect": sorted(n for n in ranges if n not in GROWTH_STRESS_STATES),
        "criteria_not_in_growth": sorted(n for n in criteria.bounds if n not in in_growth),
        "parameters": {name: {"value": p.value, "quality": p.quality} for name, p in crop_config.parameters.items()},
    }


class _DecisionSummary:
    """Per-episode counts of how decisions were made (cheap; always kept)."""

    def __init__(self) -> None:
        self.decisions = 0
        self.mode: Dict[str, int] = {}
        self.safety_key_nonzero: Dict[str, int] = {}
        self.with_safety_reason = 0
        self.unavailable_not_commanded = 0

    def add(self, info: Mapping[str, object]) -> None:
        self.decisions += 1
        mode = str(info.get("mode", "unknown"))
        self.mode[mode] = self.mode.get(mode, 0) + 1
        safety = info.get("safety")
        if isinstance(safety, Mapping):
            key = safety.get("key")
            if isinstance(key, Mapping):
                for name, value in key.items():
                    if value:
                        self.safety_key_nonzero[name] = self.safety_key_nonzero.get(name, 0) + 1
            if safety.get("reason"):
                self.with_safety_reason += 1
        if info.get("unavailable_not_commanded"):
            self.unavailable_not_commanded += 1

    def as_dict(self) -> Dict[str, object]:
        return {"decisions": self.decisions, "mode": dict(sorted(self.mode.items())),
                "safety_key_nonzero": dict(sorted(self.safety_key_nonzero.items())),
                "with_safety_reason": self.with_safety_reason,
                "unavailable_not_commanded": self.unavailable_not_commanded}


def _control_record(commands, learning, decision_info, controller_observation) -> Dict[str, object]:
    """One trace row's control part (only built when the trace is on): what the
    controller asked for, what the environment allowed, what the devices actually
    did, why, and how the controller chose (its own info, including the reasons)."""
    requested, allowed, actual, reasons = {}, {}, {}, {}
    for device_id, outcome in commands.items():
        requested[device_id] = outcome.requested.value if outcome.requested is not None else None
        allowed[device_id] = outcome.feasible.value if outcome.feasible is not None else None
        actual[device_id] = outcome.actual_output
        if outcome.reasons:
            reasons[device_id] = list(outcome.reasons)
    # what the model actually learned from (the adapter's record of the actual outputs),
    # None when this transition was not learned from (e.g. an actual output was missing)
    inputs = learning.get("inputs") if learning.get("updated") else None
    return {"requested": requested, "allowed": allowed, "actual": actual, "reasons": reasons,
            "learning_input": dict(inputs) if isinstance(inputs, Mapping) else None,
            "selection": decision_info,
            "controller_observation": dict(controller_observation)}


def _digest(rows) -> str:
    import hashlib

    h = hashlib.sha256()
    for row in rows:
        h.update(repr(row).encode("utf-8"))
    return h.hexdigest()


def _scenario_records(scenario, *, full: bool) -> Dict[str, object]:
    """The weather timeline and the forecast records. With the trace off the records
    list is left empty (same type) and forecast_records_summary keeps their size and
    a digest: the records alone are ~1 MB per simulated day (every issue time x
    horizon) and grow with the run length. With the trace on both are kept."""
    weather = [vars(point) for point in scenario.weather]
    forecasts = [
        {"issued_at_step": row.issued_at_step, "valid_at_step": row.valid_at_step,
         "issued_at": row.issued_at, "valid_time": row.valid_time,
         "weather": vars(row.weather), "grid": vars(row.grid) if row.grid else None}
        for row in scenario.forecasts
    ] if full else None
    summary_only = not full

    digest = _digest
    return {
        "weather_timeline": weather,
        "forecast_records": forecasts if full else [],
        "forecast_records_summary": {
            "omitted": summary_only,
            "count": len(scenario.forecasts),
            "sha256": digest((r.issued_at_step, r.valid_at_step, r.issued_at, r.valid_time,
                              sorted(vars(r.weather).items()),
                              sorted(vars(r.grid).items()) if r.grid else None)
                             for r in scenario.forecasts),
        },
    }


def _supply_metrics(totals: Mapping[str, float], energy: EnergyConfig,
                    battery_end: Mapping[str, float]) -> Dict[str, object]:
    """PV, battery and grid shares with stated numerators and denominators (step 13).

    served load L = devices + auxiliary actually served; requested = L + unmet.
    PV P splits into PV->load, PV->battery (charge), export and curtailment.
    Renewable energy to the load R = PV->load + battery->load drawn from PV-charged
    energy (delivered, after discharge loss). Battery->load from the energy stored
    at the start is not renewable from this run and is reported apart.

      scr                    = (P - export - curtailment) / P       PV used on site (load or battery)
      renewable_load_share   = R / L                                 share of the served load
      ssr                    = R / (L + unmet)                       share of the requested load
    None when the denominator is 0. No clipping: each share is <= 1 by construction."""
    pv = totals["pv_kwh"]
    served = totals["total_load_kwh"]
    requested = served + totals["unmet_load_kwh"]
    renewable = totals["pv_to_load_kwh"] + totals["battery_pv_to_load_kwh"]
    on_site = pv - totals["grid_export_kwh"] - totals["pv_curtailment_kwh"]
    start_wh = energy.battery_initial_soc * energy.battery_capacity_wh
    return {
        "scr": on_site / pv if pv > 0 else None,
        "ssr": renewable / requested if requested > 0 else None,
        "renewable_load_share": renewable / served if served > 0 else None,
        "pv_to_load_kwh": totals["pv_to_load_kwh"],
        "pv_to_battery_kwh": totals["battery_charge_kwh"],
        "pv_curtailment_kwh": totals["pv_curtailment_kwh"],
        "battery_to_load_kwh": totals["battery_discharge_kwh"],
        "battery_pv_to_load_kwh": totals["battery_pv_to_load_kwh"],
        "battery_initial_to_load_kwh": totals["battery_initial_to_load_kwh"],
        "battery_loss_kwh": totals["battery_charge_loss_kwh"] + totals["battery_discharge_loss_kwh"],
        "battery_start_kwh": start_wh / 1000.0,
        "battery_end_kwh": (battery_end["initial_wh"] + battery_end["pv_wh"]) / 1000.0,
        "battery_end_pv_kwh": battery_end["pv_wh"] / 1000.0,
    }


def _adaptation_hours(errors: Sequence[float], threshold: float, window: int = 24) -> Optional[int]:
    """First hour after which the rolling mean error stays below threshold for a full window."""
    n = len(errors)
    if n < 2 * window:
        return None
    roll = [sum(errors[i - window:i]) / window for i in range(window, n + 1)]
    for i, r in enumerate(roll):
        if r <= threshold and all(x <= threshold for x in roll[i:i + window]):
            return i + window
    return None


def run_episode(
    facility_name: str,
    controller_label: str,
    *,
    crop: str = "basil",
    climate: str = "summer_south",
    grid: str = "kr_stylized",
    days: int = 7,
    seed: int = 0,
    events: Sequence[Event] = (),
    weights: Optional[OptimizerWeights] = None,
    initial_state: Optional[Mapping[str, float]] = None,
) -> EpisodeResult:
    t0 = time.time()
    facility = load_facility(facility_name)
    truth = simulator_truth(facility_name)
    crop_model = get_crop_model(crop)
    clim = load_climate(climate, seed=seed)
    grid_p = load_grid(grid)
    init = {
        "water_temperature": crop_model.targets["water_temperature"],
        "EC": crop_model.targets["EC"],
        "pH": crop_model.targets["pH"],
        "flow_ratio": 1.0,
        "turbidity": 0.5,
    }
    if initial_state:
        init.update(initial_state)
    farm = VirtualFarm(facility, truth, clim, initial_state=init, seed=seed)
    ctrl = make_controller(controller_label, facility, crop_model, weights)

    steps = days * 24
    scenario = build_climate_scenario(
        clim,
        grid=grid_p,
        days=days,
        decision_interval_minutes=60,
        solar_peak_w_m2=1.0,
        site_id=facility.facility_id,
        season=climate,
        forecast_lead_steps=0,
        forecast_horizon_steps=24,
    )
    env_adapter = VirtualFarmContractAdapter(farm, facility, decision_interval_seconds=3600)
    controller_adapter = LegacyControllerAdapter(
        ctrl,
        context_factory=lambda context: Context(
            t=int(context.decision_id.rsplit(":step-", 1)[1]),
            climate=_IssuedWeatherView(scenario, int(context.decision_id.rsplit(":step-", 1)[1]), 1.0, 60),
            grid=_IssuedGridView(scenario, int(context.decision_id.rsplit(":step-", 1)[1]), 60),
        ),
    )
    controller_adapter.reset(ControllerRunInfo(
        run_id=f"{facility.facility_id}:{seed}:legacy",
        facility_id=facility.facility_id,
        crop_id=crop_model.crop,
        decision_interval_seconds=3600,
    ))
    observation_frame = env_adapter.reset(
        decision_id="legacy:step-0", timestamp=scenario.weather_at(0).timestamp
    )
    s: Dict[str, List[float]] = {k: [] for k in [
        "hour", "outdoor", "water_temperature", "EC", "flow_ratio", "turbidity", "pH",
        "risk", "energy_wh", "carbon_kg", "cost_krw", "ef", "pred_error_wt",
    ]}
    s["controls"] = []  # type: ignore[assignment]
    in_range = alert = danger = 0
    energy_wh = carbon = cost = nutrient = 0.0
    errors: List[float] = []
    pending = sorted(events, key=lambda e: e.day)

    for t in range(steps):
        while pending and t >= pending[0].day * 24:
            ev = pending.pop(0)
            if ev.type == "degrade":
                farm.degrade_device(ev.device, ev.factor)
            elif ev.type == "remove":
                farm.remove_device(ev.device)
                env_adapter.set_facility(farm.facility)
                controller_adapter.set_facility(farm.facility)

        context = make_decision_context(
            observation=observation_frame,
            capabilities=env_adapter.capabilities,
            forecasts=forecast_bundle_at(scenario, t),
            facility_id=facility.facility_id,
            decision_interval_seconds=3600,
        )
        decision = controller_adapter.decide(context)
        transition = env_adapter.step(decision, context)
        used = transition.native_result
        u = transition.applied_commands
        info = controller_adapter.last_info
        true_next = farm.state
        controller_adapter.observe(transition.feedback)

        pred = info.get("pred_next") if isinstance(info, dict) else None
        if isinstance(pred, dict):
            err = abs(float(pred["water_temperature"]) - true_next["water_temperature"])
            errors.append(err)
            s["pred_error_wt"].append(round(err, 4))

        ev_true = crop_model.evaluate(true_next)
        in_range += int(crop_model.in_optimal_range(ev_true))
        alert += int(ev_true.is_alert)
        danger += int(bool(crop_model.danger_vars(ev_true)))

        hour = t % 24
        e_wh = float(used["energy_wh"])
        energy_wh += e_wh
        c_kg = e_wh / 1000.0 * grid_p.ef(hour)
        carbon += c_kg
        k_krw = e_wh / 1000.0 * grid_p.price_at(hour)
        cost += k_krw
        nutrient += float(used.get("nutrient_ml", 0.0))

        s["hour"].append(t)
        s["outdoor"].append(round(scenario.weather_at(t).outdoor_temperature_c, 3))
        for k in ["water_temperature", "EC", "flow_ratio", "turbidity", "pH"]:
            s[k].append(round(true_next[k], 4))
        s["risk"].append(round(ev_true.risk_score, 3))
        s["energy_wh"].append(round(e_wh, 3))
        s["carbon_kg"].append(round(c_kg, 5))
        s["cost_krw"].append(round(k_krw, 3))
        s["ef"].append(grid_p.ef(hour))
        s["controls"].append({k: float(v) for k, v in u.items()})  # type: ignore[union-attr]
        observation_frame = transition.feedback.next_observation
        if t + 1 < steps:
            # Legacy VirtualFarm historically sampled once for observe(next)
            # and again at the next loop head; preserve its shared RNG sequence.
            observation_frame = env_adapter.observe(
                decision_id=f"legacy:step-{t + 1}",
                timestamp=scenario.weather_at(t + 1).timestamp,
            )

    n = float(steps)
    metrics: Dict[str, Optional[float]] = {
        "in_range_rate": round(in_range / n, 4),
        "alert_rate": round(alert / n, 4),
        "danger_hours": float(danger),
        "mean_risk": round(sum(s["risk"]) / n, 3),
        "energy_kwh": round(energy_wh / 1000.0, 4),
        "carbon_kg": round(carbon, 4),
        "cost_krw": round(cost, 1) if grid_p.price_available else None,
        "carbon_intensity_kg_per_kwh": round(carbon / (energy_wh / 1000.0), 4) if energy_wh > 0 else None,
        "nutrient_ml": round(nutrient, 1),
        "pred_mae_wt_first_day": round(sum(errors[:24]) / max(len(errors[:24]), 1), 4) if errors else None,
        "pred_mae_wt_last_day": round(sum(errors[-24:]) / max(len(errors[-24:]), 1), 4) if errors else None,
        "adaptation_hours": (lambda h: float(h) if h is not None else None)(_adaptation_hours(errors, 0.25)) if errors else None,
    }
    metrics.update(_scope_and_kpi(  # type: ignore[arg-type]
        carbon, energy_kwh=energy_wh / 1000.0, renewable_kwh=None, total_load_kwh=None,
        nutrient_ml=nutrient, drain_water_l=None,
    ))
    return EpisodeResult(
        facility=facility_name,
        controller=ctrl.label,
        controller_name=CONTROLLER_LABELS.get(ctrl.label, ctrl.name),
        crop=crop,
        climate=climate,
        days=days,
        seed=seed,
        metrics=metrics,
        series=s,  # type: ignore[arg-type]
        learned_coefficients=ctrl.model.coefficients() if ctrl.model is not None and ctrl.model.learn else None,
        runtime_sec=time.time() - t0,
        episode_config={
            "grid": _grid_info(grid_p),
            # the faults this run had, in the physical scenario-event form (step 19)
            "events": [vars(event) for event in legacy_events_to_scenario(events)],
            "run_info": run_info(
                "legacy_virtual_farm", ctrl, crop_model, energy_source="rated power (legacy path)",
                evaluation_policy="legacy metrics (in-range rate, alarm hours); no safety pass/fail"),
        },
    )


def run_physical_episode(
    facility_name: str,
    controller_label: str,
    *,
    crop: str = "basil",
    climate: str = "summer_south",
    grid: str = "kr_stylized",
    days: int = 1,
    seed: int = 0,
    scenario_events: Sequence[ScenarioEvent] = (),
    physics_step_minutes: int = 5,
    solar_peak_w_m2: float = 800.0,
    with_trace: bool = True,
    hp_curve: str = "typical",
    aeration_scale: float = 1.0,
    sensor_bias: bool = True,
    sensor_stress: str = "none",
    safety_policy: SafetyPolicy = DEFAULT_POLICY,
    hourly_weather: Optional[Sequence[WeatherPoint]] = None,
    energy_config: Optional[EnergyConfig] = None,
    water_temp_limit_c: Optional[float] = None,
    grid_import_limit_w: Optional[float] = None,
) -> EpisodeResult:
    """Run a controller against the new substepped physical environment.

    Legacy device profiles supply ratings/priors. Reservoir, crop kinetics, and
    thermal defaults without measured values remain marked as assumptions.
    """
    t0 = time.time()
    facility = load_facility(facility_name)
    crop_model = get_crop_model(crop)
    clim = None if hourly_weather is not None else load_climate(climate, seed=seed)
    grid_profile = load_grid(grid)
    step_minutes = 15
    steps_per_hour = 60 // step_minutes
    if water_temp_limit_c is None:
        raw = crop_model.profile.get("raw_growth_params", {})
        bounds = raw.get("water_temp_range") or raw.get("water_temp_optimal")
        water_temp_limit_c = bounds[1] if bounds else WATER_TEMP_LIMIT_C
    crop_targets = dict(crop_model.optimal_ranges)
    crop_config = CropConfig(
        crop_id=crop_model.crop,
        cultivar=crop_model.crop,
        growth_stage="unspecified",
        target_ranges=crop_targets,
        parameters={
            "gas_exchange": ParameterValue(1.0, "1", "literature", "van Henten lettuce model, hydroponic_env.photosynthesis; not fitted to basil"),
            "specific_leaf_area_m2_per_kg": ParameterValue(20.0, "m2/kg", "assumed", "MVP crop-growth default"),
        },
    )
    base_config = apply_sensor_stress(config_from_netzero_facility(
        facility,
        decision_interval_minutes=step_minutes,
        physics_step_minutes=physics_step_minutes,
        hp_curve=hp_curve,
        aeration_scale=aeration_scale,
        sensor_bias=sensor_bias,
    ), sensor_stress)
    config = replace(
        base_config,
        crop=crop_config,
        energy=energy_config or base_config.energy,
        initial_water_temperature_c=crop_model.targets["water_temperature"],
        initial_auxiliary_sensors={
            "pH": crop_model.targets["pH"],
            "EC": crop_model.targets["EC"],
            "turbidity": 0.5,
        },
    )
    scenario = build_climate_scenario(
        clim,
        grid=grid_profile,
        days=days,
        decision_interval_minutes=step_minutes,
        solar_peak_w_m2=solar_peak_w_m2,
        site_id=facility.facility_id,
        season=climate,
        hourly_weather=hourly_weather,
        events=scenario_events,
    )
    config = replace(config, grid_profile=scenario.grid)
    if grid_import_limit_w is not None:
        if not (math.isfinite(float(grid_import_limit_w)) and grid_import_limit_w >= 0):
            raise ValueError("grid_import_limit_w must be a finite, non-negative number of watts")
        config = replace(config, energy=replace(config.energy, grid_import_limit_w=float(grid_import_limit_w)))
    for event in scenario.events:   # fail before the run, not in the middle of it
        if event.kind == "grid_outage":
            _check_supply(event.value, config.energy)
    adapter = NetZeroAdapter(
        facility,
        decision_interval_minutes=step_minutes,
        physics_step_minutes=physics_step_minutes,
        environment_config=config,
    )
    # nobody reads the evaluation trace when with_trace is off: skip its per-step copy
    adapter.environment.record_trace = with_trace
    controller = make_controller(controller_label, adapter.facility, crop_model)
    if hasattr(controller, "set_energy_estimator"):
        # public specification only: the configured equipment and energy system,
        # without the fault overrides the plant applies during the run
        controller.set_energy_estimator(EnergyEstimator(
            config.equipment, config.energy,
            interval_seconds=config.decision_interval_minutes * 60,
            substep_seconds=config.physics_substep_durations_seconds,
        ))
    environment_adapter = HydroponicEnvironmentContractAdapter(adapter)
    controller_adapter = LegacyControllerAdapter(
        controller,
        context_factory=lambda decision_context: Context(
            t=current_step // steps_per_hour,
            climate=_IssuedWeatherView(scenario, current_step, solar_peak_w_m2, step_minutes),
            grid=_IssuedGridView(scenario, current_step, step_minutes, current=current_grid),
            time_h=current_step / steps_per_hour,
            step_h=step_minutes / 60.0,
            timestamp=decision_context.timestamp,
            air_band=schedule[current_step] if schedule else None,
        ),
    )
    controller_adapter.reset(ControllerRunInfo(
        run_id=f"{facility.facility_id}:{seed}:physical",
        facility_id=facility.facility_id,
        crop_id=crop_model.crop,
        decision_interval_seconds=step_minutes * 60,
    ))
    safety = Safety(crop_model, safety_policy) if crop in ("lettuce", "basil") else None
    total_steps = len(scenario.weather)
    # the same time-of-day air band for every controller, from the crop's ranges and the clock
    schedule = air_schedule(scenario.weather, Criteria.from_crop(crop_model),
                            place=SITES[climate][:2] if hourly_weather is not None and climate in SITES else None,
                            clock_sun=(clim.sunrise, clim.sunset) if clim is not None else DEFAULT_SUN_HOURS)
    observation_frame = environment_adapter.reset(
        seed=seed,
        decision_id="physical:step-0",
        timestamp=scenario.weather_at(0).timestamp,
        weather=scenario.weather_at(0),
    )
    samples = {key: [] for key in (
        "step", "hour", "outdoor", "water_temperature", "air_temperature", "RH", "VPD",
        "DO", "EC", "pH", "flow_ratio", "biomass_proxy", "LAI", "DLI", "CO2", "risk",
        "energy_wh", "grid_import_kwh", "carbon_kg", "cost", "unmet_load_kwh",
    )}
    initial_state = asdict(adapter.environment.state)   # before the first step
    decision_summary = _DecisionSummary()
    in_range = alert = danger = 0
    totals = {key: 0.0 for key in (
        "device_load_kwh", "total_load_kwh", "grid_import_kwh", "grid_export_kwh", "pv_kwh",
        "pv_self_consumption_kwh", "carbon_kg", "cost", "unmet_load_kwh", "water_in_l",
        "water_out_l", "essential_unmet_kwh", "battery_throughput_kwh", "fuel_kwh", "fuel_co2_kg",
        "nutrient_ml", "stock_solution_l", "liquid_discharge_l", "vapor_water_out_l",
        "battery_charge_kwh", "battery_discharge_kwh", "pv_curtailment_kwh", "pv_to_load_kwh",
        "battery_pv_to_load_kwh", "battery_initial_to_load_kwh", "battery_charge_loss_kwh",
        "battery_discharge_loss_kwh",
    )}
    has_fuel = any(item.fuel_efficiency is not None for item in config.equipment)
    do_below_min_steps = do_below_target_steps = water_over_limit_steps = 0
    risk_values: List[float] = []
    trace: List[Dict[str, object]] = []
    max_power_residual_w = 0.0
    max_water_residual_l = 0.0
    applied: set[int] = set()
    removed: List[str] = []
    current_grid: Optional[GridPoint] = None
    learning_summary: Dict[str, object] = {"updated": 0, "skipped": {}}

    for step in range(total_steps):
        active_events = scenario.events_at(step)
        for event_index, event in enumerate(scenario.events):
            if step == event.step and event_index not in applied:
                if event.kind == "degrade_device":
                    adapter.environment.degrade_device(event.target, event.value)
                elif event.kind == "remove_device":
                    adapter.environment.remove_device(event.target)
                    # removals accumulate: rebuild from the adapted facility without every removed device
                    if event.target not in removed:
                        removed.append(event.target)
                    reduced = adapter.facility
                    for device_id in removed:
                        reduced = reduced.without(device_id)
                    controller.set_facility(reduced)
                elif event.kind.startswith("sensor_"):
                    adapter.environment.set_sensor_fault(event.target, event.kind.removeprefix("sensor_"), event.value)
                applied.add(event_index)
        environment_adapter.refresh_capabilities()
        active_sensor_faults = {
            event.target for event in active_events if event.kind.startswith("sensor_")
        }
        for sensor_id in list(adapter.environment._sensor_faults):
            if sensor_id not in active_sensor_faults:
                adapter.environment.clear_sensor_fault(sensor_id)

        base_grid = scenario.grid_at(step)
        if base_grid is None:
            base_grid = GridPoint(scenario.weather_at(step).timestamp or f"step-{step}", 0.0, 0.0)
        step_grid = _step_grid(base_grid, active_events, config.energy)
        current_grid = step_grid   # observable now: the controller sees the same current supply
        water_limits = [event.value for event in active_events if event.kind == "water_restriction"]
        water_limit = min(water_limits) if water_limits else None

        current_step = step
        context = make_decision_context(
            observation=observation_frame,
            capabilities=environment_adapter.capabilities,
            forecasts=forecast_bundle_at(scenario, step),
            facility_id=facility.facility_id,
            decision_interval_seconds=step_minutes * 60,
        )
        decision = controller_adapter.decide(context)
        transition = environment_adapter.step(
            decision,
            context,
            weather=scenario.weather_at(step),
            grid_point=step_grid,
            water_available_l_per_hour=water_limit,
        )
        controller_adapter.observe(transition.feedback)
        learning = dict(controller_adapter.last_learning)
        if learning.get("updated"):
            learning_summary["updated"] = int(learning_summary["updated"]) + 1
            per_var = learning_summary.setdefault("variable_updates", {})
            for var in learning.get("updated_vars") or ():
                per_var[var] = per_var.get(var, 0) + 1  # type: ignore[union-attr]
        else:
            skipped = learning_summary["skipped"]
            reason = str(learning.get("reason", "unknown"))
            skipped[reason] = skipped.get(reason, 0) + 1  # type: ignore[union-attr]
        native_result: StepResult = transition.native_result
        next_observation = native_result.observation.as_dict()
        control = transition.applied_commands
        decision_info = controller_adapter.last_info

        state = adapter.environment.state
        crop_state = {
            "water_temperature": state.water_temperature_c,
            "pH": state.ph,
            "EC": state.ec25_mS_cm,
            "flow_ratio": state.flow_ratio,
            "turbidity": state.auxiliary_sensors.get("turbidity", 0.0),
        }
        if safety:
            safety.step(state, crop_state, config.air_pressure_kpa,
                        scenario.weather_at(step).solar_w_m2 > 0,
                        False, 1/steps_per_hour)
            # days are closed at local midnight by the environment, with the finished
            # day's total (the new day has already started counting)
            for day in native_result.info["diagnostics"]["completed_days"]:
                safety.close_day(day["dli_mol_m2"], complete=day["complete"])
        evaluation = crop_model.evaluate(crop_state)
        in_range += int(crop_model.in_optimal_range(evaluation))
        do_below_min_steps += int(state.dissolved_oxygen_mg_l < DO_MIN_MG_L)
        do_below_target_steps += int(
            state.dissolved_oxygen_mg_l < DO_TARGET_SATURATION_FRACTION * do_saturation_mg_l(state.water_temperature_c)
        )
        water_over_limit_steps += int(state.water_temperature_c > water_temp_limit_c)
        alert += int(evaluation.is_alert)
        danger += int(bool(crop_model.danger_vars(evaluation)))
        risk_values.append(evaluation.risk_score)

        resources = native_result.info["resources"]
        for key in totals:
            totals[key] += float(resources.get(key, 0.0))
        diagnostics = native_result.info["diagnostics"]
        max_power_residual_w = max(max_power_residual_w, float(diagnostics["power_balance_residual_max_w"]))
        max_water_residual_l = max(max_water_residual_l, abs(float(diagnostics["water_balance_residual_l"])))
        samples["step"].append(step)
        samples["hour"].append(round(step / steps_per_hour, 3))
        samples["outdoor"].append(scenario.weather_at(step).outdoor_temperature_c)
        samples["water_temperature"].append(state.water_temperature_c)
        samples["air_temperature"].append(state.air_temperature_c)
        samples["RH"].append(next_observation.get("RH", 0.0))
        samples["VPD"].append(next_observation.get("VPD", 0.0))
        samples["DO"].append(state.dissolved_oxygen_mg_l)
        samples["EC"].append(state.ec25_mS_cm)
        samples["pH"].append(state.ph)
        samples["flow_ratio"].append(state.flow_ratio)
        samples["biomass_proxy"].append(state.biomass_kg_m2)
        samples["LAI"].append(state.lai)
        samples["DLI"].append(state.daily_dli_mol_m2)
        samples["CO2"].append(state.air_co2_ppm)
        samples["risk"].append(evaluation.risk_score)
        samples["energy_wh"].append(float(resources.get("energy_wh", 0.0)))
        samples["grid_import_kwh"].append(float(resources.get("grid_import_kwh", 0.0)))
        samples["carbon_kg"].append(float(resources.get("carbon_kg", 0.0)))
        samples["cost"].append(float(resources.get("cost", 0.0)))
        samples["unmet_load_kwh"].append(float(resources.get("unmet_load_kwh", 0.0)))
        decision_summary.add(decision_info)
        if with_trace:
            # the environment already deep-copied this row when it recorded it; a shallow
            # copy is enough to add the keys below without touching the environment's trace
            trace_row = adapter.environment.latest_evaluation_record(deep=False)
            trace_row["learning"] = learning
            trace_row["control"] = _control_record(
                transition.feedback.commands, learning, decision_info,
                legacy_observation_values(observation_frame))
            trace_row["exogenous"] = {
                "weather": vars(scenario.weather_at(step)),
                "grid": vars(step_grid),
                "events": [vars(event) for event in active_events],
            }
            trace.append(trace_row)
        observation_frame = transition.feedback.next_observation

    n = max(total_steps, 1)
    metrics: Dict[str, Optional[float]] = {
        "in_range_rate": in_range / n,
        "alert_rate": alert / n,
        "danger_hours": danger * step_minutes / 60.0,
        "mean_risk": statistics.fmean(risk_values) if risk_values else 0.0,
        "energy_kwh": totals["device_load_kwh"],
        "total_load_kwh": totals["total_load_kwh"],
        "grid_import_kwh": totals["grid_import_kwh"],
        "grid_export_kwh": totals["grid_export_kwh"],
        "pv_kwh": totals["pv_kwh"],
        "pv_self_consumption_kwh": totals["pv_self_consumption_kwh"],
        "carbon_kg": totals["carbon_kg"],
        "cost_krw": totals["cost"] if grid_profile.price_available else None,
        "unmet_load_kwh": totals["unmet_load_kwh"],
        "water_in_l": totals["water_in_l"],
        "water_out_l": totals["water_out_l"],
        "liquid_discharge_l": totals["liquid_discharge_l"],
        "vapor_water_out_l": totals["vapor_water_out_l"],
        "stock_solution_l": totals["stock_solution_l"],
        "battery_throughput_kwh": totals["battery_throughput_kwh"],
        "carbon_intensity_kg_per_kwh": (
            totals["carbon_kg"] / totals["grid_import_kwh"] if totals["grid_import_kwh"] > 0 else None
        ),
        "max_power_balance_residual_w": max_power_residual_w,
        "max_water_balance_residual_l": max_water_residual_l,
        "fuel_kwh": totals["fuel_kwh"] if has_fuel else None,
        "do_below_min_h": do_below_min_steps * step_minutes / 60.0,
        "do_below_target_rate": do_below_target_steps / n,
        "water_temp_over_limit_h": water_over_limit_steps * step_minutes / 60.0,
        "water_temp_limit_c": water_temp_limit_c,
    }
    metrics.update(_scope_and_kpi(  # type: ignore[arg-type]
        totals["carbon_kg"], energy_kwh=totals["device_load_kwh"],
        # PV -> load plus battery -> load from PV-charged energy (not charging, not the start store)
        renewable_kwh=totals["pv_to_load_kwh"] + totals["battery_pv_to_load_kwh"],
        total_load_kwh=totals["total_load_kwh"],
        # nutrient: dosed concentrate volume; drain: liquid discharge only (drain, leak,
        # overflow), not evaporation/transpiration
        nutrient_ml=totals["nutrient_ml"], drain_water_l=totals["liquid_discharge_l"],
        heating_fuel_kg=totals["fuel_co2_kg"] if has_fuel else None,
    ))
    if safety:
        metrics.update(safety.metrics(totals["unmet_load_kwh"], totals["essential_unmet_kwh"]))
    # fixed states are held at their initial value: in_range_rate over them is not a control result
    support = config.state_support()
    metrics["fixed_states"] = sorted(k for k, v in support.items() if v == "fixed")  # type: ignore[assignment]
    metrics["unsupported_states"] = sorted(k for k, v in support.items() if v == "unsupported")  # type: ignore[assignment]
    # e.g. sensor EC over a fixed EC25: it follows water temperature, not nutrient control
    metrics["temperature_only_states"] = sorted(  # type: ignore[assignment]
        k for k, v in support.items() if v == "temperature_only")
    area = facility.raw.get("cultivation_area_m2")
    metrics.update(_supply_metrics(totals, config.energy, adapter.environment.battery_origin_wh()))
    metrics.update(
        kwh_m2_day=totals["total_load_kwh"] / (area * days) if area else None,
        co2_kg_m2_day=metrics["co2e_total_kg"] / (area * days) if area else None,
        # representative carbon comparison: total = electricity + heating fuel
        carbon_basis="co2e_total_kg",
    )
    return EpisodeResult(
        facility=facility_name,
        controller=controller.label,
        controller_name=CONTROLLER_LABELS.get(controller.label, controller.name),
        crop=crop,
        climate=climate,
        days=days,
        seed=seed,
        metrics=metrics,
        series=samples,  # type: ignore[arg-type]
        learned_coefficients=(controller.model.coefficients()
                              if controller.model is not None and controller.model.learn else None),
        runtime_sec=time.time() - t0,
        environment="hydroponic_physical",
        episode_config={
            "run_info": run_info(
                "physical", controller, crop_model,
                evaluation_policy=safety_policy if safety else f"no shared safety criteria for crop {crop}",
                energy_source=("estimate: public specification, observed SOC, issued weather and grid"
                               if hasattr(controller, "set_energy_estimator")
                               else "not costed (threshold controller)")),
            "grid": _grid_info(grid_profile),
            "scenario_id": scenario.scenario_id,
            "site_id": scenario.site_id,
            "season": scenario.season,
            "seed": seed,
            "decision_interval_minutes": step_minutes,
            "physics_step_minutes": physics_step_minutes,
            "initial_state": initial_state,
            "air_schedule": ({"phase": [b.phase for b in schedule], "lo": [b.lo for b in schedule],
                              "hi": [b.hi for b in schedule]} if schedule else None),
            "learning_summary": learning_summary,
            # what fixes the condition besides the config (step 19 comparison key)
            "run_options": {"hp_curve": hp_curve, "aeration_scale": aeration_scale, "sensor_bias": sensor_bias,
                            "sensor_stress": sensor_stress, "solar_peak_w_m2": solar_peak_w_m2,
                            "water_temp_limit_c": water_temp_limit_c, "grid_import_limit_w": grid_import_limit_w},
            "weather_source": (
                {"kind": "external", "sha256": _digest([sorted(vars(p).items()) for p in hourly_weather])}
                if hourly_weather is not None else
                # synthetic weather is drawn per seed: replicates of one condition differ in it
                {"kind": "synthetic", "climate": climate, "varies_with_seed": True}),
            # light aggregates kept with or without the trace (step 18)
            "decision_summary": decision_summary.as_dict(),
            "air_model_diagnostics": (controller.air.diagnostics() if controller.air is not None else None),
            "rls_diagnostics": (controller.model.diagnostics()
                                if controller.model is not None and controller.model.learn else None),
            "state_support": support,
            "parameter_quality": "adapter defaults and legacy priors are assumed unless explicitly configured",
            "growth_proxy": growth_proxy_interpretation(crop_config, crop_model),
            "balance_basis": config.balance_basis(),
            "config": config_to_dict(config),
            **_scenario_records(scenario, full=with_trace),
            "events": [vars(event) for event in scenario.events],
        },
        environment_trace=trace if with_trace else None,
    )


def compare(
    facilities: Sequence[str],
    controllers: Sequence[str] = DEFAULT_CONTROLLERS,
    **kwargs,
) -> List[EpisodeResult]:
    out = []
    for f in facilities:
        for c in controllers:
            out.append(run_episode(f, c, **kwargs))
    return out


def compare_physical(
    facilities: Sequence[str],
    controllers: Sequence[str],
    *,
    replicates: int = 1,
    seed: int = 0,
    **kwargs,
) -> List[EpisodeResult]:
    out = []
    for replicate in range(replicates):
        run_seed = seed + replicate
        for facility in facilities:
            for controller in controllers:
                out.append(run_physical_episode(
                    facility, controller, seed=run_seed, **kwargs
                ))
    return out


CONDITION_FIELDS = ("facility", "crop", "climate", "days", "environment", "scenario_id", "grid",
                    "events", "decision_interval_minutes", "physics_step_minutes", "config_sha256",
                    "run_options", "safety_policy", "weather_source")


def comparison_condition(result: EpisodeResult) -> tuple:
    """Everything two runs must share to be compared (all but controller and seed):
    the environment config (energy supply, PV, battery, limits, equipment presets,
    sensors), run options, the safety policy and where the weather came from. External
    weather is identified by its content (two months of one site share a scenario
    name); synthetic weather by its climate only, since it is drawn per seed and the
    seeds are the replicates."""
    ec = result.episode_config or {}
    grid = ec.get("grid") or {}

    def text(value) -> str:
        return json.dumps(value, sort_keys=True, default=str)

    run_info_ = ec.get("run_info") or {}
    config = ec.get("config")
    return (result.facility, result.crop, result.climate, result.days, result.environment,
            ec.get("scenario_id"), grid.get("grid_id") if isinstance(grid, Mapping) else None,
            text(ec.get("events") or []), ec.get("decision_interval_minutes"), ec.get("physics_step_minutes"),
            _digest([text(config)]) if config is not None else None, text(ec.get("run_options")),
            text(run_info_.get("evaluation_policy") if isinstance(run_info_, Mapping) else None),
            text(ec.get("weather_source")))


def _refuse_duplicates(results: Sequence[EpisodeResult]) -> None:
    seen: set = set()
    for result in results:
        key = (comparison_condition(result), result.controller, result.seed)
        if key in seen:
            raise ValueError(f"duplicate run for {result.facility}/{result.controller} seed {result.seed} "
                             "under the same condition")
        seen.add(key)


def aggregate_physical_results(results: Sequence[EpisodeResult]) -> List[Dict[str, object]]:
    metric_names = (
        "in_range_rate", "alert_rate", "danger_hours", "mean_risk", "energy_kwh",
        "grid_import_kwh", "carbon_kg", "co2e_electricity_kg", "co2e_heating_fuel_kg", "co2e_total_kg",
        "cost_krw", "water_in_l", "unmet_load_kwh",
    )
    # runs are compared only under the same condition (facility, crop, climate, days,
    # scenario, grid, events, step lengths): a controller is paired with the A runs of
    # its own condition, seed by seed. A repeated (condition, controller, seed) would
    # silently replace a run in the pairing, so it is refused.
    _refuse_duplicates(results)
    groups: Dict[tuple, List[EpisodeResult]] = {}
    for result in results:
        groups.setdefault((comparison_condition(result), result.controller), []).append(result)
    out = []
    for (condition, controller), rows in sorted(groups.items(), key=lambda item: (repr(item[0][0]), item[0][1])):
        facility = condition[0]
        metric_stats = {
            name: summarize_samples([float(row.metrics[name]) for row in rows if row.metrics.get(name) is not None])
            for name in metric_names
        }
        baseline_rows = groups.get((condition, "A"), [])
        paired = {}
        if controller != "A" and baseline_rows:
            left = [{"seed": row.seed, **row.metrics} for row in baseline_rows]
            right = [{"seed": row.seed, **row.metrics} for row in rows]
            for name in ("in_range_rate", "energy_kwh", "carbon_kg", "co2e_total_kg", "cost_krw"):
                diffs = paired_seed_differences(left, right, name)
                paired[name + "_candidate_minus_A"] = summarize_samples(list(diffs.values()))
        out.append({
            "facility": facility,
            "controller": controller,
            "environment": "hydroponic_physical",
            "condition": dict(zip(CONDITION_FIELDS, condition)),
            "replicates": len(rows),
            "metrics": metric_stats,
            "fixed_states": rows[0].metrics.get("fixed_states"),
            "temperature_only_states": rows[0].metrics.get("temperature_only_states"),
            "paired_vs_A": paired,
            "carbon_basis": "co2e_total_kg (electricity + heating fuel); carbon_kg is electricity only",
            # savings are recognised only for runs that passed the safety evaluation
            "safety_pass_runs": sum(1 for row in rows if row.metrics.get("safety_pass") is True),
            "safety_evaluated_runs": sum(1 for row in rows if "safety_pass" in row.metrics),
        })
    return out


def paired_environment_comparison(
    legacy_results: Sequence[EpisodeResult], physical_results: Sequence[EpisodeResult]
) -> List[Dict[str, object]]:
    # legacy and physical differ by design; everything else must match. Each side may
    # hold one condition per (facility, controller) only: mixed conditions are refused.
    for side in (legacy_results, physical_results):
        _refuse_duplicates(side)
        conditions: Dict[tuple, set] = {}
        for row in side:
            conditions.setdefault((row.facility, row.controller), set()).add(comparison_condition(row))
        if any(len(found) > 1 for found in conditions.values()):
            raise ValueError("mixed conditions for one facility and controller: compare one condition at a time")
    def grid_id(row: EpisodeResult):
        grid = (row.episode_config or {}).get("grid") or {}
        return grid.get("grid_id") if isinstance(grid, Mapping) else None

    def faults(row: EpisodeResult):
        events = (row.episode_config or {}).get("events") or []
        return sorted(json.dumps(e, sort_keys=True, default=str) for e in events
                      if isinstance(e, Mapping) and e.get("kind") in DEVICE_FAULT_KINDS)

    for legacy_row in legacy_results:
        for physical_row in physical_results:
            if (legacy_row.facility, legacy_row.controller) != (physical_row.facility, physical_row.controller):
                continue
            if ((legacy_row.crop, legacy_row.climate, legacy_row.days)
                    != (physical_row.crop, physical_row.climate, physical_row.days)):
                raise ValueError("legacy and physical runs differ in crop, climate or days")
            if grid_id(legacy_row) != grid_id(physical_row):
                raise ValueError("legacy and physical runs use different grid profiles")
            if faults(legacy_row) != faults(physical_row):
                raise ValueError("legacy and physical runs differ in device faults or their timing")
    out = []
    keys = sorted({(row.facility, row.controller) for row in legacy_results} &
                  {(row.facility, row.controller) for row in physical_results})
    metrics = ("in_range_rate", "energy_kwh", "carbon_kg", "cost_krw")
    for facility, controller in keys:
        legacy = [row for row in legacy_results if (row.facility, row.controller) == (facility, controller)]
        physical = [row for row in physical_results if (row.facility, row.controller) == (facility, controller)]
        left = [{"seed": row.seed, **row.metrics} for row in legacy]
        right = [{"seed": row.seed, **row.metrics} for row in physical]
        out.append({
            "facility": facility,
            "controller": controller,
            "paired_seed_differences_physical_minus_legacy": {
                name: summarize_samples(list(paired_seed_differences(left, right, name).values()))
                for name in metrics
            },
            "interpretation": "Model comparison only; legacy and physical dynamics use different equations and assumed parameters.",
        })
    return out


def summary_rows(results: Sequence[EpisodeResult]) -> List[Dict[str, object]]:
    # the baseline is the A run of the same condition and seed (not just facility and seed)
    _refuse_duplicates(results)
    base = {(comparison_condition(r), r.seed): r for r in results if r.controller == "A"}
    rows = []
    for r in results:
        m = r.metrics
        b = base.get((comparison_condition(r), r.seed))
        if b and not (m.get("safety_pass", True) and b.metrics.get("safety_pass", True)):
            b = None
        saving = None
        carbon_red = None
        if b is not None and b.metrics["energy_kwh"]:
            saving = round(100.0 * (b.metrics["energy_kwh"] - m["energy_kwh"]) / b.metrics["energy_kwh"], 1)
        if b is not None and b.metrics["carbon_kg"]:
            carbon_red = round(100.0 * (b.metrics["carbon_kg"] - m["carbon_kg"]) / b.metrics["carbon_kg"], 1)
        rows.append({
            "facility": r.facility,
            "controller": CONTROLLER_LABELS.get(r.controller, r.controller),
            "in_range_%": round(100 * m["in_range_rate"], 1),
            "alert_%": round(100 * m["alert_rate"], 1),
            "danger_h": m["danger_hours"],
            "energy_kWh": m["energy_kwh"],
            "energy_saving_%": saving,
            "carbon_kg": m["carbon_kg"],
            "carbon_reduction_%": carbon_red,
            "kgCO2/kWh": m["carbon_intensity_kg_per_kwh"],
            "cost_KRW": m["cost_krw"],
            "pred_mae_first→last": (
                f"{m['pred_mae_wt_first_day']:.2f}→{m['pred_mae_wt_last_day']:.2f}" if m["pred_mae_wt_first_day"] is not None else "-"
            ),
            "adapt_h": m["adaptation_hours"],
        })
    return rows


def _print_table(rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def _check_supply(availability: float, energy: EnergyConfig) -> float:
    """Grid availability of a supply event: 0 = outage, 0 < a < 1 = partial supply.

    Partial supply scales the grid import limit (hydroponic_env.energy): without a
    finite limit any availability above 0 is still unlimited, so it is refused."""
    value = float(availability)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"grid availability must be in [0, 1], got {availability!r}")
    if 0.0 < value < 1.0 and energy.grid_import_limit_w is None:
        raise ValueError("partial grid supply needs a finite grid import limit (--grid-import-limit-w)")
    return value


def _step_grid(base_grid: GridPoint, active_events: Sequence[ScenarioEvent], energy: EnergyConfig) -> GridPoint:
    """The grid as it is now: the lowest of the scenario's own availability and the
    active supply events. An event never raises an already lower availability."""
    supply = [_check_supply(event.value, energy) for event in active_events if event.kind == "grid_outage"]
    if not supply:
        return base_grid
    return replace(base_grid, availability_fraction=min(base_grid.availability_fraction, *supply))


def _parse_scenario_event(raw: str) -> ScenarioEvent:
    body, _, when = raw.partition("@")
    if not when:
        raise ValueError(f"scenario event requires @step: {raw}")
    time_parts = when.split(":")
    step = int(time_parts[0])
    duration = int(time_parts[1]) if len(time_parts) > 1 else 1
    parts = body.split(":")
    kind = parts[0]
    if kind == "grid_outage":
        # grid_outage@step[:duration] = no supply; grid_outage:<availability 0..1>@... = partial supply
        availability = float(parts[1]) if len(parts) > 1 else 0.0
        if not math.isfinite(availability) or not 0.0 <= availability <= 1.0:
            raise ValueError(f"grid_outage availability must be in [0, 1]: {raw}")
        return ScenarioEvent(step, kind, value=availability, duration_steps=duration)
    if kind == "water_restriction":
        return ScenarioEvent(step, kind, value=float(parts[1]), duration_steps=duration)
    if kind == "degrade":
        return ScenarioEvent(step, "degrade_device", target=parts[1], value=float(parts[2]))
    if kind == "remove":
        return ScenarioEvent(step, "remove_device", target=parts[1])
    if kind in {"sensor_dropout", "sensor_stuck", "sensor_drift", "sensor_spike"}:
        value = float(parts[2]) if len(parts) > 2 else 0.0
        return ScenarioEvent(step, kind, target=parts[1], value=value, duration_steps=duration)
    raise ValueError(f"unknown scenario event kind: {kind}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="가상 스마트팜 운전 방식 비교 (흔한 방식 / 학습형 / 탄소 반영)")
    ap.add_argument("--facility", nargs="+", default=available_facilities(), choices=available_facilities())
    ap.add_argument("--controllers", nargs="+", default=list(DEFAULT_CONTROLLERS),
                    help="흔한방식 학습형 탄소반영 (또는 A C D). 참고용: 경고시에만계산 (B)")
    ap.add_argument("--crop", default="basil")
    ap.add_argument("--climate", default="summer_south", choices=available_climates())
    ap.add_argument("--grid", default="kr_stylized")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replicates", type=int, default=1, help="run paired seeds starting at --seed")
    ap.add_argument("--event", action="append", default=[], help="degrade:<device>:<factor>@<day> | remove:<device>@<day>")
    ap.add_argument("--environment", choices=("legacy", "physical", "compare"), default="legacy")
    ap.add_argument("--scenario-event", action="append", default=[],
                    help="physical timeline: grid_outage[:<availability>]@step[:duration], water_restriction:<L/h>@step[:duration], degrade:<device>:<factor>@step, remove:<device>@step, sensor_<fault>:<id>[:value]@step[:duration]")
    ap.add_argument("--physics-step-minutes", type=int, default=5, help="physical simulator substep; supports 1, 2, or 5")
    ap.add_argument("--solar-peak-w-m2", type=float, default=800.0)
    ap.add_argument("--grid-import-limit-w", type=float, default=None,
                    help="grid connection limit in W (physical); required for partial supply events grid_outage:<0..1>")
    # physical simulator: item 2/6 research options (협업/계약.md 1.5)
    ap.add_argument("--hp-curve", choices=sorted(HP_CURVE_SCALE), default="typical",
                    help="heat pump COP curve: premium x1.0 / typical x0.85 / budget x0.70")
    ap.add_argument("--aeration-scale", type=float, default=1.0,
                    help="air-stone oxygen transfer relative to SOTE 1%% (0.5 = 0.5%%, 2 = 2%%)")
    ap.add_argument("--sensor-bias", choices=("on", "off"), default="on",
                    help="per-run sensor bias from datasheet accuracy; report both on and off")
    ap.add_argument("--sensor-stress", choices=("none",) + tuple(sorted(SENSOR_STRESS)), default="none",
                    help="sensor drift and dropout for stress scenarios")
    add_safety_options(ap)
    ap.add_argument("--water-temp-limit", type=float, default=None,
                    help="water temperature limit for water_temp_over_limit_h (default from crop profile)")
    ap.add_argument("--out", default=None, help="result JSON path (default: netzero/results/<timestamp>.json)")
    ap.add_argument("--no-series", action="store_true", help="omit hourly series from the JSON output")
    args = ap.parse_args(argv)

    events = [Event.parse(e) for e in args.event]
    try:
        scenario_events = [_parse_scenario_event(event) for event in args.scenario_event]
    except (ValueError, IndexError) as e:
        ap.error(str(e))
    try:
        codes = [resolve_controller(c) for c in args.controllers]
    except ValueError as e:
        ap.error(str(e))
    if "A" not in codes:
        codes.insert(0, "A")  # savings are measured against the baseline
    legacy_results: List[EpisodeResult] = []
    physical_results: List[EpisodeResult] = []
    if args.environment in {"legacy", "compare"}:
        for replicate in range(args.replicates):
            legacy_results.extend(compare(
                args.facility,
                codes,
                crop=args.crop,
                climate=args.climate,
                grid=args.grid,
                days=args.days,
                seed=args.seed + replicate,
                events=events,
            ))
    if args.environment in {"physical", "compare"}:
        converted_events = legacy_events_to_scenario(events)
        physical_results = compare_physical(
            args.facility,
            codes,
            replicates=args.replicates,
            seed=args.seed,
            crop=args.crop,
            climate=args.climate,
            grid=args.grid,
            days=args.days,
            scenario_events=tuple(converted_events + scenario_events),
            physics_step_minutes=args.physics_step_minutes,
            solar_peak_w_m2=args.solar_peak_w_m2,
            grid_import_limit_w=args.grid_import_limit_w,
            with_trace=not args.no_series,
            hp_curve=args.hp_curve,
            aeration_scale=args.aeration_scale,
            sensor_bias=args.sensor_bias == "on",
            sensor_stress=args.sensor_stress,
            water_temp_limit_c=args.water_temp_limit,
            safety_policy=SafetyPolicy.from_args(args),
        )

    if args.environment == "legacy":
        rows: object = summary_rows(legacy_results)
    elif args.environment == "physical":
        rows = aggregate_physical_results(physical_results)
    else:
        unmatched_scenario_events = bool(scenario_events)
        rows = {
            "legacy": summary_rows(legacy_results),
            "physical": aggregate_physical_results(physical_results),
            "physical_minus_legacy_paired": (
                [] if unmatched_scenario_events
                else paired_environment_comparison(legacy_results, physical_results)
            ),
            "comparison_note": (
                "Scenario events supplied via --scenario-event run only in the physical simulator; these environment differences are descriptive, not paired effects."
                if unmatched_scenario_events else
                "Seeds and day-level --event faults are paired; different equations and assumed parameters still prevent interpreting differences as controller gains."
            ),
        }
    print(f"environment={args.environment} crop={args.crop} climate={args.climate} days={args.days} seed={args.seed} replicates={args.replicates}")
    for k in codes:
        print(f"  {CONTROLLER_LABELS[k]}: {CONTROLLER_DESCRIPTIONS[k]}")
    if args.environment == "legacy":
        print("  Savings and emissions reductions are relative to the legacy threshold controller.")
    elif args.environment == "physical":
        print("  Physical-environment metrics are simulated estimates using configured/assumed parameters.")
    else:
        print("  Legacy and physical rows use different transition models; cross-model deltas are descriptive only.")
    print()
    if isinstance(rows, list):
        _print_table(rows)
    else:
        for label, table in rows.items():
            print(f"\n[{label}]")
            if isinstance(table, list):
                _print_table(table)
            else:
                print(table)

    out = Path(args.out) if args.out else RESULTS_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "summary": rows,
        "episodes": [r.to_dict(with_series=not args.no_series) for r in legacy_results + physical_results],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
