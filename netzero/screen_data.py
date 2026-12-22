"""Result file shared by the three screens (3D, time graphs, conclusion graph).

The screens only play this file. Definitions: docs/화면_구성과_결과_데이터.md
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Mapping, Optional, Sequence

from hydroponic_env.rootzone import relative_humidity_pct

from .criteria import Criteria
from .experiment import EpisodeResult, comparison_condition
from .facility import Facility

FORMAT = "groot-screen/1"
CONTROLLERS = {"A": "standard", "D": "adaptive"}
DEVICE_SETS = ("basic", "extended")

# state id -> (unit, criteria name or None when no target is judged)
STATES = {
    "air_c": ("degC", "air"),
    "rh_pct": ("%", "humidity"),
    "co2_ppm": ("ppm", None),
    "water_c": ("degC", "water_temperature"),
    "do_mg_l": ("mg/L", "do"),
    "dli_mol_m2": ("mol/m2, since local midnight", None),
    "lai": ("m2/m2", None),
    "biomass_kg_m2": ("kg/m2", None),
}
# simulator state fields: the true state, not the sensor reading. rh_pct is derived from the air state.
STATE_FIELDS = {"air_c": "air_temperature_c", "co2_ppm": "air_co2_ppm", "water_c": "water_temperature_c",
                "do_mg_l": "dissolved_oxygen_mg_l", "dli_mol_m2": "daily_dli_mol_m2",
                "lai": "lai", "biomass_kg_m2": "biomass_kg_m2"}
WEATHER = {"air_c": "outdoor_temperature_c", "rh_pct": "relative_humidity_pct",
           "solar_w_m2": "solar_w_m2", "wind_m_s": "wind_speed_m_s", "co2_ppm": "outdoor_co2_ppm"}
CUMULATIVE = {"electricity_kwh": ("total_load_kwh",), "fuel_kwh": ("fuel_kwh",),
              "co2e_kg": ("carbon_kg", "fuel_co2_kg")}
# summary key -> metric. Rates are fractions of evaluated hours.
SUMMARY = {"electricity_kwh": "total_load_kwh", "co2e_kg": "co2e_total_kg", "unmet_kwh": "unmet_load_kwh",
           "in_range_rate": "numeric_in_range_rate", "danger_h": "crop_danger_h",
           "safety_pass": "safety_pass", "safety_failures": "safety_failures"}
CRITERIA_RATES = ("air_day", "air_night", "humidity", "water_temperature", "do", "dli")


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)


def _state(state: Mapping[str, float], pressure_kpa: float) -> Dict[str, Optional[float]]:
    out = {k: _round(state[field]) for k, field in STATE_FIELDS.items()}
    out["rh_pct"] = _round(relative_humidity_pct(
        state["air_temperature_c"], state["air_humidity_ratio_kg_kg"], pressure_kpa))
    return out


def _equipment(result: EpisodeResult) -> Dict[str, object]:
    return {item["equipment_id"]: item for item in result.episode_config["config"]["equipment"]}


def _run(result: EpisodeResult, facility: Facility, device_set: str) -> Dict[str, object]:
    trace, m = result.environment_trace, result.metrics
    if {d.id for d in facility.devices} != set(_equipment(result)):
        raise ValueError(f"the {device_set} facility is not the one that was run")
    pressure = result.episode_config["config"]["air_pressure_kpa"]
    states = [_state(row["state"], pressure) for row in trace]
    cumulative: Dict[str, List[float]] = {}
    for key, parts in CUMULATIVE.items():
        total, out = 0.0, []
        for row in trace:
            total += sum(float(row["resources"][p]) for p in parts)
            out.append(_round(total))
        cumulative[key] = out
    summary = {k: m[name] for k, name in SUMMARY.items()}
    summary["fuel_kwh"] = m["fuel_kwh"] or 0.0
    summary["rates"] = {name: m[name + "_rate"] for name in CRITERIA_RATES}
    return {
        "controller": CONTROLLERS[result.controller],
        "device_set": device_set,
        "devices": [{"id": d.id, "type": d.type, "name": d.name} for d in facility.devices],
        "state": {k: [s[k] for s in states] for k in STATES},
        "device_on": {d.id: [int(row["action"]["feasible"][d.id] > 0) for row in trace]
                      for d in facility.devices},
        "device_output": {d.id: [_round(row["action"]["actual_average_output"][d.id]) for row in trace]
                          for d in facility.devices},
        "cumulative": cumulative,
        "summary": summary,
    }


ACTUATOR_STATES = ("actuator_output", "actuator_on_seconds", "actuator_off_seconds")


def _shared(result: EpisodeResult, common: frozenset) -> str:
    """What runs with different equipment must still share. The state of a device before the
    first step is compared for the devices every run has."""
    ec = dict(result.episode_config or {})
    ec["initial_state"] = {k: {d: v for d, v in value.items() if d in common} if k in ACTUATOR_STATES else value
                           for k, value in (ec.get("initial_state") or {}).items()}
    config = {k: v for k, v in (ec.get("config") or {}).items() if k not in ("equipment", "facility_id")}
    policy = (ec.get("run_info") or {}).get("evaluation_policy")
    return json.dumps([result.crop, result.days, result.seed, config, policy] + [ec.get(k) for k in (
        "grid", "events", "initial_state", "air_schedule", "decision_interval_minutes", "physics_step_minutes", "run_options", "weather_source")],
        sort_keys=True, default=str)


def synergy(runs: Sequence[Mapping[str, object]]) -> Optional[Dict[str, object]]:
    """Difference in differences over the four configurations; None unless all are present.

    Positive = adding the devices helped the adaptive controller more."""
    s = {(r["controller"], r["device_set"]): r["summary"] for r in runs}
    if len(s) < 4:
        return None

    def extra(key: str) -> float:   # (4 - 3) - (2 - 1)
        return ((s["adaptive", "extended"][key] - s["adaptive", "basic"][key])
                - (s["standard", "extended"][key] - s["standard", "basic"][key]))

    return {"in_range_pp": 100 * extra("in_range_rate"),
            "electricity_saved_kwh": -extra("electricity_kwh"),
            "co2e_saved_kg": -extra("co2e_kg"),
            "claim_allowed": all(x["safety_pass"] is True for x in s.values())}


def build(scenario_id: str, title: str, results: Sequence[tuple], criteria: Criteria, *,
          note: str = "", marks: Sequence[Mapping[str, object]] = ()) -> Dict[str, object]:
    """results: (EpisodeResult, Facility, device_set) for every run of one scenario."""
    first = results[0][0]
    if not all(result.environment_trace for result, _, _ in results):
        raise ValueError("the episodes must be run with with_trace=True")
    weather = [row["exogenous"]["weather"] for row in first.environment_trace]
    equipment: Dict[str, object] = {}
    by_set: Dict[str, tuple] = {}
    common = frozenset.intersection(*(frozenset(_equipment(result)) for result, _, _ in results))
    extra = {device_set: set(_equipment(result)) - common for result, _, device_set in results}
    if extra.get("basic"):
        raise ValueError(f"the basic set has devices the other runs lack: {sorted(extra['basic'])}")
    for result, _, device_set in results:
        if _shared(result, common) != _shared(first, common):
            raise ValueError("the runs do not share the same condition")
        if [row["exogenous"]["weather"] for row in result.environment_trace] != weather:
            raise ValueError("the runs do not share the same condition: weather or time differs")
        for device_id, spec in _equipment(result).items():
            if equipment.setdefault(device_id, spec) != spec:
                raise ValueError(f"the runs do not share the same condition: {device_id} has two specifications")
        if by_set.setdefault(device_set, comparison_condition(result)) != comparison_condition(result):
            raise ValueError(f"the {device_set} runs do not share the same condition")
    targets = {}
    for key, (_, name) in STATES.items():
        if name is None:
            continue
        bounds = [criteria.bounds[criteria.resolve(name, w["solar_w_m2"] > 0)] for w in weather]
        targets[key] = {"lo": [b[0] for b in bounds], "hi": [b[1] for b in bounds]}
    config = first.episode_config
    runs = [_run(*item) for item in results]
    data = {
        "format": FORMAT, "simulated": True, "id": scenario_id, "title": title, "note": note,
        "crop": first.crop, "start": weather[0]["timestamp"], "days": first.days,
        "step_minutes": config["decision_interval_minutes"], "steps": len(weather),
        "grid": config["grid"]["grid_id"], "base_commit": config["run_info"]["base_commit"],
        "units": {k: unit for k, (unit, _) in STATES.items()},
        "initial": _state(config["initial_state"], config["config"]["air_pressure_kpa"]),
        "marks": [dict(x) for x in marks],
        "weather": {k: [_round(w[name]) for w in weather] for k, name in WEATHER.items()},
        "targets": targets, "air_schedule": config["air_schedule"], "dli_target": list(criteria.bounds["dli"]),
        "runs": runs, "synergy": synergy(runs),
    }
    validate(data)
    return data


def validate(data: Mapping[str, object]) -> None:
    """Refuse a file a screen could misread: lengths, gaps, and totals that differ from the simulator."""
    if data["format"] != FORMAT or data["simulated"] is not True:
        raise ValueError("unknown format")
    n = data["steps"]
    if n * data["step_minutes"] != data["days"] * 1440:
        raise ValueError("steps do not cover the period")

    def series(where: str, values: Sequence[Optional[float]], allow_none: bool = False) -> None:
        if len(values) != n:
            raise ValueError(f"{where}: {len(values)} values for {n} steps")
        if not all((v is None and allow_none) or (v is not None and math.isfinite(v)) for v in values):
            raise ValueError(f"{where}: missing or non-finite value")

    def keys(where: str, found, expected) -> None:
        if set(found) != set(expected):
            raise ValueError(f"{where}: keys {sorted(set(found) ^ set(expected))} missing or unknown")

    keys("weather", data["weather"], WEATHER)
    keys("targets", data["targets"], [k for k, (_, name) in STATES.items() if name])
    keys("initial", data["initial"], STATES)
    for k, v in data["initial"].items():
        if v is None or not math.isfinite(v):
            raise ValueError(f"initial.{k}: missing or non-finite value")
    if not data["runs"]:
        raise ValueError("no runs")
    for k, v in data["weather"].items():
        series("weather." + k, v)
    for k, v in data["targets"].items():
        series(f"targets.{k}.lo", v["lo"], True)
        series(f"targets.{k}.hi", v["hi"], True)
    schedule = data["air_schedule"]
    if schedule is not None:
        keys("air_schedule", schedule, ("phase", "lo", "hi"))
        if len(schedule["phase"]) != n:
            raise ValueError("air_schedule.phase: wrong length")
        series("air_schedule.lo", schedule["lo"], True)
        series("air_schedule.hi", schedule["hi"], True)
    seen = set()
    for run in data["runs"]:
        key = (run["controller"], run["device_set"])
        if key in seen or key[0] not in CONTROLLERS.values() or key[1] not in DEVICE_SETS:
            raise ValueError(f"duplicate or unknown run {key}")
        seen.add(key)
        name = "/".join(key)
        ids = [d["id"] for d in run["devices"]]
        for group, expected in (("state", STATES), ("device_on", ids), ("device_output", ids),
                                ("cumulative", CUMULATIVE)):
            keys(f"{name}.{group}", run[group], expected)
            for k, v in run[group].items():
                if v is None:
                    raise ValueError(f"{name}.{group}.{k}: missing")
                series(f"{name}.{group}.{k}", v)
        keys(f"{name}.summary", run["summary"], [*SUMMARY, "fuel_kwh", "rates"])
        for k, v in run["cumulative"].items():
            if abs(v[-1] - run["summary"][k]) > 1e-3:
                raise ValueError(f"{name}: final {k} {v[-1]} differs from the simulator {run['summary'][k]}")
