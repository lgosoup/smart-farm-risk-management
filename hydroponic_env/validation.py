"""Reproducibility and timestep-resolution checks for configured environments."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Mapping, Sequence

from netzero.facility import load_facility

from .config import EnvironmentConfig, WeatherPoint, config_from_netzero_facility
from .environment import HydroponicEnvironment


def run_resolution_case(
    config: EnvironmentConfig,
    action: Mapping[str, float],
    *,
    physics_step_minutes: int,
    seed: int = 0,
    weather: WeatherPoint | None = None,
) -> dict[str, float]:
    case_config = replace(config, physics_step_minutes=physics_step_minutes, grid_profile=())
    env = HydroponicEnvironment(case_config)
    env.reset(seed=seed)
    result = env.step(action, weather=weather)
    state = env.state
    return {
        "water_temperature_c": state.water_temperature_c,
        "air_temperature_c": state.air_temperature_c,
        "reservoir_volume_l": state.reservoir_volume_l,
        "flow_ratio": state.flow_ratio,
        "battery_soc": state.battery_soc,
        "energy_kwh": float(result.info["resources"]["device_load_kwh"]),
        "grid_import_kwh": float(result.info["resources"]["grid_import_kwh"]),
        "water_balance_residual_l": float(result.info["diagnostics"]["water_balance_residual_l"]),
        "power_balance_residual_w": float(result.info["diagnostics"]["power_balance_residual_max_w"]),
    }


def timestep_convergence(
    config: EnvironmentConfig,
    action: Mapping[str, float],
    *,
    resolutions: Sequence[int] = (5, 2, 1),
    seed: int = 0,
    weather: WeatherPoint | None = None,
) -> dict[str, object]:
    cases = {
        str(minutes): run_resolution_case(
            config, action, physics_step_minutes=minutes, seed=seed, weather=weather
        )
        for minutes in resolutions
    }
    finest = cases[str(min(resolutions))]
    differences = {
        minutes: {
            metric: abs(values[metric] - finest[metric])
            for metric in finest
        }
        for minutes, values in cases.items()
    }
    tolerances = {
        "water_temperature_c": 0.05,
        "air_temperature_c": 0.05,
        "reservoir_volume_l": 0.01,
        "flow_ratio": 0.001,
        "battery_soc": 0.001,
        "energy_kwh": 0.002,
        "grid_import_kwh": 0.002,
        "water_balance_residual_l": 1e-8,
        "power_balance_residual_w": 0.1,
    }
    within_tolerance = {
        minutes: all(value <= tolerances[metric] for metric, value in row.items())
        for minutes, row in differences.items()
    }
    return {
        "cases": cases,
        "absolute_difference_from_finest": differences,
        "tolerances": tolerances,
        "within_tolerance": within_tolerance,
    }


def run_resolution_episode(
    config: EnvironmentConfig,
    actions: Sequence[Mapping[str, float]],
    weather: Sequence[WeatherPoint],
    *,
    physics_step_minutes: int,
    seed: int = 0,
) -> dict[str, float]:
    case_config = replace(config, physics_step_minutes=physics_step_minutes, grid_profile=())
    env = HydroponicEnvironment(case_config)
    env.reset(seed=seed)
    totals = {"device_load_kwh": 0.0, "water_in_l": 0.0, "carbon_kg": 0.0}
    max_water_residual = max_power_residual = 0.0
    for index, action in enumerate(actions):
        point = weather[index] if index < len(weather) else config.default_weather
        result = env.step(action, weather=point)
        for key in totals:
            totals[key] += float(result.info["resources"].get(key, 0.0))
        max_water_residual = max(
            max_water_residual, abs(float(result.info["diagnostics"]["water_balance_residual_l"]))
        )
        max_power_residual = max(
            max_power_residual, float(result.info["diagnostics"]["power_balance_residual_max_w"])
        )
    state = env.state
    return {
        **totals,
        "final_air_temperature_c": state.air_temperature_c,
        "final_water_temperature_c": state.water_temperature_c,
        "final_flow_ratio": state.flow_ratio,
        "final_reservoir_volume_l": state.reservoir_volume_l,
        "final_dli_mol_m2": state.daily_dli_mol_m2,
        "max_water_balance_residual_l": max_water_residual,
        "max_power_balance_residual_w": max_power_residual,
    }


def integrated_timestep_convergence(
    config: EnvironmentConfig,
    actions: Sequence[Mapping[str, float]],
    weather: Sequence[WeatherPoint],
    *,
    resolutions: Sequence[int] = (5, 2, 1),
    seed: int = 0,
) -> dict[str, object]:
    cases = {
        str(minutes): run_resolution_episode(
            config, actions, weather, physics_step_minutes=minutes, seed=seed
        )
        for minutes in resolutions
    }
    finest = cases[str(min(resolutions))]
    differences = {
        minutes: {metric: abs(values[metric] - finest[metric]) for metric in finest}
        for minutes, values in cases.items()
    }
    tolerances = {
        "device_load_kwh": 0.02,
        "water_in_l": 0.1,
        "carbon_kg": 0.02,
        "final_air_temperature_c": 0.25,
        "final_water_temperature_c": 0.1,
        "final_flow_ratio": 0.01,
        "final_reservoir_volume_l": 0.1,
        "final_dli_mol_m2": 0.1,
        "max_water_balance_residual_l": 1e-8,
        "max_power_balance_residual_w": 0.1,
    }
    within_tolerance = {
        minutes: all(value <= tolerances[metric] for metric, value in row.items())
        for minutes, row in differences.items()
    }
    return {"steps": len(actions), "cases": cases, "absolute_difference_from_finest": differences,
            "tolerances": tolerances, "within_tolerance": within_tolerance}


def deterministic_replay(
    config: EnvironmentConfig,
    actions: Sequence[Mapping[str, float]],
    *,
    seed: int,
    weather: Sequence[WeatherPoint] = (),
) -> bool:
    traces = []
    for _ in range(2):
        env = HydroponicEnvironment(config)
        env.reset(seed=seed)
        for index, action in enumerate(actions):
            env.step(action, weather=weather[index] if index < len(weather) else None)
        traces.append(env.evaluation_trace())
    return traces[0] == traces[1]


def main() -> None:
    facility = load_facility("small_rack")
    config = config_from_netzero_facility(facility)
    from netzero.simulator import load_climate
    from .scenarios import build_climate_scenario

    scenario = build_climate_scenario(load_climate("summer_south", seed=7), days=1,
                                      solar_peak_w_m2=800.0)
    idle = {item.equipment_id: item.min_level for item in config.equipment}
    actions = []
    for step in range(len(scenario.weather)):
        action = dict(idle)
        if 48 <= step < 72:
            action["peltier_bank"] = config.equipment[0].max_level
            action["main_pump"] = config.equipment[1].max_level
        actions.append(action)
    result = {
        "facility": facility.facility_id,
        "parameter_quality": "legacy device effects and adapter thermal defaults are assumed",
        "decision_interval_minutes": config.decision_interval_minutes,
        "timestep_convergence_one_step": timestep_convergence(
            config, actions[48], resolutions=(5, 2, 1), seed=7, weather=scenario.weather[48]
        ),
        "timestep_convergence_episode": integrated_timestep_convergence(
            config, actions, scenario.weather, resolutions=(5, 2, 1), seed=7
        ),
        "deterministic_replay": deterministic_replay(config, actions, seed=7, weather=scenario.weather),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
