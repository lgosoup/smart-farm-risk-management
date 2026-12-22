"""The four runs of one condition: standard and adaptive control, basic and extended devices.

  python -m netzero.four_configurations --site jeju --month 10 --scenario heatwave

The runs share weather, crop, seed, schedule and every basic device; the screen file is written
only if netzero.screen_data confirms that.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import replace
from typing import List, Sequence, Tuple

from hydroponic_env.config import WeatherPoint, netzero_facility_for_interval
from hydroponic_env.rootzone import humidity_ratio_from_rh, relative_humidity_pct
from hydroponic_env.scenarios import ScenarioEvent

from .criteria import Criteria
from .experiment import EpisodeResult, run_physical_episode
from .facility import Facility, load_facility
from .fuzzy import get_crop_model
from .power import GRIDS, consecutive_days, load_power
from .screen_data import build, synergy

FACILITIES = {"basic": "evaluation_greenhouse", "extended": "evaluation_greenhouse_extended"}
RUNS = [(controller, device_set) for controller in ("A", "D") for device_set in FACILITIES]

CROP_DAYS = 21                 # transplanting (14 days after sowing) to harvest (35 days after sowing)
SCENARIOS = ("normal", "heatwave", "degradation")
# assumptions, the same for all four runs
HEATWAVE_DAYS, HEATWAVE_C = (7, 12), 4.0        # [first, last) day of the run
DEGRADED_DAY, DEGRADED_TO = 7, 0.7              # the heat pump delivers 70 % at unchanged electricity
DEGRADED_DEVICES = ("heat_pump_heat", "heat_pump_cool")
PRESSURE_KPA = 101.325


def scenario_weather(scenario: str, hourly: Sequence[WeatherPoint]) -> List[WeatherPoint]:
    """Heatwave: the outdoor air is warmer with the same moisture in it, so its relative humidity falls."""
    if scenario != "heatwave":
        return list(hourly)

    def warmer(p: WeatherPoint) -> WeatherPoint:
        moisture = humidity_ratio_from_rh(p.outdoor_temperature_c, p.relative_humidity_pct, PRESSURE_KPA)
        t = p.outdoor_temperature_c + HEATWAVE_C
        return replace(p, outdoor_temperature_c=t, relative_humidity_pct=relative_humidity_pct(t, moisture, PRESSURE_KPA))

    first, last = (24 * d for d in HEATWAVE_DAYS)
    return [warmer(p) if first <= i < last else p for i, p in enumerate(hourly)]


def scenario_events(scenario: str) -> Tuple[ScenarioEvent, ...]:
    if scenario != "degradation":
        return ()
    return tuple(ScenarioEvent(DEGRADED_DAY * 96, "degrade_device", target=d, value=DEGRADED_TO) for d in DEGRADED_DEVICES)


def scenario_marks(scenario: str) -> List[dict]:
    if scenario == "heatwave":
        return [{"kind": scenario, "from_step": HEATWAVE_DAYS[0] * 96, "to_step": HEATWAVE_DAYS[1] * 96, "warmer_c": HEATWAVE_C}]
    if scenario == "degradation":
        return [{"kind": scenario, "from_step": DEGRADED_DAY * 96, "devices": list(DEGRADED_DEVICES), "delivers": DEGRADED_TO}]
    return []


def _one(job) -> EpisodeResult:
    controller, device_set, site, month, days, crop, scenario = job
    hourly = scenario_weather(scenario, consecutive_days(load_power(site), month, days))
    return run_physical_episode(FACILITIES[device_set], controller, crop=crop, days=days, hourly_weather=hourly,
                                climate=site, grid=GRIDS[site], scenario_events=scenario_events(scenario))


def run_four(site: str, month: int, days: int, crop: str = "basil",
             scenario: str = "normal") -> List[Tuple[EpisodeResult, Facility, str]]:
    if (scenario == "heatwave" and days < HEATWAVE_DAYS[1]) or (scenario == "degradation" and days <= DEGRADED_DAY):
        raise ValueError(f"{days} days are too short for the {scenario} scenario")
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(_one, [(*run, site, month, days, crop, scenario) for run in RUNS]))
    return [(result, netzero_facility_for_interval(load_facility(FACILITIES[device_set]), 15), device_set)
            for result, (_, device_set) in zip(results, RUNS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="jeju")
    ap.add_argument("--month", type=int, default=1)
    ap.add_argument("--days", type=int, default=CROP_DAYS)
    ap.add_argument("--scenario", choices=SCENARIOS, default="normal")
    ap.add_argument("--out", default="netzero/results/screen")
    a = ap.parse_args()
    runs = run_four(a.site, a.month, a.days, scenario=a.scenario)
    name = f"{a.site}_{a.month:02d}_{a.days}d" + ("" if a.scenario == "normal" else f"_{a.scenario}")
    data = build(name, f"{a.site}, month {a.month}", runs, Criteria.from_crop(get_crop_model("basil")),
                 marks=scenario_marks(a.scenario))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for r in data["runs"]:
        s = r["summary"]
        rates = " ".join(f"{k} {100 * v:.0f}" for k, v in s["rates"].items() if v is not None)
        print(f"{name} {r['controller']:<9}{r['device_set']:<9} {s['electricity_kwh']:6.1f} kWh  fuel {s['fuel_kwh']:5.1f}"
              f"  in range {100 * s['in_range_rate']:.0f} %  safety {s['safety_pass']}  | {rates}")
    print(name, "synergy", json.dumps(synergy(data["runs"])))


if __name__ == "__main__":
    main()
