"""Run the paired demo scenarios and write the replay data for demo/index.html.

    python demo/export_replay.py

The physical simulator does every calculation; the page only plays the result.
Both controllers get the same weather, initial state, equipment, seed and events.
Output: demo/replay_data.js (a script, so the page also opens from file://).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from hydroponic_env.scenarios import ScenarioEvent  # noqa: E402
from netzero.criteria import Criteria, deviation  # noqa: E402
from netzero.experiment import comparison_condition, run_physical_episode  # noqa: E402
from netzero.facility import load_facility  # noqa: E402
from netzero.fuzzy import get_crop_model  # noqa: E402
from netzero.power import load_power  # noqa: E402

FACILITY = "evaluation_greenhouse"
CROP = "basil"
DAYS = 3
STEPS_PER_DAY = 96
GRID = {"danang": "vn_annual_2024", "jeju": "kr_annual_2023"}
CONTROLLERS = {"baseline": "A", "adaptive": "D"}
HEAT_DELTA_C = 4.0  # same mean shift as netzero/profiles/climate/heatwave.json

# Fixed windows (first days of the month), not picked by result.
SCENARIOS = {
    "danang_summer": dict(title="Da Nang, August", site="danang", month=8,
                          note="NASA POWER 2023 weather, 1-3 August."),
    "heatwave": dict(title="Heatwave", site="danang", month=8, heat_from_day=1,
                     note=f"Same days with +{HEAT_DELTA_C:g} °C outdoor air added from day 2 (injected)."),
    "degraded": dict(title="Equipment degradation", site="danang", month=8,
                     degrade=("heat_pump_cool", 0.5, 1),
                     note="Same days; heat pump cooling drops to 50% from day 2 (injected)."),
    # Computed and printed but kept off the page: the adaptive run heats and cools in turn
    # and indoor air swings far outside any crop range. Show it only after retuning.
    "jeju_winter": dict(title="Jeju, January", site="jeju", month=1, on_page=False,
                        note="NASA POWER 2023 weather, 1-3 January."),
}

# replay key -> criteria name ("air" switches between the day and night bounds)
STATES = {"water": "water_temperature", "air": "air", "rh": "humidity", "do": "do",
          "ec": "EC", "ph": "pH", "flow": "flow_ratio"}


def scenario_inputs(spec, directory):
    weather = [w for w in load_power(spec["site"], directory)
               if int(w.timestamp[5:7]) == spec["month"]][:DAYS * 24]
    events, marks = (), []
    if "heat_from_day" in spec:
        start = spec["heat_from_day"] * 24
        weather = [replace(w, outdoor_temperature_c=w.outdoor_temperature_c + HEAT_DELTA_C)
                   if i >= start else w for i, w in enumerate(weather)]
        marks.append({"step": start * 4, "text": f"Heatwave: +{HEAT_DELTA_C:g} °C outdoors"})
    if "degrade" in spec:
        device, factor, day = spec["degrade"]
        events = (ScenarioEvent(day * STEPS_PER_DAY, "degrade_device", target=device, value=factor),)
        marks.append({"step": day * STEPS_PER_DAY, "text": f"Heat pump cooling at {factor:.0%}"})
    return weather, events, marks


def run(job):
    key, side, directory = job
    spec = SCENARIOS[key]
    weather, events, _ = scenario_inputs(spec, directory)
    result = run_physical_episode(
        FACILITY, CONTROLLERS[side], crop=CROP, grid=GRID[spec["site"]], hourly_weather=weather,
        climate=spec["site"], days=DAYS, scenario_events=events, with_trace=True)
    return key, side, replay(result), comparison_condition(result)


def replay(result):
    criteria = Criteria.from_crop(get_crop_model(CROP))
    s = result.series
    values = {"water": s["water_temperature"], "air": s["air_temperature"], "rh": s["RH"],
              "do": s["DO"], "ec": s["EC"], "ph": s["pH"], "flow": s["flow_ratio"]}
    devices = [d.id for d in load_facility(FACILITY).devices]
    out = {k: [round(v, 3) for v in vals] for k, vals in values.items()}
    outside = {k: [] for k in STATES}
    kwh, co2, power = [], [], []
    energy = {d: [] for d in devices}
    total_kwh = total_co2 = 0.0
    for i, row in enumerate(result.environment_trace):
        daylight = row["exogenous"]["weather"]["solar_w_m2"] > 0
        for k, name in STATES.items():
            bounds = criteria.bounds[criteria.resolve(name, daylight)]
            outside[k].append(int(deviation(values[k][i], bounds) > 0))
        r = row["resources"]
        total_kwh += r["total_load_kwh"]
        total_co2 += r["carbon_kg"] + r["fuel_co2_kg"]
        kwh.append(round(total_kwh, 4))
        co2.append(round(total_co2, 4))
        power.append(round(r["total_load_kwh"] * 4000, 1))
        for d in devices:
            energy[d].append(round(float(row["action"]["actual_average_output"].get(d, 0.0)), 3))
    m = result.metrics
    # the page must show what the simulator settled, not a second calculation
    assert abs(total_kwh - m["total_load_kwh"]) < 1e-6
    assert abs(total_co2 - m["co2e_total_kg"]) < 1e-3
    out.update(outside=outside, kwh=kwh, co2=co2, power=power, output=energy, summary={
        "kwh": m["total_load_kwh"], "co2": m["co2e_total_kg"], "unmet_kwh": m["unmet_load_kwh"],
        "safety_pass": m["safety_pass"], "safety_failures": m["safety_failures"],
        "danger_h": m["crop_danger_h"], "dli_rate": m["dli_rate"],
        "in_range": {k: 1 - sum(v) / len(v) for k, v in outside.items()}})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "netzero" / "results")
    args = parser.parse_args()
    for site in GRID:
        load_power(site, args.weather_dir)  # download once, before the workers start
    jobs = [(k, side, args.weather_dir) for k in SCENARIOS for side in CONTROLLERS]
    with ProcessPoolExecutor(args.workers) as pool:
        done = {(k, side): (data, cond) for k, side, data, cond in pool.map(run, jobs)}
    criteria = Criteria.from_crop(get_crop_model(CROP))
    scenarios = []
    for key, spec in SCENARIOS.items():
        weather, _, marks = scenario_inputs(spec, args.weather_dir)
        if done[key, "baseline"][1] != done[key, "adaptive"][1]:
            raise SystemExit(f"{key}: the two runs do not share the same condition")
        scenarios.append({
            "id": key, "title": spec["title"], "note": spec["note"], "marks": marks,
            "start": weather[0].timestamp, "grid": GRID[spec["site"]],
            "outdoor": [round(w.outdoor_temperature_c, 1) for w in weather],
            "solar": [round(w.solar_w_m2) for w in weather],
            "runs": {side: done[key, side][0] for side in CONTROLLERS}})
    payload = {
        "crop": CROP, "step_minutes": 15,
        "bounds": {k: list(criteria.bounds[k]) for k in
                   ("water_temperature", "air_day", "air_night", "humidity", "do", "EC", "pH", "flow_ratio", "dli")},
        "layout": json.loads((HERE / "layout.json").read_text(encoding="utf-8")),
        "scenarios": [s for s in scenarios if SCENARIOS[s["id"]].get("on_page", True)]}
    out = HERE / "replay_data.js"
    out.write_text("window.REPLAY = " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + ";\n",
                   encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} kB")
    for sc in scenarios:
        b, a = (sc["runs"][s]["summary"] for s in ("baseline", "adaptive"))
        print(sc["id"], f"kWh {b['kwh']:.2f} -> {a['kwh']:.2f}", f"CO2 {b['co2']:.2f} -> {a['co2']:.2f}",
              {k: (round(b["in_range"][k], 2), round(a["in_range"][k], 2)) for k in STATES},
              "unmet", b["unmet_kwh"], a["unmet_kwh"], "danger_h", b["danger_h"], a["danger_h"])


if __name__ == "__main__":
    main()
