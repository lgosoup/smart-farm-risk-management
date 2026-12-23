"""Tune both controllers for carbon on the two tuning periods (Jeju January, Da Nang August).

    python -m netzero.carbon_tuning tune DAYS SEEDS(e.g. 0,1,2) [PROCESSES] [OUT.json]
    python -m netzero.carbon_tuning check 21 SEEDS [PROCESSES] [OUT.json]

Both get the same number of settings, weather, devices and seeds. The rule, fixed before the runs: of the
settings that protect the crop at least as well as the standard controller with its original settings
(danger hours not above, share of time with every criterion in range not below), take the least CO2.
`check` runs the chosen settings on the six validation conditions, which `tune` never sees.

"more effort" settings let the standard controller do more for the crop, to see what it costs to
protect as well as the adaptive one.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .controllers import OptimizerWeights, ThresholdController
from .experiment import run_physical_episode
from .four_configurations import scenario_events, scenario_weather
from .power import GRIDS, consecutive_days, load_power
from .saving_sweep import FACILITIES, PERIODS, RATES

EARLY_SHADE = (0.5, 0.3)
CONDITIONS = {"tune": [(s, m, "normal") for s, m in PERIODS],
              "check": [("jeju", 12, "normal"), ("jeju", 12, "degradation"), ("jeju", 10, "normal"),
                        ("danang", 3, "normal"), ("danang", 6, "normal"), ("danang", 6, "heatwave")]}
CHECKED = {"A": ("original", "effort: water", "effort: water, humidity"), "D": ("strength 2",)}
SETTINGS = {
    "A": {"original": {}, "slack 1": {"slack_c": 1.0}, "slack 2": {"slack_c": 2.0},
          "no water": {"serve_water": False}, "early shade": {"shade_sun": EARLY_SHADE},
          "slack 1, early shade": {"slack_c": 1.0, "shade_sun": EARLY_SHADE},
          "effort: water": {"water_effort": True},
          "effort: humidity": {"humid_early_pct": 5.0},
          "effort: water, humidity": {"water_effort": True, "humid_early_pct": 5.0},
          "effort: all": {"water_effort": True, "humid_early_pct": 5.0, "slack_c": -0.5}},
    "D": {f"strength {x:g}": {"deviation_per_kwh": x, "water_first": False} for x in (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)},
}


def _run(job):
    site, month, scenario, days, facility, seed, controller, setting = job
    values = SETTINGS[controller][setting]
    before = {k: getattr(ThresholdController, k) for k in values} if controller == "A" else {}
    init = OptimizerWeights.__init__

    def patched(self, *args, **kwargs):
        init(self, *args, **kwargs)
        for k, v in values.items():
            setattr(self, k, v)

    if controller == "A":
        for k, v in values.items():
            setattr(ThresholdController, k, v)
    else:
        OptimizerWeights.__init__ = patched
    try:
        weather = scenario_weather(scenario, consecutive_days(load_power(site), month, days))
        r = run_physical_episode(facility, controller, crop="basil", days=days, hourly_weather=weather,
                                 climate=site, grid=GRIDS[site], with_trace=False, seed=seed,
                                 scenario_events=scenario_events(scenario))
    finally:
        OptimizerWeights.__init__ = init
        for k, v in before.items():
            setattr(ThresholdController, k, v)
    m = r.metrics
    return {"site": f"{site} {month} {scenario}", "facility": facility, "seed": seed, "controller": controller, "setting": setting,
            "co2_kg": m["co2e_total_kg"], "kwh": m["total_load_kwh"], "fuel_kwh": m["fuel_kwh"] or 0.0,
            "in_range": 100 * m["numeric_in_range_rate"], "danger_h": m["crop_danger_h"],
            "biomass": r.series["biomass_proxy"][-1], **{k: 100 * m[k + "_rate"] for k in RATES}}


def main():
    mode, days, seeds = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    shown = {c: list(SETTINGS[c]) if mode == "tune" else CHECKED[c] for c in SETTINGS}
    for site, _ in PERIODS:
        load_power(site)  # download once, before the processes start
    jobs = [(*condition, days, f, n, c, x) for c in ("D", "A") for x in shown[c]
            for condition in CONDITIONS[mode] for f in FACILITIES for n in seeds]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_run, jobs))
    if len(sys.argv) > 5:
        Path(sys.argv[5]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    keys = ["co2_kg", "kwh", "in_range", "danger_h", "biomass", *RATES]
    for facility in FACILITIES:
        for site in dict.fromkeys(r["site"] for r in rows):
            print(f"\n{facility} {site}: mean of {len(seeds)} seeds\n{'':<24}" + " ".join(f"{k[:9]:>9}" for k in keys))
            pick = [r for r in rows if r["facility"] == facility and r["site"] == site]
            base = {r["seed"]: r for r in pick if r["setting"] == "original"}
            for c in ("A", "D"):
                for x in shown[c]:
                    runs = [r for r in pick if (r["controller"], r["setting"]) == (c, x)]
                    held = sum(r["danger_h"] <= base[r["seed"]]["danger_h"] and r["in_range"] >= base[r["seed"]]["in_range"]
                               for r in runs)
                    print(f"{c} {x:<22}" + " ".join(f"{sum(r[k] for r in runs) / len(runs):9.3g}" for k in keys)
                          + f"  protects {held}/{len(runs)}")


if __name__ == "__main__":
    main()
