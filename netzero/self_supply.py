"""How much of the electricity can the same solar panels and battery cover under each control mode?

    python -m netzero.self_supply run LOADS.json SEEDS [PROCESSES]    # the 18 test months of `two_comparisons`
    python -m netzero.self_supply report LOADS.json

Writes netzero/results/self_supply.json.

Both controllers get the same equipment. PV_KWP and BATTERY_KWH (usable) were fixed before the runs: 20 m2 of panels
and about half a day of the standard controller's mean use. The battery starts each period empty and charges from
solar surplus only; nothing is sold. The controllers do not know about either. Carbon of making them is not counted.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hydroponic_env.config import EnergyConfig
from hydroponic_env.energy import unit_pv_w

from .controllers import OptimizerWeights
from .experiment import run_physical_episode
from .power import GRIDS, consecutive_days, load_power
from .two_comparisons import CANDIDATES, CHOSEN, DAYS, FACILITY, TEST

PV_KWP, BATTERY_KWH = 4.0, 6.0
MODES = {"standard": None, **CHOSEN}


def supply(load_kwh, pv_kwh, battery_kwh, efficiency):
    """Electricity still bought in each step; `efficiency` applies to charging and to discharging."""
    stored, bought = 0.0, []
    for load, sun in zip(load_kwh, pv_kwh, strict=True):
        direct = min(load, sun)
        stored += min((sun - direct) * efficiency, battery_kwh - stored)
        out = min(load - direct, stored * efficiency)
        stored -= out / efficiency
        bought.append(load - direct - out)
    return bought


def _run(job):
    mode, site, month, seed = job
    init = OptimizerWeights.__init__

    def patched(self, *args, **kwargs):
        init(self, *args, **kwargs)
        for k, v in CANDIDATES[MODES[mode]].items():
            setattr(self, k, v)

    if MODES[mode]:
        OptimizerWeights.__init__ = patched
    try:
        r = run_physical_episode(FACILITY, "D" if MODES[mode] else "A", crop="basil", days=DAYS, seed=seed, with_trace=False,
                                 hourly_weather=consecutive_days(load_power(site), month, DAYS), climate=site, grid=GRIDS[site])
    finally:
        OptimizerWeights.__init__ = init
    return {"mode": mode, "site": site, "month": month, "seed": seed, "kwh": r.metrics["total_load_kwh"], "co2_kg": r.metrics["co2e_total_kg"],
            "load_kwh": [x / 1000 for x in r.series["energy_wh"]], "step_co2_kg": r.series["carbon_kg"]}


def report(rows):
    config = EnergyConfig()
    sun = {}
    for site, month in TEST:
        hourly = [unit_pv_w(p, config) / 1000 for p in consecutive_days(load_power(site), month, DAYS)]
        sun[site, month] = hourly
    for r in rows:
        r["fuel_co2_kg"] = r["co2_kg"] - sum(r["step_co2_kg"])      # the steps hold electricity only; solar cannot replace fuel
        if abs(sum(r["load_kwh"]) - r["kwh"]) > 1e-3 or r["fuel_co2_kg"] < -1e-3:
            raise ValueError(f"{r['mode']} {r['site']} {r['month']}: the steps do not add up to the run")
    names = sorted({r["seed"] for r in rows})
    seeds = len(names)
    if len(rows) != len({(r["mode"], r["site"], r["month"], r["seed"]) for r in rows}) or len(rows) != len(MODES) * len(TEST) * seeds:
        raise ValueError("the file does not hold every run once")
    out = []
    for kwp, battery in ((PV_KWP, BATTERY_KWH), (PV_KWP, 0.0), (PV_KWP, 2 * BATTERY_KWH), (PV_KWP / 2, BATTERY_KWH), (2 * PV_KWP, BATTERY_KWH)):
        print(f"{kwp:g} kWp ({kwp / config.pv_efficiency_ref:.0f} m2), battery {battery:g} kWh")
        for mode in MODES:
            line, entry = f"  {mode:<11}", {"kwp": kwp, "battery_kwh": battery, "mode": mode, "seeds": names,
                                              "base_co2_kg": sum(r["co2_kg"] for r in rows if r["mode"] == mode) / seeds}
            for place in ("", "jeju", "danang"):
                use = left = co2 = 0.0
                for r in rows:
                    if r["mode"] == mode and r["site"].startswith(place):
                        n = len(r["load_kwh"]) // (24 * DAYS)
                        pv = [x * kwp / n for x in sun[r["site"], r["month"]] for _ in range(n)]
                        bought = supply(r["load_kwh"], pv, battery, config.battery_charge_efficiency)
                        use, left = use + sum(r["load_kwh"]), left + sum(bought)
                        co2 += r["fuel_co2_kg"] + sum(b * c / x for b, c, x in zip(bought, r["step_co2_kg"], r["load_kwh"]) if x)
                use, left, co2 = use / seeds, left / seeds, co2 / seeds
                entry[place or "all"] = {"kwh": use, "bought_kwh": left, "co2_left_kg": co2}
                line += f"  {place or 'all'}: own {100 * (1 - left / use):.0f} %, bought {left:.0f} kWh, CO2 left {co2:.0f} kg"
            out.append(entry)
            print(line)
    return out


def main():
    path = Path(sys.argv[2])
    if sys.argv[1] == "run":
        seeds = [int(x) for x in sys.argv[3].split(",")]
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []       # adds the seeds not there yet
        jobs = [(m, s, n, k) for k in seeds if k not in {r["seed"] for r in rows} for s, n in TEST for m in MODES]
        with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 3) as pool:
            path.write_text(json.dumps(rows + list(pool.map(_run, jobs))), encoding="utf-8")
    result = report(json.loads(path.read_text(encoding="utf-8")))
    Path("netzero/results/self_supply.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
