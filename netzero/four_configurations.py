"""The four runs of one condition: standard and adaptive control, basic and extended devices.

  python -m netzero.four_configurations --site jeju --month 1 --days 3 --out netzero/results/screen

The runs share weather, crop, seed, schedule and every basic device; the screen file is written
only if netzero.screen_data confirms that.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

from hydroponic_env.config import netzero_facility_for_interval

from .criteria import Criteria
from .experiment import EpisodeResult, run_physical_episode
from .facility import Facility, load_facility
from .fuzzy import get_crop_model
from .power import load_power
from .screen_data import build, synergy

FACILITIES = {"basic": "evaluation_greenhouse", "extended": "evaluation_greenhouse_extended"}
RUNS = [(controller, device_set) for controller in ("A", "D") for device_set in FACILITIES]


def _one(job) -> EpisodeResult:
    controller, device_set, site, month, days, crop = job
    hourly = [p for p in load_power(site) if int(p.timestamp[5:7]) == month][:24 * days]
    return run_physical_episode(FACILITIES[device_set], controller, crop=crop, days=days, hourly_weather=hourly,
                                climate=site, grid="kr_annual_2023")


def run_four(site: str, month: int, days: int, crop: str = "basil") -> List[Tuple[EpisodeResult, Facility, str]]:
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(_one, [(*run, site, month, days, crop) for run in RUNS]))
    return [(result, netzero_facility_for_interval(load_facility(FACILITIES[device_set]), 15), device_set)
            for result, (_, device_set) in zip(results, RUNS)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="jeju")
    ap.add_argument("--month", type=int, default=1)
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--out", default="netzero/results/screen")
    a = ap.parse_args()
    runs = run_four(a.site, a.month, a.days)
    name = f"{a.site}_{a.month:02d}_{a.days}d"
    data = build(name, f"{a.site}, month {a.month}", runs, Criteria.from_crop(get_crop_model("basil")))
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
