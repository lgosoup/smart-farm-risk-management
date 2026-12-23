"""Playback file for the 3D view: standard control and the two adaptive modes over the same days.

    python -m netzero.replay_export SITE MONTH [DAYS=21]

Writes netzero/results/replay/<site>_<MM>_<days>d.json in the groot-screen/1 format of `screen_data`, with `mode`
(standard, saving, protecting) and the running crop danger hours (`cumulative.danger_h`) added to each run. The runs
are those of `two_comparisons` (seed 0). The view only plays them back.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hydroponic_env.config import netzero_facility_for_interval

from .controllers import OptimizerWeights
from .criteria import Criteria
from .experiment import run_physical_episode
from .facility import load_facility
from .fuzzy import get_crop_model
from .power import GRIDS, consecutive_days, load_power
from .safety import Safety
from .screen_data import build
from .two_comparisons import CANDIDATES, CHOSEN, DAYS, FACILITY

MODES = {"standard": None, **CHOSEN}


def _one(job):
    mode, site, month, days = job
    init, step, close, danger = OptimizerWeights.__init__, Safety.step, Safety.close_day, []

    def patched(self, *args, **kwargs):
        init(self, *args, **kwargs)
        for k, v in CANDIDATES[MODES[mode]].items():
            setattr(self, k, v)

    def counted_step(self, *args, **kwargs):
        step(self, *args, **kwargs)
        danger.append(self.danger_h + self.today_danger_h)

    def counted_close(self, *args, **kwargs):     # a failed daily light total turns the whole day into danger
        close(self, *args, **kwargs)
        if danger:
            danger[-1] = self.danger_h

    Safety.step, Safety.close_day = counted_step, counted_close
    if MODES[mode]:
        OptimizerWeights.__init__ = patched
    try:
        result = run_physical_episode(FACILITY, "D" if MODES[mode] else "A", crop="basil", days=days, seed=0,
                                      hourly_weather=consecutive_days(load_power(site), month, days),
                                      climate=site, grid=GRIDS[site])
    finally:
        OptimizerWeights.__init__, Safety.step, Safety.close_day = init, step, close
    return result, danger


def main():
    site, month, days = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else DAYS
    load_power(site)
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(_one, [(mode, site, month, days) for mode in MODES]))
    facility = netzero_facility_for_interval(load_facility(FACILITY), 15)
    name = f"{site}_{month:02d}_{days}d"
    criteria = Criteria.from_crop(get_crop_model("basil"))
    # the format holds one adaptive run per file, so each mode is checked against the standard run and then merged
    (standard, _), *modes = done
    parts = [build(name, f"{site}, month {month}", [(standard, facility, "extended"), (r, facility, "extended")], criteria)
             for r, _ in modes]
    data = {**parts[0], "runs": [parts[0]["runs"][0]] + [p["runs"][1] for p in parts]}
    for run, mode, (_, danger) in zip(data["runs"], MODES, done):
        if len(danger) != len(run["cumulative"]["co2e_kg"]) or abs(danger[-1] - run["summary"]["danger_h"]) > 1e-6:
            raise ValueError(f"{mode}: running danger hours do not match the simulator")
        run["mode"], run["cumulative"]["danger_h"] = mode, danger
    out = Path("netzero/results/replay")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for run in data["runs"]:
        s = run["summary"]
        print(f"{name} {run['mode']:<11}CO2 {s['co2e_kg']:6.1f} kg  danger {s['danger_h']:5.1f} h")


if __name__ == "__main__":
    main()
