"""Compare saving-mode strengths on the two tuning periods (Jeju January, Da Nang August).

    python -m netzero.saving_sweep DAYS None,0.25,0.5,1 [PROCESSES] [SEEDS, e.g. 1,2,3]

The validation periods (Jeju Oct/Dec, Da Nang Mar/Jun) are not used here.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

from .controllers import OptimizerWeights
from .experiment import run_physical_episode
from .power import GRIDS, consecutive_days, load_power

PERIODS = (("jeju", 1), ("danang", 8))
FACILITIES = ("evaluation_greenhouse", "evaluation_greenhouse_extended")
RATES = ("water_temperature", "air_day", "air_night", "humidity", "dli")


def _run(job):
    site, month, days, controller, facility, strength, seed = job
    init = OptimizerWeights.__init__

    def patched(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.deviation_per_kwh = strength

    OptimizerWeights.__init__ = patched
    try:
        weather = consecutive_days(load_power(site), month, days)
        result = run_physical_episode(facility, controller, crop="basil", days=days, hourly_weather=weather,
                                      climate=site, grid=GRIDS[site], with_trace=False, seed=seed)
    finally:
        OptimizerWeights.__init__ = init
    return job, result.metrics


def main():
    days = int(sys.argv[1])
    strengths = [None if x == "None" else float(x) for x in sys.argv[2].split(",")]
    for site, _ in PERIODS:
        load_power(site)  # download once, before the processes start
    seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0]
    jobs = [(s, m, days, c, f, x, n) for s, m in PERIODS for f in FACILITIES for n in seeds
            for c, x in [("A", None), *(("D", x) for x in strengths)]]
    # longest jobs (adaptive) first, so that no process is left with one at the end
    jobs.sort(key=lambda j: j[3] != "D")
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for (site, month, _, controller, facility, strength, seed), m in pool.map(_run, jobs):
            rates = {k: round(100 * m[k + "_rate"]) for k in RATES if m.get(k + "_rate") is not None}
            print(f"{site:<7}{month:>2} {controller} {'extended' if 'extended' in facility else 'basic':<9}"
                  f"strength {strength!s:<5} seed {seed:<3} {m['total_load_kwh']:7.1f} kWh  fuel {m['fuel_kwh'] or 0:5.1f}  all in range {100 * m['numeric_in_range_rate']:3.0f} %"
                  f"  danger {m['crop_danger_h'] or 0:5.1f} h  {rates}", flush=True)


if __name__ == "__main__":
    main()
