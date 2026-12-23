"""The final modes under conditions that change during the run: a heat wave and a weakening heat pump.

    python -m netzero.changing_conditions OUT.json [SEEDS=0,1] [PROCESSES=3]

Da Nang in June with 4 degrees more on days 8 to 12, and Jeju in December with a heat pump that gives 70 % from
day 8 (assumed sizes, see docs/재배_기간_실행.md). The controllers are not told. The settings are those of
`two_comparisons`; these months were looked at earlier with another setting, so this is a check, not a test.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .carbon_tuning import _run
from .power import load_power
from .two_comparisons import CHOSEN, DAYS, FACILITY

CONDITIONS = [("danang", 6, "heatwave"), ("jeju", 12, "degradation")]


def main():
    seeds = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
    for site, _, _ in CONDITIONS:
        load_power(site)
    settings = [("A", "original"), *(("D", c) for c in CHOSEN.values())]
    jobs = [(s, m, x, DAYS, FACILITY, n, c, v) for s, m, x in CONDITIONS for n in seeds for c, v in settings]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as pool:
        rows = list(pool.map(_run, jobs))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['site']:<22}seed {r['seed']} {r['setting']:<11}CO2 {r['co2_kg']:6.1f} kg  danger {r['danger_h']:6.1f} h")


if __name__ == "__main__":
    main()
