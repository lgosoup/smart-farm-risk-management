"""The two comparisons once more with a simple CO2 supply, the same for both controllers.

    python -m netzero.co2_supply train SEEDS OUT.json [PROCESSES]
    python -m netzero.co2_supply test  SEEDS OUT.json [PROCESSES]

While the crop has light, CO2 is topped up to 400 ppm, just below outdoor air (420 ppm): it only stops the crop from
emptying a closed greenhouse and is not an enrichment. How it is supplied (bottle, dry ice, compost bag, small
generator) is left open and no device or electricity is modelled. All CO2 supplied counts as emitted. The controllers
and their settings are those of `two_comparisons`; neither of them sees the CO2.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hydroponic_env import photosynthesis, rootzone

from .carbon_tuning import _run
from .power import load_power
from .two_comparisons import CHOSEN, DAYS, FACILITY, TEST, TRAIN

LEVEL_PPM = 400.0


class Supply:
    """Stands in for the photosynthesis module of the root zone and keeps count of the CO2 it adds."""

    def __init__(self, level_ppm=LEVEL_PPM):
        self.level_ppm, self.added_kg = level_ppm, 0.0

    def __getattr__(self, name):
        return getattr(photosynthesis, name)

    def step(self, co2_ppm, biomass_kg_m2, **inputs):
        if inputs["par_w_m2"] > 0 and biomass_kg_m2 > 0 and co2_ppm < self.level_ppm:
            self.added_kg += photosynthesis.co2_kg(self.level_ppm - co2_ppm, inputs["air_dry_mass_kg"])
            co2_ppm = self.level_ppm
        return photosynthesis.step(co2_ppm, biomass_kg_m2, **inputs)


def run(job):
    supply = rootzone.photosynthesis = Supply()
    try:
        row = _run(job)
    finally:
        rootzone.photosynthesis = photosynthesis
    return {**row, "supplied_co2_kg": supply.added_kg, "energy_co2_kg": row["co2_kg"], "co2_kg": row["co2_kg"] + supply.added_kg}


def main():
    mode, seeds, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], Path(sys.argv[3])
    if mode not in ("train", "test"):
        raise SystemExit("mode is train or test")
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    settings = [("A", "original")] + [("D", x) for x in dict.fromkeys(CHOSEN.values())]
    conditions = TRAIN if mode == "train" else TEST
    for site in {s for s, _ in conditions}:
        load_power(site)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(run, [(s, m, "normal", DAYS, FACILITY, n, c, x) for n in seeds for s, m in conditions for c, x in settings]):
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['site']:<17}seed {r['seed']} {r['setting']:<11}CO2 {r['co2_kg']:6.1f} (supplied {r['supplied_co2_kg']:4.1f})  "
              f"danger {r['danger_h']:5.1f} h  growth {r['biomass']:.3f}")


if __name__ == "__main__":
    main()
