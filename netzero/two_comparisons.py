"""Two comparisons: standard against adaptive control, same greenhouse and devices.

    python -m netzero.two_comparisons train SEEDS OUT.json [PROCESSES]
    python -m netzero.two_comparisons test  SEEDS OUT.json [PROCESSES]

1 saving      the crop is protected like under standard control; how much less CO2?
2 protecting  as much CO2 as standard control; how many fewer hours of crop danger?

Rules, fixed before the runs. `train` uses Jeju January and Da Nang August only, 21 days each. One setting
serves both sites; the means over the seeds are compared at each site:
  saving      danger hours not above the standard controller at either site -> least CO2 in total
  protecting  CO2 at most 2 % above the standard controller at either site  -> fewest danger hours in total
`test` runs the chosen settings on every month that no earlier step used, whatever comes out.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .carbon_tuning import SETTINGS, _run
from .power import load_power

FACILITY, DAYS = "evaluation_greenhouse_extended", 21
TRAIN = [("jeju", 1), ("danang", 8)]
SEEN = {"jeju": {1, 10, 12}, "danang": {3, 6, 8}}
TEST = [(site, month) for site in SEEN for month in range(1, 13) if month not in SEEN[site]]
CANDIDATES = {**{f"strength {x:g}": {"deviation_per_kwh": x, "water_first": False} for x in (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)},
              "water first, strength 1": {"deviation_per_kwh": 1.0, "water_first": True}}
MODES = ("saving", "protecting")
CHOSEN = {"saving": "strength 8", "protecting": "strength 1"}   # from `train` with seeds 0 and 1, 2026-12-24
SETTINGS["D"].update(CANDIDATES)


def check_chosen(chosen):
    """Both modes must name a candidate; the two may share one, which then runs once."""
    if set(chosen) != set(MODES) or any(c not in CANDIDATES for c in chosen.values()):
        raise ValueError(f"every mode of {MODES} needs one of the candidates, got {chosen}")
    return dict(chosen)


def compare(rows, chosen):
    """Standard against each mode over the same site, month and seed; a missing run is an error."""
    runs = {(r["site"], r["seed"], r["setting"]): r for r in rows}
    keys = sorted({k[:2] for k in runs})
    out = {}
    for mode, setting in check_chosen(chosen).items():
        pairs = [(runs[(*k, "original")], runs[(*k, setting)]) for k in keys]
        total = {name: [sum(p[i][name] for p in pairs) for i in (0, 1)] for name in ("co2_kg", "kwh", "danger_h")}
        months = {}
        for a, d in pairs:
            m = months.setdefault(a["site"], {"co2_kg": [0.0, 0.0], "danger_h": [0.0, 0.0]})
            for name, pair in m.items():
                pair[0] += a[name]
                pair[1] += d[name]
        out[mode] = {
            "setting": setting, "months": months, "pairs": len(pairs), "total": total,
            "co2_change_pct": 100 * (total["co2_kg"][1] / total["co2_kg"][0] - 1),
            "danger_change_pct": 100 * (total["danger_h"][1] / total["danger_h"][0] - 1) if total["danger_h"][0] else None,
            # does the condition set in training still hold in each new month?
            "held": [k for k, m in months.items() if (m["danger_h"][1] <= m["danger_h"][0] if mode == "saving"
                                                     else m["co2_kg"][1] <= 1.02 * m["co2_kg"][0])]}
    return out


def choose(rows):
    def mean(site, setting, key):
        values = [r[key] for r in rows if r["site"].startswith(site) and r["setting"] == setting]
        return sum(values) / len(values)

    sites = [s for s, _ in TRAIN]
    safe = [c for c in CANDIDATES if all(mean(s, c, "danger_h") <= mean(s, "original", "danger_h") for s in sites)]
    even = [c for c in CANDIDATES if all(mean(s, c, "co2_kg") <= 1.02 * mean(s, "original", "co2_kg") for s in sites)]
    return {"saving": min(safe, key=lambda c: sum(mean(s, c, "co2_kg") for s in sites), default=None),
            "protecting": min(even, key=lambda c: sum(mean(s, c, "danger_h") for s in sites), default=None)}


def main():
    mode, seeds, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    if mode not in ("train", "test"):
        raise SystemExit("mode is train or test")
    if mode == "test":
        check_chosen(CHOSEN)
    conditions = TRAIN if mode == "train" else TEST
    settings = [("D", c) for c in (CANDIDATES if mode == "train" else dict.fromkeys(CHOSEN.values()))] + [("A", "original")]
    for site in SEEN:
        load_power(site)
    jobs = [(s, m, "normal", DAYS, FACILITY, n, c, x) for n in seeds for s, m in conditions for c, x in settings]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(_run, jobs):
            rows.append(row)
            out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for site in dict.fromkeys(r["site"] for r in rows):
        for _, x in settings[::-1]:
            p = [r for r in rows if (r["site"], r["setting"]) == (site, x)]
            print(f"{site:<18}{x:<25}" + "  ".join(f"{k} {sum(r[k] for r in p) / len(p):7.3g}" for k in (
                "co2_kg", "kwh", "danger_h", "in_range", "biomass")))
    if mode == "train":
        print("chosen:", choose(rows))
    else:
        for name, c in compare(rows, CHOSEN).items():
            missed = [k for k in c["months"] if k not in c["held"]]
            print(f"{name} ({c['setting']}): CO2 {c['co2_change_pct']:+.1f} %, danger {c['total']['danger_h'][0]:.0f} -> "
                  f"{c['total']['danger_h'][1]:.0f} h; condition held in {len(c['held'])}/{len(c['months'])} months, not in {missed}")


if __name__ == "__main__":
    main()
