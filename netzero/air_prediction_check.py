"""Prediction error of the air model on a physical run, against keeping the last reading.

  python -m netzero.air_prediction_check --site jeju --month 1 --days 7 --controller A

The run is replayed: each prediction uses only the coefficients learned before it, the readings
of that moment, the weather of that moment kept constant, and the device outputs that followed.
The error is measured against the true state. The first day is left out (learning starts from priors).
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np

from hydroponic_env.config import netzero_facility_for_interval
from hydroponic_env.rootzone import relative_humidity_pct

from .air_model import PRESSURE_KPA, AirModel, OutdoorAir
from .experiment import run_physical_episode
from .facility import load_facility
from .power import load_power

TRUTH = {"air_temperature": "air_temperature_c", "CO2": "air_co2_ppm"}
SIGNALS = ("air_temperature", "RH", "CO2")


def true_value(state, name: str) -> float:
    if name == "RH":
        return relative_humidity_pct(state["air_temperature_c"], state["air_humidity_ratio_kg_kg"], PRESSURE_KPA)
    return float(state[TRUTH[name]])


def check(result, facility, solar_peak_w_m2: float = 800.0, steps: int = 3, skip: int = 96) -> List[Dict[str, object]]:
    """Rows of (signal, minutes ahead, mean and 95th percentile error, error of keeping the last value)."""
    model = AirModel(facility)
    trace = result.environment_trace
    errors: Dict[Tuple[str, int], List[Tuple[float, float]]] = {}
    for i in range(len(trace) - steps):
        now, w = trace[i]["observation"]["values"], trace[i + 1]["exogenous"]["weather"]
        outdoor, sun = OutdoorAir.from_weather(SimpleNamespace(**w)), min(1.0, w["solar_w_m2"] / solar_peak_w_m2)

        def outputs(k: int) -> Dict[str, float]:
            return {d: share * model._full.get(d, 0.0) for d, share in trace[k]["action"]["actual_average_output"].items()}

        if i >= skip:
            x = dict(now)
            for h in range(1, steps + 1):
                x.update(model.predict_air(x, outputs(i + h), outdoor, sun))
                for name in SIGNALS:
                    target = true_value(trace[i + h]["state"], name)
                    errors.setdefault((name, h), []).append((abs(x[name] - target), abs(now[name] - target)))
        model.learn_from(now, outputs(i + 1), outdoor, sun, trace[i + 1]["observation"]["values"])
    rows = []
    for (name, h), pairs in sorted(errors.items(), key=lambda kv: (SIGNALS.index(kv[0][0]), kv[0][1])):
        e = np.array(pairs)
        rows.append({"signal": name, "minutes": 15 * h, "mae": float(e[:, 0].mean()),
                     "p95": float(np.percentile(e[:, 0], 95)), "keep_last_mae": float(e[:, 1].mean()), "n": len(e)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="jeju")
    ap.add_argument("--month", type=int, default=1)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--controller", default="A")
    a = ap.parse_args()
    hourly = [p for p in load_power(a.site) if int(p.timestamp[5:7]) == a.month][:24 * a.days]
    result = run_physical_episode("evaluation_greenhouse", a.controller, days=a.days, hourly_weather=hourly,
                                  climate=a.site, grid="kr_annual_2023")
    for r in check(result, netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15)):
        print(f"{a.site} {a.controller} {r['signal']:<16}{r['minutes']:>3} min  mean {r['mae']:6.2f}  p95 {r['p95']:6.2f}"
              f"  keep last {r['keep_last_mae']:6.2f}  n {r['n']}")


if __name__ == "__main__":
    main()
