"""Paired physical episodes for the GROOT comparison."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

from hydroponic_env.config import EnergyConfig
from hydroponic_env.energy import size_supply
from hydroponic_env.scenarios import ScenarioEvent

from .experiment import run_physical_episode
from .facility import load_facility
from .power import SITES, load_power
from .safety import DEFAULT_POLICY, SafetyPolicy, add_safety_options


def savings(base, candidate, key):
    """Saving in % against the baseline, only when both runs passed the safety
    evaluation (an unevaluated run is not a pass). Carbon uses co2e_total_kg
    (electricity + heating fuel); carbon_kg is electricity only."""
    if not (base.get("safety_pass") is True and candidate.get("safety_pass") is True):
        return None
    if base.get(key) is None or candidate.get(key) is None or not base[key]:
        return None
    return 100 * (base[key] - candidate[key]) / base[key]


def group(job, policy=DEFAULT_POLICY):
    site, crop, month, facility, aux, directory = job
    weather = load_power(site, directory)
    if month:
        weather = [w for w in weather if int(w.timestamp[5:7]) == month]
    days = len(weather) // 24
    grid = "kr_annual_2023" if site == "jeju" else "vn_annual_2024"
    normal = EnergyConfig(auxiliary_load_w=aux)
    outage = tuple(
        ScenarioEvent(day * 96 + 72, "grid_outage", duration_steps=4)
        for day in range(0, days, 7)
    )

    def episode(controller, supply, events):
        result = run_physical_episode(
            facility,
            controller,
            crop=crop,
            grid=grid,
            hourly_weather=weather,
            climate=site,
            days=days,
            with_trace=False,
            energy_config=supply,
            scenario_events=events,
            safety_policy=policy,
        )
        return result

    baseline_run = episode("A", normal, ())
    baseline = baseline_run.metrics
    essential = sum(
        d.power_w
        for d in load_facility(facility).devices
        if d.type in ("circulation_pump", "aerator")
    )
    solar = replace(
        size_supply(baseline["total_load_kwh"], weather, essential),
        auxiliary_load_w=aux,
    )
    rows = []
    for weak, events in [(False, ()), (True, outage)]:
        for power, supply in [("grid", normal), ("pv", solar)]:
            base_run = (
                baseline_run
                if not weak and power == "grid"
                else episode("A", supply, events)
            )
            ours_run = episode("D", supply, events)
            base, ours = base_run.metrics, ours_run.metrics
            # Normal-grid cross checks are shared between S1 and S2.
            for scenario in ["S3"] if weak else ["S1", "S2"]:
                for label, m, run in [("A", base, base_run), ("ours", ours, ours_run)]:
                    info = (getattr(run, "episode_config", None) or {}).get("run_info") or {}
                    src = info.get("config_source") or {}
                    commit = info.get("base_commit") or {}
                    primary = (scenario == "S1") == (power == "grid")
                    rows.append(
                        dict(
                            site=site,
                            crop=crop,
                            period=month or "year",
                            days=days,
                            facility=facility,
                            scenario=scenario,
                            primary=primary,
                            label=f"{label}-{power}",
                            environment=info.get("environment"),
                            # the controller that actually ran (the label "ours" is D)
                            controller_code=(info.get("controller") or {}).get("code"),
                            energy_cost_source=(info.get("controller") or {}).get("energy_cost_source"),
                            crop_source=(src.get("crop") or {}).get("source"),
                            improvement_applied=(src.get("improvement") or {}).get("applied"),
                            # one simulation run per run_key; S1 and S2 rows on the normal
                            # grid repeat the same runs, so never add them up across scenarios
                            run_key=f"{site}|{crop}|{month or 'year'}|{facility}|{aux}|{power}|"
                                    f"{'outage' if weak else 'normal'}|{label}",
                            shared_scenarios="S3" if weak else "S1,S2",
                            safety_minimum_rate=policy.minimum_rate,
                            safety_allowed_danger_h=policy.allowed_danger_h,
                            safety_unmet_scope=policy.unmet_scope,
                            base_commit=commit.get("commit"),  # read when this run was made
                            base_commit_tracked_changes=commit.get("tracked_changes"),
                            grid=grid,
                            basis="CO2" if site == "danang" else "CO2e",
                            aux_w=aux,
                            pv_kwp=supply.pv_kwp,
                            battery_wh=supply.battery_capacity_wh,
                            electricity_saving_pct=savings(base, m, "total_load_kwh")
                            if label == "ours"
                            else None,
                            carbon_saving_pct=savings(base, m, "co2e_total_kg")
                            if label == "ours"
                            else None,
                            **m,
                        )
                    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annual", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel worker count (default 1)"
    )
    parser.add_argument("--facility", default="evaluation_greenhouse")
    parser.add_argument(
        "--aux-w",
        type=float,
        nargs="+",
        default=[60],
        help="combined sensors and server watts, e.g. 10 60 110",
    )
    parser.add_argument("--out", type=Path, default=Path("netzero/results/groot.csv"))
    directory = Path("netzero/results")
    add_safety_options(parser)
    args = parser.parse_args()
    policy = SafetyPolicy.from_args(args)
    if args.workers < 1 or any(w < 0 for w in args.aux_w):
        parser.error("workers must be positive and auxiliary watts nonnegative")
    for site in SITES:
        load_power(site, directory)
    jobs = list(
        product(
            SITES,
            ["lettuce", "basil"],
            [0] if args.annual else [1, 8],
            [args.facility],
            args.aux_w,
            [directory],
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        args.out.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        for i, rows in enumerate(pool.map(partial(group, policy=policy), jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(i + 1, len(jobs), jobs[i][:3], flush=True)


if __name__ == "__main__":
    main()
