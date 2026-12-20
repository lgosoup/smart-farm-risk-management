"""09 성능과 코드 정리: 계산을 줄여도 행동과 결과가 같은지 (소형 고정 입력, 장기 벤치마크 없음)."""
import itertools
import json

import pytest

from hydroponic_env.config import GridPoint, WeatherPoint, netzero_facility_for_interval
from hydroponic_env.controller_adapters import forecast_bundle_at
from hydroponic_env.environment import HydroponicEnvironment
from hydroponic_env.scenarios import ForecastRecord, WeatherGridScenario
from netzero.experiment import _IssuedGridView, _IssuedWeatherView, run_physical_episode
from netzero.facility import available_facilities, load_facility


def _comparable(result):
    d = {"metrics": result.metrics, "series": result.series,
         "learned": result.learned_coefficients}
    return json.dumps(d, sort_keys=True, default=str)


def test_trace_on_and_off_give_the_same_result_and_no_full_history_copies(monkeypatch):
    calls = {"full": 0, "latest": 0, "append": 0}
    full, latest, append = (HydroponicEnvironment.evaluation_trace,
                            HydroponicEnvironment.latest_evaluation_record,
                            HydroponicEnvironment._append_trace)

    def count(name, fn):
        def wrapped(self, *a, **k):
            calls[name] += 1
            return fn(self, *a, **k)
        return wrapped

    monkeypatch.setattr(HydroponicEnvironment, "evaluation_trace", count("full", full))
    monkeypatch.setattr(HydroponicEnvironment, "latest_evaluation_record", count("latest", latest))
    monkeypatch.setattr(HydroponicEnvironment, "_append_trace", count("append", append))
    on = run_physical_episode("evaluation_greenhouse", "C", days=1, seed=3, with_trace=True)
    steps = len(on.environment_trace)
    assert calls == {"full": 0, "latest": steps, "append": steps}   # one newest-row copy per step
    calls.update(full=0, latest=0, append=0)
    off = run_physical_episode("evaluation_greenhouse", "C", days=1, seed=3, with_trace=False)
    assert calls == {"full": 0, "latest": 0, "append": 0}           # nothing collected when off
    assert off.environment_trace is None
    assert _comparable(on) == _comparable(off)


def _scenario():
    w = [WeatherPoint(timestamp=f"2023-07-01T{h:02d}:00:00+09:00", outdoor_temperature_c=20.0 + h)
         for h in range(6)]
    g = [GridPoint(p.timestamp, 100.0 + h, 0.4) for h, p in enumerate(w)]
    rows = []
    for issued in range(6):
        for valid in range(issued, 6):
            rows.append(ForecastRecord(issued, valid, w[issued].timestamp, w[valid].timestamp,
                                       WeatherPoint(timestamp=w[valid].timestamp,
                                                    outdoor_temperature_c=100.0 * issued + valid),
                                       GridPoint(w[valid].timestamp, 1000.0 * issued + valid, 0.4)))
    return WeatherGridScenario("s", "site", "summer", tuple(w), tuple(g), tuple(reversed(rows)))


def test_issue_index_blocks_future_forecasts_and_keeps_the_order():
    sc = _scenario()
    for step in range(6):
        brute = tuple(r for r in sc.forecasts if r.issued_at_step == step)
        assert sc.forecasts_issued_at(step) == brute                 # same records, same order
    view = _IssuedWeatherView(sc, 2, solar_peak_w_m2=800.0, decision_interval_minutes=60)
    assert view.outdoor_temp(4) == 204.0                            # issued at 2 for 4
    assert all(r.issued_at_step == 2 for r in sc.forecasts_issued_at(2))
    # a forecast issued later (at 3) is never visible at 2, and nothing at a past step
    assert view.outdoor_temp(1) == sc.weather_at(2).outdoor_temperature_c
    grid = _IssuedGridView(sc, 2, decision_interval_minutes=60)
    assert grid.price_at(5) == 2005.0
    bundle = forecast_bundle_at(sc, 2)
    assert [p.valid_time for p in bundle.records] == [r.valid_time for r in sc.forecasts
                                                      if r.issued_at_step == 2 and r.valid_at_step > 2]


def _reference(facility, needed, off):
    axes = []
    for d in facility.devices:
        if d.id in off:
            axes.append([0.0])
        elif needed is None or any(d.serves(f) for f in needed):
            axes.append(d.levels)
        else:
            axes.append([d.min_level])
    ids = [d.id for d in facility.devices]
    out, removed = [], 0
    for combo in itertools.product(*axes):
        c = dict(zip(ids, combo))
        if facility.exclusive_conflicts(c):
            removed += 1
        else:
            out.append(c)
    return out, removed


@pytest.mark.parametrize("name", available_facilities())
def test_pruned_candidates_equal_the_full_enumeration(name):
    facility = netzero_facility_for_interval(load_facility(name), 15)
    cases = [(None, ()), (["water_temp_down", "air_temp_up", "air_temp_down"], ()),
             (["water_temp_up", "water_temp_down"], (facility.devices[0].id,))]
    for needed, off in cases:
        expected, removed = _reference(facility, needed, set(off))
        got = facility.candidates(needed, off)
        assert got == expected                                     # same candidates, same order
        assert facility.last_candidate_report["candidates"] == len(expected)
        assert facility.last_candidate_report["removed_exclusive"] == removed


def test_controller_choice_is_the_same_with_the_full_enumeration():
    from types import SimpleNamespace

    from netzero.controllers import Context, make_controller
    from netzero.fuzzy import get_crop_model
    from netzero.grid import load_grid

    obs = {"water_temperature": 27.2, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.2, "pH": 5.8,
           "DO": 7.0, "RH": 65.0, "air_temperature": 15.0, "DLI": 5.0}
    clim = SimpleNamespace(outdoor_temp=lambda h: 26.0, sun=lambda h: 0.0)
    ctx = Context(t=0, climate=clim, grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    picks = []
    for pruned in (True, False):
        facility = netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15)
        ctrl = make_controller("D", facility, get_crop_model("basil"))
        if not pruned:
            def full(needed=None, unavailable=(), _f=facility):
                out, removed = _reference(_f, None if needed is None else set(needed), set(unavailable))
                _f.last_candidate_report = {"candidates": len(out), "removed_exclusive": removed}
                return out
            facility.candidates = full
        u, info = ctrl.decide(dict(obs), ctx)
        picks.append((u, info["n_candidates"], info["objective"]))
    assert picks[0] == picks[1]
