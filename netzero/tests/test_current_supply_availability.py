"""12 현재 전력망과 장비 가용성: 지금 관측 가능한 정전·공급 제한만 양쪽에 전달하고,
장비 제거는 누적하며, 고장 장비는 추정·후보·학습에서 일관되게 뺀다."""
from __future__ import annotations

import math

import pytest

from hydroponic_env.config import GridPoint, WeatherPoint, config_from_netzero_facility
from hydroponic_env.contract import CommandOutcome
from netzero import experiment
from netzero.energy_estimate import EnergyEstimator
from netzero.experiment import _IssuedGridView, _parse_scenario_event, run_physical_episode
from netzero.facility import load_facility


# ---------------------------------------------------------------------------
# 실제 실행 경로: 제어기가 결정할 때 본 것을 기록한다
def _recorded_run(monkeypatch, events, label="C"):
    seen = []
    original = experiment.make_controller

    def wrapped(*args, **kwargs):
        ctrl = original(*args, **kwargs)
        decide = ctrl.decide

        def recording(obs, ctx):
            u, info = decide(obs, ctx)
            point = ctx.grid.point_at(ctx.time_h)
            future = ctx.grid.point_at(ctx.time_h + 1.0)
            est = getattr(ctrl, "energy_estimator", None)
            seen.append({
                "step": len(seen),
                "availability": point.availability_fraction,
                "future_availability": future.availability_fraction,
                "devices": sorted(d.id for d in ctrl.facility.devices),
                "unavailable": sorted(ctrl.unavailable),
                "control": dict(u),
                "energy": info.get("energy"),
                "pump_fraction": est.command_fractions(u, ctrl.unavailable)["main_pump"] if est else None,
            })
            return u, info

        ctrl.decide = recording
        return ctrl

    monkeypatch.setattr(experiment, "make_controller", wrapped)
    result = run_physical_episode("evaluation_greenhouse", label, crop="basil", days=1, seed=0,
                                  with_trace=True, scenario_events=tuple(events))
    return seen, result


@pytest.fixture(scope="module")
def timeline():
    mp = pytest.MonkeyPatch()
    try:
        events = [
            _parse_scenario_event("grid_outage:0.5@8:4"),      # 부분 공급 8~11
            _parse_scenario_event("grid_outage@20:4"),         # 정전 20~23, 24 복구
            _parse_scenario_event("remove:heat_pump_cool@30"),
            _parse_scenario_event("remove:main_pump@40"),      # 상시 순환펌프 고장
        ]
        return _recorded_run(mp, events)
    finally:
        mp.undo()


def test_outage_before_during_and_after_reaches_the_controller(timeline):
    seen, _ = timeline
    assert seen[7]["availability"] == 1.0                 # 전
    assert [seen[i]["availability"] for i in range(8, 12)] == [0.5] * 4   # 부분 공급
    assert seen[12]["availability"] == 1.0
    assert [seen[i]["availability"] for i in range(20, 24)] == [0.0] * 4  # 정전 중
    assert seen[24]["availability"] == 1.0                # 복구


def test_future_outage_is_not_revealed(timeline):
    seen, _ = timeline
    # 19 단계에서 1시간 뒤(=23)는 정전이지만 발행 예보에는 없다
    assert seen[19]["availability"] == 1.0
    assert seen[19]["future_availability"] == 1.0
    assert seen[16]["future_availability"] == 1.0


def test_outage_is_settled_by_the_controller_estimate(timeline):
    seen, _ = timeline
    during, normal = seen[21]["energy"], seen[5]["energy"]
    assert during is not None and normal is not None
    assert during["grid_import_kwh"] == pytest.approx(0.0, abs=1e-12)
    assert normal["grid_import_kwh"] > 0


def test_sequential_removals_accumulate(timeline):
    seen, _ = timeline
    assert "heat_pump_cool" in seen[29]["devices"]
    assert "heat_pump_cool" not in seen[35]["devices"]
    after = seen[45]
    assert "heat_pump_cool" not in after["devices"] and "main_pump" not in after["devices"]
    assert {"heat_pump_cool", "main_pump"} <= set(after["unavailable"])
    assert after["control"].get("main_pump", 0.0) == 0.0


def test_failed_always_on_pump_is_not_restored_to_its_minimum(timeline):
    seen, _ = timeline
    assert seen[39]["pump_fraction"] == pytest.approx(1.0)   # 상시 작동 중
    assert seen[45]["pump_fraction"] == 0.0                  # 고장: 15분으로 되살리지 않음
    assert seen[45]["energy"]["served_control"]["main_pump"] == 0.0


# ---------------------------------------------------------------------------
# 구성 요소
def test_estimator_minimum_level_vs_failure():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    est = EnergyEstimator(cfg.equipment, cfg.energy, interval_seconds=900, substep_seconds=(300,) * 3)
    assert est.command_fractions({})["main_pump"] == pytest.approx(1.0)     # 생략 = 최소 작동값
    assert est.command_fractions({}, {"main_pump"})["main_pump"] == 0.0     # 고장 = 0
    weather = WeatherPoint(outdoor_temperature_c=20.0, timestamp="2023-07-01T12:00:00+09:00")
    grid = GridPoint("2023-07-01T12:00:00+09:00", 0.0, 0.4)
    on = est.estimate({}, weather=weather, grid=grid, soc=None, air_c=25.0, water_c=24.0)
    off = est.estimate({}, weather=weather, grid=grid, soc=None, air_c=25.0, water_c=24.0,
                       unavailable={"main_pump"})
    assert on.per_device_electric_kwh["main_pump"] > 0
    assert off.per_device_electric_kwh["main_pump"] == 0.0
    assert off.served_control["main_pump"] == 0.0


def test_partial_supply_parse_and_default_outage():
    assert _parse_scenario_event("grid_outage@3:2").value == 0.0
    ev = _parse_scenario_event("grid_outage:0.4@3:2")
    assert (ev.value, ev.step, ev.duration_steps) == (0.4, 3, 2)


def test_issued_grid_view_current_override_keeps_forecasts():
    from hydroponic_env.scenarios import build_climate_scenario
    from netzero.grid import load_grid
    from netzero.simulator import load_climate
    scenario = build_climate_scenario(load_climate("summer_south", seed=0), grid=load_grid("kr_stylized"),
                                      days=1, decision_interval_minutes=15)
    base = scenario.grid_at(4)
    view = _IssuedGridView(scenario, 4, 15, current=GridPoint(base.timestamp, base.tariff_per_kwh,
                                                                base.carbon_kg_per_kwh, 0.0))
    assert view.point_at(1.0).availability_fraction == 0.0      # 지금
    assert view.point_at(2.0).availability_fraction == 1.0      # 발행 예보(미래 정전 정보 없음)
    assert _IssuedGridView(scenario, 4, 15).point_at(1.0).availability_fraction == 1.0


def test_missing_actual_output_is_not_replaced_by_zero(monkeypatch):
    # 실제 연결 경로(HydroponicEnvironmentContractAdapter -> LegacyControllerAdapter):
    # 실측 누락은 None으로 남아 학습을 건너뛰고, 실제 0은 0으로 학습한다
    from hydroponic_env import controller_adapters as ca
    from hydroponic_env.environment import HydroponicEnvironment
    original = HydroponicEnvironment.step
    calls = {"n": 0}
    learned = []

    def dropping(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 3:
            result.info["action"]["actual_average_output"].pop("vent_fan", None)
        return result

    observe = ca.LegacyControllerAdapter.observe

    def spy(self, feedback):
        out = observe(self, feedback)
        learned.append((feedback.commands["vent_fan"].actual_output,
                        feedback.commands["heat_pump_heat"].actual_output, dict(self.last_learning)))
        return out

    monkeypatch.setattr(HydroponicEnvironment, "step", dropping)
    monkeypatch.setattr(ca.LegacyControllerAdapter, "observe", spy)
    run_physical_episode("evaluation_greenhouse", "C", crop="basil", days=1, seed=0, with_trace=False)
    fan, _, learning = learned[2]
    assert fan is None
    assert not learning.get("updated")
    assert "vent_fan" in str(learning)
    # 같은 실행의 다른 단계: 꺼진 장비는 실제 0으로 들어오고 학습된다
    assert any(row[1] == 0.0 and row[2].get("updated") for row in learned)
