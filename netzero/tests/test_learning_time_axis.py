"""02 실제 출력과 시간축 계약.

- 학습 입력은 실제 평균 출력을 장비 단위로 바꾼 값이다(fraction × 해당 간격의 최대 명령).
- 이미 장비 단위인 실제 출력은 다시 환산하지 않는다.
- 실제 출력이 없으면 그 전이는 학습하지 않고, 관측 불량도 건너뛴다. 이유를 남긴다.
- k번째 예측의 입력 시각은 현재 시각 + k × 제어 간격이다. 시간 단위 창은 스텝 수로 바꾼다.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from hydroponic_env.adapter import NetZeroAdapter
from hydroponic_env.config import GridPoint, WeatherPoint
from hydroponic_env.contract import (
    CapabilitySet,
    CommandOutcome,
    DeviceCapability,
    ObservationFrame,
    SignalObservation,
    TransitionFeedback,
)
from hydroponic_env.controller_adapters import (
    HydroponicEnvironmentContractAdapter,
    LegacyControllerAdapter,
    forecast_bundle_at,
    learning_inputs,
    make_decision_context,
)
from hydroponic_env.scenarios import build_climate_scenario
from netzero.controllers import Context, make_controller
from netzero.experiment import _IssuedGridView, _IssuedWeatherView
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.simulator import load_climate

T0 = "2026-01-01T00:00:00Z"
T1 = "2026-01-01T00:15:00Z"
MODELED = ("water_temperature", "flow_ratio", "EC", "turbidity", "pH")


def _cap(device_id, unit, maximum):
    return DeviceCapability(device_id, ("generic",), True, unit, 0.0, (0.0, float(maximum)), 0.0, float(maximum))


def _frame(decision_id, timestamp, valid=True):
    values = {"water_temperature": 20.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5, "pH": 6.0}
    return ObservationFrame(decision_id, timestamp, {
        k: SignalObservation(v, "1", valid if k == "water_temperature" else True, 0.0, None, "test")
        for k, v in values.items()
    })


def _feedback(outcomes, next_valid=True):
    return TransitionFeedback(
        decision_id="t:step-0", interval_start=T0, interval_end=T1,
        next_observation=_frame("t:step-1", T1, next_valid),
        commands=outcomes, resources={}, diagnostics={"degraded_devices": {"heat_pump_heat": 0.5}},
    )


CAPS = CapabilitySet({
    "heat_pump_heat": _cap("heat_pump_heat", "min", 15),   # 15분 간격의 최대 명령 15 min
    "nutrient_doser": _cap("nutrient_doser", "mL", 5),     # 장비 단위 ml ↔ 계약 단위 mL
    "fresh_water_valve": _cap("fresh_water_valve", "L", 1),
})
NATIVE = {"heat_pump_heat": "min", "nutrient_doser": "ml", "fresh_water_valve": "L"}
REQUESTED = {"heat_pump_heat": 15.0, "nutrient_doser": 5.0, "fresh_water_valve": 1.0}


def _out(actual, unit="fraction"):
    return CommandOutcome(None, None, actual, unit)


# ---------------------------------------------------------------------------
# 단위 환산
def test_fraction_times_interval_maximum():
    fb = _feedback({"heat_pump_heat": _out(0.2), "nutrient_doser": _out(0.5), "fresh_water_valve": _out(0.4)})
    control, missing = learning_inputs(REQUESTED, fb, CAPS, NATIVE)
    assert missing == []
    assert control["heat_pump_heat"] == pytest.approx(3.0)       # 15분 최대의 20 % = 3분
    assert control["nutrient_doser"] == pytest.approx(2.5)       # mL 계약 단위 → ml 장비 단위, 값은 같음
    assert control["fresh_water_valve"] == pytest.approx(0.4)    # L


def test_zero_actual_output_is_zero():
    fb = _feedback({"heat_pump_heat": _out(0.0), "nutrient_doser": _out(0.0), "fresh_water_valve": _out(0.0)})
    control, missing = learning_inputs(REQUESTED, fb, CAPS, NATIVE)
    assert missing == [] and control == {"heat_pump_heat": 0.0, "nutrient_doser": 0.0, "fresh_water_valve": 0.0}


def test_native_unit_output_is_not_rescaled():
    # VirtualFarm처럼 실제 출력이 이미 장비 단위이면 최대 명령을 곱하지 않는다
    fb = _feedback({"heat_pump_heat": _out(12.0, "min"), "nutrient_doser": _out(2.5, "mL"),
                    "fresh_water_valve": _out(0.75, "L")})
    control, missing = learning_inputs(REQUESTED, fb, CAPS, NATIVE)
    assert missing == []
    assert control == {"heat_pump_heat": 12.0, "nutrient_doser": 2.5, "fresh_water_valve": 0.75}


@pytest.mark.parametrize("outcome, reason", [
    (None, "결과 없음"),
    (CommandOutcome(None, None, None, "fraction"), "실제 출력 없음"),
    (CommandOutcome(None, None, 3.0, "W"), "단위 불일치"),
])
def test_missing_or_unusable_actual_output_is_reported(outcome, reason):
    outcomes = {"nutrient_doser": _out(0.5), "fresh_water_valve": _out(0.4)}
    if outcome is not None:
        outcomes["heat_pump_heat"] = outcome
    control, missing = learning_inputs(REQUESTED, _feedback(outcomes), CAPS, NATIVE)
    assert [m["device"] for m in missing] == ["heat_pump_heat"]
    assert missing[0]["reason"].startswith(reason)


# ---------------------------------------------------------------------------
# 어댑터의 갱신 정책
class _Recorder:
    """Fixed command; records what reaches the learning step."""

    def __init__(self, control, learn=True):
        self.control = dict(control)
        self.seen = []
        self.last_update = None
        self.learn = learn

    def decide(self, obs, ctx):
        return dict(self.control), {"mode": "fixed"}

    def observe(self, obs, control, ctx, obs_next):
        valid = getattr(obs_next, "valid_mask", {})
        if not valid.get("water_temperature", True):
            self.last_update = {"updated": False, "reason": "관측 불량"}
            return
        self.seen.append(dict(control))
        self.last_update = {"updated": True}


def _forecasts():
    from hydroponic_env.contract import ForecastBundle, ForecastPoint

    signal = {"outdoor_temperature": SignalObservation(5.0, "Cel", True, 0.0, None, "test")}
    return ForecastBundle(ForecastPoint(T0, T0, signal, "current_scenario_input", "test"), ())


def _context(caps=CAPS, valid=True):
    return make_decision_context(
        observation=_frame("t:step-0", T0, valid), capabilities=caps,
        forecasts=_forecasts(), facility_id="test", decision_interval_seconds=900,
    )


def test_adapter_learns_actual_not_requested_and_drops_diagnostics():
    rec = _Recorder(REQUESTED)
    adapter = LegacyControllerAdapter(rec, lambda _c: None)
    adapter.decide(_context())
    adapter.observe(_feedback({"heat_pump_heat": _out(0.2), "nutrient_doser": _out(0.0),
                               "fresh_water_valve": _out(1.0)}))
    assert rec.seen == [{"heat_pump_heat": 3.0, "nutrient_doser": 0.0, "fresh_water_valve": 1.0}]
    assert adapter.last_learning["updated"] is True
    assert adapter.last_learning["inputs"]["heat_pump_heat"] == 3.0
    assert "degraded_devices" not in str(rec.seen)


def test_adapter_skips_update_without_actual_output():
    rec = _Recorder(REQUESTED)
    adapter = LegacyControllerAdapter(rec, lambda _c: None)
    adapter.decide(_context())
    adapter.observe(_feedback({"nutrient_doser": _out(0.5), "fresh_water_valve": _out(0.4)}))
    assert rec.seen == []                                     # 요청값으로 대신 배우지 않는다
    assert adapter.last_learning["updated"] is False
    assert adapter.last_learning["reason"] == "실제 출력 없음"
    assert adapter.last_learning["missing"][0]["device"] == "heat_pump_heat"


def test_adapter_reports_invalid_next_observation():
    rec = _Recorder(REQUESTED)
    adapter = LegacyControllerAdapter(rec, lambda _c: None)
    adapter.decide(_context())
    adapter.observe(_feedback({k: _out(1.0) for k in REQUESTED}, next_valid=False))
    assert rec.seen == [] and adapter.last_learning["updated"] is False
    assert adapter.last_learning["reason"] == "관측 불량"


def test_learned_controller_records_invalid_observation_reason():
    facility = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15).facility
    ctrl = make_controller("C", facility, get_crop_model("basil"))
    climate = load_climate("summer_south", seed=0)
    ctx = Context(t=0, climate=climate, grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    obs = {"water_temperature": 24.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5}

    class _Bad(dict):
        valid_mask = {"water_temperature": False, "flow_ratio": True, "EC": True, "turbidity": True}

    before = ctrl.model.coefficients()
    ctrl.observe(obs, facility.idle_control(), ctx, _Bad(obs))
    assert ctrl.last_update == {"updated": False, "reason": "관측 불량", "invalid_inputs": ["next:water_temperature"]}
    assert ctrl.model.coefficients() == before


# ---------------------------------------------------------------------------
# 물리 환경과 연결: 지연·정전
def _physical(ramp_per_second=None):
    facility = load_facility("evaluation_greenhouse")
    netzero = NetZeroAdapter(facility, decision_interval_minutes=15)
    if ramp_per_second is not None:
        cfg = netzero.environment.config
        equipment = tuple(
            replace(e, actuator_ramp_per_second=ramp_per_second) if e.equipment_id == "heat_pump_heat" else e
            for e in cfg.equipment
        )
        netzero = NetZeroAdapter(facility, decision_interval_minutes=15,
                                 environment_config=replace(cfg, equipment=equipment))
    return netzero, HydroponicEnvironmentContractAdapter(netzero)


def _run_one(netzero, env, grid_point):
    weather = WeatherPoint(outdoor_temperature_c=5.0, solar_w_m2=0.0, timestamp=T0)
    control = netzero.facility.idle_control()
    control.update({"heat_pump_heat": 15.0, "nutrient_doser": 5.0, "fresh_water_valve": 1.0})
    rec = _Recorder(control)
    adapter = LegacyControllerAdapter(rec, lambda _c: None)
    obs = env.reset(seed=3, decision_id="p:step-0", timestamp=T0, weather=weather)
    ctx = make_decision_context(observation=obs, capabilities=env.capabilities,
                                forecasts=_forecasts(),
                                facility_id="p", decision_interval_seconds=900)
    decision = adapter.decide(ctx)
    transition = env.step(decision, ctx, weather=weather, grid_point=grid_point)
    adapter.observe(transition.feedback)
    actual = transition.native_result.info["action"]["actual_average_output"]
    return rec, adapter, actual


def test_actuator_lag_reaches_learning_as_shorter_run():
    netzero, env = _physical(ramp_per_second=1.0 / 1800.0)   # 0 → 100 %에 30분
    rec, adapter, actual = _run_one(netzero, env, GridPoint(T0, 100.0, 0.4))
    learned = rec.seen[0]["heat_pump_heat"]
    assert learned == pytest.approx(actual["heat_pump_heat"] * 15.0)
    assert 0.0 < learned < 7.5                                 # 요청 15분이 아니라 실제 평균
    assert rec.seen[0]["nutrient_doser"] == pytest.approx(actual["nutrient_doser"] * 5.0)


def test_outage_is_learned_as_zero_input():
    netzero, env = _physical()
    rec, adapter, actual = _run_one(netzero, env, GridPoint(T0, 100.0, 0.4, availability_fraction=0.0))
    assert actual["heat_pump_heat"] == 0.0
    assert rec.seen[0]["heat_pump_heat"] == 0.0               # 전에는 허용값 15분을 학습했다
    assert rec.seen[0]["nutrient_doser"] == 0.0 and rec.seen[0]["fresh_water_valve"] == 0.0


# ---------------------------------------------------------------------------
# 시간축
class _ClockClimate:
    def __init__(self):
        self.calls = []

    def outdoor_temp(self, t):
        self.calls.append(t)
        return 35.0

    def sun(self, t):
        return 0.0


def test_context_time_axis_15_and_60_minutes():
    q = Context(t=1, climate=None, grid=None, time_h=1.25, step_h=0.25)   # 01:15, 정각 아님
    assert [q.at(k) for k in range(4)] == [1.25, 1.5, 1.75, 2.0]
    assert q.steps_for_hours(8) == 32
    legacy = Context(t=5, climate=None, grid=None)                         # 기존 60분 경로
    assert [legacy.at(k) for k in range(3)] == [5.0, 6.0, 7.0]
    assert legacy.steps_for_hours(8) == 8


def test_precool_window_is_8_hours_of_15_minute_steps():
    facility = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15).facility
    ctrl = make_controller("D", facility, get_crop_model("basil"))
    clim = _ClockClimate()
    ctx = Context(t=1, climate=clim, grid=load_grid("kr_stylized"), time_h=1.25, step_h=0.25)
    ctrl._precool_plan({"water_temperature": 26.5, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5}, ctx)
    assert len(clim.calls) == 32
    assert clim.calls == [1.25 + 0.25 * k for k in range(32)]


def test_horizon_counts_steps_on_the_control_axis():
    facility = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15).facility
    ctrl = make_controller("C", facility, get_crop_model("basil"))
    clim = _ClockClimate()
    ctx = Context(t=1, climate=clim, grid=load_grid("kr_stylized"), time_h=1.25, step_h=0.25)
    ctrl.decide({"water_temperature": 26.5, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5, "pH": 6.0}, ctx)
    # horizon 3 → 각 후보가 1.25(현재), 1.5, 1.75 시각만 조회한다(1.25+1, +2시간이 아님)
    assert set(clim.calls) == {1.25, 1.5, 1.75}


def test_issued_views_map_quarter_hours_to_exact_steps():
    scenario = build_climate_scenario(
        load_climate("summer_south", seed=2), grid=load_grid("kr_stylized"), days=1,
        decision_interval_minutes=15, forecast_lead_steps=4, forecast_horizon_steps=32,
    )
    step = 5                                                   # 01:15 시작, 정각 아님
    view = _IssuedWeatherView(scenario, step, 800.0, 15)
    gview = _IssuedGridView(scenario, step, 15)
    now = step / 4
    for k in range(0, 33):
        target = step + k
        expected = scenario.weather_at(target) if k >= 4 else scenario.weather_at(step)  # 리드 1시간 전은 현재값 유지
        assert view.outdoor_temp(now + 0.25 * k) == expected.outdoor_temperature_c
    assert gview.ef(now + 0.25 * 4) == scenario.grid_at(step + 4).carbon_kg_per_kwh
    # 발행되지 않은 시각(호라이즌 밖)은 미래값을 쓰지 않는다
    assert view.outdoor_temp(now + 0.25 * 40) == scenario.weather_at(step).outdoor_temperature_c


def test_physical_run_uses_quarter_hour_context():
    from netzero.experiment import run_physical_episode

    seen = []
    import netzero.experiment as ex

    original = ex.make_controller

    def spy(label, facility, crop, weights=None):
        ctrl = original(label, facility, crop, weights)
        inner = ctrl.decide

        def decide(obs, ctx):
            seen.append((ctx.t, ctx.time_h, ctx.step_h))
            return inner(obs, ctx)

        ctrl.decide = decide
        return ctrl

    ex.make_controller = spy
    try:
        result = run_physical_episode("evaluation_greenhouse", "C", days=1, with_trace=True)
    finally:
        ex.make_controller = original
    assert seen[:6] == [(0, 0.0, 0.25), (0, 0.25, 0.25), (0, 0.5, 0.25), (0, 0.75, 0.25), (1, 1.0, 0.25), (1, 1.25, 0.25)]
    assert len(seen) == 96
    summary = result.episode_config["learning_summary"]
    assert summary["updated"] + sum(summary["skipped"].values()) == 96
    rows = [row["learning"] for row in result.environment_trace]
    assert len(rows) == 96 and all("updated" in row and "inputs" in row for row in rows)
    # 학습 입력 = 그 스텝의 실제 평균 출력 × 15분 간격의 최대 명령
    for row, env_row in zip(rows, result.environment_trace):
        actual = env_row["action"]["actual_average_output"]
        for device in ("main_pump", "heat_pump_cool", "vent_fan"):
            assert row["inputs"][device] == pytest.approx(actual[device] * 15.0)
