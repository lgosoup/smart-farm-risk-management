"""03 장비 역할과 동시 작동 제약 계약.

- 공기 냉난방(히트펌프·경유 온풍기)은 공기 역할이고, 수온 역할은 열전달로 간접 수행한다.
- 기존 프로필(수온 역할로 적힌 공기 장비)은 호환 규칙으로 읽는다.
- 같은 실외기(배타 그룹)의 난방+냉방은 후보 생성과 최종 명령 검증 양쪽에서 막는다. 독립 장비는 허용한다.
- 고장 장비는 후보와 명령에서 빠진다. 후보가 없으면 이유를 남긴다.
- A와 D에 같은 제약을 적용한다.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from hydroponic_env.adapter import NetZeroAdapter
from hydroponic_env.config import GridPoint, WeatherPoint
from hydroponic_env.contract import (
    CapabilitySet,
    ContractValidationError,
    ControllerDecision,
    DeviceCommand,
    ForecastBundle,
    ForecastPoint,
    ObservationFrame,
    SignalObservation,
    validate_decision,
)
from hydroponic_env.controller_adapters import (
    HydroponicEnvironmentContractAdapter,
    LegacyControllerAdapter,
    capabilities_from_facility,
    make_decision_context,
)
from netzero.controllers import Context, ThresholdController, make_controller
from netzero.facility import Device, Facility, available_facilities, load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid

T0 = "2026-01-01T00:00:00Z"


def _greenhouse():
    return NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15).facility


# ---------------------------------------------------------------------------
# 기존 프로필 로딩과 역할
def test_all_existing_profiles_load_with_compatible_roles():
    for name in available_facilities():
        facility = load_facility(name)
        for d in facility.devices:
            preset = ((facility.raw["devices"][[x["id"] for x in facility.raw["devices"]].index(d.id)]
                       .get("physical") or {}).get("preset"))
            if preset in {"heat_pump_heating", "heat_pump_cooling", "fuel_heater"}:
                assert all(f.startswith("air_temp_") for f in d.functions if "temp" in f), (name, d.id)
                assert "legacy water role" in d.role_source
            else:
                assert d.role_source == "profile", (name, d.id)


def test_air_devices_serve_water_roles_indirectly():
    f = load_facility("evaluation_greenhouse")
    heat, cool, fuel = f.device("heat_pump_heat"), f.device("heat_pump_cool"), f.device("fuel_heater")
    assert heat.functions == ["air_temp_up"] and cool.functions == ["air_temp_down"]
    assert fuel.functions == ["air_temp_up"]
    assert heat.serves("water_temp_up") and not heat.serves("water_temp_down")
    assert cool.serves("water_temp_down") and not cool.serves("water_temp_up")
    assert heat.directions() == {"air_temperature": 1, "water_temperature": 1}
    assert cool.directions() == {"air_temperature": -1, "water_temperature": -1}
    # 대체 동작: 수온 상승이 필요하면 공기 난방 장비가 공급자다(기존 난방 경로가 무동작이 되지 않음)
    assert {d.id for d in f.providers("water_temp_up")} == {"heat_pump_heat", "fuel_heater"}
    # 수조 직접 장비는 그대로 수온 역할
    assert load_facility("small_rack").device("peltier_bank").functions == ["water_temp_down"]
    assert load_facility("mid_greenhouse").device("chiller_a").functions == ["water_temp_down"]


def test_heat_pump_group_defaults_and_explicit_group():
    f = load_facility("evaluation_greenhouse")
    assert f.device("heat_pump_heat").exclusive_group == "heat_pump"
    assert f.device("heat_pump_cool").exclusive_group == "heat_pump"
    assert f.device("fuel_heater").exclusive_group is None
    assert "default" in f.device("heat_pump_heat").group_source
    d = Device.from_dict({"id": "x", "type": "heat_pump", "functions": ["air_temp_up"], "levels": [0, 60],
                          "exclusive_group": "outdoor_b"})
    assert d.exclusive_group == "outdoor_b" and d.group_source == "profile"


def test_new_format_profile_is_not_rewritten():
    d = Device.from_dict({"id": "hp", "type": "heat_pump", "functions": ["air_temp_up"], "levels": [0, 60],
                          "physical": {"preset": "heat_pump_heating"}})
    assert d.functions == ["air_temp_up"] and d.role_source == "profile"
    water = Device.from_dict({"id": "wh", "type": "heater", "functions": ["water_temp_up"], "levels": [0, 60],
                              "physical": {"preset": "electric_heater_water"}})
    assert water.functions == ["water_temp_up"] and water.role_source == "profile"


# ---------------------------------------------------------------------------
# 후보 생성
def test_candidates_never_run_heating_and_cooling_of_one_outdoor_unit():
    f = _greenhouse()
    cands = f.candidates(["water_temp_up", "water_temp_down"])
    assert cands and all(not (c["heat_pump_heat"] > 0 and c["heat_pump_cool"] > 0) for c in cands)
    assert f.last_candidate_report["removed_exclusive"] > 0
    # 독립 장비는 함께 켤 수 있다
    assert any(c["heat_pump_heat"] > 0 and c["fuel_heater"] > 0 for c in cands)
    assert any(c["heat_pump_cool"] > 0 and c["vent_fan"] > 0 for c in cands)


def test_unavailable_device_is_excluded_and_unserved_role_reported():
    f = _greenhouse()
    cands = f.candidates(["water_temp_up"], unavailable={"heat_pump_heat"})
    assert all(c["heat_pump_heat"] == 0.0 for c in cands)
    assert any(c["fuel_heater"] > 0 for c in cands)
    assert f.last_candidate_report["unavailable"] == ["heat_pump_heat"]
    f.candidates(["water_temp_up"], unavailable={"heat_pump_heat", "fuel_heater"})
    assert f.last_candidate_report["unserved_functions"] == ["water_temp_up"]


def _forced_group_facility():
    devices = [
        Device.from_dict({"id": "a", "type": "heat_pump", "functions": ["air_temp_up"], "levels": [15], "min_level": 15}),
        Device.from_dict({"id": "b", "type": "heat_pump", "functions": ["air_temp_down"], "levels": [15], "min_level": 15}),
        Device.from_dict({"id": "p", "type": "circulation_pump", "functions": ["flow_up"], "levels": [0, 15]}),
    ]
    return Facility("forced", "forced", "", devices, step_minutes=15)


def test_no_candidate_reason_is_recorded():
    f = _forced_group_facility()
    assert f.candidates(["water_temp_up"]) == []
    assert f.last_candidate_report["reason"] == "모든 조합이 동시 작동 금지에 걸림"
    ctrl = make_controller("D", f, get_crop_model("basil"))
    ctx = Context(t=0, climate=_Clim(), grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    u, info = ctrl.decide({"water_temperature": 20.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5, "pH": 6.0}, ctx)
    assert info["mode"] == "no_candidate" and "동시 작동 금지" in info["reason"]


def test_profile_with_always_on_group_members_is_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"devices": [
        {"id": "a", "type": "heat_pump", "functions": ["air_temp_up"], "levels": [60], "min_level": 60},
        {"id": "b", "type": "heat_pump", "functions": ["air_temp_down"], "levels": [60], "min_level": 60},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="always-on"):
        load_facility(p)


# ---------------------------------------------------------------------------
# 최종 명령 검증
def _context(facility, capabilities=None):
    obs = ObservationFrame("g:step-0", T0, {
        k: SignalObservation(v, "1", True, 0.0, None, "test")
        for k, v in {"water_temperature": 20.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5, "pH": 6.0}.items()
    })
    signal = {"outdoor_temperature": SignalObservation(5.0, "Cel", True, 0.0, None, "test")}
    return make_decision_context(
        observation=obs, capabilities=capabilities or capabilities_from_facility(facility),
        forecasts=ForecastBundle(ForecastPoint(T0, T0, signal, "current_scenario_input", "test"), ()),
        facility_id=facility.facility_id, decision_interval_seconds=900,
    )


def _decision(context, levels):
    commands = {k: DeviceCommand(k, "set", float(v), context.capabilities.devices[k].unit) for k, v in levels.items()}
    return ControllerDecision(context.decision_id, context.timestamp, 900, commands)


def test_validation_rejects_same_outdoor_unit_and_allows_independent_devices():
    f = _greenhouse()
    ctx = _context(f)
    assert ctx.capabilities.devices["heat_pump_cool"].exclusive_group == "heat_pump"
    both = validate_decision(_decision(ctx, {"heat_pump_heat": 15, "heat_pump_cool": 15}), ctx)
    errors = [i for i in both.issues if i.code == "exclusive_group_conflict"]
    assert {i.device_id for i in errors} == {"heat_pump_heat", "heat_pump_cool"} and not both.accepted
    ok = validate_decision(_decision(ctx, {"heat_pump_heat": 15, "fuel_heater": 15, "vent_fan": 15}), ctx)
    assert ok.accepted and not [i for i in ok.issues if i.severity == "error"]


def test_physical_adapter_refuses_conflicting_command():
    netzero = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15)
    env = HydroponicEnvironmentContractAdapter(netzero)
    weather = WeatherPoint(outdoor_temperature_c=5.0, solar_w_m2=0.0, timestamp=T0)
    env.reset(seed=0, decision_id="g:step-0", timestamp=T0, weather=weather)
    ctx = _context(netzero.facility, env.capabilities)
    with pytest.raises(ContractValidationError, match="cannot run together"):
        env.step(_decision(ctx, {"heat_pump_heat": 15, "heat_pump_cool": 15}), ctx, weather=weather,
                 grid_point=GridPoint(T0, 100.0, 0.4))


def test_adapter_does_not_command_failed_device():
    f = _greenhouse()
    caps = capabilities_from_facility(f)
    caps = CapabilitySet({k: replace(v, available=(k != "heat_pump_heat")) for k, v in caps.devices.items()})
    ctx = _context(f, caps)
    ctrl = make_controller("A", f, get_crop_model("basil"))
    legacy_ctx = Context(t=0, climate=_Clim(5.0), grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    adapter = LegacyControllerAdapter(ctrl, lambda _c: legacy_ctx)
    decision = adapter.decide(ctx)
    assert "heat_pump_heat" not in decision.commands
    assert adapter.last_info["unavailable_not_commanded"] == ["heat_pump_heat"]
    assert ctrl.unavailable == frozenset({"heat_pump_heat"})
    result = validate_decision(decision, ctx)
    assert not [i for i in result.issues if i.severity == "error"]


# ---------------------------------------------------------------------------
# A와 D에 같은 제약
class _Clim:
    def __init__(self, outdoor=15.0):
        self.outdoor = outdoor

    def outdoor_temp(self, t):
        return self.outdoor

    def sun(self, t):
        return 0.0


def _shared_group_facility():
    f = _greenhouse()
    for d in f.devices:
        if d.id in ("vent_fan", "heat_pump_heat"):
            d.exclusive_group = "shared_breaker"
    return f


def test_threshold_controller_resolves_group_conflict_and_records_it():
    f = _shared_group_facility()
    crop = get_crop_model("basil")
    target = crop.targets["water_temperature"]
    ctrl = ThresholdController(f, crop)
    ctx = Context(t=0, climate=_Clim(target - 5.0), grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    # 수온이 목표보다 0.4 °C 낮고 바깥이 차다 → 환기(냉각)와 히트펌프 난방이 둘 다 켜지려 한다
    obs = {"water_temperature": target - 0.4, "flow_ratio": 1.0, "EC": crop.targets["EC"], "turbidity": 0.3, "pH": 6.0}
    u, info = ctrl.decide(obs, ctx)
    assert f.exclusive_conflicts(u) == {}
    assert set(info["exclusive_conflicts"]["shared_breaker"]) == {"vent_fan", "heat_pump_heat"}


def test_optimizer_candidates_obey_the_same_groups():
    f = _shared_group_facility()
    ctrl = make_controller("D", f, get_crop_model("basil"))
    ctx = Context(t=0, climate=_Clim(5.0), grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    # 안정 범위 안이라 수온 상승·하강이 둘 다 필요 → 환기와 히트펌프 난방 축이 함께 열린다
    u, info = ctrl.decide({"water_temperature": 24.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.5, "pH": 6.0}, ctx)
    assert f.exclusive_conflicts(u) == {}
    assert info["candidates"]["removed_exclusive"] > 0


# ---------------------------------------------------------------------------
# 물·공기 효과의 방향 (물리 환경: 공기에 직접, 물은 열전달로)
def _state_after(control_overrides, outdoor, steps=4):
    netzero = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15)
    weather = WeatherPoint(outdoor_temperature_c=outdoor, solar_w_m2=0.0, timestamp=T0)
    netzero.reset(seed=0, weather=weather)
    control = netzero.facility.idle_control()
    control.update(control_overrides)
    for _ in range(steps):
        netzero.step(dict(control), weather=weather, grid_point=GridPoint(T0, 100.0, 0.4))
    s = netzero.environment.state
    return s.air_temperature_c, s.water_temperature_c


def test_air_heat_pump_acts_on_air_and_reaches_water_by_transfer():
    cfg = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15).environment.config
    hp = {e.equipment_id: e for e in cfg.equipment}
    for device_id in ("heat_pump_heat", "heat_pump_cool", "fuel_heater"):
        assert hp[device_id].thermal_target == "air"
        assert "water_heat_delta_c_per_hour" not in hp[device_id].effects_per_hour_at_full_output

    air0, water0 = _state_after({}, outdoor=5.0)
    air_h, water_h = _state_after({"heat_pump_heat": 15.0}, outdoor=5.0)
    assert air_h - air0 > 0 and water_h - water0 > 0
    assert air_h - air0 > water_h - water0            # 직접 대상은 공기, 물은 열전달로 덜 변한다

    air1, water1 = _state_after({}, outdoor=32.0)
    air_c, water_c = _state_after({"heat_pump_cool": 15.0}, outdoor=32.0)
    assert air_c - air1 < 0 and water_c - water1 < 0
    assert abs(air_c - air1) > abs(water_c - water1)

# ---------------------------------------------------------------------------
# seq 9 반려: hold·기본값·고장 출력을 반영한 실행 직전 조합 검증
def _physical_env():
    netzero = NetZeroAdapter(load_facility("evaluation_greenhouse"), decision_interval_minutes=15)
    env = HydroponicEnvironmentContractAdapter(netzero)
    weather = WeatherPoint(outdoor_temperature_c=5.0, solar_w_m2=0.0, timestamp=T0)
    env.reset(seed=0, decision_id="g:step-0", timestamp=T0, weather=weather)
    return netzero, env, weather


def _hold_decision(context, levels, holds=()):
    commands = {k: DeviceCommand(k, "set", float(v), context.capabilities.devices[k].unit) for k, v in levels.items()}
    for k in holds:
        commands[k] = DeviceCommand(k, "hold", None, None)
    return ControllerDecision(context.decision_id, context.timestamp, 900, commands)


def _physical_step(netzero, env, weather, step, levels, holds=()):
    ts = f"2026-01-01T00:{15 * step:02d}:00Z"
    ctx = _context(netzero.facility, env.capabilities)
    ctx = replace(ctx, decision_id=f"g:step-{step}", timestamp=ts,
                  observation=replace(ctx.observation, decision_id=f"g:step-{step}", timestamp=ts),
                  forecasts=ForecastBundle(ForecastPoint(ts, ts, ctx.forecasts.current.signals, "current_scenario_input", "test"), ()))
    decision = _hold_decision(ctx, levels, holds)
    assert validate_decision(decision, ctx).accepted          # 보낸 결정만 보면 통과한다
    return env.step(decision, ctx, weather=replace(weather, timestamp=ts), grid_point=GridPoint(ts, 100.0, 0.4))


def test_physical_rejects_held_heating_plus_new_cooling():
    netzero, env, weather = _physical_env()
    _physical_step(netzero, env, weather, 0, {"heat_pump_heat": 15})
    with pytest.raises(ContractValidationError, match="after resolving hold"):
        _physical_step(netzero, env, weather, 1, {"heat_pump_cool": 15}, holds=("heat_pump_heat",))
    assert env.last_commands["heat_pump_heat"] == 15.0         # 거부되면 step이 실행되지 않는다
    assert env.last_commands["heat_pump_cool"] == 0.0


def test_physical_allows_hold_of_a_device_that_was_off():
    netzero, env, weather = _physical_env()
    _physical_step(netzero, env, weather, 0, {"heat_pump_heat": 0})
    t = _physical_step(netzero, env, weather, 1, {"heat_pump_cool": 15}, holds=("heat_pump_heat",))
    assert t.applied_commands["heat_pump_heat"] == 0.0 and t.applied_commands["heat_pump_cool"] == 15.0


def test_failed_running_device_is_zero_before_combination_check():
    netzero, env, weather = _physical_env()
    _physical_step(netzero, env, weather, 0, {"heat_pump_heat": 15})
    netzero.environment.remove_device("heat_pump_heat")
    env.refresh_capabilities()
    # 고장 난 난방은 명령에서 빠진다. 이전 값 15가 살아 있으면 냉방과 충돌로 거부됐을 것이다
    t = _physical_step(netzero, env, weather, 1, {"heat_pump_cool": 15})
    assert t.applied_commands["heat_pump_heat"] == 0.0
    assert env.last_commands["heat_pump_heat"] == 0.0
    # 명령은 0이다. 실제 출력은 액추에이터 시상수(60 s)로 잠깐 줄어들 뿐 가동 수준이 아니다
    assert t.native_result.info["action"]["actual_average_output"]["heat_pump_heat"] < 0.01


def test_legacy_virtual_farm_rejects_held_heating_plus_new_cooling():
    from hydroponic_env.controller_adapters import VirtualFarmContractAdapter
    from netzero.facility import simulator_truth
    from netzero.simulator import VirtualFarm, load_climate

    facility = load_facility("evaluation_greenhouse")
    farm = VirtualFarm(facility, simulator_truth("evaluation_greenhouse"), load_climate("summer_south", seed=0), seed=0)
    env = VirtualFarmContractAdapter(farm, facility, decision_interval_seconds=3600)
    env.reset(decision_id="v:step-0", timestamp=T0)

    def ctx_at(step):
        ts = f"2026-01-01T{step:02d}:00:00Z"
        base = _context(facility, env.capabilities)
        signal = base.forecasts.current.signals
        return replace(base, decision_id=f"v:step-{step}", timestamp=ts, decision_interval_seconds=3600,
                       observation=replace(base.observation, decision_id=f"v:step-{step}", timestamp=ts),
                       forecasts=ForecastBundle(ForecastPoint(ts, ts, signal, "current_scenario_input", "test"), ()))

    def decision(ctx, levels, holds=()):
        d = _hold_decision(ctx, levels, holds)
        return replace(d, valid_for_seconds=3600)

    c0 = ctx_at(0)
    env.step(decision(c0, {"heat_pump_heat": 60}), c0)
    c1 = ctx_at(1)
    d1 = decision(c1, {"heat_pump_cool": 60}, holds=("heat_pump_heat",))
    assert validate_decision(d1, c1).accepted
    with pytest.raises(ContractValidationError, match="after resolving hold"):
        env.step(d1, c1)
