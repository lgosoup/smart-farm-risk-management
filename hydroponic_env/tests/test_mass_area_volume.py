"""04 열·습도·면적·잔량: 작은 고정 입력으로 단위와 보존식을 확인한다."""
from __future__ import dataclasses
import annotations

import math
from dataclasses import replace

import pytest

from hydroponic_env.adapter import NetZeroAdapter
from hydroponic_env.config import (
    CropConfig,
    EnvironmentConfig,
    EquipmentConfig,
    GridPoint,
    ReservoirConfig,
    WeatherPoint,
    config_from_netzero_facility,
)
from hydroponic_env.contract import ControllerDecision, DeviceCommand
from hydroponic_env.controller_adapters import HydroponicEnvironmentContractAdapter, make_decision_context
from hydroponic_env.environment import HydroponicEnvironment
from hydroponic_env.equipment_data import dry_air_density_kg_m3
from hydroponic_env.rootzone import transpiration_demand_l_per_hour, transpiration_demand_l_per_m2_hour
from netzero.facility import load_facility

T0 = "2026-01-01T00:00:00Z"
DRY = WeatherPoint(outdoor_temperature_c=25.0, relative_humidity_pct=40.0, solar_w_m2=0.0)
CROP = CropConfig(crop_id="lettuce", initial_lai=2.0, max_lai=2.0, gas_exchange=False)


def _env(**kw) -> HydroponicEnvironment:
    base = dict(facility_id="t", crop=CROP, air_volume_m3=30.0, default_weather=DRY,
                reservoir=ReservoirConfig(capacity_l=100.0, initial_volume_l=100.0))
    base.update(kw)
    env = HydroponicEnvironment(EnvironmentConfig(**base))
    env.reset(seed=0)
    return env


# ---------------------------------------------------------------------------
# 건공기 질량
def test_dry_air_mass_from_volume_and_density_with_explicit_override():
    assert dry_air_density_kg_m3(101.325) == pytest.approx(1.204, abs=1e-3)
    cfg = EnvironmentConfig(facility_id="t", air_volume_m3=30.0)
    assert cfg.effective_air_dry_mass_kg == pytest.approx(36.12, abs=0.01)
    assert "volume" in cfg.air_dry_mass_source
    explicit = replace(cfg, air_dry_mass_kg=50.0)
    assert explicit.effective_air_dry_mass_kg == 50.0 and explicit.air_dry_mass_source == "explicit"
    assert EnvironmentConfig(facility_id="t").effective_air_dry_mass_kg == 1000.0  # 직접 구성 기본값 유지


def test_facility_builder_records_volume_mass_and_area():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    assert cfg.air_volume_m3 == 30.0 and cfg.cultivation_area_m2 == 8.0
    assert cfg.effective_air_dry_mass_kg == pytest.approx(30.0 * 1.204, abs=0.05)
    assert "density" in cfg.parameters["air_dry_mass_kg"].source
    assert cfg.parameters["cultivation_area_m2"].quality == "estimated"
    # 외피 정보가 없는 시설: 기본 공기 열용량에 해당하는 부피, 면적 1 m2(가정)로 기록
    small = config_from_netzero_facility(load_facility("small_rack"))
    assert small.air_volume_m3 == pytest.approx(100000.0 / (1.2 * 1005.0))
    assert small.parameters["air_dry_mass_kg"].quality == "assumed"
    assert small.cultivation_area_m2 == 1.0 and small.parameters["cultivation_area_m2"].quality == "assumed"


def test_explicit_calibrated_mass_needs_a_source():
    facility = load_facility("evaluation_greenhouse")
    raw = dict(facility.raw, envelope=dict(facility.raw["envelope"], air_dry_mass_kg=40.0))
    with pytest.raises(ValueError, match="air_dry_mass_source"):
        config_from_netzero_facility(replace(facility, raw=raw))
    raw["envelope"]["air_dry_mass_source"] = "tracer-gas test 2026-11"
    cfg = config_from_netzero_facility(replace(facility, raw=raw))
    assert cfg.effective_air_dry_mass_kg == 40.0
    assert cfg.parameters["air_dry_mass_kg"].quality == "measured"


# ---------------------------------------------------------------------------
# 증산량 면적 변환은 한 번
def test_double_area_doubles_total_transpiration_at_same_lai_and_vpd():
    one, two = _env(cultivation_area_m2=4.0), _env(cultivation_area_m2=8.0)
    per_m2 = transpiration_demand_l_per_m2_hour(one.state, one.config)
    assert per_m2 > 0
    assert transpiration_demand_l_per_m2_hour(two.state, two.config) == pytest.approx(per_m2)
    assert transpiration_demand_l_per_hour(one.state, one.config) == pytest.approx(4.0 * per_m2)
    assert transpiration_demand_l_per_hour(two.state, two.config) == pytest.approx(8.0 * per_m2)

    # 한 구간(물리 단계 = 결정 구간)에서 저수조가 내준 물과 캐노피 온도
    one, two = (_env(cultivation_area_m2=a, physics_step_minutes=15) for a in (4.0, 8.0))
    r1, r2 = one.step({}), two.step({})
    t1, t2 = r1.info["resources"]["transpiration_l"], r2.info["resources"]["transpiration_l"]
    assert t2 == pytest.approx(2.0 * t1)
    assert 100.0 - two.state.reservoir_volume_l == pytest.approx(2.0 * (100.0 - one.state.reservoir_volume_l))
    # 캐노피 에너지 수지는 m2당이라 면적이 바뀌어도 같다(면적을 두 번 곱하지 않음)
    assert two.state.canopy_temperature_c == pytest.approx(one.state.canopy_temperature_c)


# ---------------------------------------------------------------------------
# 수분 수지: 밀폐와 환기
FAN = EquipmentConfig("fan", "min", (0.0, 15.0), effects_per_hour_at_full_output={"air_exchange_per_hour": 2.0},
                      actuator_tau_seconds=1.0)


def _vapor_run(fan_level):
    env = _env(cultivation_area_m2=8.0, equipment=(FAN,))
    w0 = env.state.air_humidity_ratio_kg_kg
    added = vented = condensate = residual = 0.0
    for _ in range(4):
        r = env.step({"fan": fan_level})
        res, diag = r.info["resources"], r.info["diagnostics"]
        added += res["vapor_added_kg"]; vented += res["vapor_vented_kg"]; condensate += res["condensate_kg"]
        residual += diag["vapor_balance_residual_kg"]
        assert res["vapor_added_kg"] == pytest.approx(res["transpiration_l"])   # 1 L = 1 kg
    stored = (env.state.air_humidity_ratio_kg_kg - w0) * env.config.effective_air_dry_mass_kg
    return env, added, vented, condensate, stored, residual


def test_closed_house_keeps_all_transpired_vapour():
    env, added, vented, condensate, stored, residual = _vapor_run(0.0)
    assert added > 0 and vented == pytest.approx(0.0, abs=1e-12)
    assert added == pytest.approx(stored + condensate, rel=1e-9)
    assert abs(residual) < 1e-9


def test_ventilated_house_balance_and_lower_humidity():
    closed = _vapor_run(0.0)[0]
    env, added, vented, condensate, stored, residual = _vapor_run(15.0)
    assert vented > 0
    assert added == pytest.approx(vented + condensate + stored, rel=1e-9)
    assert abs(residual) < 1e-9
    assert env.state.air_humidity_ratio_kg_kg < closed.state.air_humidity_ratio_kg_kg


# ---------------------------------------------------------------------------
# 양액 열용량: 실제 잔량과 별도 설정
HEATER = EquipmentConfig("heater", "min", (0.0, 15.0), thermal_target="water", thermal_capacity_w=500.0,
                         actuator_tau_seconds=1.0)


def _water_rise(volume_l, **kw):
    env = _env(crop=None, equipment=(HEATER,), water_air_ua_w_k=0.0,
               reservoir=ReservoirConfig(capacity_l=100.0, initial_volume_l=volume_l), **kw)
    t0 = env.state.water_temperature_c
    env.step({"heater": 15.0})
    return env.state.water_temperature_c - t0


def test_half_tank_warms_twice_as_fast():
    full, half = _water_rise(100.0), _water_rise(50.0)
    assert full > 0
    assert half == pytest.approx(2.0 * full, rel=1e-6)
    # 열용량이 따로 보정돼 있으면 잔량과 무관하게 그 값을 쓴다
    fixed = 4186.0 * 120.0
    assert _water_rise(50.0, thermal_capacity_water_j_k=fixed) == pytest.approx(
        _water_rise(100.0, thermal_capacity_water_j_k=fixed))


def test_empty_tank_heat_capacity_has_a_floor():
    cfg = EnvironmentConfig(facility_id="t", reservoir=ReservoirConfig(capacity_l=100.0, initial_volume_l=0.0))
    assert cfg.water_heat_capacity_j_k(0.0) == pytest.approx(1.0 * 4186.0)   # 1 % of capacity
    assert cfg.water_heat_capacity_j_k(-5.0) > 0


# ---------------------------------------------------------------------------
# 고갈과 재급수, 펌프 보호
PUMP = EquipmentConfig("pump", "min", (0.0, 15.0), rated_power_w=40.0,
                       effects_per_hour_at_full_output={"flow_l_min": 10.0}, actuator_tau_seconds=1.0)
REFILL = EquipmentConfig("refill", "L", (0.0, 20.0), resource_per_unit={"water_l": 1.0}, actuator_tau_seconds=1.0)


def _tank_env():
    return _env(crop=None, equipment=(PUMP, REFILL), flow_reference_l_min=10.0,
                reservoir=ReservoirConfig(capacity_l=40.0, initial_volume_l=3.0, leak_l_per_hour=4.0))


def test_depletion_protects_pumps_and_refill_restarts_them():
    env = _tank_env()
    cutoff, restart = env.config.reservoir.pump_cutoff_l, env.config.reservoir.pump_restart_l
    assert (cutoff, restart) == (2.0, 4.0)
    reasons = []
    for _ in range(8):                                    # 2 h of leak: 3 L -> 0 L
        r = env.step({"pump": 15.0})
        diag = r.info["diagnostics"]
        assert env.state.reservoir_volume_l >= 0.0
        assert abs(diag["water_balance_residual_l"]) < 1e-9
        assert all(math.isfinite(v) for v in (env.state.water_temperature_c, env.state.ec25_mS_cm, env.state.ph))
        if diag["pump_protection"]["reason"]:
            reasons.append(diag["pump_protection"]["reason"])
    assert env.state.reservoir_volume_l == 0.0
    assert env.state.pump_protected and env.state.flow_ratio == 0.0
    assert reasons and "저수위 보호" in reasons[-1]
    last = r.info
    assert last["action"]["actual_average_output"]["pump"] == 0.0
    assert last["resources"]["device_energy_wh"]["pump"] == 0.0

    # 재급수: 재가동 수위(4 L)를 넘기 전에는 계속 보호, 넘은 뒤 다시 돈다
    r = env.step({"pump": 15.0, "refill": 3.0})
    assert 0 < env.state.reservoir_volume_l <= restart and env.state.pump_protected
    r = env.step({"pump": 15.0, "refill": 20.0})
    assert env.state.reservoir_volume_l > restart
    r = env.step({"pump": 15.0})
    assert not env.state.pump_protected
    assert r.info["diagnostics"]["pump_protection"]["reason"] is None
    assert r.info["action"]["actual_average_output"]["pump"] > 0.9 and env.state.flow_ratio > 0.9


def test_pump_cutoff_settings_are_validated():
    with pytest.raises(ValueError, match="restart"):
        ReservoirConfig(capacity_l=10.0, initial_volume_l=5.0, pump_cutoff_volume_l=3.0, pump_restart_volume_l=2.0)
    with pytest.raises(ValueError, match="within"):
        ReservoirConfig(capacity_l=10.0, initial_volume_l=5.0, pump_cutoff_volume_l=12.0)


def test_contract_outcome_carries_the_protection_reason():
    facility = load_facility("evaluation_greenhouse")
    cfg = config_from_netzero_facility(facility, reservoir=ReservoirConfig(capacity_l=100.0, initial_volume_l=3.0))
    # a tank whose float valve does not fill it (28: the profile has one)
    cfg = dataclasses.replace(cfg, reservoir=dataclasses.replace(cfg.reservoir, float_valve_volume_l=None))
    netzero = NetZeroAdapter(facility, environment_config=cfg)
    env = HydroponicEnvironmentContractAdapter(netzero)
    weather = WeatherPoint(outdoor_temperature_c=20.0, timestamp=T0)
    observation = env.reset(seed=0, decision_id="g:step-0", timestamp=T0, weather=weather)
    from hydroponic_env.contract import ForecastBundle, ForecastPoint, SignalObservation
    signal = {"outdoor_temperature": SignalObservation(20.0, "Cel", True, 0.0, None, "test")}
    ctx = make_decision_context(observation=observation, capabilities=env.capabilities,
                                forecasts=ForecastBundle(ForecastPoint(T0, T0, signal, "current_scenario_input", "test"), ()),
                                facility_id=facility.facility_id, decision_interval_seconds=900)
    pump = next(d.id for d in netzero.facility.devices if d.type == "circulation_pump")
    cap = env.capabilities.devices[pump]
    decision = ControllerDecision("g:step-0", T0, 900, {pump: DeviceCommand(pump, "set", cap.maximum, cap.unit)})
    t = env.step(decision, ctx, weather=weather, grid_point=GridPoint(T0, 100.0, 0.4))
    outcome = t.feedback.commands[pump]
    assert outcome.actual_output == 0.0
    assert any("저수위 보호" in reason for reason in outcome.reasons)


# ---------------------------------------------------------------------------
# 1분과 5분 적분
def test_one_and_five_minute_substeps_agree():
    heater_air = EquipmentConfig("air_heater", "min", (0.0, 15.0), thermal_target="air", thermal_capacity_w=800.0,
                                 actuator_tau_seconds=1.0)
    finals = []
    for minutes in (1, 5):
        env = _env(cultivation_area_m2=8.0, physics_step_minutes=minutes, equipment=(FAN, HEATER, heater_air),
                   thermal_capacity_air_j_k=30.0 * 1206.0, envelope_ua_w_k=120.0,
                   default_weather=WeatherPoint(outdoor_temperature_c=10.0, relative_humidity_pct=70.0))
        for k in range(8):
            env.step({"fan": 15.0 if k % 2 else 0.0, "heater": 15.0, "air_heater": 15.0})
        s = env.state
        finals.append((s.air_temperature_c, s.water_temperature_c, s.air_humidity_ratio_kg_kg,
                       s.reservoir_volume_l, s.canopy_temperature_c))
    (a1, w1, h1, v1, c1), (a5, w5, h5, v5, c5) = finals
    # 17: 공기와 물을 함께 정확해로 풀어 물의 분할 오차가 줄었다(0.009 → 0.0007 °C)
    assert abs(a1 - a5) < 0.05 and abs(w1 - w5) < 0.005
    assert abs(h1 - h5) / h1 < 0.01
    # 증산은 부분 단계 시작의 VPD로 계산(명시적)해서 15분 구간마다 수 mL 차이가 나고
    # 2시간 합에서는 상쇄된다. 이전 1 mL 기준은 상쇄에 기대었으므로 손실량의 1 %로 본다.
    loss = 100.0 - min(v1, v5)
    assert abs(v1 - v5) < 0.01 * loss
    assert abs(c1 - c5) < 0.2


def test_humidity_rises_after_fan_stops():
    # 팬을 끈 직후 출력이 1e-100 수준으로 남아도 수식이 무너지지 않는다(밀폐 상태로 증산만 더해진다)
    env = _env(cultivation_area_m2=8.0, equipment=(FAN,))
    env.step({"fan": 15.0})
    w_before = env.state.air_humidity_ratio_kg_kg
    r = env.step({"fan": 0.0})
    assert 0.0 < r.info["action"]["actual_average_output"]["fan"] < 0.01
    assert env.state.air_humidity_ratio_kg_kg > w_before
    assert abs(r.info["diagnostics"]["vapor_balance_residual_kg"]) < 1e-9


# ---------------------------------------------------------------------------
# seq 13 반려: 펌프 보호 경계
def _pump_env(initial_l, pump=PUMP, leak=4.0):
    return _env(crop=None, equipment=(pump, REFILL), flow_reference_l_min=10.0,
                reservoir=ReservoirConfig(capacity_l=40.0, initial_volume_l=initial_l, leak_l_per_hour=leak))


def test_reset_below_cutoff_starts_protected_with_no_flow():
    env = _pump_env(1.0)
    assert env.state.pump_protected
    assert env.state.flow_ratio == 0.0 and env.state.actuator_output["pump"] == 0.0


def test_crossing_cutoff_in_last_substep_is_synced_at_step_end():
    env = _pump_env(2.9)                      # 0.333 L per 5-min substep: 2.9 -> 2.57 -> 2.23 -> 1.90
    r = env.step({"pump": 15.0})
    diag = r.info["diagnostics"]["pump_protection"]
    assert env.state.reservoir_volume_l == pytest.approx(1.9, abs=1e-9)
    assert diag["protected_seconds"] == 0.0           # every substep started above the cutoff
    assert r.info["action"]["actual_average_output"]["pump"] > 0.9   # the interval really ran
    assert diag["active_at_end"] and env.state.pump_protected
    assert env.state.flow_ratio == 0.0 and env.state.actuator_output["pump"] == 0.0
    assert "≤ 차단" in diag["reason"]


def test_protected_timers_count_each_substep_once():
    env = _pump_env(1.0, leak=0.0)
    off0 = env.state.actuator_off_seconds["pump"]
    env.step({"pump": 15.0})
    assert env.state.actuator_off_seconds["pump"] == pytest.approx(off0 + 900.0)
    assert env.state.actuator_on_seconds["pump"] == 0.0


def test_restart_after_protection_respects_min_off():
    pump = replace(PUMP, min_off_seconds=1800.0)
    env = _pump_env(2.2, pump=pump)
    r = env.step({"pump": 15.0})              # runs substep 1 (2.2 -> 1.87 L), protected for substeps 2-3
    assert env.state.pump_protected
    assert env.state.actuator_off_seconds["pump"] == pytest.approx(600.0)
    r = env.step({"pump": 15.0, "refill": 20.0})   # refilled in substep 1, released, but min_off not met
    assert not env.state.pump_protected
    assert r.info["action"]["actual_average_output"]["pump"] == 0.0
    r = env.step({"pump": 15.0})              # off 1500 s at the decision: still held off
    assert r.info["action"]["actual_average_output"]["pump"] == 0.0
    assert env.state.actuator_off_seconds["pump"] >= 1800.0
    r = env.step({"pump": 15.0})
    assert r.info["action"]["actual_average_output"]["pump"] > 0.9


def test_reason_between_cutoff_and_restart_says_held():
    env = _pump_env(1.0, leak=0.0)
    r = env.step({"pump": 15.0, "refill": 2.5})    # 1 L + 2.5 L = 3.5 L: above cutoff 2 L, not above restart 4 L
    diag = r.info["diagnostics"]["pump_protection"]
    v = env.state.reservoir_volume_l
    assert env.config.reservoir.pump_cutoff_l < v <= env.config.reservoir.pump_restart_l
    assert env.state.pump_protected
    assert diag["reason"].startswith("저수위 보호 유지") and "≤" not in diag["reason"]
