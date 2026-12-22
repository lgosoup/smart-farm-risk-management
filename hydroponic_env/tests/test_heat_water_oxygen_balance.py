"""17 열·수분·산소 수지: 밀폐 열교환 에너지 잔차, 반 탱크·고갈·재급수, 환기, 산소, 1분/5분 적분."""
from __future__ import annotations

import math

import pytest

from hydroponic_env.adapter import NetZeroAdapter
from hydroponic_env.config import (
    CropConfig,
    EnvironmentConfig,
    EquipmentConfig,
    ReservoirConfig,
    WaterSourceConfig,
    WeatherPoint,
)
from hydroponic_env.environment import HydroponicEnvironment, _two_node_step
from hydroponic_env.rootzone import _oxygen_step
from netzero.facility import load_facility

CALM = WeatherPoint(outdoor_temperature_c=20.0, relative_humidity_pct=50.0, solar_w_m2=0.0)
NO_CROP = CropConfig(crop_id="none", initial_lai=0.0, max_lai=0.0, gas_exchange=False,
                     transpiration_l_per_m2_h_kpa=0.0)
C_AIR = 30.0 * 1206.0


def _env(volume=100.0, reservoir=None, **kw) -> HydroponicEnvironment:
    base = dict(facility_id="t", crop=NO_CROP, air_volume_m3=30.0, default_weather=CALM,
                thermal_capacity_air_j_k=C_AIR, air_solar_gain_m2=0.0,
                reservoir=reservoir or ReservoirConfig(capacity_l=100.0, initial_volume_l=volume,
                                                        evaporation_l_per_hour=0.0,
                                                        oxygen_demand_mg_l_per_hour_per_kg_m2=0.0))
    base.update(kw)
    env = HydroponicEnvironment(EnvironmentConfig(**base))
    env.reset(seed=0)
    return env


def _closed(**kw):
    return _env(envelope_ua_w_k=0.0, water_air_ua_w_k=50.0, initial_air_temperature_c=30.0,
                initial_water_temperature_c=15.0, **kw)


# ---------------------------------------------------------------------------
# 밀폐 열교환: 물이 얻은 만큼 공기가 잃는다
def test_closed_air_water_exchange_conserves_energy():
    env = _closed()
    c_w = env.config.water_heat_capacity_j_k(100.0)
    e0 = C_AIR * 30.0 + c_w * 15.0
    for _ in range(8):
        info = env.step({}).info
        hb = info["heat_balance"]
        assert hb["air_residual_j"] == pytest.approx(0.0, abs=1e-6 * abs(hb["air_to_water_j"]) + 1e-6)
        assert hb["water_residual_j"] == pytest.approx(0.0, abs=1e-6 * abs(hb["air_to_water_j"]) + 1e-6)
        assert hb["air_storage_j"] == pytest.approx(-hb["water_storage_j"], rel=1e-9)
    s = env.state
    assert C_AIR * s.air_temperature_c + c_w * s.water_temperature_c == pytest.approx(e0, rel=1e-12)
    assert s.air_temperature_c < 30.0 and s.water_temperature_c > 15.0   # 공기 쪽 반대 항이 있다
    t_eq = e0 / (C_AIR + c_w)
    assert s.air_temperature_c > t_eq > s.water_temperature_c          # 넘어서지 않는다


def test_open_system_residuals_close_with_heaters_and_envelope():
    heater = EquipmentConfig("heater", "min", (0.0, 15.0), thermal_target="water", thermal_capacity_w=300.0,
                             actuator_tau_seconds=1.0)
    air_heater = EquipmentConfig("air_heater", "min", (0.0, 15.0), thermal_target="air", thermal_capacity_w=500.0,
                                 actuator_tau_seconds=1.0)
    env = _env(equipment=(heater, air_heater), envelope_ua_w_k=60.0, water_air_ua_w_k=8.0,
               default_weather=WeatherPoint(outdoor_temperature_c=5.0, relative_humidity_pct=60.0, solar_w_m2=0.0))
    for k in range(6):
        hb = env.step({"heater": 15.0 * (k % 2), "air_heater": 15.0}).info["heat_balance"]
        scale = abs(hb["air_source_j"]) + abs(hb["air_outdoor_j"]) + abs(hb["air_to_water_j"])
        assert abs(hb["air_residual_j"]) < 1e-6 * scale
        assert abs(hb["water_residual_j"]) < 1e-6 * (abs(hb["water_source_j"]) + abs(hb["air_to_water_j"]) + 1.0)


def test_two_node_step_is_independent_of_substep_length():
    args = ((C_AIR, 418600.0), ((80.0, -20.0), (-20.0, 25.0)), (80.0 * 5 + 900.0, 5.0 * 5 + 100.0), (18.0, 22.0))
    one, i_one = _two_node_step(*args, 3600.0)
    state, total = args[3], [0.0, 0.0]
    for _ in range(60):
        state, part = _two_node_step(*args[:3], state, 60.0)
        total = [total[0] + part[0], total[1] + part[1]]
    assert one == pytest.approx(state, rel=1e-10)
    assert i_one == pytest.approx(tuple(total), rel=1e-10)
    # 열린 쪽이 전혀 없는 노드(전도도 0)도 나누기 없이 적분
    alone, _ = _two_node_step((1000.0, 2000.0), ((0.0, 0.0), (0.0, 0.0)), (10.0, 0.0), (1.0, 2.0), 100.0)
    assert alone == pytest.approx((2.0, 2.0))


# ---------------------------------------------------------------------------
# 반 탱크·고갈·재급수
def test_half_tank_heats_twice_as_fast_and_aerates_twice_as_fast():
    heater = EquipmentConfig("heater", "min", (0.0, 15.0), thermal_target="water", thermal_capacity_w=400.0,
                             actuator_tau_seconds=1.0)
    aerator = EquipmentConfig("aerator", "min", (0.0, 15.0), actuator_tau_seconds=1.0)

    def run(volume):
        res = ReservoirConfig(capacity_l=100.0, initial_volume_l=volume, evaporation_l_per_hour=0.0,
                              initial_do_mg_l=2.0, oxygen_demand_mg_l_per_hour_per_kg_m2=0.0,
                              oxygen_transfer_per_hour_by_equipment={"aerator": 0.5})
        env = _env(reservoir=res, equipment=(heater, aerator), water_air_ua_w_k=0.0,
                   initial_water_temperature_c=20.0)
        env.step({"heater": 15.0, "aerator": 15.0})
        return env.state.water_temperature_c - 20.0, env.state.dissolved_oxygen_mg_l

    full_dt, full_do = run(100.0)
    half_dt, half_do = run(50.0)
    assert half_dt == pytest.approx(2.0 * full_dt, rel=1e-6)
    sat = 9.09   # 20 °C 근처 포화
    # 부족분이 exp(-kLa t)로 줄어든다: 반 탱크는 kLa 두 배 → 부족분이 제곱
    gap_full, gap_half = sat - full_do, sat - half_do
    assert gap_half < gap_full
    assert math.log(gap_half / (sat - 2.0)) == pytest.approx(2.0 * math.log(gap_full / (sat - 2.0)), rel=0.02)


def test_empty_tank_keeps_finite_heat_and_last_do():
    res = ReservoirConfig(capacity_l=100.0, initial_volume_l=2.0, evaporation_l_per_hour=0.0, drain_l_per_hour=20.0,
                          initial_do_mg_l=6.0, oxygen_demand_mg_l_per_hour_per_kg_m2=0.0,
                          oxygen_transfer_per_hour_by_equipment={"aerator": 0.5})
    aerator = EquipmentConfig("aerator", "min", (0.0, 15.0), actuator_tau_seconds=1.0)
    env = _env(reservoir=res, equipment=(aerator,), water_air_ua_w_k=10.0)
    for _ in range(3):
        info = env.step({"aerator": 15.0}).info
        assert all(math.isfinite(v) for v in info["heat_balance"].values())
    s = env.state
    assert s.reservoir_volume_l == 0.0
    assert math.isfinite(s.water_temperature_c) and math.isfinite(s.air_temperature_c)
    do_empty = s.dissolved_oxygen_mg_l
    env.step({"aerator": 15.0})
    assert env.state.dissolved_oxygen_mg_l == do_empty                  # 물이 없으니 그대로


@pytest.mark.parametrize("supply", [None, 10.0])
def test_refill_mixes_by_energy_only_when_the_supply_temperature_is_known(supply):
    refill = EquipmentConfig("refill", "min", (0.0, 15.0), resource_per_unit={"water_l": 50.0 / 15.0},
                             actuator_tau_seconds=1e-9)
    env = _env(volume=50.0, equipment=(refill,), water_air_ua_w_k=0.0, initial_water_temperature_c=30.0,
               water_source=WaterSourceConfig(temperature_c=supply), physics_step_minutes=15)
    info = env.step({"refill": 15.0}).info
    added = env.state.reservoir_volume_l - 50.0
    assert added == pytest.approx(50.0, rel=0.01)
    if supply is None:
        assert env.state.water_temperature_c == pytest.approx(30.0)
        assert info["heat_balance"]["refill_mixing_j"] == 0.0
    else:
        mixed = (50.0 * 30.0 + added * 10.0) / (50.0 + added)
        assert env.state.water_temperature_c == pytest.approx(mixed, abs=0.05)
        assert info["heat_balance"]["refill_mixing_j"] == pytest.approx(4186.0 * added * (10.0 - 30.0), rel=0.01)


def test_supply_temperature_is_validated():
    for bad in (math.nan, 150.0):
        with pytest.raises(ValueError):
            WaterSourceConfig(temperature_c=bad)


# ---------------------------------------------------------------------------
# 환기
def test_ventilation_moves_air_heat_and_vapour_with_the_same_rate():
    fan = EquipmentConfig("fan", "min", (0.0, 15.0), effects_per_hour_at_full_output={"air_exchange_per_hour": 4.0},
                          actuator_tau_seconds=1e-9)
    hot = WeatherPoint(outdoor_temperature_c=35.0, relative_humidity_pct=20.0, solar_w_m2=0.0)
    env = _env(equipment=(fan,), envelope_ua_w_k=0.0, water_air_ua_w_k=0.0, default_weather=hot,
               initial_air_temperature_c=20.0)
    w0 = env.state.air_humidity_ratio_kg_kg
    hb = env.step({"fan": 15.0}).info["heat_balance"]
    from hydroponic_env.rootzone import humidity_ratio_from_rh
    w_out = humidity_ratio_from_rh(35.0, 20.0, env.config.air_pressure_kpa)
    decay = 1.0 - math.exp(-4.0 * 0.25)
    assert (env.state.air_temperature_c - 20.0) / (35.0 - 20.0) == pytest.approx(decay, rel=1e-6)
    assert (env.state.air_humidity_ratio_kg_kg - w0) / (w_out - w0) == pytest.approx(decay, rel=1e-6)
    assert hb["air_outdoor_j"] == pytest.approx(hb["air_storage_j"], rel=1e-9)


def test_balance_basis_records_refill_oxygen_fan_and_latent_boundaries():
    basis = NetZeroAdapter(load_facility("small_rack")).config.balance_basis()
    assert basis["refill_temperature"]["value_c"] is None
    assert "tank temperature" in basis["refill_temperature"]["treatment"]
    assert basis["oxygen"]["kla_per_hour_at_full_tank"] and "capacity / volume" in basis["oxygen"]["level_dependence"]
    assert basis["fan_paths"]["devices_with_direct_water_exchange"] == ["vent_fan"]
    assert "canopy sensible heat to air" in basis["latent_heat"]["not_in_air_temperature"]
    assert "water_air_ua_w_k" in basis["level_independent"]


# ---------------------------------------------------------------------------
# 산소
def test_oxygen_step_is_exact_and_cannot_overshoot():
    # kLa·dt = 2.5 (명시 오일러라면 포화를 넘어 진동)
    v = _oxygen_step(2.0, 9.0, 30.0, 0.0, 5.0 / 60.0)
    assert 2.0 < v < 9.0
    assert v == pytest.approx(9.0 - 7.0 * math.exp(-2.5))
    fine = 2.0
    for _ in range(5):
        fine = _oxygen_step(fine, 9.0, 30.0, 0.0, 1.0 / 60.0)
    assert fine == pytest.approx(v, rel=1e-12)
    # 소비가 공급을 넘으면 0에서 멈춘다, kLa 0이면 선형
    assert _oxygen_step(1.0, 9.0, 0.1, 50.0, 1.0) == 0.0
    assert _oxygen_step(5.0, 9.0, 0.0, 1.0, 2.0) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 1분/5분 적분
def test_one_and_five_minute_heat_and_oxygen_agree():
    aerator = EquipmentConfig("aerator", "min", (0.0, 15.0), actuator_tau_seconds=1e-9)
    heater = EquipmentConfig("heater", "min", (0.0, 15.0), thermal_target="water", thermal_capacity_w=300.0,
                             actuator_tau_seconds=1e-9)
    finals = []
    for minutes in (1, 5):
        res = ReservoirConfig(capacity_l=100.0, initial_volume_l=60.0, evaporation_l_per_hour=0.0,
                              initial_do_mg_l=3.0, oxygen_demand_mg_l_per_hour_per_kg_m2=0.0,
                              oxygen_transfer_per_hour_by_equipment={"aerator": 6.0})
        env = _env(reservoir=res, equipment=(aerator, heater), envelope_ua_w_k=40.0, water_air_ua_w_k=10.0,
                   physics_step_minutes=minutes)
        for k in range(8):
            env.step({"aerator": 15.0 if k % 2 else 0.0, "heater": 15.0})
        s = env.state
        finals.append((s.air_temperature_c, s.water_temperature_c, s.dissolved_oxygen_mg_l))
    (a1, w1, d1), (a5, w5, d5) = finals
    # 장치 출력이 즉시 바뀌므로 구간 안 입력은 상수: 열은 정확해. 산소는 포화도가 수온을 따라
    # 부분 단계마다 갱신되는 만큼만 다르다.
    assert a1 == pytest.approx(a5, abs=1e-6) and w1 == pytest.approx(w5, abs=1e-6)
    assert d1 == pytest.approx(d5, abs=0.02)


def test_one_and_five_minute_oxygen_is_exact_at_constant_water_temperature():
    aerator = EquipmentConfig("aerator", "min", (0.0, 15.0), actuator_tau_seconds=1e-9)
    finals = []
    for minutes in (1, 5):
        res = ReservoirConfig(capacity_l=100.0, initial_volume_l=40.0, evaporation_l_per_hour=0.0,
                              initial_do_mg_l=3.0, oxygen_demand_mg_l_per_hour_per_kg_m2=0.0,
                              oxygen_transfer_per_hour_by_equipment={"aerator": 6.0})   # 반 탱크 이하: kLa·dt 큼
        env = _env(reservoir=res, equipment=(aerator,), water_air_ua_w_k=0.0, physics_step_minutes=minutes)
        for k in range(8):
            env.step({"aerator": 15.0 if k % 2 else 0.0})
        finals.append(env.state.dissolved_oxygen_mg_l)
    assert finals[0] == pytest.approx(finals[1], rel=1e-9)


# ---------------------------------------------------------------------------
# seq 64 반려: 혼합은 실제 잔량(0 포함)과 같은 구간 원액만, 열적분 하한과 분리
def _refill_env(volume, stock_l=0.0, refill_l=1.0, **kw):
    refill = EquipmentConfig("refill", "min", (0.0, 15.0), resource_per_unit={"water_l": refill_l / 15.0},
                             actuator_tau_seconds=1e-9)
    equipment = [refill]
    res_kw = {}
    if stock_l:
        equipment.append(EquipmentConfig("doser", "min", (0.0, 15.0), actuator_tau_seconds=1e-9))
        res_kw["stock_solution_l_per_unit"] = {"doser": stock_l / 15.0}
    res = ReservoirConfig(capacity_l=100.0, initial_volume_l=volume, evaporation_l_per_hour=0.0,
                          oxygen_demand_mg_l_per_hour_per_kg_m2=0.0, **res_kw)
    return _env(reservoir=res, equipment=tuple(equipment), water_air_ua_w_k=0.0, initial_water_temperature_c=30.0,
                water_source=WaterSourceConfig(temperature_c=10.0), physics_step_minutes=15, **kw)


def test_small_refill_into_an_empty_tank_takes_the_supply_temperature():
    env = _refill_env(0.0)
    env.step({"refill": 15.0})
    assert env.state.reservoir_volume_l == pytest.approx(1.0, rel=0.01)
    assert env.state.water_temperature_c == pytest.approx(10.0, abs=1e-9)   # 하한(1 L)의 가상 물을 섞지 않음


def test_refill_mixes_with_the_stock_solution_of_the_same_substep():
    env = _refill_env(0.0, stock_l=1.0)
    env.step({"refill": 15.0, "doser": 15.0})
    # 원액 1 L(탱크 온도 30 °C) + 급수 1 L(10 °C)
    assert env.state.water_temperature_c == pytest.approx(20.0, abs=1e-6)
    env = _refill_env(3.0, stock_l=1.0)
    env.step({"refill": 15.0, "doser": 15.0})
    assert env.state.water_temperature_c == pytest.approx((4.0 * 30.0 + 1.0 * 10.0) / 5.0, abs=1e-6)


def test_calibrated_capacity_is_the_mass_the_refill_mixes_with():
    env = _refill_env(0.0, thermal_capacity_water_j_k=4186.0 * 3.0)
    env.step({"refill": 15.0})
    assert env.state.water_temperature_c == pytest.approx((3.0 * 30.0 + 1.0 * 10.0) / 4.0, abs=1e-6)
