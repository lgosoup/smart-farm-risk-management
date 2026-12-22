"""05 양액 질량 수지와 고정 상태: 물·이온의 유입·유출과 고정 가정을 구분한다."""
from __future__ import annotations

import pytest

from hydroponic_env.config import (
    CropConfig,
    EnvironmentConfig,
    EquipmentConfig,
    ReservoirConfig,
    WaterSourceConfig,
    WeatherPoint,
    config_from_netzero_facility,
)
from hydroponic_env.environment import HydroponicEnvironment
from netzero.facility import load_facility

N0 = 100.0           # g of ion "N" at start
EC_FACTOR = {"N": 1.0}
REFILL = EquipmentConfig("refill", "L", (0.0, 20.0), resource_per_unit={"water_l": 1.0}, actuator_tau_seconds=1.0)
DOSER = EquipmentConfig("doser", "ml", (0.0, 100.0), resource_per_unit={"nutrient_ml": 1.0}, actuator_tau_seconds=1.0)


def _env(reservoir_kw=None, **kw) -> HydroponicEnvironment:
    res = dict(capacity_l=60.0, initial_volume_l=50.0, initial_ions_g={"N": N0}, ion_ec_factor_mS_cm_per_g_l=EC_FACTOR)
    res.update(reservoir_kw or {})
    base = dict(facility_id="t", reservoir=ReservoirConfig(**res), equipment=(REFILL, DOSER),
                physics_step_minutes=15)
    base.update(kw)
    env = HydroponicEnvironment(EnvironmentConfig(**base))
    env.reset(seed=0)
    return env


def _conc(env):
    return env.state.ion_mass_g["N"] / env.state.reservoir_volume_l


def _check_balances(result):
    diag = result.info["diagnostics"]
    assert abs(diag["water_balance_residual_l"]) < 1e-9
    assert all(abs(v) < 1e-9 for v in diag["ion_balance_residual_g"].values())


# ---------------------------------------------------------------------------
def test_pure_evaporation_keeps_ion_mass_and_concentrates():
    env = _env({"evaporation_l_per_hour": 4.0})
    r = env.step({})
    _check_balances(r)
    assert env.state.reservoir_volume_l == pytest.approx(49.0)
    assert env.state.ion_mass_g["N"] == pytest.approx(N0)               # ions stay behind
    assert env.state.ec25_mS_cm == pytest.approx(N0 / 49.0)
    res = r.info["resources"]
    assert res["vapor_water_out_l"] == pytest.approx(1.0) and res["liquid_discharge_l"] == 0.0
    assert r.info["diagnostics"]["ion_flows_g"]["N"]["out_liquid"] == 0.0


def test_uniform_drain_keeps_concentration():
    env = _env({"drain_l_per_hour": 4.0, "leak_l_per_hour": 4.0})
    c0 = _conc(env)
    r = env.step({})
    _check_balances(r)
    assert env.state.reservoir_volume_l == pytest.approx(48.0)
    assert _conc(env) == pytest.approx(c0)
    assert r.info["diagnostics"]["ion_flows_g"]["N"]["out_liquid"] == pytest.approx(c0 * 2.0)
    res = r.info["resources"]
    assert res["drain_l"] == pytest.approx(1.0) and res["leak_l"] == pytest.approx(1.0)
    assert res["liquid_discharge_l"] == pytest.approx(2.0)


def test_pure_refill_dilutes():
    env = _env()
    r = env.step({"refill": 10.0})
    _check_balances(r)
    v = env.state.reservoir_volume_l
    assert 59.9 < v <= 60.0                                                 # ~10 L in (actuator lag)
    assert env.state.ion_mass_g["N"] == pytest.approx(N0)
    assert _conc(env) == pytest.approx(N0 / v) and _conc(env) < N0 / 50.0


def test_source_water_brings_ions_at_its_concentration():
    env = _env(water_source=WaterSourceConfig(ion_concentration_g_per_l={"N": 0.5}))
    r = env.step({"refill": 10.0})
    _check_balances(r)
    water_in = r.info["resources"]["water_in_l"]
    assert env.state.ion_mass_g["N"] == pytest.approx(N0 + 0.5 * water_in)


def test_dose_adds_mass_and_stock_volume():
    env = _env({"ion_dose_g_per_unit": {"doser": {"N": 0.2}}, "stock_solution_l_per_unit": {"doser": 0.001}})
    r = env.step({"doser": 50.0})
    _check_balances(r)
    dosed_ml = r.info["resources"]["nutrient_ml"]
    assert 49.9 < dosed_ml <= 50.0
    assert env.state.ion_mass_g["N"] == pytest.approx(N0 + 0.2 * dosed_ml)
    assert env.state.reservoir_volume_l == pytest.approx(50.0 + dosed_ml / 1000.0)
    assert r.info["resources"]["stock_solution_l"] == pytest.approx(dosed_ml / 1000.0)


def test_overflow_leaves_at_tank_concentration():
    env = _env({"initial_volume_l": 60.0})
    c0 = _conc(env)
    r = env.step({"refill": 10.0})
    _check_balances(r)
    res = r.info["resources"]
    assert env.state.reservoir_volume_l == pytest.approx(60.0)
    assert res["overflow_l"] == pytest.approx(res["water_in_l"])
    assert res["liquid_discharge_l"] == pytest.approx(res["overflow_l"])
    lost = r.info["diagnostics"]["ion_flows_g"]["N"]["out_liquid"]
    assert 0 < lost < c0 * res["overflow_l"]               # diluted by the refill before spilling
    assert env.state.ion_mass_g["N"] == pytest.approx(N0 - lost)


def test_empty_tank_keeps_ions_as_residue_and_refill_redissolves():
    env = _env({"initial_volume_l": 0.5, "evaporation_l_per_hour": 4.0})
    ec_before = env.state.ec25_mS_cm
    r = env.step({})
    _check_balances(r)
    assert env.state.reservoir_volume_l == 0.0
    assert r.info["resources"]["evaporation_l"] == pytest.approx(0.5)      # limited by what was there
    assert env.state.ion_mass_g["N"] == pytest.approx(N0)
    assert r.info["diagnostics"]["dry_residue_g"] == {"N": pytest.approx(N0)}
    assert env.state.ec25_mS_cm == pytest.approx(ec_before)               # no concentration in an empty tank
    r = env.step({"refill": 20.0})
    v = env.state.reservoir_volume_l
    assert v > 0 and env.state.ec25_mS_cm == pytest.approx(N0 / v)
    assert r.info["diagnostics"]["dry_residue_g"] == {}


def test_losses_are_split_and_scaled_together_when_short():
    env = _env({"initial_volume_l": 1.0, "evaporation_l_per_hour": 4.0, "drain_l_per_hour": 4.0})
    r = env.step({})
    _check_balances(r)
    res = r.info["resources"]
    # 2 L requested from 1 L: each loss gets half
    assert res["evaporation_l"] == pytest.approx(0.5) and res["drain_l"] == pytest.approx(0.5)
    assert res["vapor_water_out_l"] + res["liquid_discharge_l"] == pytest.approx(res["water_out_l"])
    assert env.state.ion_mass_g["N"] == pytest.approx(N0 / 2)           # drain took half the solution


def test_crop_ion_uptake_scales_with_area():
    crop = CropConfig(crop_id="lettuce", initial_lai=1.0, gas_exchange=False, transpiration_l_per_m2_h_kpa=0.0,
                      ion_uptake_g_per_kg_hour={"N": 1.0})
    uptakes = []
    for area in (1.0, 2.0):
        env = _env(crop=crop, cultivation_area_m2=area)
        r = env.step({})
        _check_balances(r)
        uptakes.append(r.info["diagnostics"]["ion_flows_g"]["N"]["uptake"])
    assert uptakes[0] > 0 and uptakes[1] == pytest.approx(2.0 * uptakes[0])


# ---------------------------------------------------------------------------
# 동적·고정·미지원 표시
def test_default_facility_marks_fixed_and_unsupported_states():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    support = cfg.state_support()
    assert support["EC25"] == "fixed" and support["pH"] == "fixed" and support["turbidity"] == "fixed"
    assert support["EC_sensor"] == "temperature_only"     # fixed EC25 seen through temperature compensation
    assert support["ion_mass_g"] == "unsupported" and support["nutrient_dose_to_EC"] == "unsupported"
    assert support["water_temperature"] == "dynamic" and support["reservoir_volume_l"] == "dynamic"
    # 양액 펌프의 투입 부피는 연결하지만 이온 함량은 만들지 않는다
    doser = next(d.id for d in load_facility("evaluation_greenhouse").devices if d.resource_per_unit.get("nutrient_ml"))
    assert cfg.reservoir.stock_solution_l_per_unit[doser] == pytest.approx(0.001)
    assert not cfg.reservoir.ion_dose_g_per_unit


def test_configured_ions_make_ec_dynamic():
    env = _env({"ion_dose_g_per_unit": {"doser": {"N": 0.2}}, "ph_buffer_capacity_meq_l_per_ph": 5.0})
    support = env.config.state_support()
    assert support["EC25"] == support["EC_sensor"] == support["pH"] == support["ion_mass_g"] == "dynamic"
    assert support["nutrient_dose_to_EC"] == "dynamic"
    assert support["turbidity"] == "fixed"


def test_dose_counts_toward_ec_only_through_ions_with_a_coefficient():
    env = _env({"ion_dose_g_per_unit": {"doser": {"K": 0.2}}})        # EC factor only for "N"
    assert env.config.state_support()["nutrient_dose_to_EC"] == "unsupported"
    env.step({"doser": 50.0})
    assert env.state.ion_mass_g["K"] > 0
    # K has no conductivity coefficient: EC25 is N alone (no stock volume configured here)
    assert env.state.reservoir_volume_l == 50.0
    assert env.state.ec25_mS_cm == pytest.approx(N0 / 50.0)


def test_water_temperature_alone_moves_sensor_ec_not_ec25():
    readings = {}
    for temp in (20.0, 30.0):
        env = HydroponicEnvironment(EnvironmentConfig(facility_id="t", initial_water_temperature_c=temp))
        observation, _ = env.reset(seed=0)
        readings[temp] = (env.state.ec25_mS_cm, observation.values["EC"])
        assert env.config.state_support()["EC25"] == "fixed"
    (ec25_cold, ec_cold), (ec25_warm, ec_warm) = readings[20.0], readings[30.0]
    assert ec25_cold == ec25_warm == 1.5
    assert ec_cold == pytest.approx(1.5 * (1 + 0.019 * (20.0 - 25.0)))
    assert ec_warm == pytest.approx(1.5 * (1 + 0.019 * (30.0 - 25.0)))


def test_physical_episode_reports_kpis_and_fixed_states():
    from netzero.experiment import run_physical_episode

    result = run_physical_episode(
        "evaluation_greenhouse", "A", with_trace=False,
        hourly_weather=[WeatherPoint(timestamp="2023-01-01T00:00:00+09:00")] * 24,
    )
    m = result.metrics
    assert m["kpi_nutrient_ml"] is not None and "kpi_nutrient_ml" not in m["excluded"]
    assert m["kpi_drain_water_l"] == pytest.approx(round(m["liquid_discharge_l"], 3))
    assert m["water_out_l"] == pytest.approx(m["liquid_discharge_l"] + m["vapor_water_out_l"])
    assert set(m["fixed_states"]) == {"EC25", "pH", "turbidity"}
    assert m["temperature_only_states"] == ["EC_sensor"]
    assert "nutrient_dose_to_EC" in m["unsupported_states"]
    assert result.episode_config["state_support"]["EC25"] == "fixed"
