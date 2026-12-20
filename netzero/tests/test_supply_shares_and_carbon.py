"""13 전력 수지와 탄소 지표: SCR·SSR·재생에너지 부하 공급 비율의 정의, 배터리 출처와 손실,
총배출 기준 비교와 안전 미통과 절감률 불인정."""
from __future__ import annotations

import pytest

from hydroponic_env.config import EnergyConfig, EnvironmentConfig, GridPoint, WeatherPoint
from hydroponic_env.environment import HydroponicEnvironment
from netzero.batch import savings
from netzero.experiment import _supply_metrics

NOON = "2023-07-01T12:00:00+09:00"
NIGHT = "2023-07-01T22:00:00+09:00"


def _env(**energy):
    base = dict(battery_charge_efficiency=0.9, battery_discharge_efficiency=0.9)
    base.update(energy)
    env = HydroponicEnvironment(EnvironmentConfig(facility_id="t", equipment=(), energy=EnergyConfig(**base)))
    env.reset(seed=0, weather=WeatherPoint(timestamp=NOON))
    return env


def _run(env, steps, *, solar, timestamp=NOON, availability=1.0):
    totals = {}
    for _ in range(steps):
        r = env.step({}, weather=WeatherPoint(outdoor_temperature_c=25.0, solar_w_m2=solar, timestamp=timestamp),
                     grid_point=GridPoint(timestamp, 0.0, 0.5, availability_fraction=availability))
        for k, v in r.info["resources"].items():
            if isinstance(v, (int, float)):
                totals[k] = totals.get(k, 0.0) + float(v)
    return totals


def _metrics(env, totals):
    return _supply_metrics(totals, env.config.energy, env.battery_origin_wh())


def test_charge_only_case_from_the_review_is_not_900_percent():
    # 부하 50 W, PV 450 W(인버터 한도), 400 W 충전
    env = _env(pv_kwp=5.0, pv_inverter_limit_w=450.0, auxiliary_load_w=50.0, battery_capacity_wh=10_000,
               battery_initial_soc=0.2, battery_max_charge_w=400.0, battery_max_discharge_w=400.0)
    totals = _run(env, 4, solar=900.0)
    m = _metrics(env, totals)
    assert totals["pv_self_consumption_kwh"] / totals["total_load_kwh"] == pytest.approx(9.0)   # 옛 정의 900 %
    assert m["renewable_load_share"] == pytest.approx(1.0)
    assert m["ssr"] == pytest.approx(1.0)
    assert m["scr"] == pytest.approx(1.0)
    assert m["pv_to_load_kwh"] == pytest.approx(0.05)
    assert m["pv_to_battery_kwh"] == pytest.approx(0.4)
    assert m["battery_loss_kwh"] == pytest.approx(0.04)           # 충전 손실만
    # 에너지 보존: 시작 + 충전×효율 − 방전/효율 = 종료, 이중 집계 없음
    assert m["battery_end_kwh"] == pytest.approx(m["battery_start_kwh"] + 0.4 * 0.9)
    assert m["battery_end_pv_kwh"] == pytest.approx(0.36)


def test_discharge_only_from_the_initial_store_is_not_renewable():
    env = _env(auxiliary_load_w=200.0, battery_capacity_wh=5_000, battery_initial_soc=0.9,
               battery_max_charge_w=500.0, battery_max_discharge_w=500.0)
    totals = _run(env, 4, solar=0.0, timestamp=NIGHT)
    m = _metrics(env, totals)
    assert m["battery_to_load_kwh"] == pytest.approx(0.2)
    assert m["battery_initial_to_load_kwh"] == pytest.approx(0.2)
    assert m["battery_pv_to_load_kwh"] == 0.0
    assert m["renewable_load_share"] == 0.0 and m["ssr"] == 0.0
    assert m["scr"] is None                                       # PV 0: 분모 0
    assert m["battery_loss_kwh"] == pytest.approx(0.2 / 0.9 - 0.2)
    assert m["battery_end_kwh"] == pytest.approx(4.5 - 0.2 / 0.9)


def test_pv_charged_energy_discharged_later_counts_in_proportion():
    env = _env(pv_kwp=5.0, pv_inverter_limit_w=450.0, auxiliary_load_w=50.0, battery_capacity_wh=2_000,
               battery_initial_soc=0.5, battery_max_charge_w=400.0, battery_max_discharge_w=400.0)
    day = _run(env, 4, solar=900.0)
    stored = env.battery_origin_wh()
    pv_share = stored["pv_wh"] / (stored["pv_wh"] + stored["initial_wh"])
    night = _run(env, 4, solar=0.0, timestamp=NIGHT)
    totals = {k: day.get(k, 0.0) + night.get(k, 0.0) for k in set(day) | set(night)}
    m = _metrics(env, totals)
    assert m["battery_pv_to_load_kwh"] == pytest.approx(0.05 * pv_share, rel=1e-6)
    assert m["battery_initial_to_load_kwh"] == pytest.approx(0.05 * (1 - pv_share), rel=1e-6)
    renewable = m["pv_to_load_kwh"] + m["battery_pv_to_load_kwh"]
    assert m["renewable_load_share"] == pytest.approx(renewable / totals["total_load_kwh"])
    assert 0 < m["renewable_load_share"] < 1


def test_zero_load_has_no_load_share_and_curtails_when_full():
    env = _env(pv_kwp=5.0, pv_inverter_limit_w=300.0, battery_capacity_wh=1_000, battery_initial_soc=0.85,
               battery_max_charge_w=400.0, battery_max_discharge_w=400.0)
    totals = _run(env, 4, solar=900.0)
    m = _metrics(env, totals)
    assert totals["total_load_kwh"] == 0.0
    assert m["renewable_load_share"] is None and m["ssr"] is None
    assert m["pv_curtailment_kwh"] > 0
    assert 0 < m["scr"] < 1                                       # 꽉 찰 때까지만 충전


def test_outage_unmet_load_lowers_ssr_but_not_the_served_share():
    env = _env(pv_kwp=5.0, pv_inverter_limit_w=100.0, auxiliary_load_w=300.0)
    totals = _run(env, 4, solar=900.0, availability=0.0)
    m = _metrics(env, totals)
    assert totals["unmet_load_kwh"] == pytest.approx(0.2)
    assert totals["grid_import_kwh"] == 0.0
    assert m["renewable_load_share"] == pytest.approx(1.0)        # 공급된 부하는 모두 PV
    assert m["ssr"] == pytest.approx(0.1 / 0.3)                   # 요청 부하 기준


def test_fuel_switch_is_compared_on_total_emissions():
    from netzero.experiment import _scope_and_kpi
    heat_pump = _scope_and_kpi(4.0, energy_kwh=10.0, renewable_kwh=None, total_load_kwh=None,
                               nutrient_ml=None, drain_water_l=None, heating_fuel_kg=0.0)
    diesel = _scope_and_kpi(0.4, energy_kwh=1.0, renewable_kwh=None, total_load_kwh=None,
                            nutrient_ml=None, drain_water_l=None, heating_fuel_kg=5.0)
    assert diesel["co2e_total_kg"] == pytest.approx(5.4)
    base = {"safety_pass": True, "carbon_kg": 4.0, **heat_pump}
    cand = {"safety_pass": True, "carbon_kg": 0.4, **diesel}
    assert savings(base, cand, "carbon_kg") == pytest.approx(90.0)          # 전력만 보면 90 % '절감'
    assert savings(base, cand, "co2e_total_kg") == pytest.approx(-35.0)     # 총배출은 35 % 증가


def test_savings_need_both_runs_to_pass_safety():
    a = {"co2e_total_kg": 10.0, "safety_pass": True}
    b = {"co2e_total_kg": 5.0, "safety_pass": True}
    assert savings(a, b, "co2e_total_kg") == pytest.approx(50.0)
    assert savings(a, dict(b, safety_pass=False), "co2e_total_kg") is None
    assert savings(dict(a, safety_pass=False), b, "co2e_total_kg") is None
    assert savings({"co2e_total_kg": 10.0}, b, "co2e_total_kg") is None     # 평가 안 됨 ≠ 통과


def test_energy_config_refuses_non_finite_limits():
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            EnergyConfig(grid_import_limit_w=bad)
    with pytest.raises(ValueError):
        EnergyConfig(grid_export_limit_w=float("nan"))
    assert EnergyConfig(grid_import_limit_w=None).grid_import_limit_w is None


def test_physical_episode_exposes_shares_and_all_emissions():
    from netzero.experiment import run_physical_episode
    m = run_physical_episode("evaluation_greenhouse", "C", crop="basil", days=1, seed=0, with_trace=False,
                             energy_config=EnergyConfig(pv_kwp=3.0, battery_capacity_wh=4_000, battery_initial_soc=0.5,
                                                        battery_max_charge_w=1_600, battery_max_discharge_w=1_600,
                                                        auxiliary_load_w=60.0)).metrics
    for key in ("co2e_electricity_kg", "co2e_heating_fuel_kg", "co2e_total_kg", "safety_pass",
                "scr", "ssr", "renewable_load_share", "battery_loss_kwh", "battery_end_kwh"):
        assert key in m, key
    assert m["carbon_kg"] == pytest.approx(m["co2e_electricity_kg"], abs=1e-3)   # 기존 키 = 전력 전용
    assert m["carbon_basis"] == "co2e_total_kg"
    assert 0 <= m["renewable_load_share"] <= 1 and 0 <= m["ssr"] <= 1
    assert m["kpi_renewable_share"] == pytest.approx(m["renewable_load_share"], abs=1e-4)
    assert m["battery_end_kwh"] == pytest.approx(
        m["battery_start_kwh"] + m["pv_to_battery_kwh"] * 0.922 - m["battery_to_load_kwh"] / 0.922, abs=1e-6)
