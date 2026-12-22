"""19 모듈 간 계약: 11~18의 핵심 사례를 실제 연결 경로(run_physical_episode → 어댑터 → 제어기 →
환경 → 피드백 → 학습 → 안전 → 집계)로 잇고, 각 층의 기록이 서로 맞는지 본다. 장비는 시설
프로필(가짜 장비), 날씨·이벤트는 고정 입력, 1일."""
from __future__ import annotations

import json
import math
from collections import Counter

import pytest

from hydroponic_env.config import EnergyConfig, WeatherPoint
from hydroponic_env.scenarios import ScenarioEvent
from netzero.batch import savings
from netzero.controllers import SAFETY_KEY
from netzero.experiment import aggregate_physical_results, comparison_condition, run_physical_episode


def _weather(temp, rh, sun):
    return [WeatherPoint(timestamp=f"2023-07-01T{h:02d}:00:00+09:00", outdoor_temperature_c=temp,
                         relative_humidity_pct=rh, solar_w_m2=sun if 6 <= h <= 18 else 0.0) for h in range(24)]


def _run(controller="C", facility="evaluation_greenhouse", crop="basil", climate="fixed_mild", weather=None,
         events=(), with_trace=True, **kw):
    return run_physical_episode(facility, controller, crop=crop, days=1, seed=0, climate=climate,
                                hourly_weather=weather or _weather(24.0, 60.0, 600.0),
                                scenario_events=tuple(events), with_trace=with_trace, **kw)


OUTAGE = (ScenarioEvent(40, "grid_outage", value=0.0, duration_steps=8),)


@pytest.fixture(scope="module")
def hot_conflict():
    # 고온·다습 + 냉방 장비 제거: 수온·습도·기온 위험이 겹친다(11 위험 상충, 12 가용성)
    return _run(weather=_weather(38.0, 85.0, 900.0), climate="fixed_hot",
                events=(ScenarioEvent(0, "remove_device", "heat_pump_cool"),))


@pytest.fixture(scope="module")
def outage_runs():
    return {"C": _run(events=OUTAGE), "C_off": _run(events=OUTAGE, with_trace=False),
            "A": _run("A", events=OUTAGE, with_trace=False)}


# ---------------------------------------------------------------------------
# 공통: 각 행에서 층 사이 기록이 맞는다
def _check_rows(result):
    rows = result.environment_trace
    ec = result.episode_config
    updated = sum(1 for r in rows if r["learning"].get("updated"))
    skipped = Counter(str(r["learning"].get("reason", "unknown")) for r in rows if not r["learning"].get("updated"))
    # 학습 집계 = 행 기록(미갱신 사유별)
    assert ec["learning_summary"]["updated"] == updated
    assert ec["learning_summary"]["skipped"] == dict(skipped)
    per_var = Counter(v for r in rows if r["learning"].get("updated") for v in r["learning"].get("updated_vars", ()))
    assert ec["learning_summary"].get("variable_updates", {}) == dict(per_var)
    # 판단 집계 = 행의 선택 근거 (A와 관측 불량 판단에는 안전 키가 없다)
    safety = [r["control"]["selection"].get("safety") or {} for r in rows]
    nonzero = Counter(k for sf in safety for k, v in (sf.get("key") or {}).items() if v)
    assert ec["decision_summary"]["safety_key_nonzero"] == dict(nonzero)
    assert ec["decision_summary"]["with_safety_reason"] == sum(1 for sf in safety if sf.get("reason"))
    assert ec["decision_summary"]["mode"] == dict(sorted(Counter(
        str(r["control"]["selection"].get("mode", "unknown")) for r in rows).items()))
    for r in rows:
        c = r["control"]
        assert set(c["requested"]) == set(c["allowed"]) == set(c["actual"])
        key = (c["selection"].get("safety") or {}).get("key")
        if key is not None:
            assert list(key) == list(SAFETY_KEY)
        # 실제 출력이 없는 장치가 있으면 그 전이는 학습하지 않는다(0으로 채우지 않음)
        if any(v is None for v in c["actual"].values()):
            assert not r["learning"].get("updated")
        if r["learning"].get("updated"):
            assert c["learning_input"] == r["learning"]["inputs"]
    # 에너지 집계 = 행 자원 합
    total = sum(float(r["resources"].get("unmet_load_kwh", 0.0)) for r in rows)
    assert result.metrics["unmet_load_kwh"] == pytest.approx(total, abs=1e-9)
    return rows


# ---------------------------------------------------------------------------
# 11·12: 위험 상충과 가용성
def test_conflicting_risks_flow_from_observation_to_reason_summary_and_safety(hot_conflict):
    rows = _check_rows(hot_conflict)
    reasons = [r["control"]["selection"]["safety"]["reason"] or "" for r in rows]
    assert any("복수 위험 충돌" in text for text in reasons)
    # 제거된 장치는 처음부터 명령하지 않고, 학습 모델에도 없다
    assert all(r["control"]["requested"].get("heat_pump_cool") in (None, 0.0) for r in rows)
    assert all("heat_pump_cool" not in name
               for coefs in hot_conflict.learned_coefficients.values() for name in coefs)
    # 위험이 남은 실행은 안전 통과가 아니고 절감도 인정되지 않는다
    m = hot_conflict.metrics
    assert m["safety_pass"] is False
    assert savings({"safety_pass": True, "total_load_kwh": 10.0}, m, "total_load_kwh") is None


# 12: 정전 → 제어기 현재 공급 → 환경 → 집계
def test_outage_reaches_the_controller_the_environment_and_the_totals(outage_runs):
    rows = _check_rows(outage_runs["C"])
    for r in rows:
        during = 40 <= r["episode_step"] - 1 < 48
        kinds = [e["kind"] for e in r["exogenous"]["events"]]
        assert ("grid_outage" in kinds) == during
        if during:
            assert r["resources"]["grid_import_kwh"] == 0.0
            energy = r["control"]["selection"]["energy"]
            assert energy.get("grid_import_kwh", 0.0) <= 1e-9          # 제어기 추정도 수입 0
    assert any(r["resources"]["grid_import_kwh"] > 0 for r in rows)


# 18: 기록 비활성 회귀 — 명령 결과·지표·학습이 같다
def test_trace_off_regression_on_the_outage_case(outage_runs):
    on, off = outage_runs["C"], outage_runs["C_off"]
    assert json.dumps(on.metrics, sort_keys=True, default=str) == json.dumps(off.metrics, sort_keys=True, default=str)
    assert on.learned_coefficients == off.learned_coefficients
    for key in ("learning_summary", "decision_summary", "rls_diagnostics"):
        assert on.episode_config[key] == off.episode_config[key]
    assert off.environment_trace is None and off.episode_config["forecast_records"] == []


# 14: EC — 센서 결측은 학습을 막고, 평가(실제 상태)는 결측이 아니다
def test_ec_sensor_dropout_blocks_learning_but_not_evaluation():
    result = _run(events=(ScenarioEvent(10, "sensor_dropout", "EC", duration_steps=8),))
    rows = _check_rows(result)
    blocked = [r for r in rows if not r["observation"]["valid_mask"].get("EC", True)]
    assert blocked
    assert all(not r["learning"].get("updated") for r in blocked[1:])   # 결측 관측이 들어간 전이
    assert any("ec_basis=" in r["observation"]["source"].get("EC", "") for r in rows)
    assert result.metrics["EC_missing_h"] == 0.0 and result.metrics["evaluation_complete"] is True


# 13: 재생에너지 — 몫 지표가 행 자원 합과 맞는다
def test_renewable_shares_match_the_row_resources():
    supply = EnergyConfig(pv_kwp=1.0, battery_capacity_wh=2000.0, battery_max_charge_w=800.0,
                          battery_max_discharge_w=800.0)
    result = _run(energy_config=supply)
    rows = _check_rows(result)
    s = lambda key: sum(float(r["resources"].get(key, 0.0)) for r in rows)  # noqa: E731
    renewable = s("pv_to_load_kwh") + s("battery_pv_to_load_kwh")
    assert renewable > 0
    assert result.metrics["renewable_load_share"] == pytest.approx(renewable / s("total_load_kwh"), rel=1e-9)
    assert result.metrics["kpi_renewable_share"] is not None


# 13: 연료 — 대표 탄소는 전기 + 난방 연료, 절감도 그 값으로
# 히트펌프만으로 모자라 보조 난방(경유)이 켜지는 추위
def test_heating_fuel_enters_the_representative_carbon():
    result = _run("A", facility="heated_rack", weather=_weather(-25.0, 60.0, 0.0), climate="fixed_cold")
    _check_rows(result)
    m = result.metrics
    assert m["co2e_heating_fuel_kg"] > 0
    assert m["co2e_total_kg"] == pytest.approx(m["co2e_electricity_kg"] + m["co2e_heating_fuel_kg"])
    base = dict(m, safety_pass=True)
    cand = dict(m, safety_pass=True, co2e_total_kg=m["co2e_total_kg"] * 0.5, carbon_kg=m["carbon_kg"])
    assert savings(base, cand, "co2e_total_kg") == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# 비교 키: 환경·작물·조건·시드가 같을 때만 짝짓고, 중복은 거부
def test_pairing_uses_the_whole_condition_and_refuses_duplicates(outage_runs):
    a, c = outage_runs["A"], outage_runs["C_off"]
    assert comparison_condition(a) == comparison_condition(c)
    rows = aggregate_physical_results([a, c])
    paired = next(r for r in rows if r["controller"] == "C")["paired_vs_A"]
    assert paired["energy_kwh_candidate_minus_A"]["mean"] == pytest.approx(
        c.metrics["energy_kwh"] - a.metrics["energy_kwh"])
    # 다른 작물(같은 시설·제어기·시드)은 다른 조건: A와 짝짓지 않는다
    other = _run("C", crop="lettuce", events=OUTAGE, with_trace=False)
    rows = aggregate_physical_results([a, c, other])
    lettuce = next(r for r in rows if r["controller"] == "C" and r["condition"]["crop"] == "lettuce")
    assert lettuce["paired_vs_A"] == {}
    # 같은 조건·제어기·시드의 중복 실행은 거부
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_physical_results([a, c, c])


def test_paired_seed_differences_refuse_duplicate_seeds():
    from hydroponic_env.metrics import paired_seed_differences
    with pytest.raises(ValueError):
        paired_seed_differences([{"seed": 0, "x": 1.0}, {"seed": 0, "x": 2.0}], [{"seed": 0, "x": 1.0}], "x")
    assert paired_seed_differences([{"seed": 0, "x": 1.0}], [{"seed": 0, "x": 3.0}, {"seed": 1, "x": 9.0}], "x") == {0: 2.0}


# ---------------------------------------------------------------------------
# seq 72 반려: 비교 키에 고정 설정·정책·외부 기상 구분. 기존 결과를 복제해 조건만 바꾼다.
from copy import deepcopy as _deepcopy  # noqa: E402
from dataclasses import replace as _replace  # noqa: E402

from netzero.experiment import paired_environment_comparison, summary_rows  # noqa: E402


def _variant(result, controller=None, seed=None, **config_changes):
    ec = _deepcopy(result.episode_config)
    for path, value in config_changes.items():
        node = ec
        *parents, leaf = path.split("__")
        for part in parents:
            node = node[part]
        node[leaf] = value
    return _replace(result, episode_config=ec, controller=controller or result.controller,
                    seed=result.seed if seed is None else seed)


def _legacy_like(result):
    # summary_rows는 레거시 표: 레거시 전용 지표 칸만 채워 복제한다(시뮬레이션 없음)
    # 안전 통과로 두어 절감 칸이 조건 일치 여부로만 갈리게 한다
    return _replace(result, metrics={**result.metrics, "pred_mae_wt_first_day": None,
                                     "pred_mae_wt_last_day": None, "adaptation_hours": None,
                                     "safety_pass": True})


def _paired(rows, controller="C"):
    return [r["paired_vs_A"] for r in rows if r["controller"] == controller]


@pytest.mark.parametrize("change", [
    {"config__energy__pv_kwp": 2.0},                                   # PV 유무
    {"config__energy__battery_capacity_wh": 5000.0},                    # 배터리
    {"config__energy__auxiliary_load_w": 300.0},                        # 보조부하
    {"config__energy__grid_import_limit_w": 400.0},                     # 한도
    {"run_options__hp_curve": "budget"},                                # 히트펌프 곡선
    {"run_options__sensor_stress": "dropout"},                          # 센서 조건
    {"run_info__evaluation_policy": {"minimum_rate": 0.9, "allowed_danger_h": 1.0, "unmet_scope": "all"}},
    {"weather_source": {"kind": "external", "sha256": "another month"}},  # 같은 site·일수, 다른 달
])
def test_a_and_d_differing_in_fixed_settings_are_not_paired(outage_runs, change):
    a, d = outage_runs["A"], _variant(outage_runs["C_off"], controller="D")
    assert _paired(aggregate_physical_results([a, d]), "D")[0]                 # 같은 조건: 짝
    d_changed = _variant(d, **change)
    assert comparison_condition(d_changed) != comparison_condition(a)
    assert _paired(aggregate_physical_results([a, d_changed]), "D") == [{}]   # 다른 조건: 짝 없음
    same = summary_rows([_legacy_like(a), _legacy_like(d)])
    changed = summary_rows([_legacy_like(a), _legacy_like(d_changed)])
    d_label = [r for r in same if r["controller"] != same[0]["controller"]][0]["controller"]
    assert next(r for r in same if r["controller"] == d_label)["energy_saving_%"] is not None
    assert next(r for r in changed if r["controller"] == d_label)["energy_saving_%"] is None


def test_synthetic_weather_replicates_stay_in_one_group(outage_runs):
    a0 = _variant(outage_runs["A"], weather_source={"kind": "synthetic", "climate": "x", "varies_with_seed": True})
    c0 = _variant(outage_runs["C_off"], weather_source=a0.episode_config["weather_source"])
    # 시드마다 날씨 타임라인이 달라도(합성) 같은 조건의 반복이다
    a1 = _variant(a0, seed=1, weather_timeline=[{"t": "other"}])
    c1 = _variant(c0, seed=1, weather_timeline=[{"t": "other"}])
    rows = aggregate_physical_results([a0, c0, a1, c1])
    c_row = next(r for r in rows if r["controller"] == "C")
    assert c_row["replicates"] == 2
    assert c_row["paired_vs_A"]["energy_kwh_candidate_minus_A"]["n"] == 2


def test_legacy_summary_and_environment_comparison_refuse_mixed_conditions(outage_runs):
    a, c = outage_runs["A"], outage_runs["C_off"]
    with pytest.raises(ValueError, match="duplicate"):
        summary_rows([_legacy_like(a), _legacy_like(a)])
    mixed = [c, _variant(c, seed=0, config__energy__pv_kwp=2.0)]
    with pytest.raises(ValueError, match="mixed conditions"):
        paired_environment_comparison([c], mixed)
    with pytest.raises(ValueError, match="crop, climate or days"):
        paired_environment_comparison([_replace(c, crop="lettuce")], [c])
    assert paired_environment_comparison([c], [c])          # 한 조건이면 그대로 비교


# ---------------------------------------------------------------------------
# seq 74 반려: 레거시 고장 이벤트 기록·조건 반영, 환경 비교의 전력망·고장 일치
from netzero.experiment import CONTROLLER_LABELS, Event, legacy_events_to_scenario, run_episode  # noqa: E402

FAULT = (Event(0, "remove", "vent_fan"),)


@pytest.fixture(scope="module")
def legacy_runs():
    kw = dict(crop="basil", days=1, seed=0)
    return {"A": run_episode("evaluation_greenhouse", "A", **kw),
            "A_fault": run_episode("evaluation_greenhouse", "A", events=FAULT, **kw),
            "D_fault": run_episode("evaluation_greenhouse", "D", events=FAULT, **kw),
            "C_fault": run_episode("evaluation_greenhouse", "C", events=FAULT, **kw)}


def test_cli_day_events_convert_once_to_scenario_steps():
    converted = legacy_events_to_scenario([Event.parse("degrade:fan:0.5@1"), Event.parse("remove:pump@2")])
    assert [(e.step, e.kind, e.target, e.value) for e in converted] == [
        (96, "degrade_device", "fan", 0.5), (192, "remove_device", "pump", 1.0)]


def test_legacy_runs_record_their_faults_in_the_condition(legacy_runs):
    a, a_fault, d_fault = legacy_runs["A"], legacy_runs["A_fault"], legacy_runs["D_fault"]
    assert a.episode_config["events"] == []
    assert a_fault.episode_config["events"] == [vars(e) for e in legacy_events_to_scenario(FAULT)]
    assert comparison_condition(a) != comparison_condition(d_fault)
    assert comparison_condition(a_fault) == comparison_condition(d_fault)
    label = lambda rows, r: next(x for x in rows if x["controller"] == CONTROLLER_LABELS["D"])  # noqa: E731
    # 고장 없는 A와 고장 있는 D는 짝이 아니다. 같은 고장끼리는 그대로 비교된다
    assert label(summary_rows([a, d_fault]), d_fault)["energy_saving_%"] is None
    assert label(summary_rows([a_fault, d_fault]), d_fault)["energy_saving_%"] is not None


def test_environment_comparison_requires_the_same_grid_and_faults(legacy_runs):
    legacy_c = legacy_runs["C_fault"]
    physical_c = run_physical_episode("evaluation_greenhouse", "C", crop="basil", days=1, seed=0, with_trace=False,
                                      scenario_events=tuple(legacy_events_to_scenario(FAULT)))
    assert paired_environment_comparison([legacy_c], [physical_c])          # 같은 고장·시각: 비교 유지
    no_fault = _variant(physical_c, events=[])
    with pytest.raises(ValueError, match="device faults"):
        paired_environment_comparison([legacy_c], [no_fault])
    later = _variant(physical_c, events=[dict(vars(e), step=e.step + 96) for e in legacy_events_to_scenario(FAULT)])
    with pytest.raises(ValueError, match="device faults"):
        paired_environment_comparison([legacy_c], [later])                  # 시간 불일치
    other_grid = _variant(physical_c, grid__grid_id="vn_annual_2024")
    with pytest.raises(ValueError, match="grid"):
        paired_environment_comparison([legacy_c], [other_grid])
    # 고장이 없는 단일 정상 조건도 그대로 비교
    normal_legacy = run_episode("evaluation_greenhouse", "C", crop="basil", days=1, seed=0)
    normal_physical = run_physical_episode("evaluation_greenhouse", "C", crop="basil", days=1, seed=0,
                                           with_trace=False)
    assert paired_environment_comparison([normal_legacy], [normal_physical])
