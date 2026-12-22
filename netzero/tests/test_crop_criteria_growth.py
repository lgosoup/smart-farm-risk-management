"""15 작물 기준과 생장 해석: 위험선 미정과 위험 0의 구분, 단측 범위, 낮밤, 결측과 부분일,
생장 대리지표의 변수별 사용처."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from netzero.criteria import Criteria
from netzero.experiment import growth_proxy_interpretation
from netzero.fuzzy import get_crop_model
from netzero.safety import Safety

LETTUCE = get_crop_model("lettuce")
BASIL = get_crop_model("basil")


def _state(air=20.0, humidity_ratio=0.008, canopy=20.0, do=8.0, dli=14.0):
    return SimpleNamespace(air_temperature_c=air, air_humidity_ratio_kg_kg=humidity_ratio,
                           canopy_temperature_c=canopy, dissolved_oxygen_mg_l=do, daily_dli_mol_m2=dli)


def _values(**over):
    v = {"water_temperature": 22.0, "pH": 5.8, "EC": 1.3, "flow_ratio": 1.0, "turbidity": 0.2}
    v.update(over)
    return v


def test_lettuce_has_no_danger_lines_and_reports_it_as_unevaluated():
    s = Safety(LETTUCE)
    for _ in range(4):
        s.step(_state(air=40.0), _values(water_temperature=35.0), 101.3, True, False, 0.25)
    m = s.metrics(0.0)
    assert m["danger_lines"] == ""
    assert m["danger_evaluated"] is False
    assert m["crop_danger_h"] is None                    # 미정: 0이 아니다
    assert m["safety_scope"].startswith("ranges only")
    assert "water_temperature" in m["danger_lines_missing"].split("|")
    assert m["safety_pass"] is False                     # 범위 이탈은 그대로 판정
    assert Criteria.from_crop(LETTUCE).limits == {}      # 근거 없는 위험선을 만들지 않음


def test_basil_danger_lines_and_zero_danger_are_distinct():
    s = Safety(BASIL)
    s.step(_state(air=26.0), _values(water_temperature=24.0), 101.3, True, False, 0.25)
    m = s.metrics(0.0)
    assert m["danger_evaluated"] is True
    assert m["crop_danger_h"] == 0.0
    assert {"water_temperature", "humidity", "wet", "do", "pH", "dli"} <= set(m["danger_lines"].split("|"))
    s.step(_state(air=26.0), _values(water_temperature=31.0), 101.3, True, False, 0.25)
    assert s.metrics(0.0)["crop_danger_h"] == pytest.approx(0.25)


def test_one_sided_bounds_stay_one_sided():
    crit = Criteria.from_crop(LETTUCE)
    assert crit.bounds["air_day"] == (None, 24)
    assert crit.bounds["water_temperature"] == (None, 24)
    assert crit.bounds["do"] == (4, None)
    low = crit.evaluate({"air": -5.0, "water_temperature": 5.0}, daylight=True, names=("air", "water_temperature"))
    assert low.outside == frozenset()                    # 하한이 없으니 낮은 값은 이탈이 아님


def test_day_and_night_air_bounds():
    crit = Criteria.from_crop(LETTUCE)
    assert "air" in crit.evaluate({"air": 20.0}, daylight=False, names=("air",)).outside   # 밤 상한 18
    assert "air" not in crit.evaluate({"air": 20.0}, daylight=True, names=("air",)).outside
    s = Safety(LETTUCE)
    s.step(_state(air=20.0), _values(), 101.3, False, False, 1.0)
    s.step(_state(air=20.0), _values(), 101.3, True, False, 1.0)
    m = s.metrics(0.0)
    assert m["air_night_outside_h"] == 1.0 and m["air_day_outside_h"] == 0.0


def test_missing_value_is_unknown_not_in_range():
    s = Safety(LETTUCE)
    s.step(_state(), _values(EC=math.nan), 101.3, True, False, 1.0)
    m = s.metrics(0.0)
    assert m["EC_missing_h"] == 1.0
    assert m["EC_hours"] == 0.0
    assert m["numeric_in_range_rate"] == 0.0             # 결측 시간은 '범위 안'으로 세지 않음


def test_partial_day_dli_is_not_judged():
    s = Safety(LETTUCE)
    s.step(_state(), _values(), 101.3, True, False, 6.0)
    s.close_day(3.0, complete=False)                      # 6시간만 있었던 날
    m = s.metrics(0.0)
    assert m["dli_unjudged_days"] == 1
    assert m["dli_hours"] == 0


def test_diagnostics_without_a_criterion_do_not_fail_lettuce():
    s = Safety(LETTUCE)
    for _ in range(8):   # 잎 젖음(VPD 0) 8시간, 습도 100 %
        s.step(_state(air=20.0, humidity_ratio=0.0147, canopy=20.0), _values(), 101.3, True, False, 1.0)
    m = s.metrics(0.0)
    assert m["diag_leaf_wet_longest_h"] == 8.0
    assert m["diag_humidity_max_pct"] > 99
    assert "wet" not in m["crop_hazards"] and "humidity" not in m["crop_hazards"]


def test_growth_proxy_interpretation_lists_uses_and_gaps():
    from netzero.experiment import CropConfig, ParameterValue
    for crop in (LETTUCE, BASIL):
        config = CropConfig(crop_id=crop.crop, cultivar=crop.crop, growth_stage="u",
                            target_ranges=dict(crop.optimal_ranges),
                            parameters={"gas_exchange": ParameterValue(1.0, "1", "literature", "x")})
        g = growth_proxy_interpretation(config, crop)
        assert set(g["stress_variables"]) == {"water_temperature", "pH", "EC"}
        assert set(g["targets_without_growth_effect"]) == {"flow_ratio", "turbidity"}
        assert {"air_day", "air_night", "humidity", "do", "dli"} <= set(g["criteria_not_in_growth"])
        assert g["parameters"]["gas_exchange"]["quality"] == "literature"
        ec = g["stress_variables"]["EC"]
        assert ec["source"].startswith("fuzzy") and ec["criteria_bounds"] is not None


def test_controller_reports_missing_danger_lines():
    from netzero.controllers import make_controller
    from netzero.tests.test_safety_alignment import _ctx, _greenhouse, _obs
    ctrl = make_controller("C", _greenhouse(), LETTUCE)
    _, info = ctrl.decide(_obs(water_temperature=30.0), _ctx(outdoor=30.0))
    assert info["safety"]["danger_lines"] == []
    assert info["safety"]["key"]["predicted_dangers"] == 0     # 위험선 미정 → 0으로 셈(기록으로 구분)


# ---------------------------------------------------------------------------
# seq 56 반려: 필요한 평가값 결측 = 평가 불완전 → 통과·절감 불인정
def _normal_day(s, ec=1.3, hours=24, daylight_hours=12):
    for h in range(hours):
        day = h < daylight_hours   # 습도 약 62 %(낮 20 °C / 밤 16 °C)
        s.step(_state(air=20.0 if day else 16.0, humidity_ratio=0.009 if day else 0.007, canopy=21.0),
               _values(EC=ec), 101.3, h < daylight_hours, False, 1.0)
    s.close_day(14.0, complete=True)


def test_normal_fixed_state_passes_and_is_complete():
    s = Safety(LETTUCE)
    _normal_day(s)
    m = s.metrics(0.0)
    assert m["evaluation_complete"] is True and m["evaluation_missing"] == ""
    assert m["safety_pass"] is True, m["safety_failures"]


def test_ec_missing_only_is_incomplete_not_a_pass():
    from netzero.batch import savings
    s = Safety(LETTUCE)
    _normal_day(s, ec=math.nan)
    m = s.metrics(0.0)
    assert m["EC_missing_h"] == 24 and m["EC_hours"] == 0 and m["EC_rate"] is None
    assert m["evaluation_complete"] is False and m["evaluation_missing"] == "EC"
    assert m["safety_pass"] is False and "evaluation_incomplete" in m["safety_failures"]
    base = {"safety_pass": True, "co2e_total_kg": 10.0}
    assert savings(base, dict(m, co2e_total_kg=5.0), "co2e_total_kg") is None


def test_undefined_lines_partial_day_and_inactive_day_night_are_not_incomplete():
    s = Safety(LETTUCE)                                   # 위험선 없음
    for h in range(6):                                    # 밤만 6시간(낮 기준은 비활성), 부분일
        s.step(_state(air=16.0, humidity_ratio=0.007, canopy=17.0), _values(), 101.3, False, False, 1.0)
    s.close_day(0.0, complete=False)
    m = s.metrics(0.0)
    assert m["evaluation_complete"] is True
    assert m["air_day_hours"] == 0 and m["dli_unjudged_days"] == 1
    assert m["crop_danger_h"] is None


def test_missing_breaks_the_longest_outside_run():
    s = Safety(LETTUCE)
    for ec in (2.0, 2.0, math.nan, 2.0):                  # 이탈 2 h, 결측 1 h, 이탈 1 h
        s.step(_state(), _values(EC=ec), 101.3, True, False, 1.0)
    m = s.metrics(0.0)
    assert m["EC_longest_h"] == 2.0
    assert m["EC_outside_h"] == 3.0 and m["EC_missing_h"] == 1.0


def test_result_rows_have_the_same_columns_with_or_without_missing_values():
    a, b, empty = Safety(BASIL), Safety(BASIL), Safety(BASIL)
    _normal_day(a)
    _normal_day(b, ec=math.nan)
    empty.step(_state(), _values(), 101.3, True, False, 1.0)
    keys = set(a.metrics(0.0))
    assert keys == set(b.metrics(0.0)) == set(empty.metrics(0.0))
    for name in a.bounds:
        assert {name + "_missing_h", name + "_longest_h", name + "_rate"} <= keys
    assert {"diag_leaf_wet_longest_h", "diag_humidity_max_pct", "evaluation_missing"} <= keys
