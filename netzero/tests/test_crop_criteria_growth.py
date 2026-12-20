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
                            parameters={"rue_g_per_mj": ParameterValue(2.5, "g/MJ", "assumed", "x")})
        g = growth_proxy_interpretation(config, crop)
        assert set(g["stress_variables"]) == {"water_temperature", "pH", "EC"}
        assert set(g["targets_without_growth_effect"]) == {"flow_ratio", "turbidity"}
        assert {"air_day", "air_night", "humidity", "do", "dli"} <= set(g["criteria_not_in_growth"])
        assert g["parameters"]["rue_g_per_mj"]["quality"] == "assumed"
        ec = g["stress_variables"]["EC"]
        assert ec["source"].startswith("fuzzy") and ec["criteria_bounds"] is not None


def test_controller_reports_missing_danger_lines():
    from netzero.controllers import make_controller
    from netzero.tests.test_safety_alignment import _ctx, _greenhouse, _obs
    ctrl = make_controller("C", _greenhouse(), LETTUCE)
    _, info = ctrl.decide(_obs(water_temperature=30.0), _ctx(outdoor=30.0))
    assert info["safety"]["danger_lines"] == []
    assert info["safety"]["key"]["predicted_dangers"] == 0     # 위험선 미정 → 0으로 셈(기록으로 구분)
