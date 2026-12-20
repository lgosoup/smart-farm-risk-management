"""06 예측 변수와 안전 판단 정렬: 제어기와 사후 안전 평가가 같은 기준을 쓴다."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hydroponic_env.config import netzero_facility_for_interval
from netzero.controllers import Context, OptimizerWeights, make_controller
from netzero.criteria import (
    Criteria,
    PREDICTION_ROLES,
    deviation,
    dli_outlook,
    local_hours_left,
    readings_from_observation,
)
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.safety import Safety

BASIL = get_crop_model("basil")
CRIT = Criteria.from_crop(BASIL)


class _Clim:
    def __init__(self, outdoor=20.0, sun=0.0):
        self.outdoor, self.sunv = outdoor, sun

    def outdoor_temp(self, t):
        return self.outdoor

    def sun(self, t):
        return self.sunv


class _Obs(dict):
    """Observation with a validity mask, like LegacyObservationView."""

    def __init__(self, values, invalid=()):
        super().__init__(values)
        self.valid_mask = {k: k not in invalid for k in values}


def _obs(**over):
    base = {"water_temperature": 24.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.2, "pH": 5.8,
            "DO": 7.0, "RH": 65.0, "air_temperature": 26.0, "DLI": 5.0}
    base.update(over)
    return base


def _ctx(outdoor=20.0, sun=0.0, time_h=0.0):
    return Context(t=0, climate=_Clim(outdoor, sun), grid=load_grid("kr_stylized"), time_h=time_h, step_h=0.25)


def _greenhouse():
    return netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15)


# ---------------------------------------------------------------------------
# 공통 기준
def test_controller_and_safety_share_one_set_of_bounds():
    safety = Safety(BASIL)
    assert safety.bounds == dict(CRIT.bounds)
    assert safety.limits == dict(CRIT.limits)
    ctrl = make_controller("D", _greenhouse(), BASIL)
    assert ctrl.criteria == CRIT
    # 수온 기준은 퍼지 안정 범위가 아니라 안전 평가와 같은 생육 범위
    assert CRIT.bounds["water_temperature"] == (22, 27)


def test_boundary_values_and_one_sided_bounds():
    assert deviation(27.0, (22, 27)) == 0 and deviation(27.01, (22, 27)) > 0
    assert deviation(100.0, (5, None)) == 0 and deviation(4.9, (5, None)) == pytest.approx(0.1)
    assert not CRIT.is_danger("water_temperature", 30.0) and CRIT.is_danger("water_temperature", 30.01)
    assert CRIT.is_danger("humidity", 85.0) and not CRIT.is_danger("humidity", 84.99)
    assert not CRIT.is_danger("do", 4.0) and CRIT.is_danger("do", 3.99)


def test_day_night_switch_changes_air_bounds():
    readings = readings_from_observation(_obs(air_temperature=20.0))
    day = CRIT.evaluate(readings, daylight=True)
    night = CRIT.evaluate(readings, daylight=False)
    assert "air" in day.outside and "air" not in night.outside     # 낮 24~29, 밤 18~24
    assert CRIT.evaluate(readings_from_observation(_obs(air_temperature=11.0)), daylight=False).dangers == {"air"}


def test_overlapping_danger_lines_count_once_in_danger_hours():
    readings = readings_from_observation(_obs(water_temperature=31.0, pH=4.5))
    assert CRIT.evaluate(readings, daylight=False).dangers == {"water_temperature", "pH"}
    safety = Safety(BASIL)
    state = SimpleNamespace(air_temperature_c=20.0, air_humidity_ratio_kg_kg=0.008, canopy_temperature_c=20.0,
                            dissolved_oxygen_mg_l=7.0, daily_dli_mol_m2=15.0)
    safety.step(state, {"water_temperature": 31.0, "pH": 4.5}, 101.325, False, False, 1.0)
    assert safety.active == {"water_temperature", "pH"}
    assert safety.today_danger_h == 1.0                       # two hazards, one hour


def test_missing_observation_is_uncertain_not_in_range():
    obs = _Obs(_obs(DO=1.0), invalid=("DO",))
    readings = readings_from_observation(obs)
    assert readings["do"] is None
    res = CRIT.evaluate(readings, daylight=False)
    assert "do" in res.missing and "do" not in res.outside
    ctrl = make_controller("C", _greenhouse(), BASIL)
    _, info = ctrl.decide(obs, _ctx())
    assert "do" in info["safety"]["uncertain"]["missing"]


def test_local_midnight_and_dli_outlook():
    assert local_hours_left("2023-01-01T23:30:00+09:00") == pytest.approx(0.5)
    assert local_hours_left("2023-01-02T00:00:00+09:00") == pytest.approx(24.0)
    assert local_hours_left("2023-01-01T15:00:00Z") == pytest.approx(9.0)    # UTC day, not KST
    with pytest.raises(ValueError):
        local_hours_left("2023-01-01T12:00:00")
    lo = CRIT.bounds["dli"][0]
    assert dli_outlook(lo, lo, 0.0, None) == "met"
    assert dli_outlook(lo - 3, lo, 2.0, 2.0) == "reachable"
    assert dli_outlook(lo - 3, lo, 1.0, 2.0) == "unreachable"
    assert dli_outlook(lo - 3, lo, 10.0, None) == "unknown"              # no light model: say so


def test_prediction_roles_are_explicit():
    assert {n for n, r in PREDICTION_ROLES.items() if r == "learned"} == {"water_temperature", "flow_ratio", "EC", "turbidity"}
    assert PREDICTION_ROLES["air"] == "direction_only" and PREDICTION_ROLES["humidity"] == "observed_only"
    ctrl = make_controller("C", _greenhouse(), BASIL)
    assert set(ctrl.model.models) == {"water_temperature", "flow_ratio", "EC", "turbidity"}   # RLS not forced on all


# ---------------------------------------------------------------------------
# 후보 선택
def test_safe_candidate_wins_even_when_expensive():
    # 수온 27.2 °C, 외기 26 °C(환기로는 못 식힘). 비용 가중을 아주 크게, 퍼지 범위 허용을 아주
    # 넓게 둬도 안전 기준이 먼저라 히트펌프 냉방(비싼 후보)이 이긴다. 수정 전 선택은 냉방 없이
    # 펌프만 켜서 27.17 °C로 상한 27을 넘는다고 예측했다.
    weights = OptimizerWeights(energy=1e6, range_tolerance=100.0)
    ctrl = make_controller("D", _greenhouse(), BASIL, weights=weights)
    obs = _obs(water_temperature=27.2)
    u, info = ctrl.decide(obs, _ctx(outdoor=26.0))
    assert u["heat_pump_cool"] > 0
    assert "water_temperature" not in info["safety"]["predicted"]["outside"]
    cheap = dict(u, heat_pump_cool=0.0, vent_fan=0.0)
    assert ctrl.facility.energy_wh(cheap) < ctrl.facility.energy_wh(u)
    assert ctrl.model.predict(obs, cheap, 26.0, 0.0)["water_temperature"] > 27.0   # 싼 후보는 위반


def test_all_candidates_violate_least_violation_and_reason():
    ctrl = make_controller("C", _greenhouse(), BASIL)
    u, info = ctrl.decide(_obs(water_temperature=36.0), _ctx(outdoor=34.0))
    assert info["safety"]["key"]["predicted_dangers"] == 1
    assert "모든 후보가 위험선" in info["safety"]["reason"]
    # 선택된 후보의 예측 수온이 다른 어떤 후보보다 높지 않다(위반 최소)
    chosen = info["pred_next"]["water_temperature"]
    for c in ctrl.facility.candidates(ctrl.needed_functions(_obs(water_temperature=36.0), False)):
        x = ctrl.model.predict(_obs(water_temperature=36.0), c, 34.0, 0.0)
        assert chosen <= x["water_temperature"] + 1e-9


def test_observed_air_violation_opens_air_devices_when_direction_is_known():
    ctrl = make_controller("C", _greenhouse(), BASIL)
    cold_night = _obs(air_temperature=15.0)          # 밤 하한 18 미만
    need = ctrl.needed_functions(cold_night, daylight=False)
    assert "air_temp_up" in need
    u, info = ctrl.decide(cold_night, _ctx(outdoor=5.0))
    assert "air" in info["safety"]["uncertain"]["not_predicted"]
    assert info["safety"]["key"]["unaddressed_observed"] == 0
    assert any(u[d] > 0 for d in ("heat_pump_heat", "fuel_heater"))


def test_d_precool_credit_cannot_override_the_water_limit():
    # 02에서 남긴 D의 수온 초과 위험: 예냉 가치 항이 커도 안전 순위가 먼저다
    weights = OptimizerWeights(energy=1e6, range_tolerance=100.0)
    ctrl = make_controller("D", _greenhouse(), BASIL, weights=weights)
    u, info = ctrl.decide(_obs(water_temperature=27.2), _ctx(outdoor=22.0, time_h=12.0))
    assert info["precool"]
    assert "water_temperature" not in info["safety"]["predicted"]["outside"]
    assert ctrl.facility.energy_wh(u) > ctrl.facility.energy_wh(ctrl.facility.idle_control())
    assert info["safety"]["dli"]["hours_left"] == pytest.approx(12.0)
