"""11 관측 위험과 예측 위험의 우선순위: 관측된 위험을 키우는 직접 작용을 먼저 거른다."""
from __future__ import annotations

import pytest

from netzero.controllers import SAFETY_KEY, make_controller
from netzero.tests.test_safety_alignment import BASIL, _Obs, _ctx, _greenhouse, _obs

NOON = dict(sun=300 / 800, time_h=12.0)
HEATERS = ("heat_pump_heat", "fuel_heater")


def _running(u, ids):
    return [d for d in ids if u.get(d, 0.0) > 0]


def _decide(label, obs, outdoor, ctrl=None, **ctx):
    ctrl = ctrl or make_controller(label, _greenhouse(), BASIL)
    u, info = ctrl.decide(obs, _ctx(outdoor=outdoor, **(ctx or NOON)))
    return ctrl, u, info


# ---------------------------------------------------------------------------
# 두 재현 사례 (a03e988: 히트펌프+경유 난방 / 냉방+환풍기가 선택됐다)
def test_hot_air_cold_water_does_not_heat():
    for label in ("C", "D"):
        _, u, info = _decide(label, _obs(air_temperature=37.0, water_temperature=21.0), 36.0)
        assert not _running(u, HEATERS), label
        assert info["safety"]["key"]["aggravated_observed_dangers"] == 0
        assert info["safety"]["stages"][0]["stage"] == "aggravated_observed_dangers"
        # 외기 36 °C < 기온 37 °C: 환풍기가 공기를 식히고 수온은 외기 쪽으로 올린다
        assert _running(u, ("vent_fan", "heat_pump_cool")), label
        assert info["safety"]["predicted"]["unaddressed"] == []


def test_cold_air_hot_water_does_not_cool_air():
    for label in ("C", "D"):
        _, u, info = _decide(label, _obs(air_temperature=11.0, water_temperature=29.0), 12.0)
        assert u["heat_pump_cool"] == 0, label
        # 외기 12 °C > 기온 11 °C: 환풍기는 공기를 데우는 방향이라 허용된다
        assert info["safety"]["predicted"]["aggravated"] == []


# ---------------------------------------------------------------------------
# 정상·경계
def test_normal_state_has_no_observed_terms():
    _, u, info = _decide("C", _obs(air_temperature=26.0, water_temperature=24.0), 22.0)
    key = info["safety"]["key"]
    assert tuple(key) == SAFETY_KEY
    assert key["aggravated_observed_dangers"] == key["aggravated_observed"] == 0
    assert key["uncertain_actions"] == 0


def test_air_on_the_bound_is_inside_so_heating_is_not_aggravation():
    ctrl, u, info = _decide("C", _obs(air_temperature=29.0, water_temperature=21.0), 20.0)
    assert info["safety"]["predicted"]["aggravated"] == []
    assert _running(u, HEATERS)          # 수온 하한 미달을 그대로 난방으로 다룬다


def test_fan_direction_follows_outdoor_minus_air():
    ctrl = make_controller("C", _greenhouse(), BASIL)
    readings = {"air": 37.0}
    assert ctrl._direct_signs({"vent_fan": 15.0}, "air", readings, 36.0) == [-1]
    assert ctrl._direct_signs({"vent_fan": 15.0}, "air", readings, 40.0) == [1]
    assert ctrl._direct_signs({"vent_fan": 15.0}, "air", {"air": None}, 36.0) == [0]


# ---------------------------------------------------------------------------
# 고장·반대 방향 동시 명령·위험 중첩·센서 무효
def test_air_devices_failed_hot_air_still_no_heating_and_reason_recorded():
    ctrl = make_controller("D", _greenhouse(), BASIL)
    ctrl.set_unavailable({"heat_pump_cool", "vent_fan"})
    _, u, info = _decide("D", _obs(air_temperature=37.0, water_temperature=21.0), 36.0, ctrl=ctrl)
    assert not _running(u, HEATERS)
    assert u["heat_pump_cool"] == 0 and u["vent_fan"] == 0
    # 대응할 장비가 없으면 관측 위험은 후보 사이에 차이를 만들지 않는다
    assert info["safety"]["predicted"]["unaddressed_dangers"] == []
    assert "air" in info["safety"]["predicted"]["unaddressed"]


def test_opposite_commands_on_the_same_state_count_as_aggravation():
    ctrl = make_controller("C", _greenhouse(), BASIL)
    obs = _obs(air_temperature=37.0, water_temperature=21.0)
    from netzero.criteria import readings_from_observation
    readings = readings_from_observation(obs)
    observed = ctrl.criteria.evaluate(readings, daylight=True)
    both = {"fuel_heater": 15.0, "heat_pump_cool": 15.0}
    acts = ctrl._observed_actions(both, readings, observed, True, 36.0)
    assert acts["aggravated"] == ["air"]
    assert not ctrl._pushes_toward(both, "air", 37.0, True, readings, 36.0)
    assert ctrl._pushes_toward({"heat_pump_cool": 15.0}, "air", 37.0, True, readings, 36.0)


def test_overlapping_risks_observed_danger_ranks_before_predicted_range():
    # 기온 위험(37 °C > 35)과 수온 하한 미달이 겹친다: 냉방은 수온을 더 낮추지만 관측 위험에
    # 대응하므로, 수온 이탈이 더 작은 '무대응' 후보보다 앞선다
    ctrl, u, info = _decide("C", _obs(air_temperature=37.0, water_temperature=21.0), 38.0)
    assert u["heat_pump_cool"] > 0
    assert u["vent_fan"] == 0            # 외기 38 °C: 환풍기는 공기를 데운다
    assert info["safety"]["key"]["predicted_dangers"] == 0
    assert "복수 위험 충돌" in info["safety"]["reason"]


def test_missing_air_reading_is_not_treated_as_safe():
    obs = _Obs(_obs(air_temperature=37.0, water_temperature=21.0), invalid=("air_temperature",))
    ctrl = make_controller("C", _greenhouse(), BASIL)
    from netzero.criteria import readings_from_observation
    readings = readings_from_observation(obs)
    observed = ctrl.criteria.evaluate(readings, daylight=True)
    acts = ctrl._observed_actions({"heat_pump_heat": 15.0}, readings, observed, True, 36.0)
    assert acts == {"aggravated": [], "uncertain": ["air"]}
    u, info = ctrl.decide(obs, _ctx(outdoor=36.0, **NOON))
    assert "air" in info["safety"]["uncertain"]["missing"]
    if _running(u, ("heat_pump_heat", "heat_pump_cool", "fuel_heater", "vent_fan")):
        assert "방향 불명" in info["safety"]["reason"]


# ---------------------------------------------------------------------------
# 동점 결정과 결정성
def test_selection_is_deterministic_and_independent_of_candidate_order():
    obs = _obs(air_temperature=11.0, water_temperature=29.0)
    first = _decide("C", obs, 12.0)[1]
    ctrl = make_controller("C", _greenhouse(), BASIL)
    original = ctrl.facility.candidates
    ctrl.facility.candidates = lambda *a, **k: list(reversed(original(*a, **k)))
    second = ctrl.decide(obs, _ctx(outdoor=12.0, **NOON))[0]
    assert first == second


# ---------------------------------------------------------------------------
# B 모니터 경로: 작물 퍼지 경보가 없으면 장비를 쓰지 않으므로 관측 위험을 키우지도 않는다
def test_b_monitor_path_idles_and_keeps_observed_safety():
    _, u, info = _decide("B", _obs(air_temperature=37.0, water_temperature=21.0), 36.0)
    if info["mode"] == "monitor":
        assert not _running(u, HEATERS + ("heat_pump_cool",))
        assert "air" in info["safety"]["observed_dangers"]
    else:
        assert not _running(u, HEATERS)


# ---------------------------------------------------------------------------
# seq 42 반려: 위험선 이탈 크기와 방향 불명 + 확인된 악화
def test_danger_deviation_is_measured_from_the_danger_line():
    from netzero.tests.test_safety_alignment import CRIT
    # 바질 수온 위험선 30 °C: 30.01은 0.01/30 만큼만 넘는다 (적정 상한 27 기준이면 3.01/5)
    assert CRIT.danger_excess("water_temperature", 30.01, True) == pytest.approx(0.01 / 30.0)
    assert CRIT.danger_excess("water_temperature", 29.9, True) == 0.0
    assert CRIT.danger_excess("air", 37.0, True) == pytest.approx(2.0 / (35.0 - 12.0))


def test_danger_count_first_then_size_past_the_line():
    from netzero.criteria import readings_from_observation
    ctrl = make_controller("C", _greenhouse(), BASIL)
    obs = _obs(water_temperature=29.0)
    readings = readings_from_observation(obs)
    observed = ctrl.criteria.evaluate(readings, daylight=True)

    def key(*waters, **over):
        states = [dict(obs, water_temperature=w, **over) for w in waters]
        return ctrl._safety_key(states, {}, readings, observed, True, 20.0)[0]

    i = SAFETY_KEY.index("danger_deviation")
    slightly, far = key(30.01), key(31.5)
    assert slightly[1] == far[1] == 1
    assert slightly[i] == pytest.approx(0.01 / 30.0, abs=1e-4)
    assert slightly < far
    # 크기 역전: 위험선을 조금 넘는 후보(30.01)는 범위 이탈이 작아도 위험선을 안 넘는 후보보다 뒤
    inside_line = key(29.99, EC=2.5)          # 수온 위험 없음, EC 범위 이탈은 더 큼
    assert inside_line[1] == 0 and inside_line < slightly
    assert inside_line[SAFETY_KEY.index("deviation")] > slightly[SAFETY_KEY.index("deviation")]


def test_unknown_direction_does_not_hide_a_confirmed_aggravation():
    from netzero.criteria import readings_from_observation
    ctrl = make_controller("C", _greenhouse(), BASIL)
    obs = _obs(air_temperature=37.0, water_temperature=21.0)
    readings = readings_from_observation(obs)
    observed = ctrl.criteria.evaluate(readings, daylight=True)
    both = {"fuel_heater": 15.0, "vent_fan": 15.0}
    acts = ctrl._observed_actions(both, readings, observed, True, None)     # 외기 불명
    assert acts == {"aggravated": ["air"], "uncertain": ["air"]}
    key, detail = ctrl._safety_key([obs], both, readings, observed, True, None)
    assert key[0] == 1 and key[-1] == 1
    fan_only = ctrl._safety_key([obs], {"vent_fan": 15.0}, readings, observed, True, None)[0]
    assert fan_only[0] == 0 and fan_only < key
