"""14 센서 EC와 EC25 정렬: 원시 센서(용액 온도 기준)와 25 °C 환산값을 구분하고, 제어·학습에는
관측 수온과 공개 계수로 환산한 EC25를 써서 평가 기준과 맞춘다."""
from __future__ import annotations

from dataclasses import replace

import pytest

from hydroponic_env.config import CropConfig, WeatherPoint, config_from_netzero_facility
from hydroponic_env.contract import ObservationFrame, SignalObservation
from hydroponic_env.controller_adapters import (
    ec25_signal,
    legacy_observation_values,
    observation_from_mapping,
    observation_from_physical,
)
from hydroponic_env.environment import HydroponicEnvironment
from netzero.criteria import Criteria, readings_from_observation
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model

LETTUCE = get_crop_model("lettuce")
ALPHA = 0.019


def _env(water_c, *, alpha=ALPHA, basis="solution_temperature", **sensor):
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"), sensor_bias=False)
    cfg = replace(cfg, sensor_noise_sd={}, sensor_noise_relative={}, sensor_ec_basis=basis,
                  reservoir=replace(cfg.reservoir, ec_temperature_coefficient_per_c=alpha),
                  initial_water_temperature_c=water_c, initial_auxiliary_sensors={"EC": 1.15, "pH": 5.8},
                  **sensor)
    env = HydroponicEnvironment(cfg)
    obs, _ = env.reset(seed=0, weather=WeatherPoint(timestamp="2023-07-01T12:00:00+09:00"))
    return env, legacy_observation_values(observation_from_physical(obs, decision_id="d", timestamp="2023-07-01T12:00:00+09:00"))


def test_only_water_temperature_changes_ec25_stays():
    for water in (18.0, 22.0, 28.0):
        env, view = _env(water)
        assert env.state.ec25_mS_cm == pytest.approx(1.15)
        assert view["EC_raw"] == pytest.approx(1.15 * (1 + ALPHA * (water - 25)))
        assert view["EC"] == pytest.approx(1.15)
        assert view.valid_mask["EC"] and view.valid_mask["EC_raw"]


def test_lettuce_lower_bound_case_from_the_review():
    _, view = _env(22.0)
    assert view["EC_raw"] == pytest.approx(1.08445)
    crit = Criteria.from_crop(LETTUCE)
    raw_side = crit.evaluate({"EC": view["EC_raw"]}, daylight=True, names=("EC",))
    ours = crit.evaluate(readings_from_observation(view), daylight=True, names=("EC",))
    assert "EC" in raw_side.outside              # 원시값으로 보면 하한 1.15 미만
    assert "EC" not in ours.outside              # EC25 = 1.15: 경계 위(이탈 0)


def test_temperature_sensor_error_uses_the_observed_temperature_not_the_truth():
    env, view = _env(22.0, sensor_bias={"water_temperature": 1.0})
    observed_t = view["water_temperature"]
    assert observed_t == pytest.approx(23.0)
    assert view["EC"] == pytest.approx(view["EC_raw"] / (1 + ALPHA * (observed_t - 25)))
    assert view["EC"] != pytest.approx(env.state.ec25_mS_cm, abs=1e-6)     # 내부 상태 누출 없음


def test_missing_water_temperature_makes_ec25_invalid():
    _, view = _env(22.0, sensor_dropout_probability={"water_temperature": 1.0})
    assert not view.valid_mask.get("water_temperature", False)
    assert view.valid_mask["EC_raw"]
    assert not view.valid_mask["EC"]
    assert readings_from_observation(view)["EC"] is None      # 평가·제어에서 '결측'


def test_coefficient_zero_keeps_the_raw_value():
    _, view = _env(18.0, alpha=0.0)
    assert view["EC"] == pytest.approx(view["EC_raw"]) == pytest.approx(1.15)


def test_sensor_that_already_compensates_is_not_converted_twice():
    _, view = _env(18.0, basis="ec25")
    assert "EC_raw" not in view.valid_mask
    assert view["EC"] == pytest.approx(1.15)


def test_unknown_basis_is_refused():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    with pytest.raises(ValueError):
        replace(cfg, sensor_ec_basis="whatever")


def test_legacy_path_without_a_basis_tag_is_unchanged():
    frame = observation_from_mapping({"EC": 1.08, "water_temperature": 22.0}, decision_id="d",
                                     timestamp="2023-07-01T12:00:00+09:00", source="virtual_farm")
    assert ec25_signal(frame) is None
    view = legacy_observation_values(frame)
    assert view["EC"] == pytest.approx(1.08)
    assert "EC_raw" not in view.valid_mask


def test_direct_frame_conversion_and_invalid_raw():
    tag = "simulated_sensor;ec_basis=solution_temperature;ec_alpha=0.02"
    frame = ObservationFrame("d", "2023-07-01T12:00:00+09:00", {
        "EC": SignalObservation(1.0, "mS/cm", False, 900.0, 0.01, tag),
        "water_temperature": SignalObservation(20.0, "Cel", True, 0.0, 0.1, "simulated_sensor"),
    })
    ec = ec25_signal(frame)
    assert ec.value == pytest.approx(1.0 / 0.9)
    assert not ec.valid and ec.age_seconds == 900.0
    assert ec.uncertainty == pytest.approx(0.01 / 0.9)


def test_growth_stress_uses_ec25():
    # 작물 EC 범위 [1.1, 1.2], EC25 1.15, 수온 18 °C: 원시값(1.07)이면 하한 아래지만 생장식은 EC25로 본다
    env, _ = _env(18.0)
    crop = CropConfig(crop_id="lettuce", cultivar="t", growth_stage="t", target_ranges={"EC": (1.1, 1.2)})
    env.config = replace(env.config, crop=crop)
    env.state.water_temperature_c = 18.0
    result = env.step({}, weather=WeatherPoint(outdoor_temperature_c=18.0, timestamp="2023-07-01T12:15:00+09:00"))
    assert env.state.stress_dose.get("EC", 0.0) == 0.0
    assert result.observation.values["EC"] < 1.1


def test_real_path_initial_and_next_observation_and_evaluation_use_ec25(monkeypatch):
    """run_physical_episode: 결정(초기·매 단계 관측)과 학습(다음 관측)이 EC25를 받고,
    평가(crop_state)는 내부 EC25를 쓴다. 기록에 원시값과 환산값이 함께 남는다."""
    from netzero import controllers, experiment
    seen = {"decide": [], "observe": []}
    original_decide = controllers.FuzzyOptimizer.decide
    original_observe = controllers.Controller.observe

    def decide(self, obs, ctx):
        seen["decide"].append((obs.get("EC"), obs.get("EC_raw"), obs.get("water_temperature"),
                               obs.valid_mask.get("EC")))
        return original_decide(self, obs, ctx)

    def observe(self, obs, control, ctx, obs_next):
        seen["observe"].append((obs_next.get("EC"), obs_next.get("EC_raw"), obs_next.get("water_temperature")))
        return original_observe(self, obs, control, ctx, obs_next)

    monkeypatch.setattr(controllers.FuzzyOptimizer, "decide", decide)
    monkeypatch.setattr(controllers.Controller, "observe", observe)
    result = experiment.run_physical_episode("evaluation_greenhouse", "C", crop="lettuce", days=1, seed=0,
                                             with_trace=True)
    alpha = 0.019
    for ec, raw, water, _ in seen["decide"][:5] + seen["decide"][-3:]:
        assert ec == pytest.approx(raw / (1 + alpha * (water - 25)), rel=1e-9)
    for ec, raw, water in seen["observe"][:5]:
        assert ec == pytest.approx(raw / (1 + alpha * (water - 25)), rel=1e-9)
    # 평가 기록: 환경 관측은 원시 센서값과 그 기준·계수를 함께 남긴다(제어 쪽 EC25는 위에서 확인)
    row = result.environment_trace[0]["observation"]
    assert "ec_basis=solution_temperature" in row["source"]["EC"]
    assert result.metrics["temperature_only_states"] is not None


# ---------------------------------------------------------------------------
# seq 52 반려
def test_state_support_marks_an_ec25_sensor_over_fixed_ec_as_fixed():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    assert not cfg.reservoir.ion_ec_factor_mS_cm_per_g_l            # 고정 EC25
    assert cfg.state_support()["EC_sensor"] == "temperature_only"
    assert replace(cfg, sensor_ec_basis="ec25").state_support()["EC_sensor"] == "fixed"


def _frame(tag, ec=1.0, water=20.0):
    return ObservationFrame("d", "2023-07-01T12:00:00+09:00", {
        "EC": SignalObservation(ec, "mS/cm", True, 0.0, 0.01, tag),
        "water_temperature": SignalObservation(water, "Cel", True, 0.0, 0.1, "simulated_sensor"),
    })


@pytest.mark.parametrize("tag", [
    "simulated_sensor;ec_basis=solution_temperature",                  # 계수 누락
    "simulated_sensor;ec_basis=solution_temperature;ec_alpha=nan",
    "simulated_sensor;ec_basis=solution_temperature;ec_alpha=inf",
    "simulated_sensor;ec_basis=solution_temperature;ec_alpha=-0.01",
    "simulated_sensor;ec_basis=solution_temperature;ec_alpha=abc",
    "simulated_sensor;ec_basis=ec20;ec_alpha=0.019",                   # 미지 기준
])
def test_bad_or_unknown_tags_make_ec_invalid_not_compensated(tag):
    ec = ec25_signal(_frame(tag))
    assert ec is not None and not ec.valid
    view = legacy_observation_values(_frame(tag))
    assert not view.valid_mask["EC"]
    assert readings_from_observation(view)["EC"] is None


def test_derived_signal_is_not_converted_again():
    first = ec25_signal(_frame("simulated_sensor;ec_basis=solution_temperature;ec_alpha=0.02"))
    assert "ec_basis=solution_temperature" not in first.source
    again = ObservationFrame("d", "2023-07-01T12:00:00+09:00", {
        "EC": first, "water_temperature": SignalObservation(20.0, "Cel", True, 0.0, 0.1, "simulated_sensor")})
    assert ec25_signal(again) is None
    assert legacy_observation_values(again)["EC"] == pytest.approx(first.value)


def test_reservoir_coefficient_must_be_finite_and_non_negative():
    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    for bad in (float("nan"), float("inf"), -0.01):
        with pytest.raises(ValueError):
            replace(cfg.reservoir, ec_temperature_coefficient_per_c=bad)
