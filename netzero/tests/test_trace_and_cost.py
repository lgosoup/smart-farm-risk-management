"""18 기록과 계산 비용: 기록 유무의 명령·지표·학습 동일성, 복사 호출 수, 켠 경우 선택 이유와
요청·허용·실제 출력의 구분, 집계 진단, 예보 직렬화."""
from __future__ import annotations

import copy as copy_module
import json
import sys

import pytest

from hydroponic_env import controller_adapters, environment
from netzero.experiment import run_physical_episode


def _run(with_trace, controller="C", **kw):
    return run_physical_episode("evaluation_greenhouse", controller, crop="basil", days=1, seed=4,
                                with_trace=with_trace, **kw)


@pytest.fixture
def recorded(monkeypatch):
    """Commands per step (as the controller adapter issued them) and environment deep copies."""
    seen = {"commands": [], "deepcopy": 0, "deepcopy_all": 0}
    decide = controller_adapters.LegacyControllerAdapter.decide

    def recording(self, context):
        decision = decide(self, context)
        seen["commands"].append({k: (c.mode, c.value) for k, c in sorted(decision.commands.items())})
        return decision

    real = copy_module.deepcopy
    depth = [0]

    def counting(obj, *a, **k):
        # top-level calls only (deepcopy recurses through the same module name)
        if depth[0] == 0:
            seen["deepcopy_all"] += 1
            if sys._getframe(1).f_globals.get("__name__") == "hydroponic_env.environment":
                seen["deepcopy"] += 1
        depth[0] += 1
        try:
            return real(obj, *a, **k)
        finally:
            depth[0] -= 1

    monkeypatch.setattr(controller_adapters.LegacyControllerAdapter, "decide", recording)
    monkeypatch.setattr(environment.copy, "deepcopy", counting)
    return seen


def _learning(result):
    ec = result.episode_config
    return json.dumps({"coef": result.learned_coefficients, "summary": ec["learning_summary"],
                       "rls": ec["rls_diagnostics"], "decisions": ec["decision_summary"]},
                      sort_keys=True, default=str)


def test_trace_on_and_off_give_identical_commands_metrics_and_learning(recorded):
    _run(False)                      # 설정 해석 캐시를 채운다(첫 실행만 복사가 더 있음)
    recorded["commands"].clear()
    recorded["deepcopy"] = recorded["deepcopy_all"] = 0
    on = _run(True)
    on_commands, on_copies, on_all = list(recorded["commands"]), recorded["deepcopy"], recorded["deepcopy_all"]
    recorded["commands"].clear()
    recorded["deepcopy"] = recorded["deepcopy_all"] = 0
    off = _run(False)
    steps = len(on.environment_trace)
    assert recorded["commands"] == on_commands and len(on_commands) == steps
    assert json.dumps(on.metrics, sort_keys=True, default=str) == json.dumps(off.metrics, sort_keys=True, default=str)
    assert on.series == off.series
    assert _learning(on) == _learning(off)
    # 켠 경우: 환경이 기록할 때 한 단계 한 번만 깊은 복사(가져올 때는 얕은 복사), 끈 경우 0
    assert on_copies == steps
    assert recorded["deepcopy"] == 0
    assert on_all - recorded["deepcopy_all"] == steps     # 기록 외의 복사는 켜고 끔에 무관
    assert off.environment_trace is None


def test_trace_keeps_requested_allowed_actual_and_the_selection_reasons():
    result = _run(True)
    rows = result.environment_trace
    control = rows[0]["control"]
    assert set(control) == {"requested", "allowed", "actual", "reasons", "learning_input", "selection",
                            "controller_observation"}
    assert set(control["requested"]) == set(control["allowed"]) == set(control["actual"])
    selection = rows[0]["control"]["selection"]
    assert selection["mode"] == "optimize"
    assert {"key", "stages", "tie_break", "reason"} <= set(selection["safety"])
    # 구동기 지연: 요청과 실제 평균 출력이 다른 단계가 있다(둘을 따로 남겨야 보인다)
    assert any(abs((row["control"]["requested"][d] or 0.0) - (row["control"]["actual"][d] or 0.0)) > 1e-9
               for row in rows for d in row["control"]["requested"])
    # 행마다 별도 객체(얕은 복사로 붙인 키가 환경 기록을 바꾸지 않음)
    assert rows[0] is not rows[1] and "control" in rows[1]


def test_environment_trace_is_not_changed_by_the_keys_the_experiment_adds():
    from hydroponic_env.config import WeatherPoint
    from hydroponic_env.environment import HydroponicEnvironment
    from hydroponic_env.config import EnvironmentConfig
    env = HydroponicEnvironment(EnvironmentConfig(facility_id="t", default_weather=WeatherPoint()))
    env.reset(seed=0)
    env.step({})
    row = env.latest_evaluation_record(deep=False)
    row["control"] = {"x": 1}
    assert "control" not in env.trace[-1]
    assert env.latest_evaluation_record(deep=True) == env.trace[-1]


def test_light_aggregates_are_kept_without_the_trace():
    off = _run(False)
    ec = off.episode_config
    summary = ec["decision_summary"]
    steps = 24 * 60 // ec["decision_interval_minutes"]
    assert summary["decisions"] == steps and sum(summary["mode"].values()) == steps
    assert set(summary["safety_key_nonzero"]) <= {
        "aggravated_observed_dangers", "predicted_dangers", "danger_deviation", "aggravated_observed",
        "crop_range_missed", "predicted_outside", "deviation", "learned_deviation", "unaddressed_observed", "uncertain_actions"}
    rls = ec["rls_diagnostics"]
    assert {"water_temperature", "EC", "_transitions"} <= set(rls)
    assert "guard_rejected" in rls["EC"]
    assert _run(False, controller="A").episode_config["rls_diagnostics"] is None


def test_forecast_records_are_summarised_when_the_trace_is_off():
    on, off, again = _run(True), _run(False), _run(False)
    full = on.episode_config["forecast_records"]
    brief = off.episode_config["forecast_records_summary"]
    assert isinstance(full, list) and len(full) > 0
    assert off.episode_config["forecast_records"] == []          # 꺼도 목록 타입 유지
    assert brief["omitted"] is True and brief["count"] == len(full)
    assert on.episode_config["forecast_records_summary"]["omitted"] is False
    assert brief["sha256"] == again.episode_config["forecast_records_summary"]["sha256"] \
        == on.episode_config["forecast_records_summary"]["sha256"]
    assert off.episode_config["weather_timeline"] == on.episode_config["weather_timeline"]
    size_off = len(json.dumps(off.episode_config, default=str))
    size_on = len(json.dumps(on.episode_config, default=str))
    assert size_off < 0.2 * size_on
    # 공개 키와 순서 유지
    assert list(off.to_dict(with_series=False)) == [
        "facility", "controller", "controller_name", "crop", "climate", "days", "seed", "metrics",
        "learned_coefficients", "runtime_sec", "environment", "episode_config"]


# ---------------------------------------------------------------------------
# seq 68 반려: learning_input은 실제로 학습한 값(구동기 지연·미갱신 반영)
def test_learning_input_is_what_the_model_learned_not_the_merged_command():
    result = _run(True)
    rows = result.environment_trace
    checked_lag = False
    for row in rows:
        learning, control = row["learning"], row["control"]
        if learning.get("updated"):
            assert control["learning_input"] == learning["inputs"]
            for device, value in control["learning_input"].items():
                req = control["requested"].get(device)
                if req is not None and abs(req - value) > 1e-9:
                    checked_lag = True      # 지연 때 요청(병합 지령)과 다르다
        else:
            assert control["learning_input"] is None
    assert checked_lag


def test_learning_input_is_none_when_the_transition_was_not_learned():
    from netzero.experiment import _control_record
    rec = _control_record({}, {"updated": False, "reason": "실제 출력 없음", "inputs": {"fan": 1.0}}, {}, {})
    assert rec["learning_input"] is None
    rec = _control_record({}, {"updated": True, "inputs": {"fan": 0.4}}, {}, {})
    assert rec["learning_input"] == {"fan": 0.4}
