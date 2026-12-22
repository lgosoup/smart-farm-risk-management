"""10 운영·화면·평가 연결: 가짜 장비와 고정 관측으로 공통 판단·명령·피드백 경로를 확인하고,
결과마다 실행 환경·제어기·설정 출처·평가 정책·기준 커밋이 남는지 본다."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hydroponic_env.config import WeatherPoint, netzero_facility_for_interval
from hydroponic_env.contract import CommandOutcome, TransitionFeedback, validate_decision
from hydroponic_env.controller_adapters import (
    LegacyControllerAdapter,
    capabilities_from_facility,
    make_decision_context,
    observation_from_mapping,
    _forecast_signals,
    resolve_final_commands,
)
from hydroponic_env.contract import ForecastBundle, ForecastPoint
from netzero.controllers import Context, make_controller
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid

BASIL = get_crop_model("basil")
FIXED = {"water_temperature": 27.4, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.2, "pH": 5.8,
         "DO": 7.0, "RH": 65.0, "air_temperature": 22.0, "DLI": 5.0}
T0, T1 = "2023-07-01T12:00:00+09:00", "2023-07-01T12:15:00+09:00"


class FakeDevices:
    """Records the final command set; reports it back as the actual output. No physics."""

    def __init__(self, facility, failed=()):
        self.facility = facility
        caps = capabilities_from_facility(facility)
        devices = {k: (replace(c, available=False) if k in failed else c) for k, c in caps.devices.items()}
        self.capabilities = replace(caps, devices=devices)
        self.last = facility.idle_control()
        self.received = []

    def step(self, decision, context):
        validation = validate_decision(decision, context)
        assert validation.accepted, validation.issues
        applied = resolve_final_commands(self.last, validation, context.capabilities, self.facility, "fake")
        self.received.append(dict(applied))
        self.last = dict(applied)
        nxt = observation_from_mapping(FIXED, decision_id="fake:step-1", timestamp=T1, source="fixed")
        outcomes = {k: CommandOutcome(decision.commands.get(k), validation.commands.get(k), applied.get(k), c.unit)
                    for k, c in context.capabilities.devices.items()}
        return TransitionFeedback(context.decision_id, T0, T1, nxt, outcomes, {}, {}), applied


def _ctx_factory(_context):
    clim = SimpleNamespace(outdoor_temp=lambda h: 26.0, sun=lambda h: 0.0)
    return Context(t=0, climate=clim, grid=load_grid("kr_stylized"), time_h=12.0, step_h=0.25)


def _context(devices):
    obs = observation_from_mapping(FIXED, decision_id="fake:step-0", timestamp=T0, source="fixed")
    now = ForecastPoint(issued_at=T0, valid_time=T0, signals=_forecast_signals(WeatherPoint(timestamp=T0), None),
                        quality="fixed", source="test")
    return make_decision_context(observation=obs, capabilities=devices.capabilities,
                                 forecasts=ForecastBundle(current=now, records=()),
                                 facility_id="evaluation_greenhouse", decision_interval_seconds=900)


@pytest.mark.parametrize("label", ["A", "C", "D"])
def test_fixed_observation_through_the_common_contract_reaches_fake_devices(label):
    facility = netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15)
    devices = FakeDevices(facility, failed=("fuel_heater",))
    adapter = LegacyControllerAdapter(make_controller(label, facility, BASIL), context_factory=_ctx_factory)
    context = _context(devices)
    decision = adapter.decide(context)
    # the same controller called directly on the same input gives the same control
    twin = make_controller(label, facility, BASIL)
    twin.set_unavailable(["fuel_heater"]) if hasattr(twin, "set_unavailable") else None
    direct, _ = twin.decide(dict(FIXED), _ctx_factory(context))
    assert {k: c.value for k, c in decision.commands.items()} == {k: v for k, v in direct.items() if k != "fuel_heater"}
    assert "fuel_heater" not in decision.commands                         # failed device is never commanded
    feedback, applied = devices.step(decision, context)
    assert devices.received == [applied] and applied["fuel_heater"] == 0.0
    assert not facility.exclusive_conflicts(applied)
    adapter.observe(feedback)
    learning = adapter.last_learning
    assert learning["inputs"] == {k: applied[k] for k in learning["inputs"]}  # learns what actually ran
    if label in ("C", "D"):
        assert learning["updated"] is True


def test_results_say_which_environment_controller_settings_policy_and_commit():
    from netzero.experiment import run_episode, run_physical_episode
    from netzero.safety import SafetyPolicy

    phys = run_physical_episode("evaluation_greenhouse", "A", crop="basil", days=1, with_trace=False,
                                safety_policy=SafetyPolicy(minimum_rate=0.9))
    info = phys.episode_config["run_info"]
    assert info["environment"] == "physical" and info["operational_path"] is False
    assert info["controller"]["code"] == "A"
    assert info["evaluation_policy"] == {"minimum_rate": 0.9, "allowed_danger_h": 0.0, "unmet_scope": "all"}
    assert info["config_source"]["crop"]["source"] == "smartfarm/crop_profile/profiles/basil.json"
    assert info["config_source"]["improvement"]["applied"] is False
    commit = info["base_commit"]
    assert commit is None or len(commit["commit"]) == 40

    legacy = run_episode("evaluation_greenhouse", "D", crop="basil", days=1)
    linfo = legacy.episode_config["run_info"]
    assert linfo["environment"] == "legacy_virtual_farm"
    assert linfo["controller"]["code"] == "D" and linfo["controller"]["energy_cost_source"].startswith("rated")
    assert "no safety pass/fail" in linfo["evaluation_policy"]

    import netzero_app

    back = netzero_app.results_from_dicts([legacy.to_dict(with_series=False)])
    table = netzero_app.run_info_table(back)
    assert table.loc[0, "Environment"] == "legacy_virtual_farm"
    assert table.loc[0, "Operational path"] == "no (simulation)"
    assert table.loc[0, "Improvement state"].startswith("not applied")


def test_batch_rows_mark_shared_runs_and_keep_environments_apart(monkeypatch):
    import netzero.batch as batch

    weather = [WeatherPoint(timestamp=f"2023-01-0{1 + h // 24}T{h % 24:02d}:00:00+09:00",
                            solar_w_m2=500.0 if 9 <= h % 24 <= 15 else 0.0) for h in range(48)]
    monkeypatch.setattr(batch, "load_power", lambda site, directory: weather)
    calls = []

    def fake_episode(facility, controller, **kw):
        calls.append((controller, kw["energy_config"].pv_kwp, bool(kw["scenario_events"])))
        load = 10.0 if controller == "A" else 8.0
        info = {"environment": "physical", "controller": {"code": controller, "energy_cost_source": f"src-{controller}"},
                "config_source": {"crop": {"applied": True, "source": "smartfarm/crop_profile/profiles/basil.json"},
                                  "improvement": {"applied": False, "reason": "허용하지 않음"}},
                "base_commit": {"commit": f"c{len(calls)}", "tracked_changes": False}}
        return SimpleNamespace(metrics={"safety_pass": True, "total_load_kwh": load, "co2e_total_kg": load},
                               episode_config={"run_info": info})

    monkeypatch.setattr(batch, "run_physical_episode", fake_episode)
    rows = batch.group(("jeju", "basil", 1, "evaluation_greenhouse", 60, None))
    assert all(r["environment"] == "physical" for r in rows)
    normal = [r for r in rows if r["scenario"] in ("S1", "S2")]
    # S1 and S2 repeat the same runs: equal run_key, marked as shared
    s1 = {r["run_key"] for r in normal if r["scenario"] == "S1"}
    s2 = {r["run_key"] for r in normal if r["scenario"] == "S2"}
    assert s1 == s2 and all(r["shared_scenarios"] == "S1,S2" for r in normal)
    assert len({r["run_key"] for r in rows}) == len(set(calls))       # one key per distinct run
    assert all(r["safety_minimum_rate"] == 1.0 for r in rows)
    # the run's own record, not the row label: "ours" rows were made by D
    assert {r["controller_code"] for r in rows if r["label"].startswith("ours")} == {"D"}
    assert {r["controller_code"] for r in rows if r["label"].startswith("A")} == {"A"}
    assert all(r["crop_source"].endswith("basil.json") and r["improvement_applied"] is False for r in rows)
    assert all(r["energy_cost_source"] == f"src-{r['controller_code']}" for r in rows)
    assert len({r["base_commit"] for r in rows}) > 1                 # each run's own commit reading
    ours = [r for r in rows if r["label"].startswith("ours")]
    assert all(r["electricity_saving_pct"] == pytest.approx(20.0) for r in ours)


def test_base_commit_is_read_for_every_run(monkeypatch):
    import subprocess

    from netzero import run_info as ri

    answers = iter([("a" * 40, ""), ("a" * 40, " M netzero/x.py"), ("b" * 40, "")])
    state = {}

    def fake_run(args, **kw):
        if args[:2] == ["git", "rev-parse"]:
            state["pair"] = next(answers)
            out = state["pair"][0]
        else:
            out = state["pair"][1]
        return subprocess.CompletedProcess(args, 0, stdout=out + "\n", stderr="")

    monkeypatch.setattr(ri.subprocess, "run", fake_run)
    seen = [ri.base_commit() for _ in range(3)]
    assert seen == [{"commit": "a" * 40, "tracked_changes": False},
                    {"commit": "a" * 40, "tracked_changes": True},
                    {"commit": "b" * 40, "tracked_changes": False}]

    def fail(args, **kw):
        raise OSError("no git")

    monkeypatch.setattr(ri.subprocess, "run", fail)
    assert ri.base_commit() is None


def test_app_marks_results_without_a_record_as_unknown():
    import netzero_app
    from netzero.experiment import EpisodeResult

    old = EpisodeResult(facility="f", controller="D", controller_name="d", crop="basil", climate="c",
                        days=1, seed=0, metrics={})
    row = netzero_app.run_info_table([old]).iloc[0]
    assert row["Environment"] == "not recorded" and row["Improvement state"] == "not recorded"
    assert row["Operational path"] == "not recorded" and row["Base commit"] == "unknown"
