# test_regressions.py
"""오늘 감사에서 고친 버그들의 회귀 테스트."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from config import load_config
from explain import build_evidence_packet
from fuzzify import fuzzify_inputs, load_default_config
from inference import infer
from main import run_assessment
from membership import trap, tri
from rules import build_rules


STABLE = {"water_temperature": 12.5, "pH": 6.5, "flow_ratio": 1.0, "EC": 0.12, "turbidity": 0.3}


def _infer(**overrides):
    cfg = load_default_config()
    x = dict(STABLE)
    x.update(overrides)
    m = fuzzify_inputs(x, cfg, ec_mode="water")
    return m, infer(m, cfg)


# ---------- membership: 숄더 끝점 ----------

def test_trap_left_and_right_shoulder_endpoints_are_full_membership():
    assert trap(0.0, 0.0, 0.35, 0.45, 0.0) == 1.0   # 유량 정체 at FR=0
    assert trap(88.0, 95.0, 100.0, 100.0, 100.0) == 1.0  # 습도 100%
    assert tri(0.0, 0.0, 1.0, 0.0) == 1.0
    assert tri(0.0, 1.0, 1.0, 1.0) == 1.0
    # 일반 모양은 그대로
    assert trap(1.0, 2.0, 3.0, 4.0, 1.0) == 0.0
    assert trap(1.0, 2.0, 3.0, 4.0, 1.5) == pytest.approx(0.5)
    assert tri(1.0, 2.0, 3.0, 3.0) == 0.0


@pytest.mark.parametrize(
    "overrides, var, label",
    [
        ({"flow_ratio": 0.0}, "flow_ratio", "Stagnant / Danger"),
        ({"pH": 0.0}, "pH", "Strongly Acidic / Danger"),
        ({"EC": 0.0}, "EC", "Very Low"),
        ({"turbidity": 0.0}, "turbidity", "Clear / Stable"),
        ({"water_temperature": -5.0}, "water_temperature", "Very Low"),
    ],
)
def test_range_endpoint_values_get_extreme_set(overrides, var, label):
    m, _ = _infer(**overrides)
    assert m[var][label] == 1.0


def test_flow_zero_is_danger_not_fallback():
    # 펌프 완전 정지(FR=0.0)가 아무 규칙도 발화하지 않아 50점 '경계'로 나오던 버그
    _, (score, label, _, _, fired) = _infer(flow_ratio=0.0)
    assert label == "Danger"
    assert any(r["rule_id"] == "R3" for r in fired)


def test_ph_zero_is_danger_not_fallback():
    _, (score, label, _, _, fired) = _infer(pH=0.0)
    assert label == "Danger"
    assert fired


# ---------- R10/R11 이중 계산 ----------

def test_r10_r11_identical_rules_do_not_double_count_into_r12():
    _, (_, _, _, _, fired) = _infer(water_temperature=16.0, flow_ratio=0.85)
    ids = {r["rule_id"] for r in fired}
    assert {"R10", "R11"} <= ids
    assert "R12" not in ids


def test_r12_still_promotes_on_two_distinct_warning_rules():
    # 수온 고온(R16 경고) + 유량 매우낮음(R17 경고) — 서로 다른 경고 규칙 2개
    _, (_, label, _, _, fired) = _infer(water_temperature=20.0, flow_ratio=0.45)
    assert "R12" in {r["rule_id"] for r in fired}
    assert label == "Danger"


def test_r12_stub_premise_is_not_turbidity():
    cfg = load_default_config()
    m = fuzzify_inputs(dict(STABLE, turbidity=1.5), cfg, ec_mode="water")
    assert m["turbidity"]["Slightly Turbid / Watch"] > 0.9
    assert build_rules(cfg)["R12"].evaluate(m) == 0.0


# ---------- explain: 시계열 플래그 이름 ----------

def test_timeseries_recommendations_match_current_flag_names():
    pkt = build_evidence_packet(
        raw_inputs={},
        memberships={},
        risk_score=50.0,
        risk_label="주의",
        score_membership={},
        fired_rules=[],
        timestamp="t",
        top_n=5,
        aggregated_label_peaks={},
        timeseries_flags=[
            "TS_PERSIST_water_temperature_HIGH",
            "TS_TREND_water_temperature_UP",
            "TS_TREND_flow_ratio_DOWN",
            "TS_RECOVERY_FAIL_flow_ratio",
        ],
        integrity_flags={},
        recent_risk_labels=[],
        alert_policy=None,
    )
    notes = " ".join(pkt["recommendations"]["scenario_notes"])
    assert "persisted" in notes
    assert "trending upward" in notes
    assert "Flow ratio is trending downward" in notes
    assert "Flow recovery" in notes


# ---------- config: 잘못된 override ----------

def test_bad_membership_override_is_ignored(tmp_path):
    state = {"overrides": {"memberships": {"pH": {"안정(최적)": [6.0, 6.5]}, "flow_ratio": {"안정": [1.1, 1.0, 1.05, 1.2]}}}}
    sp = tmp_path / "state.json"
    sp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    cfg = load_config(state_path=str(sp))
    m = fuzzify_inputs(dict(STABLE), cfg, ec_mode="water")  # ValueError가 나면 안 된다
    assert m["pH"]["Optimal"] == 1.0
    shapes = {s.label: s.points for s in cfg["variables"]["flow_ratio"].shapes}
    assert shapes["Stable"] == (0.9, 1.0, 1.05, 1.1)


# ---------- ec_mode: 패킷 ↔ 최적화 일치 ----------

def test_packet_records_effective_ec_mode(tmp_path, monkeypatch):
    import config

    crop = tmp_path / "crop.json"
    crop.write_text(json.dumps({"crop": "x", "ec_mode": "hydro"}), encoding="utf-8")
    monkeypatch.setattr(config, "CROP_CONFIG_PATH", str(crop))
    pkt = run_assessment(dict(STABLE, EC=1.5), ec_mode="water", history_inputs=[], recent_risk_labels=[], save_history=False)
    assert pkt["ec_mode"] == "hydro"


def test_optimizer_uses_packet_ec_mode(monkeypatch):
    import control.optimizer as opt

    seen = []
    real = opt.calculate_over_control_penalty

    def spy(current_inputs, control, config, ec_mode):
        seen.append(ec_mode)
        return real(current_inputs, control, config, ec_mode)

    monkeypatch.setattr(opt, "calculate_over_control_penalty", spy)
    inputs = dict(STABLE, flow_ratio=0.0, air_temperature=22.0, humidity=55.0)
    pkt = run_assessment(inputs, ec_mode="hydro", history_inputs=[], recent_risk_labels=[], save_history=False)
    cfg = {
        "assessment_context": {"history_inputs": [], "recent_risk_labels": []},
        "control_history_path": "__nonexistent__.jsonl",
        "circulation_pump_minutes_candidates": [0, 5],
        "nutrient_pump_ml_candidates": [0],
        "aeration_minutes_candidates": [0],
        "cooler_minutes_candidates": [0],
        "fan_minutes_candidates": [0],
    }
    opt.optimize_control(inputs, pkt, ec_mode="water", config=cfg)
    assert seen and set(seen) == {"hydro"}


# ---------- run_control_optimizer: 상대 경로 ----------

def test_run_control_optimizer_resolves_bare_input_name_to_data_dir():
    import run_control_optimizer as rco

    assert rco.resolve_path("inputs.json") == (rco.DATA_DIR / "inputs.json").resolve()


# ---------- improvement ----------

def test_vision_reward_root_points_at_project_root():
    from improvement import reward

    assert (reward._ROOT_DIR / "smartfarm").is_dir()
    assert (reward._ROOT_DIR / "fuzzyLogic").is_dir()


def test_llm_gate_falls_back_without_gpu_or_transformers(monkeypatch):
    from improvement import llm_gate

    monkeypatch.setattr(llm_gate, "_llm_runtime_available", lambda: False)
    out = llm_gate.llm_gate(current_packet={}, recent_packets=[], action={"action_type": "rule_weight"})
    assert out["decision"] in {"APPROVE", "HOLD"}


def test_llm_gate_module_does_not_import_torch():
    import importlib

    sys.modules.pop("improvement.llm_gate", None)
    had_torch = "torch" in sys.modules
    importlib.import_module("improvement.llm_gate")
    if not had_torch:
        assert "torch" not in sys.modules


def test_membership_delta_cap_is_cumulative():
    from improvement.apply_action import apply_action_to_state
    from improvement.types import Action

    cfg = load_default_config()
    base = load_default_config()
    state = {"overrides": {"memberships": {}, "rule_weights": {}}}
    act = Action(
        action_id="M_WT_OPT_P1_UP",
        action_type="membership_points",
        var_key="water_temperature",
        shape_label="Optimal",
        point_index=1,
        delta=0.2,
    )
    results = [apply_action_to_state(cfg=cfg, state=state, action=act, base_cfg=base) for _ in range(10)]
    pts = state["overrides"]["memberships"]["water_temperature"]["Optimal"]
    cap = cfg["improvement"]["membership_delta_cap"]["water_temperature"]
    assert pts[1] <= 12.0 + cap + 1e-9
    assert results[-1]["ok"] is False


def test_reward_uses_only_packets_after_action(tmp_path):
    from improvement.run_cycle import run_improvement_cycle

    now = datetime.now().astimezone()
    applied = now - timedelta(minutes=10)

    def pkt(ts, action_key):
        return {"inputs": {"timestamp": ts.isoformat(timespec="seconds")}, "action_key": action_key, "risk": {"risk_score": 30.0}}

    # 적용 전에는 경보만, 적용 후에는 정상(+경보 10%)만
    rows = [pkt(applied - timedelta(minutes=i + 1), "위험") for i in range(20)]
    rows += [pkt(applied + timedelta(minutes=1), "위험")]
    rows += [pkt(applied + timedelta(minutes=i + 2), "안정") for i in range(9)]
    hp = tmp_path / "packets.jsonl"
    hp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    sp = tmp_path / "state.json"
    state = {
        "overrides": {"memberships": {}, "rule_weights": {}},
        "bandit": {"algo": "ucb1", "c": 0.35, "actions": {}},
        "pending": {"action_id": "W_R6_UP", "applied_at": applied.isoformat(timespec="seconds")},
    }
    sp.write_text(json.dumps(state), encoding="utf-8")

    out = run_improvement_cycle(
        state_path=str(sp),
        history_packets_path=str(hp),
        use_llm_gate=False,
        vision_capture_dir=str(tmp_path / "no_vision"),
    )
    assert out["reward_updated"]
    # 적용 후 10개 중 경보 1개 → alarm_rate 0.1 (목표 범위 안)
    assert out["reward_details"]["alarm_rate"] == pytest.approx(0.1)


def test_strong_warning_rule_not_diluted_by_boundary_rules():
    """수온 경계 + 유량 경계(R10 경고 1.0)가 R22/R25 경계 규칙과 평균돼 '주의'로 내려가면 안 된다."""
    from fuzzify import fuzzify_inputs, load_default_config
    from inference import infer

    cfg = load_default_config()
    inputs = {"water_temperature": 16.0, "pH": 6.5, "flow_ratio": 0.85, "EC": 0.12, "turbidity": 0.5}
    _, label, *_ = infer(fuzzify_inputs(inputs, cfg, ec_mode="water"), cfg)
    assert label in {"Warning", "Danger"}


def _improvement_files(tmp_path, applied, rows):
    hp = tmp_path / "packets.jsonl"
    hp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    sp = tmp_path / "state.json"
    state = {
        "overrides": {"memberships": {}, "rule_weights": {}},
        "bandit": {"algo": "ucb1", "c": 0.35, "actions": {}},
        "pending": {"action_id": "W_R6_UP", "applied_at": applied.isoformat(timespec="seconds")},
    }
    sp.write_text(json.dumps(state), encoding="utf-8")
    return hp, sp


def test_no_packet_after_the_change_gives_no_reward_and_no_new_change(tmp_path):
    """08: 변경 뒤 새 관측이 없으면 이전 패킷으로 보상을 주지 않고, 다른 변경도 쌓지 않는다."""
    from improvement.run_cycle import run_improvement_cycle

    applied = datetime.now().astimezone() - timedelta(minutes=1)
    rows = [{"inputs": {"timestamp": (applied - timedelta(minutes=i + 1)).isoformat(timespec="seconds")},
             "action_key": "Danger", "risk": {"risk_score": 80.0}} for i in range(20)]
    hp, sp = _improvement_files(tmp_path, applied, rows)
    out = run_improvement_cycle(state_path=str(sp), history_packets_path=str(hp), use_llm_gate=False,
                                vision_capture_dir=str(tmp_path / "no_vision"))
    assert out["reward_updated"] is False and out["decision"] == "HOLD"
    assert out["change"] == {"ok": False} and out["selected_action"] is None
    saved = json.loads(sp.read_text(encoding="utf-8"))
    assert saved["pending"]["action_id"] == "W_R6_UP"                  # still waiting for its evaluation
    assert saved["bandit"]["actions"] == {}                             # no reward recorded
    assert saved["overrides"] == {"memberships": {}, "rule_weights": {}}


def test_vision_image_older_than_the_change_is_not_used(tmp_path):
    import os

    from improvement.reward import compute_reward

    captures = tmp_path / "captures"
    captures.mkdir()
    image = captures / f"{datetime.now():%Y%m%d}.jpg"
    image.write_bytes(b"not read: older than the change")
    old = (datetime.now() - timedelta(hours=2)).timestamp()
    os.utime(image, (old, old))
    applied = datetime.now().astimezone() - timedelta(minutes=30)
    packets = [{"action_key": "Stable", "risk": {"risk_score": 20.0}}] * 10
    reward, details = compute_reward(recent_packets=packets, vision_capture_dir=str(captures),
                                     not_before=applied.isoformat(timespec="seconds"))
    assert details["source"] == "heuristic"
    # fewer alarms is a proxy, not growth
    assert details["growth_evidence"] is False and "not a growth measure" in details["basis"]


def test_packet_in_the_same_second_as_the_change_is_not_used_until_a_later_one_arrives(tmp_path):
    """08 seq31: 적용과 같은 초의 패킷은 적용 전일 수 있다. 그것만 있으면 대기, 다음 초 패킷만 보상."""
    from improvement.run_cycle import run_improvement_cycle

    applied = (datetime.now().astimezone() - timedelta(minutes=5)).replace(microsecond=0)

    def pkt(ts, key, risk):
        return {"inputs": {"timestamp": ts.isoformat(timespec="seconds")}, "action_key": key,
                "risk": {"risk_score": risk}}

    before = [pkt(applied - timedelta(seconds=i + 1), "Danger", 80.0) for i in range(10)]
    same_second = [pkt(applied, "Danger", 80.0)]
    hp, sp = _improvement_files(tmp_path, applied, before + same_second)
    kw = dict(state_path=str(sp), history_packets_path=str(hp), use_llm_gate=False,
              vision_capture_dir=str(tmp_path / "no_vision"))
    out = run_improvement_cycle(**kw)
    assert out["reward_updated"] is False and out["decision"] == "HOLD"
    assert json.loads(sp.read_text(encoding="utf-8"))["pending"]["action_id"] == "W_R6_UP"

    later = [pkt(applied + timedelta(seconds=1 + i), "Stable", 20.0) for i in range(9)] + \
            [pkt(applied + timedelta(seconds=10), "Danger", 20.0)]
    with hp.open("a", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in later) + "\n")
    out = run_improvement_cycle(**kw)
    assert out["reward_updated"] is True
    # only the 10 later packets: 1 alarm in 10 (the same-second alarm is not counted)
    assert out["reward_details"]["n_packets"] == 10
    assert out["reward_details"]["alarm_rate"] == pytest.approx(0.1)


def test_vision_image_in_the_same_second_as_the_change_is_not_used(tmp_path, monkeypatch):
    import os

    from improvement.reward import _import_vision

    compute_vision_reward = _import_vision()
    import smartfarm.vision.plant_health_analyzer as analyzer

    # the image is not analysed here: any image that passes the time check scores 0.5
    monkeypatch.setattr(analyzer, "compute_plant_health_score", lambda path, d: (0.5, {}))
    captures = tmp_path / "captures"
    captures.mkdir()
    image = captures / f"{datetime.now():%Y%m%d}.jpg"
    image.write_bytes(b"not read: same second as the change")
    applied = datetime.now().astimezone().replace(microsecond=0) - timedelta(minutes=1)
    same = applied.timestamp() + 0.7                       # later within the same second
    os.utime(image, (same, same))
    assert compute_vision_reward(str(captures), not_before=applied.timestamp()) is None
    later = applied.timestamp() + 1.0                      # the next second: after the change
    os.utime(image, (later, later))
    assert compute_vision_reward(str(captures), not_before=applied.timestamp())[1]["source"] == "vision"
