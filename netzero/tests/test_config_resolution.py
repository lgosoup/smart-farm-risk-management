"""01 설정 출처 계약: 기본값 → 명시한 작물 → 명시적으로 허용한 개선값.

임시 작물 두 개와 가짜 개선 상태로 다음을 확인한다.
- netzero는 운영 파일(data/crop_config.json, data/improvement_state.json)을 읽지 않는다(기본 격리).
- 개선 상태는 명시적으로 넘길 때만 반영되고 출처가 기록된다.
- 연속 실행 사이에 설정이 새지 않는다.
- 잘못된 키는 적용되지 않고 이유가 기록된다.
- 같은 작물·개선 입력이면 운영 load_config와 netzero가 같은 소속함수·가중치를 만든다.
"""
from __future__ import annotations

import copy
import json

import pytest

from netzero.fuzzy import CropModel, get_crop_model
import config as fz  # fuzzyLogic/config.py (netzero.fuzzy가 sys.path에 넣는다)


def _profile(name: str, stable_wt, r6: float, ec_mode: str = "hydro") -> dict:
    return {
        "crop": name,
        "crop_ko": name,
        "cultivation_mode": ec_mode,
        "fuzzy_params": {
            "water_temperature": {"안정(최적)": stable_wt},
            "EC_hydro": {"안정": [1.0, 1.2, 1.6, 1.8]},
        },
        "rule_weights": {"R6_high_temp_low_flow": r6, "R7": 1.1},
        "control_targets": {"target_water_temp": 20.0, "ec_mode": ec_mode},
        "improvement_limits": {"water_temperature": 0.5},
    }


FAKE_IMPROVEMENT = {
    "version": 1,
    "overrides": {
        "memberships": {"pH": {"안정(최적)": [5.9, 6.1, 6.4, 6.6]}},
        "rule_weights": {"R8": 0.7},
    },
    "bandit": {"actions": {}},
}


def _stable(cfg, var="water_temperature"):
    return next(s.points for s in cfg["variables"][var].shapes if s.label in ("Optimal", "Stable", "Clear / Stable"))


@pytest.fixture
def profiles(tmp_path):
    d = tmp_path / "profiles"
    d.mkdir()
    (d / "crop_a.json").write_text(json.dumps(_profile("crop_a", [18.0, 19.0, 22.0, 23.0], 1.3)), encoding="utf-8")
    (d / "crop_b.json").write_text(json.dumps(_profile("crop_b", [24.0, 25.0, 28.0, 29.0], 0.9)), encoding="utf-8")
    return d


@pytest.fixture
def poisoned_runtime(tmp_path, monkeypatch):
    """운영 파일 위치를 눈에 띄는 값으로 채운다. netzero가 읽으면 테스트가 깨진다."""
    crop_cfg = tmp_path / "crop_config.json"
    state = tmp_path / "improvement_state.json"
    crop_cfg.write_text(json.dumps({
        "crop": "poison", "ec_mode": "water",
        "overrides": {"memberships": {"water_temperature": {"안정(최적)": [1.0, 2.0, 3.0, 4.0]}},
                      "rule_weights": {"R6": 9.0}},
    }), encoding="utf-8")
    state.write_text(json.dumps({"overrides": {"rule_weights": {"R8": 9.0}}}), encoding="utf-8")
    monkeypatch.setattr(fz, "CROP_CONFIG_PATH", str(crop_cfg))
    monkeypatch.setattr(fz, "DEFAULT_STATE_PATH", str(state))
    return crop_cfg, state


def test_default_isolation_ignores_runtime_files(profiles, poisoned_runtime):
    m = CropModel("crop_a", profiles)
    assert _stable(m.cfg) == (18.0, 19.0, 22.0, 23.0)
    assert m.cfg["rule_weights"]["R6"] == 1.3          # 작물 가중치는 반영(이름 → R6)
    assert m.cfg["rule_weights"]["R8"] == 1.0          # 운영 개선 상태(9.0)는 미반영
    assert m.cfg["_crop_loaded"] == "crop_a"
    assert m.ec_mode == "hydro"
    default, crop, imp = m.provenance["layers"]
    assert default["applied"] and crop["applied"] and crop["source"].endswith("crop_a.json")
    assert not imp["applied"] and "허용하지 않음" in imp["reason"]
    # 운영 경로는 같은 파일을 읽는다(대조용)
    op = fz.load_config()
    assert op["rule_weights"]["R6"] == 9.0 and op["rule_weights"]["R8"] == 9.0


def test_explicit_improvement_is_applied_with_source(profiles, poisoned_runtime):
    m = CropModel("crop_a", profiles, improvement=FAKE_IMPROVEMENT, improvement_source="fake_state")
    assert _stable(m.cfg, "pH") == (5.9, 6.1, 6.4, 6.6)
    assert m.cfg["rule_weights"]["R8"] == 0.7
    assert _stable(m.cfg) == (18.0, 19.0, 22.0, 23.0)   # 작물 층은 유지
    imp = m.provenance["layers"][2]
    assert imp == {"layer": "improvement", "applied": True, "source": "fake_state", "ignored": []}


def test_improvement_overrides_crop_layer_in_fixed_order():
    crop = fz.crop_layer_from_profile(_profile("crop_a", [18.0, 19.0, 22.0, 23.0], 1.3))
    imp = {"overrides": {"memberships": {"water_temperature": {"안정(최적)": [17.0, 18.0, 21.0, 22.0]}},
                         "rule_weights": {"R6": 0.5}}}
    cfg = fz.resolve_config(crop, imp, allow_improvement=True)
    assert _stable(cfg) == (17.0, 18.0, 21.0, 22.0)
    assert cfg["rule_weights"]["R6"] == 0.5
    assert cfg["_provenance"]["order"] == ["default", "crop", "improvement"]
    # 허용하지 않으면 넘겨도 적용되지 않는다
    off = fz.resolve_config(crop, imp)
    assert off["rule_weights"]["R6"] == 1.3
    assert off["_provenance"]["layers"][2]["reason"] == "허용하지 않음"


def test_consecutive_runs_do_not_leak(profiles, poisoned_runtime):
    baseline_default = copy.deepcopy(fz.default_config())
    a1 = CropModel("crop_a", profiles)
    a_imp = CropModel("crop_a", profiles, improvement=FAKE_IMPROVEMENT)
    b = CropModel("crop_b", profiles)
    a2 = CropModel("crop_a", profiles)

    assert _stable(b.cfg) == (24.0, 25.0, 28.0, 29.0) and b.cfg["rule_weights"]["R6"] == 0.9
    assert b.cfg["rule_weights"]["R8"] == 1.0 and _stable(b.cfg, "pH") == _stable(baseline_default, "pH")
    assert _stable(a2.cfg) == _stable(a1.cfg) and a2.cfg["rule_weights"] == a1.cfg["rule_weights"]
    assert _stable(a2.cfg, "pH") == _stable(a1.cfg, "pH") != _stable(a_imp.cfg, "pH")
    assert fz.default_config()["rule_weights"] == baseline_default["rule_weights"]
    # 넘긴 개선 상태 dict도 바뀌지 않는다
    assert FAKE_IMPROVEMENT["overrides"]["rule_weights"] == {"R8": 0.7}
    # 같은 상태로 평가하면 같은 결과
    x = {"water_temperature": 30.0, "pH": 6.0, "EC": 1.4, "flow_ratio": 0.4, "turbidity": 1.0}
    assert a1.evaluate(x) == a2.evaluate(x)


def test_cached_crop_model_ignores_runtime_files(poisoned_runtime):
    get_crop_model.cache_clear()
    try:
        m = get_crop_model("basil")
        assert m.cfg["rule_weights"]["R6"] == 1.2           # basil 프로필 값
        assert m.cfg["rule_weights"]["R8"] == 1.0
        assert not m.provenance["layers"][2]["applied"]
    finally:
        get_crop_model.cache_clear()


def test_invalid_keys_are_ignored_and_recorded():
    crop = {
        "crop": "crop_x",
        "overrides": {
            "memberships": {
                "water_temp": {"안정(최적)": [1, 2, 3, 4]},                    # 알 수 없는 변수
                "pH": {"없는라벨": [1, 2, 3], "안정(최적)": [6.0, 6.3, 6.7]},  # 라벨 없음, 점 개수 오류
                "turbidity": {"안정(최적)": [5.0, 1.0, 0.5, 0.0]},             # 순서 오류(있으면)
            },
            "rule_weights": {"R99": 2.0, "R6": "high", "R7": 1.4},
            "extra": {},
        },
    }
    cfg = fz.resolve_config(crop)
    default = fz.default_config()
    assert _stable(cfg, "pH") == _stable(default, "pH")
    assert cfg["rule_weights"]["R6"] == default["rule_weights"]["R6"]
    assert cfg["rule_weights"]["R7"] == 1.4
    assert "R99" not in cfg["rule_weights"]
    ignored = cfg["_provenance"]["layers"][1]["ignored"]
    for needle in ("memberships.water_temp: 알 수 없는 변수",
                   "memberships.pH.없는라벨: 알 수 없는 소속함수",
                   "memberships.pH.안정(최적): 점 개수·순서·형식 오류",
                   "rule_weights.R99: 알 수 없는 규칙",
                   "rule_weights.R6: 유한한 숫자가 아님",
                   "extra: 알 수 없는 항목"):
        assert needle in ignored, (needle, ignored)


def test_saved_korean_label_is_applied_and_not_recorded_as_ignored():
    pts = [5.8, 6.1, 6.4, 6.6]
    cfg = fz.resolve_config({"crop": "crop_x", "overrides": {"memberships": {"pH": {"안정(최적)": pts}}}})
    assert _stable(cfg, "pH") == tuple(pts)
    assert cfg["_provenance"]["layers"][1]["ignored"] == []


@pytest.mark.parametrize("bad", [False, True, float("nan"), float("inf"), float("-inf")])
def test_bool_and_nonfinite_are_rejected_and_record_matches_applied(bad):
    """기록한 '무시'와 실제 적용 결과가 같아야 한다(예: R6=false가 0.0으로 적용되면 안 됨)."""
    default = fz.default_config()
    trap = list(next(s.points for s in default["variables"]["pH"].shapes if s.label == "Optimal"))
    # 순서 검사는 통과하는 자리에 둔다(이전 코드에서는 False→0.0, -inf 등이 그대로 적용됐다)
    pts = trap[:3] + [bad] if bad == float("inf") else [bad] + trap[1:]
    layer = {"crop": "crop_x",
             "overrides": {"memberships": {"pH": {"안정(최적)": pts}},
                           "rule_weights": {"R6": bad, "R7": 1.4}}}
    for cfg in (fz.resolve_config(layer),
                fz.resolve_config(None, {"overrides": layer["overrides"]}, allow_improvement=True)):
        ignored = [l for l in cfg["_provenance"]["layers"] if l.get("applied") and "ignored" in l][0]["ignored"]
        assert "rule_weights.R6: 유한한 숫자가 아님" in ignored
        assert "memberships.pH.안정(최적): 점 개수·순서·형식 오류" in ignored
        assert cfg["rule_weights"]["R6"] == default["rule_weights"]["R6"]   # 실제로도 적용 안 됨
        assert cfg["rule_weights"]["R7"] == 1.4                               # 정상 값은 적용
        assert _stable(cfg, "pH") == _stable(default, "pH")


def test_reused_input_dicts_are_not_shared():
    layer = fz.crop_layer_from_profile(_profile("crop_a", [18.0, 19.0, 22.0, 23.0], 1.3))
    snapshot = copy.deepcopy(layer)
    first = fz.resolve_config(layer)
    first["control_targets"]["target_water_temp"] = 99.0
    first["improvement"]["membership_delta_cap"]["water_temperature"] = 99.0
    assert layer == snapshot                                  # 입력이 바뀌지 않는다
    second = fz.resolve_config(layer)
    assert second["control_targets"]["target_water_temp"] == 20.0
    assert second["improvement"]["membership_delta_cap"]["water_temperature"] == 0.5


def test_improvement_for_other_crop_is_not_applied(profiles):
    m = CropModel("crop_a", profiles, improvement={**FAKE_IMPROVEMENT, "crop": "crop_b"})
    imp = m.provenance["layers"][2]
    assert not imp["applied"] and "작물 불일치" in imp["reason"]
    assert m.cfg["rule_weights"]["R8"] == 1.0


def test_operational_and_netzero_resolve_same_settings(profiles, tmp_path):
    """같은 작물·개선 입력이면 운영 load_config와 netzero가 같은 판단 기준을 만든다."""
    from smartfarm.fuzzy_config.fuzzy_config_manager import FuzzyConfigManager

    profile = json.loads((profiles / "crop_a.json").read_text(encoding="utf-8"))
    crop_cfg = tmp_path / "op_crop.json"
    state = tmp_path / "op_state.json"
    crop_cfg.write_text(json.dumps(FuzzyConfigManager.__new__(FuzzyConfigManager)._profile_to_crop_config(profile)),
                        encoding="utf-8")
    state.write_text(json.dumps(FAKE_IMPROVEMENT), encoding="utf-8")

    op = fz.load_config(state_path=str(state), crop_config_path=str(crop_cfg))
    nz = CropModel("crop_a", profiles, improvement=FAKE_IMPROVEMENT)
    assert op["rule_weights"] == nz.cfg["rule_weights"]
    assert op["variables"] == nz.cfg["variables"]
    assert op["ec_mode_active"] == nz.ec_mode
    assert [l["applied"] for l in op["_provenance"]["layers"]] == [True, True, True]


def test_load_config_records_missing_and_broken_files(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    cfg = fz.load_config(state_path=str(broken), crop_config_path=str(tmp_path / "none.json"))
    _, crop, imp = cfg["_provenance"]["layers"]
    assert not crop["applied"] and crop["reason"] == "파일 없음"
    assert not imp["applied"] and imp["reason"].startswith("읽기 실패")
    off = fz.load_config(state_path=str(broken), crop_config_path=str(tmp_path / "none.json"), apply_state=False)
    assert off["_provenance"]["layers"][2]["reason"] == "apply_state=False"
