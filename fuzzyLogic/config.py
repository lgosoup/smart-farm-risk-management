# config.py
"""
Configuration for fuzzy membership functions, output sets, and runtime policies.

Policy note:
- Sensor inputs MUST NOT be modified (no smoothing, no clipping, no imputation).
- Time-series behavior is handled via qualitative flags (trend/volatility/persistence/spike/recovery),
  which can be used as explainable contributors in inference and reporting.

Sensor variables:
  water_temperature : nutrient solution / reservoir temperature (°C)
  pH                : acidity / alkalinity (0-14)
  EC                : electrical conductivity (mS/cm or dS/m)
  flow_ratio        : relative flow (unitless, 1.0 = baseline)
  turbidity         : turbidity (NTU)
  air_temperature   : air temperature (°C; SHTC3, monitoring only)
  humidity          : relative humidity (%; SHTC3, monitoring only)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import json
import copy
import math
from pathlib import Path

try:
    from .labels import normalize_label
except ImportError:  # modules are also run with fuzzyLogic as the working directory
    from labels import normalize_label


_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_STATE_PATH = str(_DATA_DIR / "improvement_state.json")
CROP_CONFIG_PATH = str(_DATA_DIR / "crop_config.json")


@dataclass(frozen=True)
class MembershipShape:
    label: str
    shape: str  # "tri" or "trap"
    points: Tuple[float, ...]


@dataclass(frozen=True)
class VariableConfig:
    name: str
    shapes: List[MembershipShape]


@dataclass(frozen=True)
class OutputSetConfig:
    label: str
    shape: str
    points: Tuple[float, ...]


def default_config() -> Dict[str, object]:
    """
    Default config builder. Returns new objects each time to avoid accidental mutation.
    """
    # Water temperature anchors (°C): optimum 12–13, acceptable 10–15
    water_temperature_shapes = [
        MembershipShape("Very Low", "trap", (-5.0, -1.0, 6.0, 8.0)),
        MembershipShape("Low", "tri", (7.0, 9.0, 11.0)),
        MembershipShape("Optimal", "trap", (10.0, 12.0, 13.0, 15.0)),
        MembershipShape("Rising / Watch", "tri", (14.0, 16.0, 18.0)),
        MembershipShape("High Temperature / Warning", "tri", (17.0, 20.0, 24.0)),
        MembershipShape("Extreme Temperature / Danger", "trap", (22.0, 26.0, 35.0, 40.0)),
    ]

    # pH anchors: optimum 6.0–7.0
    ph_shapes = [
        MembershipShape("Strongly Acidic / Danger", "trap", (0.0, 0.0, 4.5, 5.5)),
        MembershipShape("Slightly Acidic / Caution", "tri", (5.2, 5.8, 6.2)),
        MembershipShape("Optimal", "trap", (6.0, 6.3, 6.7, 7.0)),
        MembershipShape("Slightly Alkaline / Caution", "tri", (6.8, 7.4, 7.8)),
        MembershipShape("Strongly Alkaline / Danger", "trap", (7.6, 8.2, 14.0, 14.5)),
    ]

    # Flow ratio FR (unitless, relative)
    flow_ratio_shapes = [
        MembershipShape("Stagnant / Danger", "trap", (0.0, 0.0, 0.35, 0.45)),
        MembershipShape("Very Low / Warning", "tri", (0.3, 0.45, 0.6)),
        MembershipShape("Low / Caution", "tri", (0.5, 0.65, 0.8)),
        MembershipShape("Watch", "tri", (0.75, 0.85, 0.95)),
        MembershipShape("Stable", "trap", (0.9, 1.0, 1.05, 1.1)),
        MembershipShape("Excessive / Caution", "trap", (1.05, 1.2, 1.6, 2.0)),
    ]

    # EC is mode dependent
    ec_shapes_water = [
        MembershipShape("Very Low", "trap", (0.0, 0.0, 0.015, 0.03)),
        MembershipShape("Low", "tri", (0.02, 0.05, 0.1)),
        MembershipShape("Stable", "trap", (0.03, 0.08, 0.2, 0.25)),
        MembershipShape("High / Warning", "tri", (0.18, 0.3, 0.45)),
        MembershipShape("Very High / Danger", "trap", (0.4, 0.6, 1.0, 1.5)),
    ]
    ec_shapes_hydro = [
        MembershipShape("Very Low", "trap", (0.0, 0.0, 0.25, 0.45)),
        MembershipShape("Low", "tri", (0.4, 0.65, 0.9)),
        MembershipShape("Stable", "trap", (0.5, 1.0, 2.0, 2.5)),
        MembershipShape("High / Warning", "tri", (1.8, 2.6, 3.4)),
        MembershipShape("Very High / Danger", "trap", (3.0, 4.0, 5.5, 6.5)),
    ]

    # Turbidity (NTU) – tunable
    turbidity_shapes = [
        MembershipShape("Clear / Stable", "trap", (0.0, 0.0, 0.5, 1.0)),
        MembershipShape("Slightly Turbid / Watch", "tri", (0.8, 1.5, 3.0)),
        MembershipShape("Turbid / Caution", "tri", (2.5, 5.0, 8.0)),
        MembershipShape("Very Turbid / Warning", "tri", (7.0, 10.0, 14.0)),
        MembershipShape("Extremely Turbid / Danger", "trap", (12.0, 15.0, 25.0, 35.0)),
    ]

    # Air temperature (°C) - SHTC3-based, monitoring only (no fuzzy rules)
    air_temperature_shapes = [
        MembershipShape("Very Low", "trap", (-5.0, 0.0, 10.0, 15.0)),
        MembershipShape("Low", "tri", (12.0, 15.0, 20.0)),
        MembershipShape("Optimal", "trap", (18.0, 22.0, 28.0, 32.0)),
        MembershipShape("High / Caution", "tri", (30.0, 35.0, 40.0)),
        MembershipShape("Very High / Danger", "trap", (38.0, 42.0, 60.0, 65.0)),
    ]

    # Humidity (%) - SHTC3-based, monitoring only (no fuzzy rules)
    humidity_shapes = [
        MembershipShape("Very Low", "trap", (0.0, 0.0, 20.0, 35.0)),
        MembershipShape("Low", "tri", (25.0, 40.0, 55.0)),
        MembershipShape("In Range", "trap", (50.0, 60.0, 75.0, 80.0)),
        MembershipShape("High / Caution", "tri", (75.0, 85.0, 90.0)),
        MembershipShape("Very High / Danger", "trap", (88.0, 95.0, 100.0, 100.0)),
    ]

    # Output risk fuzzy sets over 0–100
    risk_outputs = [
        OutputSetConfig("Very Stable", "trap", (0.0, 0.0, 10.0, 20.0)),
        OutputSetConfig("Stable", "tri", (10.0, 25.0, 35.0)),
        OutputSetConfig("Watch", "tri", (25.0, 40.0, 50.0)),
        OutputSetConfig("Caution", "tri", (40.0, 55.0, 65.0)),
        OutputSetConfig("Warning", "tri", (55.0, 70.0, 80.0)),
        OutputSetConfig("Danger", "trap", (70.0, 85.0, 100.0, 100.0)),
    ]

    cfg: Dict[str, object] = {
        "variables": {
            "water_temperature": VariableConfig("water_temperature", water_temperature_shapes),
            "pH": VariableConfig("pH", ph_shapes),
            "flow_ratio": VariableConfig("flow_ratio", flow_ratio_shapes),
            "EC": {
                "water": VariableConfig("EC_water", ec_shapes_water),
                "hydro": VariableConfig("EC_hydro", ec_shapes_hydro),
            },
            "turbidity": VariableConfig("turbidity", turbidity_shapes),
            # air_temperature and humidity are monitoring-only (no rules)
            "air_temperature": VariableConfig("air_temperature", air_temperature_shapes),
            "humidity": VariableConfig("humidity", humidity_shapes),
        },
        "output_risk_sets": risk_outputs,
        "risk_universe": {"min": 0.0, "max": 100.0, "step": 1.0},
        "ec_mode_default": "water",

        # Input handling policy: DO NOT MODIFY inputs.
        "flow": {
            "accept_raw_flow": False,
            "default_F0": 1.0,
            "treat_excess_as_warning": True,
        },
        "missing_policy": {"strategy": "skip", "default_missing_value": None},
        "outlier_policy": {"clip": False, "ranges": {}},
        "smoothing": {"enabled": False, "window": 0, "fields": []},

        # Sensor integrity checks (flags only; no clipping)
        "integrity_policy": {
            "enabled": True,
            "ranges": {
                "water_temperature": (-5.0, 45.0),
                "pH": (0.0, 14.0),
                "flow_ratio": (0.0, 3.0),
                "EC": (0.0, 10.0),
                "turbidity": (0.0, 100.0),
                "air_temperature": (-10.0, 60.0),
                "humidity": (0.0, 100.0),
            },
            "spike_thresholds": {
                "water_temperature": 5.0,
                "pH": 1.5,
                "flow_ratio": 0.8,
                "EC": 2.5,
                "turbidity": 25.0,
                "air_temperature": 8.0,
                "humidity": 20.0,
            },
        },

        # Rapid change (optional)
        "delta_policy": {
            "enabled": False,
            "thresholds": {"water_temperature": 2.0, "flow_ratio": 0.3},
            "weight": 0.1,
        },

        # Time-series policy (flags only; no input modification)
        "timeseries_policy": {
            "enabled": True,
            "window": 5,
            "trend": {
                "water_temperature": {"direction": "up", "threshold": 1.0, "fast_threshold": 2.5},
                "flow_ratio": {"direction": "down", "threshold": 0.15, "fast_threshold": 0.35},
            },
            "spike": {
                "water_temperature": {"up": 1.5, "down": 1.5},
                "flow_ratio": {"up": 0.2, "down": 0.2},
            },
            "volatility": {"water_temperature": 0.6, "flow_ratio": 0.12},
            "persistence": {
                "water_temperature": {"op": "ge", "threshold": 17.0, "count": 3},
                "flow_ratio": {"op": "le", "threshold": 0.65, "count": 3},
            },
            "recovery_fail": {
                "flow_ratio": {"bad_op": "le", "bad_threshold": 0.65, "count": 3, "min_recover_delta": 0.05},
            },
            "weights": {
                "trend_per_flag": 0.08,
                "trend_fast_bonus": 0.06,
                "trend_max": 0.30,

                "persist_per_flag": 0.12,
                "persist_max": 0.36,

                "vol_per_flag": 0.05,
                "vol_max": 0.15,

                "spike_per_flag": 0.10,
                "spike_max": 0.20,

                "recovery_fail_per_flag": 0.12,
                "recovery_fail_max": 0.24,
            },
            "labels": {
                "trend": "Warning",
                "persistence": "Warning",
                "volatility": "Caution",
                "spike": "Warning",
                "recovery_fail": "Warning",
            },
        },

        # Alert escalation policy (post inference; for action_key only)
        "alert_policy": {
            "enabled": True,
            "danger_escalation": {"label": "Danger", "count": 3, "escalated_action_key": "Emergency"},
        },

        # Logging policy (JSONL retention)
        "logging_policy": {
            "inputs_max_records": 2000,
            "packets_max_records": 2000,
        },

        "rule_policies": {
            "R4": {"base_label": "Warning", "promote_label": "Danger", "promote_threshold": 0.75},
            "R9": {"base_label": "Warning", "promote_label": "Danger", "promote_threshold": 0.8},
            "R12": {
                "warning_rules": [
                    # R11 duplicates R10's premise and conclusion. Counting both would
                    # treat one condition as two warnings and trigger R12 incorrectly.
                    "R2","R4","R5","R6","R7","R8","R10","R16","R17","R18","R19","R21"
                ],
                "firing_threshold": 0.6,
                "count_threshold": 2,
                "promote_strength": 0.7,
            },
        },
        "rule_execution": {
            "top_n": 5,
            "tolerance": 1e-6,
            "fallback_label": "Watch",
            "fallback_score": 50.0,
        },

        # -------- Improvement hooks (bandit + optional LLM gate) --------
        "improvement": {
            "enabled": False,
            "state_path": DEFAULT_STATE_PATH,
            "membership_delta_cap": {
                "water_temperature": 0.5,
                "pH": 0.15,
                "flow_ratio": 0.08,
                "EC": 0.25,
                "turbidity": 1.5,
            },
            "rule_weight_bounds": {
                "min": 0.80,
                "max": 1.25,
            },
        },

        "rule_weights": {
            "R1": 1.0, "R2": 1.0, "R3": 1.0, "R4": 1.0, "R5": 1.0,
            "R6": 1.0, "R7": 1.0, "R8": 1.0, "R9": 1.0, "R10": 1.0,
            "R11": 1.0, "R12": 1.0,
            "R13": 1.0, "R14": 1.0,
            "R16": 1.0, "R17": 1.0, "R18": 1.0, "R19": 1.0, "R20": 1.0, "R21": 1.0,
            "R22": 1.0, "R23": 1.0, "R24": 1.0, "R25": 1.0, "R26": 1.0, "R27": 1.0, "R28": 1.0, "R29": 1.0, "R30": 1.0,
        },
    }

    return cfg


def _apply_membership_overrides(cfg: Dict[str, object], overrides: Dict[str, object]) -> None:
    """
    Apply membership point overrides in-place.

    Expected override format:
    {
      "memberships": {
        "water_temperature": {"Optimal": [10.0, 12.1, 13.0, 15.0], ...},
        "flow_ratio": {...},
        "EC_water": {...},
        "EC_hydro": {...},
      }
    }
    """
    mem = overrides.get("memberships")
    if not isinstance(mem, dict):
        return

    variables = cfg.get("variables")
    if not isinstance(variables, dict):
        return

    def _rebuilt_var(var_key: str, var_cfg_obj) -> object:
        raw_ov = mem.get(var_key)
        ov = (
            {normalize_label(label): points for label, points in raw_ov.items()}
            if isinstance(raw_ov, dict)
            else raw_ov
        )
        if not isinstance(ov, dict):
            return var_cfg_obj

        shapes = getattr(var_cfg_obj, "shapes", None)
        if not isinstance(shapes, list):
            return var_cfg_obj

        new_shapes: List[MembershipShape] = []
        for s in shapes:
            pts = ov.get(s.label)
            # 점 개수가 모양(tri=3, trap=4)과 다르거나 순서가 뒤집혔거나, bool·NaN·무한대가 섞인
            # override는 무시한다. (그대로 쓰면 evaluate()에서 ValueError로 추론 전체가 멈춘다)
            # 판정은 _ignored_override_keys의 기록과 같은 _points_ok를 쓴다.
            if _points_ok(pts, len(s.points)):
                new_pts = tuple(float(x) for x in pts)
            else:
                new_pts = s.points
            new_shapes.append(MembershipShape(s.label, s.shape, new_pts))
        return VariableConfig(getattr(var_cfg_obj, "name", var_key), new_shapes)

    for k in ["water_temperature", "pH", "flow_ratio", "turbidity", "air_temperature", "humidity"]:
        if k in variables:
            variables[k] = _rebuilt_var(k, variables[k])

    # EC has mode split
    ec = variables.get("EC")
    if isinstance(ec, dict):
        if "water" in ec:
            ec["water"] = _rebuilt_var("EC_water", ec["water"])
        if "hydro" in ec:
            ec["hydro"] = _rebuilt_var("EC_hydro", ec["hydro"])


def _apply_rule_weight_overrides(cfg: Dict[str, object], overrides: Dict[str, object]) -> None:
    rw = overrides.get("rule_weights")
    if not isinstance(rw, dict):
        return
    cur = cfg.get("rule_weights")
    if not isinstance(cur, dict):
        return
    for k, v in rw.items():
        if k in cur and _is_number(v):  # bool·NaN·무한대는 무시(_ignored_override_keys와 같은 판정)
            cur[k] = float(v)


# ---------------------------------------------------------------------------
# 공통 설정 해석기 (운영 경로 load_config와 netzero 평가가 함께 쓴다)
#
# 층 순서는 고정이다: 기본값 → 명시한 작물 → 명시적으로 허용한 개선값.
# resolve_config 자체는 파일을 읽지 않는다. 운영 파일(data/crop_config.json,
# data/improvement_state.json)을 읽는 것은 load_config뿐이다.
# 결과 cfg["_provenance"]에 층별 적용 여부·출처·미적용 이유·무시한 키를 남긴다.
# ---------------------------------------------------------------------------

# 작물 프로필의 이름 붙은 규칙 가중치 → 규칙 ID
# (smartfarm/fuzzy_config/fuzzy_config_manager.py의 변환과 같은 표)
RULE_WEIGHT_ALIASES: Dict[str, str] = {
    "R6_high_temp_low_flow": "R6",
    "R7_high_ec_low_flow": "R7",
    "R8_low_flow_turbidity": "R8",
    "R9_high_ec_flow_border": "R9",
}

_MEMBERSHIP_KEYS = ("water_temperature", "pH", "flow_ratio", "turbidity", "air_temperature", "humidity")


def _membership_var(cfg: Dict[str, object], key: str):
    variables = cfg.get("variables") or {}
    if key in _MEMBERSHIP_KEYS:
        return variables.get(key)
    if key in ("EC_water", "EC_hydro"):
        ec = variables.get("EC")
        return ec.get(key[3:]) if isinstance(ec, dict) else None
    return None


def _is_number(x) -> bool:
    """적용과 기록이 함께 쓰는 수 판정: int·float만, bool·NaN·무한대는 거부."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _points_ok(pts, expected_len: int) -> bool:
    return (
        isinstance(pts, list)
        and len(pts) == expected_len
        and all(_is_number(x) for x in pts)
        and all(float(a) <= float(b) for a, b in zip(pts, pts[1:]))
    )


def _ignored_override_keys(cfg: Dict[str, object], overrides: object) -> List[str]:
    """_apply_*_overrides가 조용히 무시하는 항목을 이유와 함께 나열한다(적용 동작은 바꾸지 않는다)."""
    if not isinstance(overrides, dict):
        return [f"overrides: dict가 아님({type(overrides).__name__})"]
    out: List[str] = []
    for top in overrides:
        if top not in ("memberships", "rule_weights"):
            out.append(f"{top}: 알 수 없는 항목")
    mem = overrides.get("memberships")
    if mem is not None and not isinstance(mem, dict):
        out.append("memberships: dict가 아님")
    for var_key, labels in (mem.items() if isinstance(mem, dict) else []):
        var = _membership_var(cfg, var_key)
        if var is None:
            out.append(f"memberships.{var_key}: 알 수 없는 변수")
            continue
        if not isinstance(labels, dict):
            out.append(f"memberships.{var_key}: dict가 아님")
            continue
        shapes = {s.label: s for s in var.shapes}
        for lbl, pts in labels.items():
            known = normalize_label(lbl)  # 적용할 때와 같은 별칭 변환(저장된 한글 라벨)
            if known not in shapes:
                out.append(f"memberships.{var_key}.{lbl}: 알 수 없는 소속함수")
            elif not _points_ok(pts, len(shapes[known].points)):
                out.append(f"memberships.{var_key}.{lbl}: 점 개수·순서·형식 오류")
    rw = overrides.get("rule_weights")
    if rw is not None and not isinstance(rw, dict):
        out.append("rule_weights: dict가 아님")
    cur = cfg.get("rule_weights") or {}
    for rid, w in (rw.items() if isinstance(rw, dict) else []):
        if rid not in cur:
            out.append(f"rule_weights.{rid}: 알 수 없는 규칙")
        elif not _is_number(w):
            out.append(f"rule_weights.{rid}: 유한한 숫자가 아님")
    return out


def crop_layer_from_profile(profile: Dict[str, object]) -> Dict[str, object]:
    """작물 프로필(smartfarm/crop_profile/profiles/*.json)을 crop_config.json 형식의 작물 층으로 바꾼다.

    ec_mode 우선순위는 운영 변환(FuzzyConfigManager)과 같다:
    profile.ec_mode → control_targets.ec_mode → cultivation_mode → "water".
    알 수 없는 규칙 이름은 버리지 않고 그대로 넘겨 해석기가 무시 이유를 기록하게 한다.
    """
    targets = profile.get("control_targets") or {}
    targets = targets if isinstance(targets, dict) else {}
    fuzzy_params = profile.get("fuzzy_params") or {}
    memberships = {
        k: {lbl: pts for lbl, pts in v.items() if isinstance(pts, list)}
        for k, v in (fuzzy_params.items() if isinstance(fuzzy_params, dict) else [])
        if isinstance(v, dict)
    }
    rule_weights_raw = profile.get("rule_weights") or {}
    rule_weights: Dict[str, object] = {}
    for k, w in (rule_weights_raw.items() if isinstance(rule_weights_raw, dict) else []):
        rule_weights[RULE_WEIGHT_ALIASES.get(str(k), str(k))] = w
    layer: Dict[str, object] = {
        "crop": profile.get("crop", "unknown"),
        "ec_mode": str(
            profile.get("ec_mode") or targets.get("ec_mode") or profile.get("cultivation_mode") or "water"
        ),
        "control_targets": dict(targets),
        "overrides": {"memberships": memberships, "rule_weights": rule_weights},
    }
    if isinstance(profile.get("improvement_limits"), dict):
        layer["improvement_limits"] = profile["improvement_limits"]
    return layer


def resolve_config(
    crop: Dict[str, object] | None = None,
    improvement: Dict[str, object] | None = None,
    *,
    allow_improvement: bool = False,
    crop_source: str = "explicit",
    improvement_source: str = "explicit",
) -> Dict[str, object]:
    """기본값 → 작물 층 → 개선 층 순서로 새 설정을 만든다. 파일은 읽지 않는다.

    crop: crop_config.json 형식 dict(crop_layer_from_profile 결과 포함). None이면 작물 층 없음.
    improvement: improvement_state.json 형식 dict. allow_improvement=True일 때만 적용한다.
      개선 상태에 "crop"이 있고 작물 층과 다르면 적용하지 않는다.
    """
    cfg = copy.deepcopy(default_config())
    layers: List[Dict[str, object]] = [{"layer": "default", "applied": True, "source": "default_config"}]

    crop_name = None
    if crop is None:
        layers.append({"layer": "crop", "applied": False, "source": None, "reason": "작물을 지정하지 않음"})
    elif not isinstance(crop, dict):
        layers.append({"layer": "crop", "applied": False, "source": crop_source,
                       "reason": f"dict가 아님({type(crop).__name__})"})
    else:
        ov = crop.get("overrides", {}) or {}
        ignored = _ignored_override_keys(cfg, ov)
        if isinstance(ov, dict):
            _apply_membership_overrides(cfg, ov)
            _apply_rule_weight_overrides(cfg, ov)
        if "ec_mode" in crop:
            cfg["ec_mode_active"] = crop["ec_mode"]
        if "control_targets" in crop:
            cfg["control_targets"] = copy.deepcopy(crop["control_targets"])  # 입력 dict와 공유하지 않는다
        if "improvement_limits" in crop:
            imp_cfg = cfg.get("improvement") or {}
            imp_cfg["membership_delta_cap"] = copy.deepcopy(crop["improvement_limits"])
            cfg["improvement"] = imp_cfg
        crop_name = crop.get("crop", "unknown")
        cfg["_crop_loaded"] = crop_name
        layers.append({"layer": "crop", "applied": True, "source": crop_source,
                       "crop": crop_name, "ignored": ignored})

    if not allow_improvement:
        reason = "허용하지 않음" if improvement is not None else "허용하지 않음(개선 상태 없음)"
        layers.append({"layer": "improvement", "applied": False, "source": None, "reason": reason})
    elif improvement is None:
        layers.append({"layer": "improvement", "applied": False, "source": improvement_source,
                       "reason": "개선 상태 없음"})
    elif not isinstance(improvement, dict):
        layers.append({"layer": "improvement", "applied": False, "source": improvement_source,
                       "reason": f"dict가 아님({type(improvement).__name__})"})
    elif improvement.get("crop") is not None and crop_name is not None and improvement["crop"] != crop_name:
        layers.append({"layer": "improvement", "applied": False, "source": improvement_source,
                       "reason": f"작물 불일치(개선 상태 {improvement['crop']} ≠ 작물 {crop_name})"})
    else:
        ov = improvement.get("overrides", {}) or {}
        ignored = _ignored_override_keys(cfg, ov)
        if isinstance(ov, dict):
            _apply_membership_overrides(cfg, ov)
            _apply_rule_weight_overrides(cfg, ov)
        layers.append({"layer": "improvement", "applied": True, "source": improvement_source,
                       "ignored": ignored})

    cfg["_provenance"] = {"order": ["default", "crop", "improvement"], "layers": layers}
    return cfg


def _read_json_layer(path: Path) -> Tuple[object, str | None]:
    """(내용, 미적용 이유). 파일이 없거나 읽기 실패면 내용은 None."""
    if not path.exists():
        return None, "파일 없음"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as e:  # 운영 경로는 손상된 파일로 멈추지 않는다(기존 동작)
        return None, f"읽기 실패({type(e).__name__})"


def load_config(
    state_path: str | None = None,
    crop_config_path: str | None = None,
    *,
    apply_state: bool = True,
) -> Dict[str, object]:
    """
    운영 경로 설정. 운영 파일을 읽어 resolve_config에 넘긴다.

    Layer order: base → crop_config.json → improvement_state.json
    apply_state=False 이면 improvement_state.json 층을 건너뛴다
    (개선 루프가 누적 변경 한도를 '작물 기준값' 대비로 계산할 때 사용).
    파일이 없거나 손상되면 그 층만 건너뛰고 이유를 cfg["_provenance"]에 남긴다.
    """
    base = default_config()
    imp = base.get("improvement") if isinstance(base.get("improvement"), dict) else {}
    sp = state_path or str((imp or {}).get("state_path", DEFAULT_STATE_PATH))
    cp = crop_config_path or CROP_CONFIG_PATH

    crop_data, crop_reason = _read_json_layer(Path(cp))
    if crop_data is not None and not isinstance(crop_data, dict):
        crop_data, crop_reason = None, f"dict가 아님({type(crop_data).__name__})"

    state_data, state_reason = (None, None)
    if apply_state:
        state_data, state_reason = _read_json_layer(Path(sp))
        if state_data is not None and not isinstance(state_data, dict):
            state_data, state_reason = None, f"dict가 아님({type(state_data).__name__})"

    cfg = resolve_config(
        crop_data,
        state_data,
        allow_improvement=apply_state and state_data is not None,
        crop_source=str(cp),
        improvement_source=str(sp),
    )
    layers = cfg["_provenance"]["layers"]
    if crop_reason:
        layers[1].update({"source": str(cp), "reason": crop_reason})
    if not apply_state:
        layers[2].update({"reason": "apply_state=False"})
    elif state_reason:
        layers[2].update({"source": str(sp), "reason": state_reason})
    return cfg
