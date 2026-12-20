from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

import matplotlib as mpl
from matplotlib import font_manager

BASE_DIR = Path(__file__).resolve().parent / "fuzzyLogic"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from labels import membership_label_english  # noqa: E402
from config import load_config  # noqa: E402
from fuzzify import (
    compute_delta_flags,
    compute_integrity_flags,
    compute_timeseries_flags,
    fuzzify_inputs,
    preprocess_inputs,
)  # noqa: E402
from inference import infer  # noqa: E402
from membership import evaluate  # noqa: E402
from rules import build_rules  # noqa: E402


HISTORY_INPUTS_PATH = Path(__file__).resolve().parent / "data" / "history_inputs.jsonl"
DEFAULT_INPUTS_PATH = Path(__file__).resolve().parent / "data" / "inputs.json"

VAR_INFO = {
    "water_temperature": {"label": "Water Temperature", "unit": "°C", "cmap": "YlOrRd"},
    "pH": {"label": "pH", "unit": "", "cmap": "Greens"},
    "EC": {"label": "EC", "unit": "mS/cm", "cmap": "Purples"},
    "flow_ratio": {"label": "Flow Ratio", "unit": "", "cmap": "Oranges"},
    "turbidity": {"label": "Turbidity", "unit": "NTU", "cmap": "Greys"},
    "air_temperature": {"label": "Air Temperature", "unit": "°C", "cmap": "RdPu"},
    "humidity": {"label": "Humidity", "unit": "%", "cmap": "Blues"},
}


def _load_default_inputs() -> Dict[str, float]:
    if DEFAULT_INPUTS_PATH.exists():
        data = json.loads(DEFAULT_INPUTS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
    return {
        "water_temperature": 18.0, "pH": 6.3, "EC": 0.5,
        "flow_ratio": 1.0, "turbidity": 1.0,
        "air_temperature": 25.0, "humidity": 60.0,
    }


def _read_history_inputs(path: Path) -> Tuple[List[Dict[str, Optional[float]]], List[str]]:
    if not path.exists():
        return [], []
    rows: List[Dict[str, Optional[float]]] = []
    ts_labels: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            sensor = obj.get("sensor")
            if isinstance(sensor, dict):
                rows.append(
                    {k: (float(v) if isinstance(v, (int, float)) else None) for k, v in sensor.items()}
                )
                ts = obj.get("ts")
                ts_labels.append(str(ts) if isinstance(ts, str) else "")
    return rows, ts_labels


def _get_var_cfg(cfg: Dict[str, object], var_name: str, ec_mode: str):
    variables = cfg.get("variables", {})
    if var_name == "EC":
        return variables.get("EC", {}).get(ec_mode)
    return variables.get(var_name)


def _infer_ranges(cfg: Dict[str, object]) -> Dict[str, Tuple[float, float]]:
    ranges: Dict[str, Tuple[float, float]] = {}
    integrity = cfg.get("integrity_policy", {}) or {}
    integrity_ranges = integrity.get("ranges", {}) or {}
    for var, bounds in integrity_ranges.items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            ranges[var] = (float(bounds[0]), float(bounds[1]))
    return ranges


def _shape_range(var_cfg) -> Tuple[float, float]:
    if not var_cfg:
        return 0.0, 1.0
    all_pts: List[float] = []
    for shape in var_cfg.shapes:
        all_pts.extend(list(shape.points))
    if not all_pts:
        return 0.0, 1.0
    return float(min(all_pts)), float(max(all_pts))


def _ideal_range(var_cfg) -> Optional[Tuple[float, float]]:
    if not var_cfg:
        return None
    candidates: List[Tuple[float, float]] = []
    for shape in var_cfg.shapes:
        if _is_ideal_label(shape.label):
            candidates.append((float(min(shape.points)), float(max(shape.points))))
    if not candidates:
        return None
    lo = min(a for a, _ in candidates)
    hi = max(b for _, b in candidates)
    return lo, hi


def _is_ideal_label(label: str) -> bool:
    text = str(label)
    keywords = ["적정", "안정", "최적", "목표", "맑음"]
    return any(k in text for k in keywords)


def _fmt_range(bounds: Optional[Tuple[float, float]], digits: int = 2) -> str:
    if not bounds:
        return "-"
    lo, hi = bounds
    fmt = f"{{:.{digits}f}}"
    return f"{fmt.format(lo)} ~ {fmt.format(hi)}"


def _var_label(var: str) -> str:
    return VAR_INFO.get(var, {}).get("label", var)


def _var_unit(var: str) -> str:
    return VAR_INFO.get(var, {}).get("unit", "")


def _range_hint(var_key: str, var_cfg, ranges: Dict[str, Tuple[float, float]]) -> str:
    ideal = _ideal_range(var_cfg)
    unit = _var_unit(var_key)
    unit_text = f" ({unit})" if unit else ""
    if ideal:
        return f"Target range{unit_text}: {_fmt_range(ideal)}"
    return f"Target range{unit_text}: -"


def _plot_memberships(var_cfg, current_value: float, var_key: str):
    import matplotlib.pyplot as plt

    _set_korean_font()

    xs_min, xs_max = _shape_range(var_cfg)
    pad = (xs_max - xs_min) * 0.1 if xs_max > xs_min else 1.0
    start = xs_min - pad
    end = xs_max + pad
    step = (end - start) / 200 if end > start else 0.1

    xs: List[float] = []
    x = start
    while x <= end + 1e-9:
        xs.append(float(x))
        x += step

    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    ideal = _ideal_range(var_cfg)
    if ideal:
        ax.axvspan(ideal[0], ideal[1], color="#ffd166", alpha=0.15, label="Target range")

    mu_now: List[Tuple[str, float]] = []
    for shape in var_cfg.shapes:
        mu_now.append((shape.label, evaluate(shape.shape, shape.points, current_value)))
    top_labels = {lbl for lbl, _ in sorted(mu_now, key=lambda x: x[1], reverse=True)[:2]}

    for idx, shape in enumerate(var_cfg.shapes):
        ys = [evaluate(shape.shape, shape.points, xv) for xv in xs]
        color = _label_color(shape.label)
        lw = 2.6 if shape.label in top_labels else 1.2
        alpha = 0.9 if shape.label in top_labels else 0.6
        ax.plot(xs, ys, label=_display_label(shape.label), color=color, linewidth=lw, alpha=alpha)
        if shape.label in top_labels:
            ax.fill_between(xs, 0, ys, color=color, alpha=0.08)

    ax.axvline(current_value, color="black", linestyle="--", linewidth=1)
    for lbl, mu in mu_now:
        if lbl in top_labels and mu > 0:
            ax.scatter([current_value], [mu], color="black", s=30, zorder=5)
            ax.text(
                current_value,
                mu + 0.05,
                f"{_display_label(lbl)} ({mu:.2f})",
                fontsize=9,
                ha="center",
            )
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel(var_cfg.name)
    ax.set_ylabel("Membership (0-1)")
    ax.legend(fontsize="small", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True)
    fig.subplots_adjust(bottom=0.28)
    st.pyplot(fig, clear_figure=True)


def _set_korean_font() -> None:
    preferred = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            mpl.rcParams["font.family"] = name
            mpl.rcParams["axes.unicode_minus"] = False
            return
    mpl.rcParams["axes.unicode_minus"] = False


def _format_flags(flags: Dict[str, object]) -> List[str]:
    if not flags:
        return []
    return [str(k) for k, v in flags.items() if v]


def _format_spike_flags(spike: Dict[str, Dict[str, object]]) -> List[str]:
    rows: List[str] = []
    for var, info in spike.items():
        direction = info.get("direction")
        delta = info.get("delta")
        if direction:
            rows.append(f"{var}: {direction} ({delta:+.3f})")
        else:
            rows.append(f"{var}")
    return rows


def _score_membership_table(score_membership: Dict[str, float]) -> Dict[str, float]:
    return {k: float(v) for k, v in sorted(score_membership.items(), key=lambda kv: kv[1], reverse=True)}


def _display_label(label: str) -> str:
    return membership_label_english(label)


def _display_map_dict(values: Dict[str, float]) -> Dict[str, float]:
    return {_display_label(k): float(v) for k, v in values.items()}


def _memberships_table(memberships: Dict[str, float]) -> List[Dict[str, object]]:
    rows = [
        {"label": _display_label(k), "degree": float(v)}
        for k, v in sorted(memberships.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return rows


def _label_color(label: str) -> str:
    disp = _display_label(label)
    # Safe/ideal
    if any(k in disp for k in ["Very Stable", "Stable", "Optimal", "Clear"]):
        return "#2E7D32"  # green
    # Boundary / caution
    if any(k in disp for k in ["Watch", "Caution"]):
        return "#F9A825"  # amber
    # Warning / danger
    if "Warning" in disp:
        return "#EF6C00"  # orange
    if any(k in disp for k in ["Danger", "Emergency", "Critical", "Extremely"]):
        return "#C62828"  # red
    # Low/High extremes (tend to be riskier than neutral)
    if any(k in disp for k in ["Very Low", "Low", "Excessive", "High"]):
        return "#D32F2F"  # red-ish
    return "#546E7A"  # fallback gray-blue


def _rule_name(rule_id: str) -> str:
    mapping = {
        "R2": "Critical Water Temperature",
        "R3": "Flow Stagnation",
        "R4": "Extreme pH",
        "R5": "Extreme Turbidity",
        "R6": "High Temperature + Low Flow",
        "R7": "High EC + Low Flow",
        "R8": "Low Flow + Rising Turbidity",
        "R9": "High EC + Borderline Flow",
        "R10": "Borderline Temperature / Flow",
        "R11": "Combined Borderline Conditions",
        "R12": "Repeated Warning Escalation",
        "R13": "Overall Optimal",
        "R14": "Default Optimal",
        "R16": "High Temperature Warning",
        "R17": "Low Flow Warning",
        "R18": "Turbidity Warning",
        "R19": "High EC Warning",
        "R20": "Borderline pH",
        "R21": "High EC Danger",
        "R22": "Borderline Temperature",
        "R23": "Low Temperature",
        "R24": "Very Low Temperature",
        "R25": "Borderline Flow",
        "R26": "Low Flow",
        "R27": "Excessive Flow",
        "R28": "Turbidity Caution",
        "R29": "Low EC",
        "R30": "Very Low EC",
        "DELTA": "Rapid-Change Flag",
        "TS_TREND": "Trend Flag",
        "TS_VOL": "Variability Flag",
        "TS_PERSIST": "Persistence Flag",
        "TS_SPIKE": "Spike Flag",
        "TS_RECOVERY_FAIL": "Recovery-Failure Flag",
    }
    return mapping.get(rule_id, rule_id)


_TS_KINDS = ("RECOVERY_FAIL", "TREND", "VOL", "PERSIST", "SPIKE")
_TS_SUFFIX_TOKENS = {"UP", "DOWN", "FAST", "HIGH", "LOW"}


def _parse_ts_flag(flag: str) -> Tuple[Optional[str], str, List[str]]:
    """'TS_TREND_water_temperature_UP_FAST' -> ('TREND', 'water_temperature', ['UP', 'FAST']).

    변수명에 '_'가 들어가므로(water_temperature, flow_ratio, air_temperature)
    단순 split('_') 인덱싱으로는 변수/방향을 잘못 읽는다.
    """
    if not flag.startswith("TS_"):
        return None, "", []
    rest = flag[3:]
    for kind in _TS_KINDS:
        if not rest.startswith(kind + "_"):
            continue
        body = rest[len(kind) + 1:]
        for var in sorted(VAR_INFO, key=len, reverse=True):
            if body == var:
                return kind, var, []
            if body.startswith(var + "_"):
                return kind, var, body[len(var) + 1:].split("_")
        # 알 수 없는 변수명: 뒤쪽 대문자 방향 토큰만 suffix로 분리
        tokens = body.split("_")
        suffix: List[str] = []
        while len(tokens) > 1 and tokens[-1] in _TS_SUFFIX_TOKENS:
            suffix.insert(0, tokens.pop())
        return kind, "_".join(tokens), suffix
    return None, "", []


def _describe_ts_flag(flag: str, cfg: Dict[str, object]) -> Dict[str, str]:
    ts_cfg = cfg.get("timeseries_policy", {}) or {}
    window = int(ts_cfg.get("window", 0))

    def _detail(text: str) -> str:
        return f"{text} (window={window})" if window else text

    kind, var, suffix = _parse_ts_flag(flag)
    if kind is None:
        return {"flag": flag, "variable": "-", "meaning": "Unknown", "detail": "-"}

    var_label = _var_label(var)

    if kind == "TREND":
        direction = suffix[0] if suffix else ""
        fast = "FAST" in suffix
        spec = (ts_cfg.get("trend", {}) or {}).get(var, {})
        th = spec.get("threshold")
        fast_th = spec.get("fast_threshold")
        dir_text = "upward" if direction == "UP" else "downward"
        fast_text = " (fast)" if fast else ""
        detail = f"change ≥ {th}" if th is not None else "change threshold"
        if fast and fast_th is not None:
            detail += f", fast ≥ {fast_th}"
        return {
            "flag": flag,
            "variable": var_label,
            "meaning": f"Trend {dir_text}{fast_text}",
            "detail": _detail(detail),
        }

    if kind == "VOL":
        th = (ts_cfg.get("volatility", {}) or {}).get(var)
        detail = f"standard deviation ≥ {th}" if th is not None else "standard deviation threshold"
        return {
            "flag": flag,
            "variable": var_label,
            "meaning": "High variability",
            "detail": _detail(detail),
        }

    if kind == "PERSIST":
        level = suffix[0] if suffix else ""
        spec = (ts_cfg.get("persistence", {}) or {}).get(var, {})
        th = spec.get("threshold")
        cnt = spec.get("count")
        op = spec.get("op")
        lvl = "high" if level == "HIGH" else "low"
        detail = f"{cnt} consecutive {op} {th}" if th is not None else "persistence threshold"
        return {
            "flag": flag,
            "variable": var_label,
            "meaning": f"Persistence {lvl}",
            "detail": _detail(detail),
        }

    if kind == "SPIKE":
        direction = suffix[0] if suffix else ""
        spec = (ts_cfg.get("spike", {}) or {}).get(var, {})
        th = spec.get("up" if direction == "UP" else "down")
        dir_text = "upward spike" if direction == "UP" else "downward spike"
        detail = f"delta from previous ≥ {th}" if th is not None else "spike threshold"
        return {
            "flag": flag,
            "variable": var_label,
            "meaning": dir_text,
            "detail": _detail(detail),
        }

    if kind == "RECOVERY_FAIL":
        spec = (ts_cfg.get("recovery_fail", {}) or {}).get(var, {})
        th = spec.get("bad_threshold")
        cnt = spec.get("count")
        min_rec = spec.get("min_recover_delta")
        detail = f"{cnt} consecutive bad (≤/≥ {th}), recovery < {min_rec}" if th is not None else "recovery-failure threshold"
        return {
            "flag": flag,
            "variable": var_label,
            "meaning": "Recovery failure",
            "detail": _detail(detail),
        }

    return {"flag": flag, "variable": var_label, "meaning": "Time-series flag", "detail": _detail("-")}


def _build_flag_rows(
    cfg: Dict[str, object],
    delta_flags: Dict[str, bool],
    ts_flags: Dict[str, bool],
    integrity_flags: Dict[str, object],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []

    delta_cfg = cfg.get("delta_policy", {}) or {}
    delta_th = delta_cfg.get("thresholds", {}) or {}
    for var, on in delta_flags.items():
        if not on:
            continue
        th = delta_th.get(var)
        detail = f"delta ≥ {th}" if th is not None else "change threshold"
        rows.append(
            {
                "type": "Delta",
                "flag": var,
                "variable": _var_label(var),
                "meaning": "Rapid change from previous step",
                "detail": detail,
            }
        )

    for flag in ts_flags.keys():
        desc = _describe_ts_flag(flag, cfg)
        rows.append(
            {
                "type": "Time series",
                "flag": desc["flag"],
                "variable": desc["variable"],
                "meaning": desc["meaning"],
                "detail": desc["detail"],
            }
        )

    out_of_range = integrity_flags.get("out_of_range", {}) if isinstance(integrity_flags, dict) else {}
    for var, on in out_of_range.items():
        if not on:
            continue
        ranges = (cfg.get("integrity_policy", {}) or {}).get("ranges", {}) or {}
        bounds = ranges.get(var)
        detail = f"allowed {bounds[0]}~{bounds[1]}" if isinstance(bounds, (list, tuple)) else "outside allowed range"
        rows.append(
            {
                "type": "Integrity",
                "flag": f"OUT_{var}",
                "variable": _var_label(var),
                "meaning": "Outside allowed range",
                "detail": detail,
            }
        )

    spike = integrity_flags.get("spike", {}) if isinstance(integrity_flags, dict) else {}
    spike_th = (cfg.get("integrity_policy", {}) or {}).get("spike_thresholds", {}) or {}
    for var, info in spike.items():
        if not isinstance(info, dict):
            continue
        direction = info.get("direction")
        delta = info.get("delta")
        th = spike_th.get(var)
        detail = f"delta {delta:+.2f}, threshold {th}" if th is not None else f"delta {delta:+.2f}"
        rows.append(
            {
                "type": "Integrity",
                "flag": f"SPIKE_{var}",
                "variable": _var_label(var),
                "meaning": f"Spike ({direction})" if direction else "Spike",
                "detail": detail,
            }
        )

    return rows


def _fired_rules_table(fired_rules: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for r in sorted(fired_rules, key=lambda x: float(x.get("firing_strength", 0.0)), reverse=True):
        rows.append(
            {
                "rule": _rule_name(str(r.get("rule_id"))),
                "strength": round(float(r.get("firing_strength", 0.0)), 4),
                "label": membership_label_english(str(r.get("conclusion_label", ""))),
                "reason": f"{_rule_name(str(r.get('rule_id')))} fired",
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="Smart Farm Risk Dashboard", layout="wide")
    st.title("Smart Farm Risk Management System – Fuzzy Logic Demo")
    st.caption("Adjust sensor inputs and inspect the fuzzy inference and risk result.")

    cfg = load_config()  # data/improvement_state.json 사용 (config.py 기본값)
    default_inputs = _load_default_inputs()
    ranges = _infer_ranges(cfg)

    st.sidebar.header("Inputs")
    _ec_options = ["water", "hydro"]
    _active_ec = cfg.get("ec_mode_active", "water")
    _ec_default_idx = _ec_options.index(_active_ec) if _active_ec in _ec_options else 0
    ec_mode = st.sidebar.selectbox("EC mode", _ec_options, index=_ec_default_idx)

    def _num_input(key: str, label: str, default: float, step: float, var_cfg) -> float:
        lo, hi = ranges.get(key, (-1000.0, 1000.0))
        span = hi - lo
        if span > 0:
            lo -= span * 0.2
            hi += span * 0.2
        # 센서값이 허용 범위를 크게 벗어나도(무결성 데모 대상) number_input이 예외로 죽지 않게
        lo = min(lo, float(default))
        hi = max(hi, float(default))
        value = float(
            st.sidebar.number_input(
                label,
                min_value=float(lo),
                max_value=float(hi),
                value=float(default),
                step=float(step),
                format="%.3f",
                key=f"input_{key}",
            )
        )
        st.sidebar.caption(_range_hint(key, var_cfg, ranges))
        return value

    inputs = {
        "water_temperature": _num_input(
            "water_temperature", "Water temperature (°C)",
            default_inputs.get("water_temperature", 18.0), 0.1,
            _get_var_cfg(cfg, "water_temperature", ec_mode),
        ),
        "pH": _num_input("pH", "pH", default_inputs.get("pH", 6.3), 0.01, _get_var_cfg(cfg, "pH", ec_mode)),
        "EC": _num_input("EC", "EC (mS/cm)", default_inputs.get("EC", 0.5), 0.01, _get_var_cfg(cfg, "EC", ec_mode)),
        "flow_ratio": _num_input(
            "flow_ratio", "Flow ratio",
            default_inputs.get("flow_ratio", 1.0), 0.01,
            _get_var_cfg(cfg, "flow_ratio", ec_mode),
        ),
        "turbidity": _num_input(
            "turbidity", "Turbidity (NTU)",
            default_inputs.get("turbidity", 1.0), 0.1,
            _get_var_cfg(cfg, "turbidity", ec_mode),
        ),
        "air_temperature": _num_input(
            "air_temperature", "Air temperature (°C)",
            default_inputs.get("air_temperature", 25.0), 0.1,
            _get_var_cfg(cfg, "air_temperature", ec_mode),
        ),
        "humidity": _num_input(
            "humidity", "Humidity (%)",
            default_inputs.get("humidity", 60.0), 0.5,
            _get_var_cfg(cfg, "humidity", ec_mode),
        ),
    }

    st.sidebar.header("History / time series")
    history_source = st.sidebar.selectbox("History source", ["File (history_inputs.jsonl)", "Session (temporary)"], index=0)
    auto_append = st.sidebar.checkbox("Append current input to session history", value=True)
    clear_session = st.sidebar.button("Clear session history")

    if "session_history" not in st.session_state:
        st.session_state.session_history = []

    if clear_session:
        st.session_state.session_history = []

    history_rows, history_ts = _read_history_inputs(HISTORY_INPUTS_PATH)
    if history_source.startswith("Session"):
        # 평가에는 "이전" 샘플만 넣는다 (main.run_assessment와 동일: 현재 입력은 평가 후 append).
        # 현재 입력을 먼저 넣으면 previous_inputs == 현재값이 되어 Delta/스파이크가 항상 0.
        history_inputs = st.session_state.session_history[:]
    else:
        history_inputs = history_rows

    processed = preprocess_inputs(inputs, cfg, history=history_inputs)
    memberships = fuzzify_inputs(processed, cfg, ec_mode=ec_mode)

    previous_inputs = history_inputs[-1] if history_inputs else None
    delta_flags = compute_delta_flags(processed, previous_inputs, cfg)
    integrity_flags = compute_integrity_flags(processed, previous_inputs, cfg)
    ts_flags = compute_timeseries_flags(processed, history_inputs, cfg)

    merged_flags: Dict[str, bool] = {}
    merged_flags.update({k: bool(v) for k, v in (delta_flags or {}).items()})
    merged_flags.update({k: True for k in ts_flags.keys()})

    risk_score, risk_label, score_membership, label_peaks, fired_rules = infer(
        memberships, cfg, delta_flags=merged_flags
    )

    if history_source.startswith("Session") and auto_append:
        history_inputs = history_inputs + [dict(inputs)]
        st.session_state.session_history = history_inputs

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Current inputs")
        rows = []
        for var in ["water_temperature", "pH", "EC", "flow_ratio", "turbidity", "air_temperature", "humidity"]:
            var_cfg = _get_var_cfg(cfg, var, ec_mode)
            rows.append(
                {
                    "Variable": f"{_var_label(var)} ({var})",
                    "Current value": processed.get(var),
                    "Unit": _var_unit(var),
                    "Target range": _fmt_range(_ideal_range(var_cfg)),
                }
            )
        st.dataframe(rows, use_container_width=True)
        with st.expander("Raw input JSON"):
            st.json(processed)

    with col2:
        st.subheader("Risk result")
        st.metric("Risk Score", f"{risk_score:.2f}")
        st.write(f"**Risk Label:** {_display_label(risk_label)}")
        st.write("Risk-label membership")
        st.bar_chart(_display_map_dict(_score_membership_table(score_membership)))
        st.write("Risk-label output peaks")
        st.bar_chart(_display_map_dict(_score_membership_table(label_peaks)))

    st.subheader("Fuzzy membership results")
    _FUZZY_VARS = ["water_temperature", "pH", "EC", "flow_ratio", "turbidity", "air_temperature", "humidity"]
    _TAB_NAMES = ["Water Temperature", "pH", "EC", "Flow Ratio", "Turbidity", "Air Temperature", "Humidity"]
    tabs = st.tabs(_TAB_NAMES)
    for tab, var in zip(tabs, _FUZZY_VARS):
        with tab:
            var_cfg = _get_var_cfg(cfg, var, ec_mode)
            if not var_cfg:
                st.info("No membership configuration.")
                continue
            st.markdown(
                f"**{_var_label(var)} ({var})** | Unit: {_var_unit(var) or '-'} | "
                f"Target {_fmt_range(_ideal_range(var_cfg))}"
            )
            st.caption("x-axis=value, y-axis=membership (0-1), dashed line=current input, shading=target range, bold lines=highest memberships")
            _plot_memberships(var_cfg, float(inputs[var]), var)
            st.write("Membership distribution at the current value")
            st.bar_chart(_display_map_dict(memberships.get(var, {})))
            st.write("Membership degrees, sorted")
            st.dataframe(_memberships_table(memberships.get(var, {})), use_container_width=True)

    st.subheader("Fired rules")
    if fired_rules:
        st.dataframe(_fired_rules_table(fired_rules), use_container_width=True)
    else:
        st.info("No rules fired.")

    st.subheader("Time-series and integrity flags")
    flag_rows = _build_flag_rows(cfg, delta_flags, ts_flags, integrity_flags)
    if flag_rows:
        st.dataframe(flag_rows, use_container_width=True)
    else:
        st.info("No active flags.")

    with st.expander("Flag definitions"):
        st.markdown(
            "- **Delta**: rapid change from the previous step\n"
            "- **Time series**: trend, variability, persistence, spike, or recovery failure in the recent window\n"
            "- **Integrity**: input outside the allowed range or a sudden spike"
        )

    st.subheader("Historical input samples")
    if history_inputs:
        show_n = st.slider("Recent samples to display", min_value=3, max_value=30, value=10)
        st.dataframe(history_inputs[-show_n:], use_container_width=True)
    else:
        st.info("No historical inputs.")

    with st.expander("View rule base"):
        rules = build_rules(cfg)
        rows = [
            {
                "rule_id": r.rule_id,
                "conclusion": membership_label_english(r.conclusion_label),
                "reason": f"{_rule_name(r.rule_id)} rule",
            }
            for r in rules.values()
        ]
        st.dataframe(rows, use_container_width=True)


if __name__ == "__main__":
    main()
