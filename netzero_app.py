"""Net-zero smart farm demo page.

실행: streamlit run netzero_app.py

계산 함수(run_comparison 등)는 streamlit 없이도 import해서 쓸 수 있다.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from netzero.controllers import CONTROLLER_DESCRIPTIONS, DEFAULT_CONTROLLERS
from netzero.experiment import CONTROLLER_LABELS, EpisodeResult, Event, run_episode, summary_rows
from netzero.facility import available_facilities, load_facility
from netzero.fuzzy import available_crops
from netzero.grid import load_grid
from netzero.simulator import CLIMATE_DIR, available_climates

GRID_NAME = "kr_stylized"

FUNCTION_LABELS = {
    "water_temp_down": "Lower water temperature",
    "water_temp_up": "Raise water temperature",
    "air_temp_down": "Lower air temperature (indirect on water)",
    "air_temp_up": "Raise air temperature (indirect on water)",
    "flow_up": "Increase flow",
    "ec_up": "Increase EC",
    "ec_down": "Reduce EC",
    "turbidity_down": "Reduce turbidity",
    "oxygen_supply": "Supply oxygen",
    "air_exchange": "Air exchange",
}

VAR_LABELS = {
    "water_temperature": "Water temperature",
    "flow_ratio": "Flow ratio",
    "EC": "EC",
    "turbidity": "Turbidity",
    "pH": "pH",
}

SUMMARY_COLUMNS = {
    "facility": "Facility",
    "controller": "Controller",
    "in_range_%": "Time in target range (%)",
    "alert_%": "Alert rate (%)",
    "danger_h": "Danger hours (h)",
    "energy_kWh": "Energy (kWh)",
    "energy_saving_%": "Energy saved (%)",
    "carbon_kg": "Carbon emissions (kgCO2e)",
    "carbon_reduction_%": "Carbon reduced (%)",
    "kgCO2/kWh": "Mean emissions factor (kg/kWh)",
    "cost_KRW": "Electricity cost (KRW)",
    "pred_mae_first→last": "Water temperature prediction error (first to last day)",
    "adapt_h": "Adaptation time (h)",
}


# ----------------------------------------------------------------------
# 계산 (streamlit 불필요)
# ----------------------------------------------------------------------
def build_events(
    degrade: Optional[Tuple[str, float, int]] = None,
    remove: Optional[Tuple[str, int]] = None,
) -> List[Event]:
    events: List[Event] = []
    if degrade:
        dev, factor, day = degrade
        events.append(Event(day=int(day), type="degrade", device=str(dev), factor=float(factor)))
    if remove:
        dev, day = remove
        events.append(Event(day=int(day), type="remove", device=str(dev)))
    return events


def run_comparison(
    facility: str,
    controllers: Sequence[str],
    crop: str,
    climate: str,
    days: int,
    seed: int,
    events: Sequence[Event] = (),
    grid: str = GRID_NAME,
) -> List[Dict[str, object]]:
    """제어기별 에피소드를 실행하고 dict 리스트로 돌려준다 (캐시 가능한 형태)."""
    out = []
    for c in controllers:
        r = run_episode(facility, c, crop=crop, climate=climate, grid=grid, days=days, seed=seed, events=list(events))
        out.append(r.to_dict(with_series=True))
    return out


def results_from_dicts(dicts: Sequence[Dict[str, object]]) -> List[EpisodeResult]:
    res = []
    for d in dicts:
        res.append(EpisodeResult(
            facility=d["facility"], controller=d["controller"], controller_name=d["controller_name"],
            crop=d["crop"], climate=d["climate"], days=d["days"], seed=d["seed"], metrics=d["metrics"],
            series=d.get("series") or {}, learned_coefficients=d.get("learned_coefficients"),
            runtime_sec=float(d.get("runtime_sec") or 0.0),
            environment=str(d.get("environment") or "legacy"),
            episode_config=d.get("episode_config"),
        ))
    return res


def run_info_table(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    """제어기별로 무엇으로 평가했는지: 실행 환경, 제어기, 설정 출처, 평가 정책, 기준 커밋."""
    rows = []
    for r in results:
        info = (r.episode_config or {}).get("run_info") or {}
        ctrl = info.get("controller") or {}
        src = info.get("config_source") or {}
        crop_layer = src.get("crop") or {}
        improvement = src.get("improvement") or {}
        commit = info.get("base_commit") or {}
        policy = info.get("evaluation_policy")
        rows.append({
            "Controller": _nm(r.controller),
            "Environment": info.get("environment", "not recorded"),
            "Operational path": "no (simulation)" if info.get("operational_path") is False else "not recorded",
            "Energy cost source": ctrl.get("energy_cost_source"),
            "Crop config source": crop_layer.get("source"),
            "Improvement state": ("not recorded" if not improvement else "applied" if improvement.get("applied")
                       else f"not applied ({improvement.get('reason', '')})"),
            "Evaluation policy": json.dumps(policy, ensure_ascii=False) if isinstance(policy, dict) else policy,
            "Base commit": (str(commit.get("commit", ""))[:10] + (" +modified" if commit.get("tracked_changes") else ""))
            if commit else "unknown",
        })
    return pd.DataFrame(rows)


def device_table(facility_name: str) -> pd.DataFrame:
    fac = load_facility(facility_name)
    rows = []
    for d in fac.devices:
        if d.unit == "min":
            levels = ", ".join(f"{x:g}" for x in d.levels) + " min/hour"
            power = f"{d.power_w:g} W"
        else:
            levels = ", ".join(f"{x:g}" for x in d.levels) + f" {d.unit}/hour"
            power = f"{d.energy_wh_per_unit:g} Wh/{d.unit}"
        rows.append({
            "ID": d.id,
            "Device": d.name,
            "Functions": ", ".join(FUNCTION_LABELS.get(f, f) for f in d.functions),
            "Control levels": levels,
            "Power use": power,
        })
    return pd.DataFrame(rows)


def _nm(code: str) -> str:
    return CONTROLLER_LABELS.get(code, code)


def summary_table(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    df = pd.DataFrame(summary_rows(results))
    if df.empty:
        return df
    df = df.rename(columns=SUMMARY_COLUMNS)
    if "Facility" in df.columns:
        df = df.drop(columns=["Facility"])
    return df


def d_vs_a(results: Sequence[EpisodeResult]) -> Optional[Dict[str, float]]:
    by = {r.controller: r for r in results}
    a, d = by.get("A"), by.get("D")
    if a is None or d is None:
        return None
    ma, md = a.metrics, d.metrics
    out: Dict[str, float] = {}
    out["energy_saving_%"] = 100.0 * (ma["energy_kwh"] - md["energy_kwh"]) / ma["energy_kwh"] if ma["energy_kwh"] else 0.0
    out["carbon_reduction_%"] = 100.0 * (ma["carbon_kg"] - md["carbon_kg"]) / ma["carbon_kg"] if ma["carbon_kg"] else 0.0
    out["in_range_D_%"] = 100.0 * md["in_range_rate"]
    out["in_range_diff_pp"] = 100.0 * (md["in_range_rate"] - ma["in_range_rate"])
    return out


def water_temp_frame(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    s0 = results[0].series
    df = pd.DataFrame({"Outdoor temperature": s0.get("outdoor", [])}, index=s0.get("hour", []))
    for r in results:
        df[f"{_nm(r.controller)} water temperature"] = r.series.get("water_temperature", [])
    df.index.name = "Time (h)"
    return df


def cumulative_carbon_frame(results: Sequence[EpisodeResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(index=results[0].series.get("hour", []))
    for r in results:
        df[_nm(r.controller)] = pd.Series(r.series.get("carbon_kg", []), index=df.index).cumsum()
    df.index.name = "Time (h)"
    return df


def grid_ef_frame(grid: str = GRID_NAME) -> pd.DataFrame:
    g = load_grid(grid)
    df = pd.DataFrame({"Emissions factor (kg/kWh)": g.emission_factor}, index=list(range(24)))
    df.index.name = "Hour"
    return df


def pred_error_frame(results: Sequence[EpisodeResult], window: int = 24) -> pd.DataFrame:
    """학습형 제어기(C, D)의 수온 예측오차 24시간 이동평균."""
    cols = {}
    for r in results:
        if r.controller not in ("C", "D"):
            continue
        err = r.series.get("pred_error_wt") or []
        if not err:
            continue
        cols[_nm(r.controller)] = pd.Series(err).rolling(window, min_periods=1).mean()
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols)
    df.index.name = "Time (h)"
    return df


def coefficient_table(results: Sequence[EpisodeResult], facility_name: str) -> pd.DataFrame:
    """학습 계수와 프로필 사전값 비교."""
    fac = load_facility(facility_name)
    priors: Dict[Tuple[str, str], float] = {}
    dev_names: Dict[str, str] = {}
    for d in fac.devices:
        for e in d.effects:
            nm = d.id if e.model != "exchange" else f"{d.id}:exchange"
            priors[(e.var, nm)] = e.prior
            dev_names[nm] = d.name + (" (outdoor exchange)" if e.model == "exchange" else "")
    priors[("water_temperature", "ambient")] = fac.prior_thermal_coupling
    term_names = {"bias": "Constant offset", "ambient": "Outdoor heat transfer", "sun": "Solar radiation"}

    learned = {r.controller: r.learned_coefficients for r in results if r.controller in ("C", "D") and r.learned_coefficients}
    if not learned:
        return pd.DataFrame()
    keys: List[Tuple[str, str]] = []
    for coefs in learned.values():
        for var, terms in coefs.items():
            for nm in terms:
                if (var, nm) not in keys:
                    keys.append((var, nm))
    rows = []
    for var, nm in keys:
        prior = priors.get((var, nm), 0.0 if nm in term_names else None)
        row: Dict[str, object] = {
            "Variable": VAR_LABELS.get(var, var),
            "Term": dev_names.get(nm, term_names.get(nm, nm)),
            "Prior (profile)": prior,
        }
        for c, coefs in learned.items():
            v = (coefs.get(var) or {}).get(nm)
            row[f"{_nm(c)} learned"] = v
            if v is not None and prior not in (None, 0.0):
                row[f"{_nm(c)} / prior"] = round(v / prior, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def last_commands(results: Sequence[EpisodeResult], facility_name: str, events: Sequence[Event] = ()) -> Tuple[Optional[str], Dict[str, object]]:
    """D(없으면 마지막 선택 제어기)의 마지막 스텝 제어값을 장치 명령으로 변환."""
    if not results:
        return None, {}
    by = {r.controller: r for r in results}
    r = by.get("D") or results[-1]
    controls = r.series.get("controls") or []
    if not controls:
        return r.controller, {}
    fac = load_facility(facility_name)
    for ev in events:
        if ev.type == "remove" and ev.day * 24 < len(controls):
            try:
                fac = fac.without(ev.device)
            except Exception:
                pass
    return r.controller, fac.build_commands(controls[-1])


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Net-Zero Smart Farm", layout="wide")

    @st.cache_data(show_spinner=False)
    def cached_run(facility, controllers, crop, climate, days, seed, degrade, remove):
        events = build_events(degrade, remove)
        return run_comparison(facility, list(controllers), crop, climate, days, seed, events)

    st.title("Net-Zero Smart Farm: Controller Comparison")
    st.caption("Compare energy use, carbon emissions, and crop conditions for controllers A-D in the same virtual farm.")

    facilities = available_facilities()
    fac_names = {f: load_facility(f).name for f in facilities}
    climates = available_climates()
    clim_names = {}
    for c in climates:
        try:
            clim_names[c] = json.loads((CLIMATE_DIR / f"{c}.json").read_text(encoding="utf-8")).get("name", c)
        except Exception:
            clim_names[c] = c
    crops = available_crops()

    with st.sidebar:
        st.header("Experiment settings")
        facility = st.selectbox("Facility", facilities, format_func=lambda f: fac_names.get(f, f))
        crop = st.selectbox("Crop", crops, index=crops.index("basil") if "basil" in crops else 0)
        climate = st.selectbox("Climate", climates, index=climates.index("summer_south") if "summer_south" in climates else 0,
                               format_func=lambda c: clim_names.get(c, c))
        days = st.slider("Duration (days)", 1, 14, 5)
        seed = int(st.number_input("Seed", min_value=0, max_value=9999, value=0, step=1))
        controllers = st.multiselect("Controllers", list(CONTROLLER_LABELS.keys()), default=list(DEFAULT_CONTROLLERS),
                                     format_func=_nm)

        fac_obj = load_facility(facility)
        dev_ids = [d.id for d in fac_obj.devices]
        dev_label = {d.id: d.name for d in fac_obj.devices}

        st.subheader("Optional events")
        degrade = None
        if st.checkbox("Degrade a device"):
            dv = st.selectbox("Device to degrade", dev_ids, format_func=lambda i: dev_label[i], key="deg_dev")
            factor = st.slider("Performance factor", 0.1, 1.0, 0.5, 0.05, key="deg_factor")
            dday = st.slider("Start day", 0, max(days - 1, 0), min(2, max(days - 1, 0)), key="deg_day") if days > 1 else 0
            degrade = (dv, float(factor), int(dday))
        remove = None
        if st.checkbox("Remove a device"):
            rv = st.selectbox("Device to remove", dev_ids, format_func=lambda i: dev_label[i], key="rm_dev")
            rday = st.slider("Removal day", 0, max(days - 1, 0), min(2, max(days - 1, 0)), key="rm_day") if days > 1 else 0
            remove = (rv, int(rday))

        run = st.button("Run experiment", type="primary", use_container_width=True)

    params = (facility, tuple(controllers), crop, climate, int(days), int(seed), degrade, remove)
    if run:
        st.session_state["params"] = params

    # 1. 장치 프로필
    st.header("1. Facility equipment profile")
    if fac_obj.description:
        st.caption(fac_obj.description)
    st.dataframe(device_table(facility), hide_index=True, use_container_width=True)
    st.caption("Controllers use device functions and effect coefficients rather than device names; changing the facility swaps the profile.")

    run_params = st.session_state.get("params")
    if run_params is None:
        st.info("Choose settings in the sidebar and run the experiment.")
        return
    if run_params != params:
        st.warning("Settings have changed. Results below are from the previous run; run the experiment again.")
    r_fac, r_ctrls, r_crop, r_clim, r_days, r_seed, r_deg, r_rm = run_params
    if not r_ctrls:
        st.warning("Select at least one controller.")
        return

    with st.spinner("Running simulation..."):
        try:
            dicts = cached_run(*run_params)
        except Exception as e:  # noqa: BLE001
            st.error(f"Run failed: {e}")
            return
    results = results_from_dicts(dicts)
    events = build_events(r_deg, r_rm)
    st.caption(
        f"Facility: {fac_names.get(r_fac, r_fac)} · Crop: {r_crop} · Climate: {clim_names.get(r_clim, r_clim)} · {r_days} days · Seed: {r_seed}"
        + (" · Events: " + ", ".join(
            f"{ev.device} performance x{ev.factor:g} (day {ev.day})" if ev.type == "degrade" else f"{ev.device} removed (day {ev.day})"
            for ev in events) if events else "")
    )

    # 2. 비교 결과
    st.header("2. Comparison results")
    cmp = d_vs_a(results)
    if cmp is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Energy saved (carbon-aware vs baseline)", f"{cmp['energy_saving_%']:.1f}%")
        c2.metric("Carbon reduced (carbon-aware vs baseline)", f"{cmp['carbon_reduction_%']:.1f}%")
        c3.metric("Time in target range (carbon-aware)", f"{cmp['in_range_D_%']:.1f}%", f"{cmp['in_range_diff_pp']:+.1f} pp vs baseline")
    else:
        st.info("Select both the threshold baseline and carbon-aware controller to show comparison metrics.")
    st.dataframe(summary_table(results), hide_index=True, use_container_width=True)
    st.warning("These results come from the demo virtual farm (legacy VirtualFarm, 1-hour steps). "
               "It is a different model from the physical evaluation (hydroponic_env, "
               "`python -m netzero.experiment --environment physical`, `netzero.batch`) and from the "
               "operational path (orchestrator.py). Do not mix or swap the numbers.")
    with st.expander("Run conditions (environment, controller, config source, policy, base commit)"):
        st.dataframe(run_info_table(results), hide_index=True, use_container_width=True)
    with st.expander("Controller descriptions"):
        for k in r_ctrls:
            st.markdown(f"- **{_nm(k)}**: {CONTROLLER_DESCRIPTIONS.get(k, '')}")
    if "A" not in r_ctrls:
        st.caption("Savings and reduction metrics require the threshold baseline.")

    # 3. 그래프
    st.header("3. Hourly trends")
    left, right = st.columns(2)
    with left:
        st.subheader("Water and outdoor temperature (°C)")
        st.line_chart(water_temp_frame(results))
    with right:
        st.subheader("Cumulative carbon emissions (kgCO2e)")
        st.line_chart(cumulative_carbon_frame(results))
    left, right = st.columns(2)
    with left:
        st.subheader("Hourly grid emissions factor")
        st.bar_chart(grid_ef_frame())
        st.caption("The carbon-aware controller shifts electricity use to hours with lower emissions factors.")
    with right:
        st.subheader("Water temperature prediction error (24-hour moving average, °C)")
        pe = pred_error_frame(results)
        if pe.empty:
            st.info("Select the adaptive or carbon-aware controller to show this chart.")
        else:
            st.line_chart(pe)
            st.caption("A declining error over time indicates that the model is adapting to this facility.")

    # 4. 학습 계수
    st.header("4. Learned device-effect coefficients")
    ct = coefficient_table(results, r_fac)
    if ct.empty:
        st.info("Select the adaptive or carbon-aware controller to show learned coefficients.")
    else:
        st.dataframe(ct, hide_index=True, use_container_width=True)
        st.caption("Priors are profile estimates; learned values are fitted from run data (hourly change per control unit). A learned-to-prior ratio below 1 means the observed effect is weaker than expected.")

    # 5. 장치 명령
    st.header("5. Example device commands")
    who, cmds = last_commands(results, r_fac, events)
    if not cmds:
        st.info("No commands are available to display.")
    else:
        st.caption(f"Hardware commands generated from the last hourly control values for {_nm(who) if who else 'the selected controller'}.")
        st.json(cmds)


if __name__ == "__main__":
    main()
