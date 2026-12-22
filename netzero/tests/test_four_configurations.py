"""Step 27: dehumidifier, LED and the four configurations."""
import copy
import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta

import pytest

from hydroponic_env.config import WeatherPoint, config_from_netzero_facility, netzero_facility_for_interval
from hydroponic_env.environment import HEAT_BALANCE_KEYS, HydroponicEnvironment
from hydroponic_env.rootzone import advance_rootzone_crop, dehumidifier_removal_kg, humidity_ratio_from_rh
from netzero import four_configurations
from netzero.criteria import Criteria
from netzero.experiment import run_physical_episode
from netzero.facility import FACILITIES_DIR, load_facility
from netzero.four_configurations import FACILITIES, RUNS
from netzero.fuzzy import get_crop_model
from netzero.lighting import LightPlan, simple_light, simple_shade
from netzero.power import GRIDS, SITES, consecutive_days
from netzero.screen_data import build

DAYS = 1


@pytest.fixture(scope="module")
def runs():
    out = []
    for controller, device_set in RUNS:
        result = run_physical_episode(FACILITIES[device_set], controller, crop="basil", days=DAYS, seed=0)
        out.append((result, netzero_facility_for_interval(load_facility(FACILITIES[device_set]), 15), device_set))
    return out


@pytest.fixture(scope="module")
def criteria():
    return Criteria.from_crop(get_crop_model("basil"))


def equipment(name):
    return {e.equipment_id: e for e in config_from_netzero_facility(load_facility(name)).equipment}


def test_extended_is_the_basic_house_plus_two_devices():
    basic, extended = (config_from_netzero_facility(load_facility(FACILITIES[k])) for k in ("basic", "extended"))
    a, b = equipment(FACILITIES["basic"]), equipment(FACILITIES["extended"])
    assert set(b) - set(a) == {"dehumidifier", "grow_light"} and set(a) <= set(b)
    assert all(asdict(a[k]) == asdict(b[k]) for k in a)
    same = replace(extended, facility_id=basic.facility_id, equipment=basic.equipment)
    assert asdict(same) == asdict(basic)


def test_an_extended_profile_may_only_add_devices(tmp_path):
    source = json.loads((FACILITIES_DIR / f"{FACILITIES['extended']}.json").read_text(encoding="utf-8"))
    (tmp_path / "evaluation_greenhouse.json").write_text(
        (FACILITIES_DIR / "evaluation_greenhouse.json").read_text(encoding="utf-8"), encoding="utf-8")
    path = tmp_path / "x.json"
    for change in ({"envelope": {}}, {"add_devices": [{**source["add_devices"][0], "id": "vent_fan"}]}):
        path.write_text(json.dumps({**source, **change}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_facility(path)


def test_added_devices_have_the_stated_power_and_effect():
    e = equipment(FACILITIES["extended"])
    dryer, lamp = e["dehumidifier"], e["grow_light"]
    litres = dryer.effects_per_hour_at_full_output["dehumidifier_l_per_hour"]
    assert litres / (dryer.electric_power_w(1.0, 25, 25) / 1000) == pytest.approx(1.70, rel=0.01)
    assert lamp.effects_per_hour_at_full_output["led_ppfd_umol_m2_s"] * 8 / lamp.electric_power_w(1.0, 25, 25) == pytest.approx(2.5)
    assert dryer.waste_heat_target == lamp.waste_heat_target == "air" and not dryer.is_thermal and not lamp.is_thermal


def test_dehumidifier_removal_depends_on_the_moisture_in_the_air():
    class State:
        air_humidity_ratio_kg_kg = 0.0
    config = config_from_netzero_facility(load_facility(FACILITIES["extended"]))
    eq = {e.equipment_id: e for e in config.equipment}
    out = {k: 0.0 for k in eq}
    out["dehumidifier"] = 1.0

    def litres_per_hour(humidity):
        State.air_humidity_ratio_kg_kg = humidity
        return dehumidifier_removal_kg(State, config, out, eq, 1.0) * 3600

    assert litres_per_hour(0.0054) == 0.0 and litres_per_hour(0.004) == 0.0
    assert litres_per_hour(0.0079) == pytest.approx(0.49, rel=0.01)
    assert 0 < litres_per_hour(0.006) < 0.49
    assert litres_per_hour(0.020) == pytest.approx(0.49)      # never above the rating
    out["dehumidifier"] = 0.0
    assert litres_per_hour(0.020) == 0.0


def test_heat_moisture_and_electricity_are_counted_once():
    """One second of physics with and without each device: the difference is that device's own heat."""
    config = config_from_netzero_facility(load_facility(FACILITIES["extended"]))
    weather = WeatherPoint(timestamp="2023-01-01T00:00:00", outdoor_temperature_c=20.0,
                           relative_humidity_pct=60.0, solar_w_m2=0.0)
    eq = {e.equipment_id: e for e in config.equipment}

    def air_heat_j(name, removed_kg):
        env = HydroponicEnvironment(config)
        env.reset(seed=0)
        env._heat_balance = {key: 0.0 for key in HEAT_BALANCE_KEYS}
        env._advance_physics(weather, {k: float(k == name) for k in eq}, eq, 1.0, 0.0, removed_kg)
        return env._heat_balance["air_source_j"]

    none, kg = air_heat_j(None, 0.0), 0.49 / 3600
    assert air_heat_j("grow_light", 0.0) - none == pytest.approx(320.0)
    assert air_heat_j("dehumidifier", kg) - none == pytest.approx(290.0 + kg * config.latent_heat_vaporization_j_kg)


def test_vapor_balance_closes_while_the_dehumidifier_runs():
    config = replace(config_from_netzero_facility(load_facility(FACILITIES["extended"])),
                     default_weather=WeatherPoint(outdoor_temperature_c=20.0, relative_humidity_pct=95.0))
    removed = []
    for on in (0.0, 15.0):
        env = HydroponicEnvironment(config)
        env.reset(seed=0)
        total = 0.0
        for _ in range(8):
            r = env.step({"dehumidifier": on, "main_pump": 15.0, "oxygen_pump": 15.0})
            assert abs(r.info["diagnostics"]["vapor_balance_residual_kg"]) < 1e-9
            total += r.info["resources"]["vapor_removed_by_dehumidifier_kg"]
        removed.append((total, env.state.air_humidity_ratio_kg_kg))
    assert removed[0][0] == 0.0 and 0.0 < removed[1][0] <= 0.49 * 2
    assert removed[1][1] < removed[0][1]


@pytest.mark.parametrize("humidity, outdoor_rh, exchange", [
    (0.0055, 1.0, 400.0), (0.0055, 1.0, 0.0), (0.020, 1.0, 400.0), (0.0, 1.0, 400.0), (0.020, 95.0, 0.0)])
def test_heat_and_moisture_use_the_same_removed_water_at_the_extremes(humidity, outdoor_rh, exchange):
    """Very dry air, very strong ventilation: the water taken from the air is the water that gave heat."""
    base = config_from_netzero_facility(load_facility(FACILITIES["extended"]))
    config = replace(base, equipment=tuple(
        replace(e, effects_per_hour_at_full_output={"air_exchange_per_hour": exchange}) if e.equipment_id == "vent_fan"
        else replace(e, effects_per_hour_at_full_output={"dehumidifier_l_per_hour": 50.0})
        if e.equipment_id == "dehumidifier" else e for e in base.equipment))
    eq = {e.equipment_id: e for e in config.equipment}
    out = {k: float(k in ("dehumidifier", "vent_fan")) for k in eq}
    weather = WeatherPoint(timestamp="2023-01-01T00:00:00", outdoor_temperature_c=-5.0,
                           relative_humidity_pct=outdoor_rh, solar_w_m2=0.0)
    env = HydroponicEnvironment(config)
    env.reset(seed=0)
    env.state.air_humidity_ratio_kg_kg = humidity
    kg = dehumidifier_removal_kg(env.state, config, out, eq, 300.0)
    info = advance_rootzone_crop(env.state, config, weather, out, eq, 300.0, 0.0, kg)
    assert info["vapor_removed_by_dehumidifier_kg"] == kg
    assert 0.0 <= kg <= humidity * config.effective_air_dry_mass_kg
    assert env.state.air_humidity_ratio_kg_kg >= 0.0
    assert info["vapor_added_kg"] - info["vapor_vented_kg"] - info["vapor_removed_by_cooling_kg"] - kg \
        - info["condensate_kg"] == pytest.approx(info["vapor_storage_change_kg"], abs=1e-12)


def hours(n):
    start = datetime(2023, 1, 1)
    return [WeatherPoint(timestamp=(start + timedelta(hours=h)).isoformat()) for h in range(n)]


def test_the_weather_runs_on_over_the_end_of_a_month():
    year = hours(8760)
    out = consecutive_days(year, 4, 35)
    assert len(out) == 35 * 24 and out[0].timestamp == "2023-04-01T00:00:00" and out[-1].timestamp == "2023-05-05T23:00:00"
    assert consecutive_days(year, 12, 31)[-1].timestamp == "2023-12-31T23:00:00"
    for month, days in ((12, 32), (4, 0)):
        with pytest.raises(ValueError, match="days from month"):
            consecutive_days(year, month, days)


@pytest.mark.parametrize("site, grid", [("jeju", "kr_annual_2023"), ("danang", "vn_annual_2024")])
def test_all_four_runs_use_the_grid_of_their_site(monkeypatch, site, grid):
    used = []
    monkeypatch.setattr(four_configurations, "load_power", lambda _: hours(8760))
    monkeypatch.setattr(four_configurations, "run_physical_episode", lambda *a, **k: used.append(k["grid"]))
    for run in RUNS:
        four_configurations._one((*run, site, 1, 1, "basil", "normal"))
    assert used == [grid] * 4 and set(GRIDS) == set(SITES)


def test_heatwave_warms_only_its_days_and_keeps_the_moisture():
    plain = [replace(p, outdoor_temperature_c=30.0, relative_humidity_pct=80.0) for p in hours(21 * 24)]
    hot = four_configurations.scenario_weather("heatwave", plain)
    a, b = (24 * d for d in four_configurations.HEATWAVE_DAYS)
    assert hot[:a] == plain[:a] and hot[b:] == plain[b:]
    for x, y in zip(plain[a:b], hot[a:b]):
        assert y.outdoor_temperature_c == x.outdoor_temperature_c + 4.0 and y.solar_w_m2 == x.solar_w_m2
        assert humidity_ratio_from_rh(34.0, y.relative_humidity_pct, 101.325) == pytest.approx(
            humidity_ratio_from_rh(30.0, 80.0, 101.325))
    assert four_configurations.scenario_weather("degradation", plain) == plain


def test_degradation_hits_both_heat_pump_modes_at_the_same_step():
    events = four_configurations.scenario_events("degradation")
    assert {(e.step, e.kind, e.target, e.value) for e in events} == {
        (672, "degrade_device", "heat_pump_heat", 0.7), (672, "degrade_device", "heat_pump_cool", 0.7)}
    assert four_configurations.scenario_events("normal") == four_configurations.scenario_events("heatwave") == ()


@pytest.mark.parametrize("scenario, days", [("heatwave", 11), ("degradation", 7)])
def test_a_run_too_short_for_its_scenario_is_refused(scenario, days):
    with pytest.raises(ValueError, match="too short"):
        four_configurations.run_four("jeju", 1, days, scenario=scenario)


def test_a_different_grid_is_refused(runs, criteria):
    with pytest.raises(ValueError, match="condition"):
        build("t", "t", changed(runs, lambda ec: ec["grid"].update(grid_id="other")), criteria)


def test_simple_light_rule():
    noon, night = "2023-01-01T12:00:00", "2023-01-01T23:00:00"
    assert simple_light(3.0, 12.0, 0.1, noon)
    assert not simple_light(3.0, 12.0, 0.5, noon)        # enough sun
    assert not simple_light(12.0, 12.0, 0.1, noon)       # enough light today
    assert not simple_light(3.0, 12.0, 0.0, night)       # outside the photoperiod
    assert not simple_light(None, 12.0, 0.1, noon)
    assert simple_light(3.0, 12.0, 0.1, "2026-01-01T12:00:00Z")   # the clock of the synthetic weather


def run_light_day(plan, day, sun_per_hour, dli_min=12.0):
    """One day: returns (hours lit, final DLI)."""
    dli, lit = 0.0, []
    for h in range(24):
        on, _, _ = plan.decide(dli, dli_min, 17.0, 0.1, f"2023-01-{day:02d}T{h:02d}:00:00", 1.0)
        plan.note(on, 0.0, 1.0)
        if on:
            lit.append(h)
        dli += (sun_per_hour if 8 <= h < 16 else 0.0) + (plan.mol_per_hour if on else 0.0)
    return lit, dli


def test_light_plan_waits_for_the_sun_and_still_reaches_the_bound():
    plan = LightPlan(200.0)                               # 0.72 mol/m2 per hour
    run_light_day(plan, 1, 1.0)
    lit, dli = run_light_day(plan, 2, 1.0)                # 8 from the sun, 4 missing
    assert lit == list(range(14, 21)) and dli >= 12.0     # 4.5 mol needs the last seven hours
    lit, dli = run_light_day(plan, 3, 2.0)
    assert dli >= 12.0 and len(lit) <= 1                  # a brighter day needs no lamp


def test_light_plan_starts_earlier_on_a_day_duller_than_yesterday():
    plan = LightPlan(200.0)
    run_light_day(plan, 1, 1.5)
    run_light_day(plan, 2, 1.5)
    lit, dli = run_light_day(plan, 3, 0.75)               # half of yesterday's sun
    assert dli >= 12.0 and lit[0] < 12


def run_shaded_day(plan, day, sun_per_hour, when_free=False):
    """One day of the curtain alone: (hours closed, final DLI, positions)."""
    dli, closed, positions = 0.0, [], []
    for h in range(24):
        sun = 0.9 if 8 <= h < 16 else 0.0
        _, position, _ = plan.decide(dli, 12.0, 17.0, sun, f"2023-06-{day:02d}T{h:02d}:00:00", 1.0)
        shut = position == "closed" or (position == "free" and when_free)
        plan.note(False, float(shut), 1.0)
        positions.append(position)
        if shut:
            closed.append(h)
        dli += (sun_per_hour if sun else 0.0) * (0.4 if shut else 1.0)
    return closed, dli, positions


def test_curtain_plan_keeps_the_day_between_the_light_bounds():
    for free in (False, True):
        plan = LightPlan(0.0, 0.6)
        run_shaded_day(plan, 1, 4.0, free)
        closed, dli, _ = run_shaded_day(plan, 2, 4.0, free)      # 32 mol without a curtain
        assert 12.0 <= dli <= 17.0 and closed
    plan = LightPlan(0.0, 0.6)
    run_shaded_day(plan, 1, 1.0)
    closed, dli, positions = run_shaded_day(plan, 2, 1.0, True)  # 8 mol: the light is needed
    assert closed == [] and set(positions) == {"open"} and dli == 8.0


def test_the_plan_sees_the_sunlight_behind_a_closed_curtain():
    plan = LightPlan(0.0, 0.6)
    run_shaded_day(plan, 1, 4.0, True)
    plan.decide(0.0, 12.0, 17.0, 0.0, "2023-06-02T00:00:00", 1.0)
    assert max(plan._yesterday.values()) == pytest.approx(32.0)


def test_simple_shade_rule():
    assert simple_shade(3.0, 12.0, 0.8, False) and not simple_shade(3.0, 12.0, 0.6, False)
    assert simple_shade(3.0, 12.0, 0.6, True) and not simple_shade(3.0, 12.0, 0.4, True)
    assert simple_shade(12.0, 12.0, 0.1, False) and not simple_shade(12.0, 12.0, 0.0, True)   # enough light; night


def test_curtain_stops_the_same_share_of_heat_and_of_crop_light():
    config = config_from_netzero_facility(load_facility(FACILITIES["basic"]))
    eq = {e.equipment_id: e for e in config.equipment}
    assert eq["vent_fan"].effects_per_hour_at_full_output["air_exchange_per_hour"] == pytest.approx(60.0)
    weather = WeatherPoint(timestamp="2023-01-01T12:00:00", outdoor_temperature_c=25.0, solar_w_m2=800.0)
    heat, light = [], []
    for closed in (0.0, 1.0):
        env = HydroponicEnvironment(config)
        env.reset(seed=0)
        env._heat_balance = {key: 0.0 for key in HEAT_BALANCE_KEYS}
        out = {k: closed if k == "shade_curtain" else 0.0 for k in eq}
        env._advance_physics(weather, out, eq, 1.0, 0.0)
        heat.append(env._heat_balance["air_source_j"])
        light.append(advance_rootzone_crop(env.state, config, weather, out, eq, 1.0, 0.0)["ppfd_umol_m2_s"])
    assert heat[1] / heat[0] == pytest.approx(0.4) and light[1] / light[0] == pytest.approx(0.4)


def test_lamp_never_runs_under_a_closed_curtain(runs):
    for result, _, device_set in runs:
        for row in result.environment_trace:
            action = row["action"]["feasible"]
            assert not (action.get("grow_light", 0) > 0 and action["shade_curtain"] > 0)


def test_float_valve_keeps_the_tank_filled_and_the_water_balance_closed():
    config = config_from_netzero_facility(load_facility(FACILITIES["basic"]))
    assert config.reservoir.float_valve_volume_l == 95.0
    thirsty = replace(config, reservoir=replace(config.reservoir, crop_water_uptake_l_per_hour=2.0))
    volumes = []
    for reservoir in (thirsty.reservoir, replace(thirsty.reservoir, float_valve_volume_l=None)):
        env = HydroponicEnvironment(replace(thirsty, reservoir=reservoir))
        env.reset(seed=0)
        water_in = water_out = 0.0
        for _ in range(48):
            r = env.step({"main_pump": 15.0, "oxygen_pump": 15.0})
            water_in += r.info["resources"]["water_in_l"]
            water_out += r.info["resources"]["water_out_l"]
        volumes.append(env.state.reservoir_volume_l)
        assert env.state.reservoir_volume_l == pytest.approx(100.0 + water_in - water_out, abs=1e-6)
    assert volumes[0] == pytest.approx(95.0, abs=0.5) and volumes[1] < 80.0


def test_controllers_never_dry_and_air_the_house_together(runs):
    for result, _, device_set in runs:
        if device_set == "extended":
            for row in result.environment_trace:
                action = row["action"]["feasible"]
                assert not (action["dehumidifier"] > 0 and action["vent_fan"] > 0)


def test_both_controllers_use_the_light(runs):
    for result, _, device_set in runs:
        if device_set == "extended":
            assert any(row["action"]["feasible"]["grow_light"] > 0 for row in result.environment_trace)


def test_four_runs_share_everything_but_controller_and_devices(runs, criteria):
    data = build("t", "t", runs, criteria)
    assert {(r["controller"], r["device_set"]) for r in data["runs"]} == {
        (c, d) for c in ("standard", "adaptive") for d in ("basic", "extended")}


def changed(runs, edit):
    result, facility, device_set = runs[1]                # standard, extended
    result = copy.copy(result)
    result.episode_config = copy.deepcopy(result.episode_config)
    edit(result.episode_config)
    return [runs[0], (result, facility, device_set), *runs[2:]]


@pytest.mark.parametrize("edit", [
    lambda ec: ec["initial_state"]["actuator_output"].update(vent_fan=1.0),
    lambda ec: ec["initial_state"]["actuator_on_seconds"].update(main_pump=5.0),
    lambda ec: ec["initial_state"].update(air_temperature_c=10.0),
    lambda ec: ec["config"]["equipment"][0].update(rated_power_w=1.0),
    lambda ec: ec["config"].update(envelope_ua_w_k=1.0),
])
def test_a_hidden_difference_is_refused(runs, criteria, edit):
    with pytest.raises(ValueError, match="condition"):
        build("t", "t", changed(runs, edit), criteria)


def test_the_state_of_an_added_device_is_not_a_difference(runs, criteria):
    build("t", "t", changed(runs, lambda ec: None), criteria)
