from hydroponic_env.config import EnergyConfig, WeatherPoint
from hydroponic_env.energy import dispatch_power


def test_no_grid_charging():
    power = dispatch_power(
        load_w=100,
        weather=WeatherPoint(),
        air_temperature_c=20,
        duration_seconds=900,
        grid=None,
        battery_soc=0.1,
        energy=EnergyConfig(battery_capacity_wh=500, battery_max_charge_w=200),
        battery_charge_request_w=100,
    )
    assert power["grid_import_w"] == 100
    assert power["battery_charge_w"] == 0


def test_automatic_storage():
    from hydroponic_env.energy import size_supply

    sun = WeatherPoint(solar_w_m2=800)
    config = size_supply(24, [sun] * 12 + [WeatherPoint()] * 12, 100)
    assert config.battery_capacity_wh == 4100
    args = {
        "load_w": 300,
        "energy": config,
        "air_temperature_c": 20,
        "duration_seconds": 3600,
        "grid": None,
    }
    day = dispatch_power(weather=sun, battery_soc=0.1, **args)
    assert day["battery_charge_w"] > 0
    night = dispatch_power(
        weather=WeatherPoint(), battery_soc=day["battery_soc"], **args
    )
    assert night["battery_discharge_w"] == 300
    assert night["grid_import_w"] == 0


def test_local_calendar_and_gap():
    from datetime import datetime, timedelta

    import pytest

    from netzero.power import FIELDS, parse_power

    start = datetime(2022, 12, 31, 15)
    values = {(start + timedelta(hours=i)).strftime("%Y%m%d%H"): 1 for i in range(8762)}
    data = {
        "header": {"time_standard": "UTC", "fill_value": -999},
        "parameters": {FIELDS[2]: {"units": "Wh/m^2"}},
        "properties": {"parameter": dict.fromkeys(FIELDS, values)},
    }
    for offset in [7, 9]:
        rows = parse_power(data, offset)
        assert len(rows) == 8760
        assert rows[0].timestamp == f"2023-01-01T00:00:00+0{offset}:00"
        assert rows[-1].timestamp.startswith("2023-12-31T23")
    del values["2022123115"]
    with pytest.raises(ValueError):
        parse_power(data, 9)


def test_basil_limits():
    from netzero.fuzzy import get_crop_model
    from netzero.safety import Safety

    check = Safety(get_crop_model("basil"))
    check.record("water_temperature", 30, 0.25)
    assert check.failures == set()
    check.record("water_temperature", 30.1, 0.25)
    check.record("dli", 6.9, 24)
    assert check.failures == {"water_temperature", "dli"}
    assert check.stats["water_temperature_longest_h"] == 0.5


def test_savings_gate():
    from netzero.batch import savings

    base = {"safety_pass": True, "numeric_in_range_rate": 0.9, "kwh": 10}
    assert savings(base, dict(base, kwh=8), "kwh") == 20
    assert savings(base, dict(base, kwh=8, safety_pass=False), "kwh") is None
    # Joint overlap is descriptive when both runs pass every configured threshold.
    assert savings(base, dict(base, kwh=8, numeric_in_range_rate=0.8), "kwh") == 20
    assert savings(dict(base, safety_pass=False), dict(base, kwh=8), "kwh") is None


def test_greenhouse_load_and_limits():
    import pytest

    from hydroponic_env.config import config_from_netzero_facility
    from netzero.experiment import run_physical_episode
    from netzero.facility import load_facility

    name = "evaluation_greenhouse"
    cfg = config_from_netzero_facility(load_facility(name))
    assert cfg.envelope_ua_w_k == pytest.approx(4 * 47 + 0.335 * 0.5 * 30)
    for crop, limit in [("lettuce", 24), ("basil", 27)]:
        metrics = run_physical_episode(
            name,
            "A",
            crop=crop,
            with_trace=False,
            hourly_weather=[WeatherPoint(timestamp="2023-01-01T00:00:00+09:00")] * 24,
            energy_config=EnergyConfig(auxiliary_load_w=60),
        ).metrics
        assert metrics["water_temp_limit_c"] == limit
        assert metrics["total_load_kwh"] - metrics["energy_kwh"] == pytest.approx(1.44)
        assert metrics["kwh_m2_day"] == pytest.approx(metrics["total_load_kwh"] / 8)
        assert metrics["dli_rate"] == 0
        assert not metrics["safety_pass"]


def test_outage_auxiliary_is_not_local_generation():
    import pytest

    from hydroponic_env.scenarios import ScenarioEvent
    from netzero.experiment import run_physical_episode

    m = run_physical_episode(
        "evaluation_greenhouse",
        "A",
        with_trace=False,
        scenario_events=[ScenarioEvent(0, "grid_outage", duration_steps=4)],
        energy_config=EnergyConfig(auxiliary_load_w=60),
    ).metrics
    assert m["unmet_load_kwh"] >= 0.06
    assert m["ssr"] == pytest.approx(0)
    assert m["total_load_kwh"] == pytest.approx(m["grid_import_kwh"])


def test_full_storage_curtails_and_empty_storage_uses_grid():
    from dataclasses import replace

    import pytest

    config = EnergyConfig(
        pv_kwp=1,
        battery_capacity_wh=500,
        battery_max_charge_w=500,
        battery_max_discharge_w=500,
    )
    args = {
        "load_w": 100,
        "duration_seconds": 900,
        "grid": None,
        "air_temperature_c": 35,
        "weather": WeatherPoint(outdoor_temperature_c=0, solar_w_m2=800),
    }
    full = dispatch_power(energy=config, battery_soc=0.9, **args)
    assert full["pv_w"] == pytest.approx(800 * 0.86 * 0.96)
    assert full["pv_curtailment_w"] == pytest.approx(full["pv_w"] - 100)
    assert full["grid_export_w"] == 0
    limited = dispatch_power(energy=config, battery_soc=0.1, **args)
    assert limited["battery_charge_w"] == 200
    empty = dispatch_power(energy=replace(config, pv_kwp=0), battery_soc=0.1, **args)
    assert empty["grid_import_w"] == 100


def test_basil_canopy_wetness_and_day_night():
    from types import SimpleNamespace

    from hydroponic_env.rootzone import humidity_ratio_from_rh
    from netzero.fuzzy import get_crop_model
    from netzero.safety import Safety

    check = Safety(get_crop_model("basil"))
    state = SimpleNamespace(
        air_temperature_c=25,
        canopy_temperature_c=10,
        air_humidity_ratio_kg_kg=humidity_ratio_from_rh(25, 65, 101.325),
        dissolved_oxygen_mg_l=6,
    )
    for _ in range(15):
        check.step(state, {}, 101.325, True, False, 0.25)
    assert not check.failures
    check.step(state, {}, 101.325, False, False, 0.25)
    assert check.failures == {"wet"}
    assert check.stats["air_night_max_deviation"] == 1
    assert check.stats["air_day_max_deviation"] == 0


def test_paired_layout(monkeypatch):
    from types import SimpleNamespace

    from netzero import batch

    monkeypatch.setattr(
        batch, "load_power", lambda *args: [WeatherPoint(solar_w_m2=500)] * 24
    )
    calls = []

    def episode(facility, controller, **kwargs):
        calls.append((controller, kwargs))
        return SimpleNamespace(
            metrics={
                "safety_pass": True,
                "numeric_in_range_rate": 1,
                "total_load_kwh": 24,
                "co2e_total_kg": 10,
            }
        )

    monkeypatch.setattr(batch, "run_physical_episode", episode)
    policy = batch.SafetyPolicy(0.95, 0.25, "essential")
    rows = batch.group(
        ("jeju", "lettuce", 0, "evaluation_greenhouse", 60, None), policy
    )
    assert all(kwargs["safety_policy"] == policy for _, kwargs in calls)
    assert len(calls) == 8
    assert len(rows) == 12
    assert sum(r["primary"] for r in rows) == 6
    assert calls[0][0] == "A" and calls[0][1]["energy_config"].pv_kwp == 0
    assert len({r["pv_kwp"] for r in rows if r["label"].endswith("-pv")}) == 1
    assert all(kwargs["energy_config"].auxiliary_load_w == 60 for _, kwargs in calls)
    assert all(kwargs["scenario_events"] for _, kwargs in calls[4:])


def test_flow_is_instantaneous_and_tracks_pump_degradation():
    from dataclasses import replace

    import pytest

    from hydroponic_env.config import config_from_netzero_facility
    from hydroponic_env.environment import HydroponicEnvironment
    from netzero.facility import load_facility

    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    with pytest.raises(ValueError):
        replace(cfg, flow_reference_l_min=0)
    for ref in (10, 20):
        env = HydroponicEnvironment(replace(cfg, flow_reference_l_min=ref))
        env.reset()
        for _ in range(4):
            env.step({"main_pump": 15})
            assert env.state.flow_ratio == pytest.approx(10 / ref)
        env.degrade_device("main_pump", 0.5)
        env.step({"main_pump": 15})
        assert env.state.flow_ratio == pytest.approx(5 / ref)


def test_policy_options_and_hazard_overlap():
    import argparse
    from types import SimpleNamespace

    import pytest

    from hydroponic_env.rootzone import humidity_ratio_from_rh
    from netzero.fuzzy import get_crop_model
    from netzero.safety import Safety, SafetyPolicy, add_safety_options

    parser = argparse.ArgumentParser()
    add_safety_options(parser)
    defaults = SafetyPolicy.from_args(parser.parse_args([]))
    assert defaults == SafetyPolicy(1, 0, "all")
    policy = SafetyPolicy.from_args(
        parser.parse_args(
            [
                "--minimum-rate",
                "0.95",
                "--allowed-danger-h",
                "0.25",
                "--unmet-scope",
                "essential",
            ]
        )
    )
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SafetyPolicy(allowed_danger_h=bad)
    for settings in [policy, defaults, SafetyPolicy(0.95, 0), SafetyPolicy(0.96, 0.25)]:
        check = Safety(get_crop_model("basil"), settings)
        state = SimpleNamespace(
            air_temperature_c=25,
            canopy_temperature_c=25,
            air_humidity_ratio_kg_kg=humidity_ratio_from_rh(25, 65, 101.325),
            dissolved_oxygen_mg_l=6,
        )
        for _ in range(19):
            check.step(state, {"water_temperature": 25}, 101.325, True, False, 0.25)
        state.dissolved_oxygen_mg_l = 3
        check.step(state, {"water_temperature": 31}, 101.325, True, False, 0.25)
        m = check.metrics(0)
        assert m["crop_danger_h"] == 0.25
        assert m["safety_pass"] == (settings == policy)
        assert m["minimum_rate"] == settings.minimum_rate
        assert m["allowed_danger_h"] == settings.allowed_danger_h
        assert m["unmet_scope"] == settings.unmet_scope
        assert check.metrics(1, 0)["safety_pass"] == (settings == policy)
        assert not check.metrics(1, 0.01)["safety_pass"]


def test_essential_load_accounting():
    from dataclasses import replace

    import pytest

    from hydroponic_env.config import config_from_netzero_facility
    from hydroponic_env.environment import HydroponicEnvironment
    from netzero.facility import load_facility

    cfg = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    cfg = replace(
        cfg, energy=EnergyConfig(auxiliary_load_w=60, grid_available_fraction=0)
    )
    env = HydroponicEnvironment(cfg)
    env.reset()
    resources = env.step({"main_pump": 15, "oxygen_pump": 15}).info["resources"]
    assert resources["essential_unmet_kwh"] == pytest.approx(
        resources["unmet_load_kwh"] - 0.015
    )
    assert resources["unmet_load_kwh"] > resources["essential_unmet_kwh"]
    assert env.state.flow_ratio == 0
