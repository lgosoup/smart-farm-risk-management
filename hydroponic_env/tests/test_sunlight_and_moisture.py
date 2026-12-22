"""Step 23: sunlight entering the house, leaks and cooling-coil moisture."""
from dataclasses import replace

import pytest

from hydroponic_env import CropConfig, EnvironmentConfig, HydroponicEnvironment
from hydroponic_env.config import EquipmentConfig, WeatherPoint, config_from_netzero_facility
from hydroponic_env.equipment_data import HP_COOL_COIL_HUMIDITY_KG_KG
from hydroponic_env.rootzone import humidity_ratio_from_rh
from netzero.facility import load_facility

SUN = WeatherPoint(outdoor_temperature_c=25.0, relative_humidity_pct=60.0, solar_w_m2=500.0,
                   timestamp="2023-08-01T12:00:00+07:00")
DARK = replace(SUN, solar_w_m2=0.0)
COOLER = EquipmentConfig("cool", "min", (0.0, 15.0), rated_power_w=800.0, thermal_target="air",
                         capacity_curve_outdoor=((20.0, -2600.0), (40.0, -2600.0)),
                         cop_table_indoor_c=(27.0,), cop_table_outdoor_c=(20.0, 40.0), cop_table=((4.0, 4.0),),
                         sensible_heat_ratio=0.76)


def house(**kw):
    base = dict(facility_id="t", decision_interval_minutes=15, physics_step_minutes=5,
                envelope_ua_w_k=100.0, water_air_ua_w_k=0.0, air_volume_m3=30.0)
    env = HydroponicEnvironment(EnvironmentConfig(**{**base, **kw}))
    return env


def step(env, weather, **action):
    env.reset(seed=0, weather=weather)
    return env.step(action, weather=weather)


def test_crop_light_uses_the_par_share_once():
    r = step(house(crop=CropConfig("basil", "basil", "x"), cover_solar_transmittance=0.75), SUN)
    ppfd = r.info["diagnostics"]["completed_days"], r.info["rootzone"]["daily_dli_mol_m2"] / 900 * 1e6
    # total sunlight to photons: 1.96-2.3 umol/J in the literature, here 0.48 x 4.57
    assert ppfd[1] == pytest.approx(500 * 0.75 * 0.48 * 4.57)
    assert 1.96 <= 0.48 * EnvironmentConfig("t").par_to_ppfd_umol_per_j <= 2.3
    c = EnvironmentConfig("t")
    assert c.par_to_ppfd_umol_per_j * c.photon_energy_j_per_umol == pytest.approx(1.0)


def test_entering_sun_heats_the_air_less_transpiration():
    crop = CropConfig("basil", "basil", "x", initial_lai=3.0)
    env = house(crop=crop, solar_floor_area_m2=12.0, cover_solar_transmittance=0.75, cultivation_area_m2=8.0)
    r = step(env, SUN)
    entered = 500 * 0.75 * 12 * 900
    latent = r.info["resources"]["transpiration_l"] * env.config.latent_heat_vaporization_j_kg
    assert latent > 0.02 * entered
    assert r.info["heat_balance"]["air_source_j"] == pytest.approx(entered - latent, rel=1e-9)
    assert abs(r.info["heat_balance"]["air_residual_j"]) < 1e-3


def test_leaks_carry_moisture_without_a_second_heat_loss():
    dry = replace(DARK, relative_humidity_pct=20.0)
    results = {}
    for rate in (0.0, 0.5):
        env = house(infiltration_per_hour=rate)
        env.reset(seed=0, weather=DARK)
        r = env.step({}, weather=dry)
        results[rate] = env.state.air_temperature_c, env.state.air_humidity_ratio_kg_kg, r
    assert results[0.5][0] == results[0.0][0]
    assert results[0.5][1] < results[0.0][1]
    assert abs(results[0.5][2].info["diagnostics"]["vapor_balance_residual_kg"]) < 1e-12


@pytest.mark.parametrize("rh", [95.0, 50.0, 20.0])
def test_cooling_removes_moisture_only_from_humid_air(rh):
    weather = replace(DARK, relative_humidity_pct=rh)
    env = house(equipment=(COOLER,), envelope_ua_w_k=500.0)
    r = step(env, weather, cool=15.0)
    removed = r.info["resources"]["vapor_removed_by_cooling_kg"]
    limit = 2600 * (1 / 0.76 - 1) * 900 / 2.45e6
    assert 0 <= removed <= limit
    assert (removed > 0) == (humidity_ratio_from_rh(25.0, rh, 101.325) > HP_COOL_COIL_HUMIDITY_KG_KG)
    assert abs(r.info["diagnostics"]["vapor_balance_residual_kg"]) < 1e-12
    assert env.state.air_humidity_ratio_kg_kg >= min(
        HP_COOL_COIL_HUMIDITY_KG_KG, humidity_ratio_from_rh(25.0, rh, 101.325)) - 1e-12


def test_no_moisture_removal_when_cooling_is_off_and_none_from_heating():
    assert step(house(equipment=(COOLER,)), DARK).info["resources"]["vapor_removed_by_cooling_kg"] == 0
    config = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    shr = {item.equipment_id: item.sensible_heat_ratio for item in config.equipment}
    assert shr["heat_pump_heat"] == 1.0 and shr["heat_pump_cool"] == 0.76


def test_facility_supplies_floor_cover_and_leak_rate():
    config = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    assert (config.solar_floor_area_m2, config.cover_solar_transmittance, config.infiltration_per_hour) == (12, .75, .5)
    rack = config_from_netzero_facility(load_facility("small_rack"))
    assert (rack.solar_floor_area_m2, rack.cover_solar_transmittance, rack.infiltration_per_hour) == (None, 1.0, 0.0)


@pytest.mark.parametrize("bad", [{"cover_solar_transmittance": 0.0}, {"cover_solar_transmittance": 1.1},
                                 {"solar_floor_area_m2": 0.0}, {"infiltration_per_hour": -1.0}])
def test_invalid_values_are_refused(bad):
    with pytest.raises(ValueError):
        EnvironmentConfig("t", **bad)
