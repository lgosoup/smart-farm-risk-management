"""Step 24: indoor CO2, photosynthesis, respiration and structural heat capacity."""
import math

import pytest

from hydroponic_env import CropConfig, EnvironmentConfig, HydroponicEnvironment, photosynthesis as ps
from hydroponic_env.config import WeatherPoint, config_from_netzero_facility
from netzero.facility import load_facility

AIR = 36.0  # kg, 30 m3


def step(ppm=420.0, biomass=0.1, **kw):
    base = dict(outdoor_ppm=420.0, par_w_m2=150.0, air_c=22.0, growth_factor=1.0, exchange_per_hour=0.5,
                air_dry_mass_kg=AIR, area_m2=8.0, dt_seconds=300.0)
    return ps.step(ppm, biomass, **{**base, **kw})


def test_day_draws_co2_down_and_night_adds_it():
    day, grown, _ = step()
    night, shrunk, flows = step(par_w_m2=0.0)
    assert day < 420 < night
    assert grown > 0.1 > shrunk and flows["co2_uptake_kg"] == 0


def test_ventilation_pulls_co2_towards_outdoors():
    gaps = [abs(step(ppm=900.0, biomass=0.0, exchange_per_hour=n, dt_seconds=3600)[0] - 420) for n in (0, .5, 6, 60)]
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[0] == pytest.approx(480) and gaps[2] == pytest.approx(480 * math.exp(-6))


def test_photosynthesis_responds_to_light_co2_and_temperature():
    def p(par=150.0, air=22.0, c=7.6e-4, x=0.1):
        return ps.gross_photosynthesis_kg_m2_s(par, air, c, x)

    assert p(par=300) > p() > p(par=50) > p(par=0) == 0
    assert p(c=1.5e-3) > p() and p(c=ps.CO2_COMPENSATION_KG_M3) == 0
    assert p(air=22) > p(air=10) and p(air=22) > p(air=35) and p(air=45) == 0
    # a cooler night costs less: respiration doubles every 10 degC
    assert ps.respiration_factor(28) == pytest.approx(2 * ps.respiration_factor(18))


def test_light_use_stays_near_the_quantum_yield_limit():
    mol_co2_per_mol_photons = ps.LIGHT_USE_KG_PER_J_PAR / 0.04401 / (4.57e-6)
    assert 0.05 < mol_co2_per_mol_photons < 0.08


@pytest.mark.parametrize("dt", [300.0, 3600.0])
def test_balance_closes_and_never_falls_below_the_compensation_point(dt):
    ppm = 420.0
    for _ in range(50):
        before = ppm
        ppm, _, f = step(ppm, biomass=0.3, par_w_m2=400.0, exchange_per_hour=0.0, dt_seconds=dt)
        stored = ps.co2_kg(ppm, AIR) - ps.co2_kg(before, AIR)
        assert stored == pytest.approx(f["co2_respired_kg"] - f["co2_uptake_kg"] - f["co2_vented_kg"], abs=1e-12)
    assert ps.co2_kg(ppm, AIR) / (AIR / ps.DRY_AIR_KG_M3) >= ps.CO2_COMPENSATION_KG_M3


def test_result_hardly_depends_on_the_substep():
    one = step(dt_seconds=900.0)[0]
    ppm, x = 420.0, 0.1
    for _ in range(90):
        ppm, x, _ = step(ppm, x, dt_seconds=10.0)
    assert one == pytest.approx(ppm, rel=0.05)


def test_environment_reports_co2_and_closes_the_balance():
    crop = CropConfig("basil", initial_lai=2.0)
    weather = WeatherPoint(outdoor_temperature_c=22, solar_w_m2=400, outdoor_co2_ppm=430)
    env = HydroponicEnvironment(EnvironmentConfig("t", crop=crop, air_volume_m3=30.0, infiltration_per_hour=.5))
    env.reset(seed=0, weather=weather)
    assert env.state.air_co2_ppm == 430
    r = env.step({}, weather=weather)
    assert env.state.air_co2_ppm < 430 and r.info["resources"]["co2_uptake_kg"] > 0
    assert abs(r.info["diagnostics"]["co2_balance_residual_kg"]) < 1e-12
    assert r.info["resources"]["carbon_kg"] == 0  # indoor CO2 is not an emission


def test_structure_slows_the_air_but_not_the_ventilation_loss():
    config = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
    assert config.thermal_capacity_air_j_k + config.structure_heat_capacity_j_k == pytest.approx(12 * 30000)
    assert config_from_netzero_facility(load_facility("small_rack")).structure_heat_capacity_j_k == 0
    sun = WeatherPoint(outdoor_temperature_c=25, solar_w_m2=500)
    temperatures = []
    for extra in (0.0, 300000.0):
        env = HydroponicEnvironment(EnvironmentConfig("t", thermal_capacity_air_j_k=36000.0, solar_floor_area_m2=12.0,
                                                      structure_heat_capacity_j_k=extra))
        env.reset(seed=0, weather=sun)
        env.step({}, weather=sun)
        temperatures.append(env.state.air_temperature_c)
    assert temperatures[0] > temperatures[1] > 25
