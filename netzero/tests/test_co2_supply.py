"""A simple CO2 supply: only in the light, only up to the level, and all of it counted."""
import pytest

from hydroponic_env import photosynthesis
from netzero.co2_supply import Supply

INPUTS = {"outdoor_ppm": 420.0, "par_w_m2": 100.0, "air_c": 24.0, "growth_factor": 1.0, "exchange_per_hour": 0.5,
          "air_dry_mass_kg": 36.0, "area_m2": 8.0, "dt_seconds": 300.0}


def test_supply_tops_up_and_counts_what_it_adds():
    supply = Supply(400.0)
    got = supply.step(250.0, 0.1, **INPUTS)
    assert got == photosynthesis.step(400.0, 0.1, **INPUTS)
    assert got[1] > photosynthesis.step(250.0, 0.1, **INPUTS)[1]
    assert supply.added_kg == pytest.approx(photosynthesis.co2_kg(150.0, 36.0))


@pytest.mark.parametrize("co2, biomass, par", [(250.0, 0.1, 0.0), (410.0, 0.1, 100.0), (250.0, 0.0, 100.0)])
def test_no_supply_in_the_dark_above_the_level_or_without_a_crop(co2, biomass, par):
    supply, inputs = Supply(400.0), {**INPUTS, "par_w_m2": par}
    assert supply.step(co2, biomass, **inputs) == photosynthesis.step(co2, biomass, **inputs)
    assert supply.added_kg == 0
