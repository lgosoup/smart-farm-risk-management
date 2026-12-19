from hydroponic_env.config import EnergyConfig, WeatherPoint
from hydroponic_env.energy import dispatch_power


def test_no_grid_charging():
    power = dispatch_power(load_w=100, weather=WeatherPoint(), air_temperature_c=20,
                           duration_seconds=900, grid=None, battery_soc=0.1,
                           energy=EnergyConfig(battery_capacity_wh=500, battery_max_charge_w=200),
                           battery_charge_request_w=100)
    assert power["grid_import_w"] == 100
    assert power["battery_charge_w"] == 0
