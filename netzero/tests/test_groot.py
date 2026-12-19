from hydroponic_env.config import EnergyConfig, WeatherPoint
from hydroponic_env.energy import dispatch_power


def test_no_grid_charging():
    power = dispatch_power(load_w=100, weather=WeatherPoint(), air_temperature_c=20,
                           duration_seconds=900, grid=None, battery_soc=0.1,
                           energy=EnergyConfig(battery_capacity_wh=500, battery_max_charge_w=200),
                           battery_charge_request_w=100)
    assert power["grid_import_w"] == 100
    assert power["battery_charge_w"] == 0


def test_automatic_storage():
    from hydroponic_env.energy import size_supply
    sun = WeatherPoint(solar_w_m2=800)
    config = size_supply(24, [sun]*12 + [WeatherPoint()]*12, 100)
    assert config.battery_capacity_wh == 4100
    args = dict(load_w=300, energy=config, air_temperature_c=20, duration_seconds=3600, grid=None)
    day = dispatch_power(weather=sun, battery_soc=0.1, **args)
    assert day["battery_charge_w"] > 0
    night = dispatch_power(weather=WeatherPoint(), battery_soc=day["battery_soc"], **args)
    assert night["battery_discharge_w"] == 300
    assert night["grid_import_w"] == 0
