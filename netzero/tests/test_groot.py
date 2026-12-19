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


def test_local_calendar_and_gap():
    import pytest
    from datetime import datetime, timedelta
    from netzero.power import parse_power, FIELDS
    start = datetime(2022,12,31,15)
    values = {(start+timedelta(hours=i)).strftime("%Y%m%d%H"):1 for i in range(8762)}
    data = {"header":{"time_standard":"UTC","fill_value":-999},
            "parameters":{FIELDS[2]:{"units":"Wh/m^2"}},
            "properties":{"parameter":dict.fromkeys(FIELDS,values)}}
    for offset in [7,9]:
        rows = parse_power(data,offset)
        assert len(rows)==8760
        assert rows[0].timestamp == f"2023-01-01T00:00:00+0{offset}:00"
        assert rows[-1].timestamp.startswith("2023-12-31T23")
    del values["2022123115"]
    with pytest.raises(ValueError):
        parse_power(data,9)


def test_basil_limits():
    from netzero.safety import Safety
    from netzero.fuzzy import get_crop_model
    check = Safety(get_crop_model("basil"))
    check.record("water_temperature",30,0.25)
    assert check.failures == set()
    check.record("water_temperature",30.1,0.25)
    check.record("dli",6.9,24)
    assert check.failures == {"water_temperature","dli"}
    assert check.stats["water_temperature_longest_h"] == 0.5


def test_savings_gate():
    from netzero.batch import savings
    base = dict(safety_pass=True,numeric_in_range_rate=.9,kwh=10)
    assert savings(base,dict(base,kwh=8),"kwh")==20
    assert savings(base,dict(base,kwh=8,safety_pass=False),"kwh") is None
    assert savings(base,dict(base,kwh=8,numeric_in_range_rate=.8),"kwh") is None
