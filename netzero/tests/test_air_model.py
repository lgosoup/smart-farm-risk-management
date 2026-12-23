"""Step 26: prediction of indoor air temperature, humidity and CO2 by the adaptive controller."""
import math

import numpy as np
import pytest

from hydroponic_env.config import WeatherPoint
from netzero.air_model import MIN_UPDATES, AirModel, OutdoorAir
from netzero.controllers import LEARNED_CRITERIA, Context, make_controller
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.temperature_schedule import AirBand
from netzero.tests.test_safety_alignment import _greenhouse, _obs

OUT = OutdoorAir.from_weather(WeatherPoint(outdoor_temperature_c=10.0, relative_humidity_pct=60.0))
FULL = 15.0


def plant(x, u, sun):
    """A made-up greenhouse with known coefficients (temperature and CO2 only)."""
    t = x["air_temperature"]
    fan = u.get("vent_fan", 0.0) / FULL
    return {**x, "air_temperature": t + (0.35 + 0.15 * fan) * (OUT.temperature_c - t) + 12.0 * sun
            + 9.0 * u.get("heat_pump_heat", 0.0) / FULL - 5.0 * u.get("heat_pump_cool", 0.0) / FULL,
            "CO2": x["CO2"] + (0.05 + 0.5 * fan) * (420.0 - x["CO2"]) - 80.0 * sun * x["CO2"] / 420.0}


def taught(n=300, seed=1):
    rng, model = np.random.default_rng(seed), AirModel(_greenhouse())
    x = {"air_temperature": 20.0, "water_temperature": 22.0, "RH": 60.0, "CO2": 420.0}
    for _ in range(n):
        mode = rng.integers(3)
        u = {"heat_pump_heat": FULL * rng.integers(4) / 3 if mode == 0 else 0.0,
             "heat_pump_cool": FULL * rng.integers(4) / 3 if mode == 1 else 0.0, "vent_fan": FULL * rng.integers(2)}
        sun = float(rng.random())
        nxt = {**plant(x, u, sun), "water_temperature": 22.0 + rng.normal(0, 0.5)}
        model.learn_from(x, u, OUT, sun, nxt)
        x = nxt
    return model


def test_model_finds_the_effect_of_each_device():
    model, x = taught(), {"air_temperature": 20.0, "water_temperature": 22.0, "RH": 60.0, "CO2": 400.0}
    for u in ({}, {"heat_pump_heat": 5.0}, {"heat_pump_cool": 15.0}, {"vent_fan": 15.0}):
        got, true = model.predict_air(x, u, OUT, 0.3), plant(x, u, 0.3)
        assert got["air_temperature"] == pytest.approx(true["air_temperature"], abs=0.4)
        assert got["CO2"] == pytest.approx(true["CO2"], abs=5.0)
        assert 0.0 <= got["RH"] <= 100.0


def test_a_missing_reading_is_neither_learned_nor_predicted():
    model = AirModel(_greenhouse())
    x = {"air_temperature": 20.0, "water_temperature": 22.0, "RH": 60.0, "CO2": 420.0}
    no_rh = {k: v for k, v in x.items() if k != "RH"}
    assert "RH" not in model.predict_air(no_rh, {}, OUT, 0.0)
    model.learn_from(no_rh, {}, OUT, 0.0, x)
    assert (model.models["vapor_g_kg"].n, model.models["air_temperature"].n) == (0, 1)
    assert model.learn_from({**x, "air_temperature": None}, {}, OUT, 0.0, x) == {}


class _Weather:
    """Climate view with weather points, like the one of a physical run."""

    def __init__(self, outdoor):
        self.point = WeatherPoint(outdoor_temperature_c=outdoor, relative_humidity_pct=60.0)

    def outdoor_temp(self, _):
        return self.point.outdoor_temperature_c

    def sun(self, _):
        return 0.0

    def point_at(self, _):
        return self.point


def _adaptive(model=None):
    c = make_controller("D", _greenhouse(), get_crop_model("basil"))
    if model is not None:
        c.air = model
    return c


def _ctx(outdoor=10.0, band=AirBand("night", 18.5, 21.0)):
    return Context(0, _Weather(outdoor), load_grid("kr_stylized"), time_h=0.0, step_h=0.25,
                   timestamp="2023-01-01T00:00:00+09:00", air_band=band)


def test_air_is_predicted_only_after_enough_learning():
    obs = _obs(CO2=420.0)
    _, info = _adaptive().decide(obs, _ctx())
    assert info["safety"]["predicted_criteria"] == sorted(LEARNED_CRITERIA)
    model = taught()
    for vm in model.models.values():
        vm.n = MIN_UPDATES
    _, info = _adaptive(model).decide(obs, _ctx())
    assert {"air", "humidity"} <= set(info["safety"]["predicted_criteria"])
    assert "CO2" in info["pred_next"]
    for vm in model.models.values():
        vm.n = MIN_UPDATES - 1
    _, info = _adaptive(model).decide(obs, _ctx())
    assert "air" not in info["safety"]["predicted_criteria"]


def _taught_controller():
    model = taught()
    model.models["vapor_g_kg"].n = 0   # judge the temperature alone here
    return _adaptive(model)


def test_prediction_heats_before_the_air_leaves_the_band():
    """20 degC is inside the band, but at 10 degC outside it falls below 18.5 within a step."""
    u, info = _taught_controller().decide(_obs(air_temperature=20.0, CO2=420.0), _ctx())
    assert u["heat_pump_heat"] > 0
    assert info["pred_next"]["air_temperature"] > 18.0


def test_never_heats_and_cools_together_and_fuel_is_a_backup():
    c = _taught_controller()
    for air in (5.0, 12.0, 18.0, 20.0, 24.0, 30.0):
        u, _ = c.decide(_obs(air_temperature=air, CO2=420.0), _ctx())
        assert not (u["heat_pump_heat"] or u["fuel_heater"]) or not u["heat_pump_cool"]
        assert not u["fuel_heater"] or u["heat_pump_heat"] == FULL
    c.set_unavailable({"heat_pump_heat", "heat_pump_cool"})
    assert c._allowed({"fuel_heater": FULL})   # the backup may run alone when the heat pump is out


def test_observed_danger_still_comes_first():
    """Even with a trained model, nothing may cool air that is below its danger line."""
    danger = get_crop_model("basil").profile["danger_limits"]["air_night"][0]
    model = taught()
    vm = model.models["air_temperature"]
    vm.theta = -vm.theta   # a model that is wrong about every direction
    u, info = _adaptive(model).decide(_obs(air_temperature=danger - 2.0, CO2=420.0), _ctx(outdoor=danger - 12.0))
    assert info["safety"]["observed_dangers"] == ["air"]
    assert u["heat_pump_cool"] == 0 and u["vent_fan"] == 0
    assert math.isfinite(info["objective"])


def test_environment_reports_co2_with_its_unit():
    from hydroponic_env.controller_adapters import SIGNAL_UNITS
    from netzero.tests.test_module_contracts import _run
    values = _run("A").environment_trace[0]["observation"]["values"]
    assert SIGNAL_UNITS["CO2"] == "ppm" and 300.0 < values["CO2"] < 600.0


class _FixedAir:
    """Air model stand-in: the prediction is a given function of the control."""

    def __init__(self, humidity):
        self.humidity = humidity

    def ready(self, _):
        return True

    def predict_air(self, readings, u, outdoor, sun):
        return {"air_temperature": 20.0, "RH": self.humidity(u), "CO2": 420.0}


def _water(ctrl, value):
    """Fix the predicted water temperature as a function of the control."""
    predict = ctrl.model.predict
    ctrl.model.predict = lambda x, u, *rest: {**predict(x, u, *rest), "water_temperature": value(u), "flow_ratio": 1.0}


def _with_strength(strength):
    c = _adaptive()
    c.w.deviation_per_kwh = strength
    return c


def test_without_saving_a_cheap_candidate_outside_the_crop_range_never_beats_one_inside():
    """deviation_per_kwh = None: 4 % of the range past the humidity limit is within the tolerance, yet it must lose."""
    c = _with_strength(None)
    _water(c, lambda u: 24.0)
    c.air = _FixedAir(lambda u: 74.0 if u["heat_pump_cool"] == FULL else 75.8)
    u, info = c.decide(_obs(air_temperature=20.0, CO2=420.0), _ctx())
    assert u["heat_pump_cool"] == FULL                       # the dearest way, but the only one inside
    assert info["safety"]["key"]["crop_range_missed"] == 0 and info["safety"]["saving"] is False
    # when nobody can keep the range, so small a difference is left to energy
    c = _with_strength(None)
    _water(c, lambda u: 24.0)
    c.air = _FixedAir(lambda u: 76.0 if u["heat_pump_cool"] == FULL else 76.8)
    u, info = c.decide(_obs(air_temperature=20.0, CO2=420.0), _ctx())
    assert u["heat_pump_cool"] == 0 and info["safety"]["key"]["crop_range_missed"] == 1


def test_saving_weighs_a_range_miss_against_energy():
    """The same small miss is accepted, a large one is still worth the electricity."""
    for humidity, cools in ((75.8, False), (95.0, True)):
        c = _with_strength(1.0)
        _water(c, lambda u: 24.0)
        c.air = _FixedAir(lambda u: 74.0 if u["heat_pump_cool"] == FULL else humidity)
        u, info = c.decide(_obs(air_temperature=20.0, CO2=420.0), _ctx())
        assert (u["heat_pump_cool"] == FULL) is cools
        assert info["safety"]["saving"] is True


@pytest.mark.parametrize("strength", [None, 1.0, 1000.0])
def test_water_first_compares_the_water_temperature_strictly_before_energy(strength):
    c = _with_strength(strength)
    c.w.water_first = True
    _water(c, lambda u: 27.50 if u["heat_pump_cool"] == FULL else 27.55)
    c.air = _FixedAir(lambda u: 60.0)
    u, _ = c.decide(_obs(water_temperature=27.6, air_temperature=20.0, CO2=420.0), _ctx())
    assert u["heat_pump_cool"] == FULL


@pytest.mark.parametrize("strength", [None, 1.0, 1000.0])
def test_a_danger_is_avoided_at_any_price(strength):
    """Only full cooling keeps the humidity below its danger line; no strength may save that electricity."""
    danger = get_crop_model("basil").profile["danger_limits"]["humidity_ge"]
    c = _with_strength(strength)
    _water(c, lambda u: 24.0)
    c.air = _FixedAir(lambda u: danger - 0.1 if u["heat_pump_cool"] == FULL else danger + 0.1)
    u, info = c.decide(_obs(air_temperature=20.0, RH=80.0, CO2=420.0), _ctx())
    assert u["heat_pump_cool"] == FULL and info["safety"]["key"]["predicted_dangers"] == 0


def test_a_band_of_one_point_does_not_inflate_the_deviation():
    criteria = make_controller("D", _greenhouse(), get_crop_model("basil")).crop_criteria
    point = criteria.with_air_band(23.5, 23.5).evaluate({"air": 23.4}, daylight=False, names=("air",))
    assert point.normalized["air"] == pytest.approx(0.1 / 6.0)   # width of the crop's 18-24 range
