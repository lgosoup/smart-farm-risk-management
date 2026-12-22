"""Step 25: one time-of-day air band for both controllers, and the extended simple rules."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from hydroponic_env.config import WeatherPoint
from netzero.controllers import Context, make_controller
from netzero.criteria import Criteria
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.power import SITES
from netzero.temperature_schedule import AirBand, air_schedule, sun_hours
from netzero.tests.test_safety_alignment import _greenhouse

T0 = datetime(2023, 8, 1, tzinfo=timezone(timedelta(hours=7)))
WEATHER = [WeatherPoint(solar_w_m2=300.0 if 24 <= i % 96 < 72 else 0.0, timestamp=(T0 + timedelta(minutes=15 * i)).isoformat())
           for i in range(192)]
OBS = {"water_temperature": 24.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.4, "pH": 5.8, "DO": 7.0,
       "RH": 65.0, "air_temperature": 22.0, "DLI": 5.0, "battery_soc": 0.5}


def bands(crop="basil"):
    return air_schedule(WEATHER, Criteria.from_crop(get_crop_model(crop)))


def test_phases_follow_the_sun():
    b = bands()
    assert [b[i].phase for i in (0, 15, 16, 23, 24, 71, 72, 79, 80, 95, 111, 112)] == [
        "night", "night", "warmup", "warmup", "day", "day", "dusk", "dusk", "night", "night", "night", "warmup"]
    warm = [x.lo for x in b[16:25]]
    assert warm == sorted(warm) and b[15].lo <= warm[0] < warm[-1]
    assert b[85].hi < b[75].hi and b[85].lo < b[75].lo   # the night is cooler than dusk


@pytest.mark.parametrize("crop", ["basil", "lettuce"])
def test_band_never_leaves_the_crop_range(crop):
    criteria = Criteria.from_crop(get_crop_model(crop))
    for point, band in zip(WEATHER, bands(crop)):
        lo, hi = criteria.bounds[criteria.air_name(point.solar_w_m2 > 0)]
        assert (band.lo is None) == (lo is None) or band.lo is None
        if band.lo is not None:
            assert band.lo >= lo
        if hi is not None:
            assert band.hi <= hi
        if band.lo is not None and band.hi is not None:
            assert band.lo <= band.hi


@pytest.mark.parametrize("place", [None, SITES["danang"][:2]])
def test_later_sunlight_never_changes_an_earlier_target(place):
    criteria = Criteria.from_crop(get_crop_model("basil"))
    base = air_schedule(WEATHER, criteria, place)
    for now in (10, 16, 24, 40, 71, 80, 100):
        for sun in (0.0, 900.0):
            later = [p if i <= now else replace(p, solar_w_m2=sun) for i, p in enumerate(WEATHER)]
            assert air_schedule(later, criteria, place)[:now + 1] == base[:now + 1]


def test_sunrise_and_sunset_come_from_the_date_and_the_place():
    """Against published times: Jeju 1 Jan about 07:38 and 17:36, Da Nang 1 Aug about 05:32 and 18:17."""
    jeju = sun_hours(datetime(2023, 1, 1, tzinfo=timezone(timedelta(hours=9))), *SITES["jeju"][:2])
    danang = sun_hours(datetime(2023, 8, 1, tzinfo=timezone(timedelta(hours=7))), *SITES["danang"][:2])
    assert jeju == pytest.approx((7 + 38 / 60, 17 + 36 / 60), abs=0.15)
    assert danang == pytest.approx((5 + 32 / 60, 18 + 17 / 60), abs=0.15)


def test_outdoor_co2_must_be_a_real_concentration():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            WeatherPoint(outdoor_co2_ppm=bad)


def test_no_schedule_without_times():
    assert air_schedule([WeatherPoint()], Criteria.from_crop(get_crop_model("basil"))) is None


class _Climate:
    def __init__(self, outdoor):
        self.outdoor = outdoor

    def outdoor_temp(self, _):
        return self.outdoor

    def sun(self, _):
        return 0.5


def decide(controller, outdoor=20.0, t=12.0, band=AirBand("day", 24.5, 28.5), **obs):
    ctx = Context(0, _Climate(outdoor), load_grid("kr_stylized"), time_h=t, step_h=0.25,
                  timestamp="2023-08-01T12:00:00+07:00", air_band=band)
    u, info = controller.decide({**OBS, **obs}, ctx)
    return {k for k in ("heat_pump_heat", "heat_pump_cool", "fuel_heater", "vent_fan") if u[k] > 0}, info


def simple():
    return make_controller("A", _greenhouse(), get_crop_model("basil"))


def test_simple_rules_react_to_air_and_humidity():
    assert decide(simple(), air_temperature=26.0)[0] == set()
    assert decide(simple(), air_temperature=22.0)[0] == {"heat_pump_heat"}
    assert decide(simple(), air_temperature=30.0)[0] == {"vent_fan"}
    assert decide(simple(), air_temperature=30.0, outdoor=33.0)[0] == {"heat_pump_cool"}   # no fan with hotter air
    assert decide(simple(), air_temperature=26.0, RH=80.0)[0] == {"vent_fan"}
    assert decide(simple(), air_temperature=26.0, RH=80.0, outdoor=30.0)[0] == set()


def test_second_stage_only_after_the_first_was_not_enough():
    a = simple()
    decide(a, air_temperature=22.0)   # one step of the heat pump, not all of it yet
    assert decide(a, t=12.25, air_temperature=22.0)[0] == {"heat_pump_heat"}
    assert decide(a, t=12.5, air_temperature=20.0)[0] == {"heat_pump_heat"}
    assert decide(a, t=12.75, air_temperature=20.0)[0] == {"heat_pump_heat", "fuel_heater"}
    a = simple()
    decide(a, air_temperature=30.0)
    assert decide(a, t=12.25, air_temperature=30.0)[0] == {"vent_fan", "heat_pump_cool"}


def test_heating_and_cooling_change_over_with_a_wait():
    a = simple()
    assert decide(a, air_temperature=24.0)[0] == {"heat_pump_heat"}
    assert decide(a, t=12.25, air_temperature=25.0)[0] == {"heat_pump_heat"}   # dead band
    assert decide(a, t=12.5, air_temperature=30.0)[0] == set()                 # just heated
    assert decide(a, t=12.5, air_temperature=32.0)[0] == {"vent_fan"}          # too hot to wait
    assert decide(a, t=13.5, air_temperature=30.0)[0] >= {"vent_fan"}
    for air in (18.0, 24.0, 26.0, 29.0, 34.0):
        for water in (18.0, 24.0, 30.0):
            on, _ = decide(simple(), air_temperature=air, water_temperature=water)
            assert not {"heat_pump_heat", "heat_pump_cool"} <= on and not {"heat_pump_heat", "vent_fan"} <= on


def test_heat_pump_run_time_moves_one_step_at_a_time():
    a, minutes = simple(), []
    for i, air in enumerate((24.4, 24.0, 24.8, 25.8, 20.0, 27.0)):
        ctx = Context(0, _Climate(5.0), load_grid("kr_stylized"), time_h=12.0 + i / 4, step_h=0.25,
                      timestamp="2023-01-01T12:00:00+09:00", air_band=AirBand("day", 24.5, 28.5))
        minutes.append(a.decide({**OBS, "air_temperature": air}, ctx)[0]["heat_pump_heat"])
    assert minutes == [5.0, 10.0, 10.0, 5.0, 15.0, 0.0]


def test_both_controllers_follow_the_same_band():
    """21.5 degC is inside the crop's night range: only the time-of-day band can call for action."""
    night = AirBand("night", 18.5, 21.0)
    dusk = AirBand("dusk", 22.5, 23.5)
    for label in ("A", "D"):
        make = lambda: make_controller(label, _greenhouse(), get_crop_model("basil"))
        assert not {"heat_pump_heat"} & decide(make(), air_temperature=21.5, band=night, outdoor=15.0)[0]
        assert "heat_pump_heat" in decide(make(), air_temperature=21.5, band=dusk, outdoor=15.0)[0]
        assert "vent_fan" in decide(make(), air_temperature=22.5, band=night, outdoor=15.0)[0]


def test_band_does_not_change_the_safety_criteria():
    c = Criteria.from_crop(get_crop_model("basil"))
    narrowed = c.with_air_band(20.0, 21.0)
    assert narrowed.limits == c.limits and c.bounds["air_day"] == (24, 29)
    assert {k: v for k, v in narrowed.bounds.items() if not k.startswith("air")} == {
        k: v for k, v in c.bounds.items() if not k.startswith("air")}
