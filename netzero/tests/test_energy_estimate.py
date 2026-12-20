"""07 에너지 예측과 탄소 정산: 후보 비용이 실제 구매전력·연료 정산과 같은 규칙을 따르는지."""
from dataclasses import replace

import pytest

from hydroponic_env.config import netzero_facility_for_interval
from hydroponic_env.config import EnergyConfig, GridPoint, WeatherPoint, config_from_netzero_facility
from hydroponic_env.environment import HydroponicEnvironment
from netzero.controllers import Context, _control_key, make_controller
from netzero.energy_estimate import CandidateEnergy, EnergyEstimator
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import GridProfile

BASIL = get_crop_model("basil")
TS = "2023-01-15T12:00:00+09:00"
BASE = config_from_netzero_facility(load_facility("evaluation_greenhouse"))
EQUIP = {item.equipment_id: item for item in BASE.equipment}
FULL = 15.0  # minutes on in a 15-minute decision = full output


def _energy(**over):
    base = dict(pv_kwp=1.0, battery_capacity_wh=1000.0, battery_initial_soc=0.5,
                battery_max_charge_w=400.0, battery_max_discharge_w=400.0)
    base.update(over)
    return EnergyConfig(**base)


def _est(energy):
    return EnergyEstimator(BASE.equipment, energy, interval_seconds=900, substep_seconds=(300, 300, 300))


def _w(solar=0.0, outdoor=10.0):
    return WeatherPoint(timestamp=TS, outdoor_temperature_c=outdoor, solar_w_m2=solar)


GRID = GridPoint(TS, tariff_per_kwh=100.0, carbon_kg_per_kwh=0.45)
PUMPS = {"main_pump": FULL, "oxygen_pump": FULL}


def _run(est, control, *, solar=0.0, outdoor=10.0, soc=0.5, grid=GRID, air=20.0, water=22.0):
    return est.estimate(control, weather=_w(solar, outdoor), grid=grid, soc=soc, air_c=air, water_c=water)


# ---------------------------------------------------------------------------
def test_estimate_matches_the_plant_settlement():
    """같은 장비 사양·SOC·날씨면 후보 추정이 물리 환경의 정산과 같다(구동기 지연 없음)."""
    energy = _energy()
    fast = tuple(replace(e, actuator_tau_seconds=1e-3, dead_time_seconds=0.0, min_on_seconds=0.0,
                         min_off_seconds=0.0) for e in BASE.equipment)
    env = HydroponicEnvironment(replace(BASE, equipment=fast, energy=energy))
    weather = _w(solar=300.0, outdoor=2.0)
    obs, _ = env.reset(seed=0, weather=weather)
    control = {"heat_pump_heat": FULL, "fuel_heater": FULL, **PUMPS}
    e = EnergyEstimator(fast, energy, interval_seconds=900, substep_seconds=BASE.physics_substep_durations_seconds) \
        .estimate(control, weather=weather, grid=GRID, soc=obs.values["battery_soc"],
                  air_c=obs.values["air_temperature"], water_c=obs.values["water_temperature"])
    r = env.step(control, weather=weather, grid_point=GRID).info["resources"]
    assert e.fuel_kwh == pytest.approx(r["fuel_kwh"], rel=1e-6)
    assert e.fuel_co2_kg == pytest.approx(r["fuel_co2_kg"], rel=1e-6)
    # COP follows the indoor temperature, which moves a little inside the interval
    assert e.device_electric_kwh == pytest.approx(r["device_load_kwh"], rel=0.03)
    assert e.grid_import_kwh == pytest.approx(r["grid_import_kwh"], rel=0.03)
    assert e.electricity_co2_kg == pytest.approx(r["carbon_kg"], rel=0.03)


def test_pv_surplus_is_free_and_not_sold_and_the_soc_is_only_estimated():
    est = _est(_energy())
    soc = 0.5
    small = _run(est, PUMPS, solar=800.0, soc=soc)
    more = _run(est, {**PUMPS, "vent_fan": FULL}, solar=800.0, soc=soc)
    assert small.grid_import_kwh == more.grid_import_kwh == 0.0     # surplus covers the extra load
    assert small.grid_export_kwh == 0.0 and small.curtailment_kwh > 0  # no export allowed: curtailed
    assert small.battery_charge_kwh > 0 and small.soc_after > small.soc_before == soc
    assert _run(est, PUMPS, solar=800.0, soc=soc) == small          # no hidden state carried over


def test_pv_shortfall_is_bought_after_the_battery():
    est = _est(_energy())
    load = {**PUMPS, "heat_pump_heat": FULL}
    with_battery = _run(est, load, solar=100.0, soc=0.5)
    empty = _run(est, load, solar=100.0, soc=0.1)                     # at battery_min_soc
    assert empty.battery_discharge_kwh == 0.0
    assert empty.grid_import_kwh == pytest.approx(empty.device_electric_kwh - empty.pv_kwh, rel=1e-9)
    assert with_battery.grid_import_kwh < empty.grid_import_kwh


def test_soc_at_both_ends():
    est = _est(_energy())
    full = _run(est, PUMPS, solar=800.0, soc=0.9)                     # battery_max_soc: cannot charge
    assert full.battery_charge_kwh == 0.0 and full.curtailment_kwh > 0
    empty = _run(est, PUMPS, solar=0.0, soc=0.1)                      # battery_min_soc: cannot discharge
    assert empty.battery_discharge_kwh == 0.0
    assert empty.grid_import_kwh == pytest.approx(empty.device_electric_kwh, rel=1e-9)
    missing = _run(est, PUMPS, solar=0.0, soc=None)                   # no reading: no battery assumed
    assert missing.battery_discharge_kwh == 0.0 and missing.soc_source.startswith("assumed")


def test_battery_losses_and_no_grid_charging():
    energy = _energy()
    est = _est(energy)
    night = _run(est, PUMPS, solar=0.0, soc=0.8)
    # discharging 1 kWh takes 1 / efficiency from the battery
    drawn = (night.soc_before - night.soc_after) * energy.battery_capacity_wh / 1000.0
    assert drawn == pytest.approx(night.battery_discharge_kwh / energy.battery_discharge_efficiency, rel=1e-9)
    day = _run(est, PUMPS, solar=800.0, soc=0.5)
    stored = (day.soc_after - day.soc_before) * energy.battery_capacity_wh / 1000.0
    assert stored == pytest.approx(day.battery_charge_kwh * energy.battery_charge_efficiency, rel=1e-9)
    # a low battery at night with cheap power is not charged from the grid
    cheap = GridPoint(TS, tariff_per_kwh=1.0, carbon_kg_per_kwh=0.1)
    low = _run(est, PUMPS, solar=0.0, soc=0.2, grid=cheap)
    assert low.battery_charge_kwh == 0.0


def test_heat_pump_power_follows_cop_with_temperature():
    est = _est(_energy(pv_kwp=0.0, battery_capacity_wh=0.0, battery_max_charge_w=0.0, battery_max_discharge_w=0.0))
    cold = _run(est, {"heat_pump_heat": FULL}, outdoor=-10.0)
    mild = _run(est, {"heat_pump_heat": FULL}, outdoor=10.0)
    hp = EQUIP["heat_pump_heat"]
    for e, out in ((cold, -10.0), (mild, 10.0)):
        heat_kwh = abs(hp.rated_heat_w(1.0, out)) * 0.25 / 1000.0
        cop = hp.cop_at(1.0, 20.0, out)
        assert e.per_device_electric_kwh["heat_pump_heat"] == pytest.approx(heat_kwh / cop, rel=1e-9)
    assert hp.cop_at(1.0, 20.0, -10.0) < hp.cop_at(1.0, 20.0, 10.0)
    rated_kwh = 1200 * 0.25 / 1000.0
    assert cold.per_device_electric_kwh["heat_pump_heat"] != pytest.approx(rated_kwh)   # not the rated power


def test_fuel_heater_burns_fuel_and_draws_only_auxiliary_power():
    est = _est(_energy(pv_kwp=0.0, battery_capacity_wh=0.0, battery_max_charge_w=0.0, battery_max_discharge_w=0.0))
    e = _run(est, {"fuel_heater": FULL})
    fh = EQUIP["fuel_heater"]
    fuel_kwh = 3000.0 / fh.fuel_efficiency * 0.25 / 1000.0
    assert e.fuel_kwh == pytest.approx(fuel_kwh, rel=1e-9)
    assert e.per_device_electric_kwh["fuel_heater"] == pytest.approx(fuel_kwh * fh.fuel_aux_electric_fraction, rel=1e-9)
    assert e.per_device_electric_kwh["fuel_heater"] < 4000 * 0.25 / 1000.0 / 10   # not the 4 kW rating
    # electricity and fuel emissions are computed separately, then added
    assert e.electricity_co2_kg == pytest.approx(e.grid_import_kwh * 0.45, rel=1e-9)
    assert e.fuel_co2_kg == pytest.approx(fuel_kwh * fh.fuel_co2_kg_per_kwh_fuel, rel=1e-9)
    assert e.co2_kg == pytest.approx(e.electricity_co2_kg + e.fuel_co2_kg)
    assert e.purchased_kwh == pytest.approx(e.grid_import_kwh + e.fuel_kwh)


def test_outage_leaves_load_unmet_and_buys_nothing():
    est = _est(_energy(battery_capacity_wh=0.0, battery_max_charge_w=0.0, battery_max_discharge_w=0.0))
    outage = GridPoint(TS, tariff_per_kwh=100.0, carbon_kg_per_kwh=0.45, availability_fraction=0.0)
    e = _run(est, {**PUMPS, "heat_pump_heat": FULL}, solar=0.0, grid=outage)
    assert e.grid_import_kwh == 0.0 and e.electricity_co2_kg == 0.0
    assert e.unmet_kwh == pytest.approx(e.requested_electric_kwh, rel=1e-9)
    assert e.device_electric_kwh == 0.0 and all(v == 0.0 for v in e.served_control.values())


# ---------------------------------------------------------------------------
class _Clim:
    def __init__(self, outdoor, solar):
        self.point = _w(solar, outdoor)

    def outdoor_temp(self, h):
        return self.point.outdoor_temperature_c

    def sun(self, h):
        return min(1.0, self.point.solar_w_m2 / 800.0)

    def point_at(self, h):
        return self.point


def _grid_profile(ef):
    return GridProfile("g", "g", [ef] * 24, [0.0] * 24, kind="annual_constant", price_available=False)


class _Grid:
    def __init__(self, ef=0.45, available=1.0):
        self.profile = _grid_profile(ef)
        self.point = GridPoint(TS, 0.0, ef, availability_fraction=available)

    def __getattr__(self, name):
        return getattr(self.profile, name)

    def point_at(self, h):
        return self.point


def _ctrl(label="D", energy=None):
    ctrl = make_controller(label, netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15), BASIL)
    ctrl.set_energy_estimator(_est(energy or _energy()))
    return ctrl


OBS = {"water_temperature": 24.0, "flow_ratio": 1.0, "EC": 1.3, "turbidity": 0.2, "pH": 5.8,
       "DO": 7.0, "RH": 65.0, "air_temperature": 20.0, "DLI": 5.0, "battery_soc": 0.5}


def _ctx(outdoor=10.0, solar=0.0, grid=None):
    return Context(t=0, climate=_Clim(outdoor, solar), grid=grid or _Grid(), time_h=12.0, step_h=0.25)


def test_controller_reports_the_settled_estimate_and_keeps_the_observed_soc():
    ctrl = _ctrl()
    obs = dict(OBS)
    u, info = ctrl.decide(obs, _ctx())
    e = info["energy"]
    assert e["source"].startswith("estimate")
    assert obs["battery_soc"] == 0.5 and e["soc_before"] == 0.5        # candidate costing changes no SOC
    assert e["co2_kg"] == pytest.approx(e["electricity_co2_kg"] + e["fuel_co2_kg"])
    legacy = make_controller("D", netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15), BASIL)
    _, info_legacy = legacy.decide(dict(OBS), _ctx())
    assert info_legacy["energy"]["source"].startswith("rated")


def test_carbon_term_gives_no_gain_for_moving_the_same_purchase_under_an_annual_factor():
    ctrl = _ctrl("D")
    e = CandidateEnergy(device_electric_kwh=1.0, requested_electric_kwh=1.0, auxiliary_kwh=0.0, pv_kwh=0.0, grid_import_kwh=1.0,
                        grid_export_kwh=0.0, battery_charge_kwh=0.0, battery_discharge_kwh=0.0, unmet_kwh=0.0,
                        curtailment_kwh=0.0, fuel_kwh=0.0, electricity_co2_kg=0.45, fuel_co2_kg=0.0, cost=0.0,
                        soc_before=0.5, soc_after=0.5, soc_source="observed")
    annual = _grid_profile(0.45)
    # the term has no hour of its own: under a constant factor the same purchase costs the same at any hour
    assert ctrl._settled_energy_term(e, annual) == pytest.approx(1.0 / ctrl.w.energy_normalizer_kwh)
    assert all(annual.weighted_cost_factor(h, ctrl.w.w_carbon, ctrl.w.w_price) == pytest.approx(1.0) for h in range(24))
    # fuel carbon is counted at its own factor, converted at the mean grid factor
    fuel = replace(e, grid_import_kwh=0.0, electricity_co2_kg=0.0, fuel_kwh=1.0, fuel_co2_kg=0.27)
    assert ctrl._settled_energy_term(fuel, annual) == pytest.approx(
        (ctrl.w.w_carbon * 0.27 / 0.45 + ctrl.w.w_price * 1.0) / ctrl.w.energy_normalizer_kwh)
    # B/C: purchased energy (electricity + fuel)
    assert _ctrl("C")._settled_energy_term(fuel, annual) == pytest.approx(1.0 / ctrl.w.energy_normalizer_kwh)


def test_pv_surplus_makes_extra_load_free_but_an_outage_penalises_it():
    ctrl = _ctrl("C")
    ctx_sun = _ctx(solar=800.0)
    ctrl._last_obs, ctrl._last_ctx = OBS, ctx_sun
    a = ctrl._estimate_energy({**PUMPS}, OBS, ctx_sun)
    b = ctrl._estimate_energy({**PUMPS, "vent_fan": FULL}, OBS, ctx_sun)
    assert ctrl._settled_energy_term(a, ctx_sun.grid) == ctrl._settled_energy_term(b, ctx_sun.grid) == 0.0
    out = _ctx(grid=_Grid(available=0.0))
    dark = _ctrl("C", _energy(battery_capacity_wh=0.0, battery_max_charge_w=0.0, battery_max_discharge_w=0.0))
    assert dark._estimate_energy({**PUMPS, "heat_pump_heat": FULL}, OBS, out).unmet_kwh > 0


def test_equal_candidates_do_not_depend_on_their_listing_order():
    rows = [{"b": 1.0, "a": 0.0}, {"a": 1.0, "b": 0.0}]
    assert min(rows, key=_control_key) == min(list(reversed(rows)), key=_control_key)
    picks = []
    for reverse in (False, True):
        ctrl = _ctrl("C")
        original = ctrl.facility.candidates

        def listed(*args, _orig=original, _rev=reverse, **kwargs):
            out = _orig(*args, **kwargs)
            return list(reversed(out)) if _rev else out

        ctrl.facility.candidates = listed
        u, _ = ctrl.decide(dict(OBS, water_temperature=27.2), _ctx(outdoor=26.0, solar=800.0))
        picks.append(_control_key(u))
    assert picks[0] == picks[1]


# ---------------------------------------------------------------------------
# seq 27 반려: 정전·공급 제한 시 물리 경로와 같은 재정산 (보조부하 우선, 출력 축소, 같은 시작 SOC)
def _fast():
    return tuple(replace(e, actuator_tau_seconds=1e-3, dead_time_seconds=0.0, min_on_seconds=0.0,
                         min_off_seconds=0.0) for e in BASE.equipment)


@pytest.mark.parametrize("case", ["full", "partial"])
def test_outage_settles_like_the_plant_with_fuel_and_electricity(case):
    if case == "full":   # no PV, no battery, grid down: the diesel heater's burner cannot run
        energy = EnergyConfig(auxiliary_load_w=50.0)
        grid = GridPoint(TS, 100.0, 0.45, availability_fraction=0.0)
    else:                # import capped at 120 W x 0.5 availability, small battery
        energy = _energy(pv_kwp=0.0, auxiliary_load_w=20.0, grid_import_limit_w=120.0,
                         battery_capacity_wh=40.0, battery_max_charge_w=16.0, battery_max_discharge_w=16.0)
        grid = GridPoint(TS, 100.0, 0.45, availability_fraction=0.5)
    fast = _fast()
    env = HydroponicEnvironment(replace(BASE, equipment=fast, energy=energy))
    # partial case: outdoor near the indoor air so the air does not drift inside the
    # interval (the estimate holds the starting temperature for the COP)
    weather = _w(solar=0.0, outdoor=-2.0 if case == "full" else 24.0)
    obs, _ = env.reset(seed=0, weather=weather)
    control = {"fuel_heater": FULL, "heat_pump_heat": FULL, **PUMPS}
    soc = obs.values["battery_soc"]
    e = EnergyEstimator(fast, energy, interval_seconds=900, substep_seconds=BASE.physics_substep_durations_seconds) \
        .estimate(control, weather=weather, grid=grid, soc=soc,
                  air_c=obs.values["air_temperature"], water_c=obs.values["water_temperature"])
    assert soc == obs.values["battery_soc"]                        # the estimate changes no SOC
    r = env.step(control, weather=weather, grid_point=grid).info["resources"]
    assert e.fuel_kwh == pytest.approx(r["fuel_kwh"], rel=0.03, abs=1e-9)
    assert e.fuel_co2_kg == pytest.approx(r["fuel_co2_kg"], rel=0.03, abs=1e-9)
    assert e.device_electric_kwh == pytest.approx(r["device_load_kwh"], rel=0.03, abs=1e-9)
    assert e.grid_import_kwh == pytest.approx(r["grid_import_kwh"], rel=0.03, abs=1e-9)
    assert e.unmet_kwh == pytest.approx(r["unmet_load_kwh"], rel=0.03, abs=1e-9)
    assert e.unmet_kwh > 0
    if case == "full":
        assert e.fuel_kwh == 0.0 and e.fuel_co2_kg == 0.0           # no burner power, no fuel burnt
        assert e.served_control["fuel_heater"] == 0.0
        # requested shortfall kept: the commanded load plus the auxiliary load
        assert e.unmet_kwh == pytest.approx(e.requested_electric_kwh + 50.0 * 0.25 / 1000.0, rel=1e-9)
    else:
        assert 0.0 < e.served_control["fuel_heater"] < FULL          # scaled, not all or nothing
        assert 0.0 < e.fuel_kwh < 3000.0 / EQUIP["fuel_heater"].fuel_efficiency * 0.25 / 1000.0


def test_outage_prediction_and_direction_use_the_served_output():
    """완전 정전에서는 경유 난방기도 보조전력이 없어 못 돈다: 기온 이탈을 '대응함'으로 치지 않는다."""
    dark = dict(pv_kwp=0.0, battery_capacity_wh=0.0, battery_max_charge_w=0.0, battery_max_discharge_w=0.0)
    cold = dict(OBS, air_temperature=12.0)
    ok = _ctrl("C", _energy(**dark))
    _, info_ok = ok.decide(dict(cold), _ctx(outdoor=-2.0))
    assert "air" not in info_ok["safety"]["predicted"]["unaddressed"]   # supply available: heating counts
    out = _ctrl("C", _energy(**dark))
    obs = dict(cold)
    _, info = out.decide(obs, _ctx(outdoor=-2.0, grid=_Grid(available=0.0)))
    assert "air" in info["safety"]["predicted"]["unaddressed"]         # nothing can heat in a full outage
    assert all(v == 0.0 for v in info["energy"]["served_control"].values())
    assert info["energy"]["fuel_kwh"] == 0.0 and info["energy"]["unmet_kwh"] > 0
    assert obs["battery_soc"] == 0.5
