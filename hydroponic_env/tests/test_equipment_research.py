"""Item 2/6 research values in the physical simulator (협업/계약.md 1.5, R-011)."""
from __future__ import annotations

import unittest
from dataclasses import replace

from hydroponic_env.config import (
    EquipmentConfig,
    WeatherPoint,
    apply_sensor_stress,
    config_from_netzero_facility,
)
from hydroponic_env.environment import HydroponicEnvironment
from hydroponic_env.equipment_data import (
    FUEL_EFFICIENCY,
    HP_CURVE_SCALE,
    SENSOR_BIAS_SD,
    do_saturation_mg_l,
    envelope_ua_w_k,
)
from netzero.controllers import ThresholdController
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model


def _equipment(config, equipment_id: str) -> EquipmentConfig:
    return next(item for item in config.equipment if item.equipment_id == equipment_id)


class EquipmentResearchTests(unittest.TestCase):
    def setUp(self):
        self.facility = load_facility("heated_rack")
        self.config = config_from_netzero_facility(self.facility)

    def test_do_saturation_benson_krause(self):
        self.assertAlmostEqual(do_saturation_mg_l(20.0), 9.09, places=2)
        self.assertAlmostEqual(do_saturation_mg_l(30.0), 7.56, places=2)

    def test_heat_pump_cop_curve_and_electricity(self):
        hp = _equipment(self.config, "heat_pump_heat")
        # nominal COP at indoor 20 C, outdoor 7 C (A7) is 4.04 for the premium unit; typical = x0.85
        q_nom = 4000.0
        output = q_nom / hp.rated_heat_w(1.0, 7.0)
        self.assertAlmostEqual(hp.cop_at(output, 20.0, 7.0), 4.04 * HP_CURVE_SCALE["typical"], places=2)
        # at full output the COP falls toward COP_max (2.55 x 0.85)
        self.assertAlmostEqual(hp.cop_at(1.0, 20.0, 7.0), 2.55 * 0.85, places=2)
        # electricity follows heat / COP
        self.assertAlmostEqual(hp.electric_power_w(1.0, 20.0, 7.0), 5200.0 / (2.55 * 0.85), delta=1.0)
        # colder outside -> less capacity and lower COP
        self.assertLess(hp.heat_w(1.0, -4.0), hp.heat_w(1.0, 7.0))
        self.assertLess(hp.cop_at(0.5, 20.0, -4.0), hp.cop_at(0.5, 20.0, 7.0))

    def test_hp_curve_option_scales_cop(self):
        premium = _equipment(config_from_netzero_facility(self.facility, hp_curve="premium"), "heat_pump_heat")
        budget = _equipment(config_from_netzero_facility(self.facility, hp_curve="budget"), "heat_pump_heat")
        ratio = budget.cop_at(0.5, 20.0, 7.0) / premium.cop_at(0.5, 20.0, 7.0)
        self.assertAlmostEqual(ratio, 0.70, places=6)

    def test_fuel_heater_co2_per_delivered_heat(self):
        env = HydroponicEnvironment(self.config)
        env.reset(seed=1)
        result = env.step({"fuel_heater": 15}, weather=WeatherPoint(outdoor_temperature_c=2.0))
        resources = result.info["resources"]
        heat_kwh = resources["fuel_kwh"] * FUEL_EFFICIENCY
        self.assertGreater(heat_kwh, 0.0)
        self.assertAlmostEqual(resources["fuel_co2_kg"] / heat_kwh, 0.356, places=3)
        # only burner/blower electricity is drawn from the grid
        self.assertLess(resources["device_load_kwh"], 0.05 * resources["fuel_kwh"])

    def test_degradation_cuts_heat_not_electricity(self):
        hp = _equipment(self.config, "heat_pump_heat")
        weak = replace(hp, effect_scale=0.5)
        self.assertAlmostEqual(weak.heat_w(1.0, 7.0), 0.5 * hp.heat_w(1.0, 7.0))
        self.assertAlmostEqual(weak.electric_power_w(1.0, 20.0, 7.0), hp.electric_power_w(1.0, 20.0, 7.0))

    def test_heating_raises_air_and_water(self):
        weather = WeatherPoint(outdoor_temperature_c=2.0)
        temps = {}
        for name, action in (("off", {}), ("heat", {"heat_pump_heat": 15})):
            env = HydroponicEnvironment(self.config)
            env.reset(seed=1)
            for _ in range(4):
                env.step(action, weather=weather)
            temps[name] = (env.state.air_temperature_c, env.state.water_temperature_c)
        self.assertGreater(temps["heat"][0], temps["off"][0] + 5.0)
        self.assertGreater(temps["heat"][1], temps["off"][1])

    def test_submersible_pump_heat_goes_to_water(self):
        pump = _equipment(self.config, "main_pump")
        self.assertEqual(pump.waste_heat_target, "water")
        no_heat = replace(self.config, equipment=tuple(
            replace(item, waste_heat_target=None) if item.equipment_id == "main_pump" else item
            for item in self.config.equipment
        ))
        weather = WeatherPoint(outdoor_temperature_c=20.0)
        temps = []
        for config in (self.config, no_heat):
            env = HydroponicEnvironment(replace(config, sensor_bias_sd={}, sensor_bias_relative_sd={}))
            env.reset(seed=1)
            for _ in range(4):
                env.step({"main_pump": 15}, weather=weather)
            temps.append(env.state.water_temperature_c)
        self.assertGreater(temps[0], temps[1])

    def test_aerator_kla_raises_do(self):
        self.assertGreater(self.config.reservoir.oxygen_transfer_per_hour_by_equipment["oxygen_pump"], 0.0)
        env = HydroponicEnvironment(self.config)
        env.reset(seed=1)
        env.state.dissolved_oxygen_mg_l = 3.0
        for _ in range(8):
            env.step({"oxygen_pump": 15}, weather=WeatherPoint(outdoor_temperature_c=20.0))
        self.assertGreater(env.state.dissolved_oxygen_mg_l, 3.5)

    def test_sensor_bias_is_per_run_and_bounded(self):
        a = HydroponicEnvironment(self.config)
        a.reset(seed=4)
        b = HydroponicEnvironment(self.config)
        b.reset(seed=4)
        self.assertEqual(a._sensor_bias_draw, b._sensor_bias_draw)
        for name, value in a._sensor_bias_draw.items():
            self.assertLessEqual(abs(value), 2.0 * SENSOR_BIAS_SD[name] + 1e-12)
        off = HydroponicEnvironment(config_from_netzero_facility(self.facility, sensor_bias=False))
        off.reset(seed=4)
        self.assertEqual(off._sensor_bias_draw, {})

    def test_sensor_stress_sets_drift_and_dropout(self):
        stressed = apply_sensor_stress(self.config, "severe")
        # 5 % per 5-minute sample -> about 14 % per 15-minute reading
        self.assertAlmostEqual(stressed.sensor_dropout_probability["water_temperature"], 1 - 0.95 ** 3)
        self.assertEqual(stressed.sensor_drift_per_day["pH"], 0.01)
        self.assertIs(apply_sensor_stress(self.config, "none"), self.config)

    def test_envelope_ua_from_cover_and_ventilation(self):
        self.assertAlmostEqual(self.config.envelope_ua_w_k, envelope_ua_w_k(30.0, 4.0, 0.5, 20.0))
        self.assertAlmostEqual(self.config.envelope_ua_w_k, 123.35, places=2)

    def test_threshold_controller_heats_and_keeps_fuel_as_backup(self):
        crop = get_crop_model("basil")
        ctrl = ThresholdController(self.facility, crop)
        target = crop.targets["water_temperature"]

        class _Ctx:
            t = 0

            class climate:
                @staticmethod
                def outdoor_temp(_t):
                    return 2.0

        obs = {"water_temperature": target - 1.2, "flow_ratio": 1.0, "EC": crop.targets["EC"], "turbidity": 0.3, "pH": 6.0}
        u, _ = ctrl.decide(obs, _Ctx())
        self.assertGreater(u["heat_pump_heat"], 0)
        self.assertEqual(u["fuel_heater"], 0)
        obs["water_temperature"] = target - 2.0
        u, _ = ctrl.decide(obs, _Ctx())
        self.assertGreater(u["fuel_heater"], 0)


if __name__ == "__main__":
    unittest.main()
