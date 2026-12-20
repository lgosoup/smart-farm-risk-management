from __future__ import annotations

import unittest
from dataclasses import replace

from hydroponic_env import (
    CropConfig,
    EnergyConfig,
    EnvironmentConfig,
    EquipmentConfig,
    GridPoint,
    HydroponicEnvironment,
    ReservoirConfig,
    WeatherPoint,
    NetZeroAdapter,
)
from netzero.controllers import Context, make_controller
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.simulator import load_climate
from netzero.experiment import EpisodeResult, run_physical_episode, run_episode, summary_rows
from hydroponic_env.metrics import paired_seed_differences, summarize_samples
from hydroponic_env.scenarios import ScenarioEvent, build_climate_scenario
from hydroponic_env.validation import (
    deterministic_replay,
    integrated_timestep_convergence,
    run_resolution_case,
    timestep_convergence,
)
from hydroponic_env.units import (
    celsius_to_kelvin,
    liters_per_minute_to_cubic_meters_per_second,
    micromoles_to_moles,
    ppm_to_mole_fraction,
    power_kw_seconds_to_kwh,
)


class PhysicalMilestoneTests(unittest.TestCase):
    def test_legacy_fixed_seed_baseline_and_physical_scenario_trace(self):
        legacy = run_episode("small_rack", "A", days=1, seed=7)
        self.assertAlmostEqual(legacy.metrics["energy_kwh"], 1.0778, places=4)

        physical = run_physical_episode(
            "small_rack",
            "A",
            days=1,
            seed=7,
            scenario_events=(
                ScenarioEvent(0, "grid_outage", duration_steps=1),
                ScenarioEvent(0, "sensor_dropout", target="water_temperature", duration_steps=1),
                ScenarioEvent(2, "remove_device", target="vent_fan"),
            ),
            with_trace=True,
        )
        trace = physical.environment_trace
        self.assertEqual(len(trace), 96)
        self.assertEqual(trace[0]["exogenous"]["grid"]["availability_fraction"], 0.0)
        self.assertFalse(trace[0]["observation"]["valid_mask"]["water_temperature"])
        self.assertEqual(trace[2]["exogenous"]["events"][0]["kind"], "remove_device")

    def test_substeps_land_exactly_on_decision_boundary(self):
        config = EnvironmentConfig(facility_id="fractional-step", physics_step_minutes=2)
        env = HydroponicEnvironment(config)
        env.reset(seed=1)
        result = env.step({})

        self.assertEqual(config.physics_substep_durations_seconds, (120, 120, 120, 120, 120, 120, 120, 60))
        self.assertEqual(result.info["diagnostics"]["substeps"], 8)
        self.assertEqual(env.state.time_seconds, 900.0)

    def test_unit_conversions_determinism_and_state_bounds(self):
        self.assertAlmostEqual(celsius_to_kelvin(0.0), 273.15)
        self.assertAlmostEqual(liters_per_minute_to_cubic_meters_per_second(60.0), 0.001)
        self.assertAlmostEqual(power_kw_seconds_to_kwh(2.0, 1800.0), 1.0)
        self.assertAlmostEqual(ppm_to_mole_fraction(420.0), 420e-6)
        self.assertAlmostEqual(micromoles_to_moles(1e6), 1.0)

        config = EnvironmentConfig(
            facility_id="determinism-test",
            sensor_noise_sd={"water_temperature": 0.1},
            sensor_dropout_probability={"RH": 0.2},
        )
        weather = WeatherPoint(outdoor_temperature_c=30.0, solar_w_m2=400.0)
        self.assertTrue(deterministic_replay(config, [{}, {}], seed=12, weather=[weather, weather]))
        metrics = run_resolution_case(config, {}, physics_step_minutes=2, weather=weather)
        self.assertGreaterEqual(metrics["reservoir_volume_l"], 0.0)
        self.assertLessEqual(metrics["reservoir_volume_l"], config.reservoir.capacity_l)
        self.assertGreaterEqual(metrics["flow_ratio"], 0.0)
        self.assertLessEqual(metrics["flow_ratio"], config.flow_max_ratio)
        self.assertAlmostEqual(metrics["water_balance_residual_l"], 0.0, places=9)
        convergence = timestep_convergence(config, {}, weather=weather)
        self.assertTrue(all(convergence["within_tolerance"].values()))
        episode = integrated_timestep_convergence(
            config, [{}] * 4, [weather] * 4, resolutions=(5, 2, 1)
        )
        self.assertTrue(all(episode["within_tolerance"].values()))

    def test_timestep_convergence_for_water_temperature(self):
        outputs = []
        for physics_minutes in (5, 2, 1):
            config = EnvironmentConfig(
                facility_id=f"convergence-{physics_minutes}",
                physics_step_minutes=physics_minutes,
                initial_air_temperature_c=31.0,
                initial_water_temperature_c=24.0,
                water_air_ua_w_k=4.0,
                equipment=(
                    EquipmentConfig(
                        "cooler", "fraction", (0.0, 1.0), actuator_tau_seconds=60.0,
                        effects_per_hour_at_full_output={"water_heat_delta_c_per_hour": -0.8},
                    ),
                ),
                default_weather=WeatherPoint(outdoor_temperature_c=31.0, solar_w_m2=300.0),
            )
            env = HydroponicEnvironment(config)
            env.reset(seed=4)
            env.step({"cooler": 1.0})
            outputs.append(env.state.water_temperature_c)

        self.assertLess(max(outputs) - min(outputs), 0.05)

    def test_solar_ventilation_and_flow_decay_response(self):
        base = EnvironmentConfig(
            facility_id="response-test",
            initial_air_temperature_c=25.0,
            initial_water_temperature_c=25.0,
            initial_flow_ratio=1.0,
            envelope_ua_w_k=0.0,
            water_air_ua_w_k=0.0,
        )
        hot_solar = HydroponicEnvironment(base)
        hot_solar.reset(seed=1)
        hot_solar.step({}, weather=WeatherPoint(outdoor_temperature_c=25.0, solar_w_m2=500.0))
        no_sun = HydroponicEnvironment(base)
        no_sun.reset(seed=1)
        no_sun.step({}, weather=WeatherPoint(outdoor_temperature_c=25.0, solar_w_m2=0.0))
        self.assertGreater(hot_solar.state.air_temperature_c, no_sun.state.air_temperature_c)
        self.assertLess(hot_solar.state.flow_ratio, 1.0)

        vent_config = replace(
            base,
            air_solar_gain_m2=0.0,
            equipment=(EquipmentConfig(
                "fan", "fraction", (0.0, 1.0), actuator_tau_seconds=1.0,
                effects_per_hour_at_full_output={"air_exchange_per_hour": 2.0},
            ),),
        )
        vented = HydroponicEnvironment(vent_config)
        vented.reset(seed=1)
        vented.step({"fan": 1.0}, weather=WeatherPoint(outdoor_temperature_c=15.0))
        self.assertLess(vented.state.air_temperature_c, 25.0)

    def test_scenario_weather_is_correlated_and_forecast_is_issue_gated(self):
        climate = load_climate("summer_south", seed=3)
        scenario = build_climate_scenario(climate, days=1, solar_peak_w_m2=800.0)

        self.assertEqual(len(scenario.weather), 96)
        self.assertEqual(scenario.weather[0].outdoor_temperature_c, scenario.weather[1].outdoor_temperature_c)
        self.assertGreater(len(scenario.forecasts_available(0)), 1)
        self.assertTrue(all(item.issued_at_step <= 0 for item in scenario.forecasts_available(0)))
        self.assertTrue(all(item.valid_at_step >= 4 for item in scenario.forecasts_available(0)))
        self.assertEqual(len(scenario.events_at(0)), 0)

    def test_fault_hooks_and_paired_statistics(self):
        config = EnvironmentConfig(
            facility_id="fault-test",
            sensor_noise_sd={"water_temperature": 0.0},
            equipment=(
                EquipmentConfig("cooler", "fraction", (0.0, 1.0),
                                effects_per_hour_at_full_output={"water_heat_delta_c_per_hour": -1.0}),
            ),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=5)
        env.degrade_device("cooler", 0.5)
        env.set_sensor_fault("water_temperature", "drift", value=1.0)
        before = env.observe().values["water_temperature"]
        env.step({"cooler": 1.0})
        after = env.observe().values["water_temperature"]

        self.assertGreater(after - before, 0.0)
        self.assertEqual(env.evaluation_trace()[-1]["faults"]["degraded_devices"]["cooler"], 0.5)
        self.assertEqual(summarize_samples([1.0, 2.0, 3.0])["median"], 2.0)
        self.assertEqual(
            paired_seed_differences(
                [{"seed": 1, "energy": 2.0}, {"seed": 2, "energy": 3.0}],
                [{"seed": 1, "energy": 1.0}, {"seed": 3, "energy": 5.0}],
                "energy",
            ),
            {1: -1.0},
        )

    def test_legacy_summary_pairs_replicates_by_seed(self):
        def episode(controller, seed, energy):
            return EpisodeResult(
                facility="rack", controller=controller, controller_name=controller,
                crop="basil", climate="summer", days=1, seed=seed,
                metrics={"energy_kwh": energy, "carbon_kg": energy, "in_range_rate": 1.0,
                         "alert_rate": 0.0, "danger_hours": 0.0, "mean_risk": 0.0,
                         "carbon_intensity_kg_per_kwh": 1.0, "cost_krw": energy,
                         "pred_mae_wt_first_day": None, "adaptation_hours": None},
            )

        rows = summary_rows([
            episode("A", 1, 1.0), episode("A", 2, 2.0),
            episode("C", 1, 0.5), episode("C", 2, 1.5),
        ])

        self.assertEqual([row["energy_saving_%"] for row in rows], [0.0, 0.0, 50.0, 25.0])

    def test_legacy_controller_uses_adapter_observation(self):
        adapter = NetZeroAdapter(load_facility("small_rack"))
        controller = make_controller("A", adapter.facility, get_crop_model("basil"))
        observation = adapter.reset(seed=11)
        climate = load_climate("summer_south", seed=11)
        context = Context(t=0, climate=climate, grid=load_grid("kr_stylized"))

        control, _ = controller.decide(observation, context)
        result = adapter.step(control)

        self.assertEqual(set(control), {device.id for device in adapter.facility.devices})
        self.assertIn("water_temperature", result.observation.values)
        self.assertNotIn("ion_mass_g", observation)

    def test_rootzone_crop_and_oxygen_advance(self):
        config = EnvironmentConfig(
            facility_id="crop-test",
            crop=CropConfig(
                crop_id="lettuce",
                rue_g_per_mj=5.0,
                initial_lai=0.5,
                target_ranges={"water_temperature": (18.0, 26.0), "DO": (5.0, 10.0)},
            ),
            reservoir=ReservoirConfig(
                initial_do_mg_l=1.0,
                oxygen_transfer_per_hour_by_equipment={"aerator": 4.0},
            ),
            equipment=(
                EquipmentConfig("aerator", "fraction", (0.0, 1.0), actuator_tau_seconds=1.0),
            ),
            default_weather=WeatherPoint(
                outdoor_temperature_c=25.0,
                relative_humidity_pct=50.0,
                solar_w_m2=500.0,
            ),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=4)
        initial_biomass = env.state.biomass_kg_m2
        result = env.step({"aerator": 1.0})

        self.assertGreater(env.state.dissolved_oxygen_mg_l, 1.0)
        self.assertGreater(env.state.daily_dli_mol_m2, 0.0)
        self.assertGreater(env.state.biomass_kg_m2, initial_biomass)
        self.assertGreaterEqual(env.state.dissolved_oxygen_mg_l, 0.0)
        self.assertTrue(0.0 <= env.state.ph <= 14.0)
        self.assertTrue(0.0 <= env.state.lai <= config.crop.max_lai)
        self.assertTrue(config.energy.battery_min_soc <= env.state.battery_soc <= config.energy.battery_max_soc)
        self.assertIn("VPD", result.observation.values)
        self.assertIn("RH", result.observation.values)
        self.assertTrue(0.0 <= result.observation.values["RH"] <= 100.0)

    def test_ion_balance_and_ec_temperature_compensation(self):
        config = EnvironmentConfig(
            facility_id="ion-test",
            reservoir=ReservoirConfig(
                capacity_l=20.0,
                initial_volume_l=10.0,
                initial_ions_g={"K": 1.0},
                source_ions_g_per_l={"K": 0.01},
                ion_ec_factor_mS_cm_per_g_l={"K": 1.0},
            ),
            equipment=(
                EquipmentConfig("fill", "L", (0.0, 2.0), resource_per_unit={"water_l": 1.0},
                                actuator_tau_seconds=1.0),
            ),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=2)
        result = env.step({"fill": 2.0})

        self.assertAlmostEqual(env.state.reservoir_volume_l, 12.0, places=5)
        self.assertAlmostEqual(env.state.ion_mass_g["K"], 1.02, places=5)
        self.assertAlmostEqual(result.info["diagnostics"]["water_balance_residual_l"], 0.0, places=9)
        self.assertAlmostEqual(result.info["diagnostics"]["ion_balance_residual_g"]["K"], 0.0, places=9)
        self.assertGreater(result.observation.values["EC"], 0.0)

    def test_power_limit_sheds_actuator_and_closes_balance(self):
        config = EnvironmentConfig(
            facility_id="power-test",
            equipment=(
                EquipmentConfig("pump", "min", (0.0, 15.0), rated_power_w=100.0,
                                actuator_tau_seconds=1.0),
            ),
            energy=EnergyConfig(grid_import_limit_w=50.0),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=1)
        result = env.step({"pump": 15.0})

        self.assertLess(env.state.actuator_output["pump"], 1.0)
        self.assertAlmostEqual(result.info["resources"]["energy_wh"], 12.5, delta=0.2)
        self.assertAlmostEqual(result.info["diagnostics"]["power_balance_residual_max_w"], 0.0, places=8)

    def test_buffered_ph_responds_to_configured_acid_dose(self):
        config = EnvironmentConfig(
            facility_id="ph-test",
            reservoir=ReservoirConfig(
                initial_alkalinity_meq_l=2.0,
                reference_alkalinity_meq_l=2.0,
                reference_ph=6.0,
                ph_buffer_capacity_meq_l_per_ph=1.0,
                alkalinity_dose_meq_per_unit={"acid": -1.0},
            ),
            equipment=(
                EquipmentConfig("acid", "ml", (0.0, 10.0), actuator_tau_seconds=1.0),
            ),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=1)
        env.step({"acid": 10.0})

        self.assertAlmostEqual(env.state.ph, 5.9, places=5)

    def test_grid_outage_records_unmet_load_and_stops_devices(self):
        config = EnvironmentConfig(
            facility_id="outage-test",
            equipment=(
                EquipmentConfig("pump", "min", (0.0, 15.0), rated_power_w=100.0,
                                actuator_tau_seconds=1.0),
            ),
            energy=EnergyConfig(grid_available_fraction=0.0),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=1)
        result = env.step({"pump": 15.0})

        self.assertEqual(result.info["resources"]["energy_wh"], 0.0)
        self.assertGreater(result.info["resources"]["unmet_load_kwh"], 0.0)
        self.assertAlmostEqual(env.state.actuator_output["pump"], 0.0, places=8)

    def test_pv_battery_grid_and_carbon_accounting(self):
        config = EnvironmentConfig(
            facility_id="energy-test",
            grid_profile=(GridPoint("t0", tariff_per_kwh=0.2, carbon_kg_per_kwh=0.5),),
            energy=EnergyConfig(
                pv_area_m2=2.0,
                pv_efficiency_ref=0.2,
                pv_inverter_limit_w=200.0,
                battery_capacity_wh=1000.0,
                battery_initial_soc=0.5,
                battery_min_soc=0.1,
                battery_max_soc=0.9,
                battery_max_charge_w=100.0,
                grid_import_limit_w=100.0,
                grid_export_limit_w=0.0,
            ),
            default_weather=WeatherPoint(solar_w_m2=500.0),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=3)
        result = env.step({"battery_charge_w": 50.0})

        self.assertGreater(env.state.battery_soc, 0.5)
        self.assertAlmostEqual(env.state.battery_soc, 0.511875, places=7)
        self.assertGreater(result.info["resources"]["pv_self_consumption_kwh"], 0.0)
        self.assertGreaterEqual(result.info["resources"]["carbon_kg"], 0.0)
        self.assertAlmostEqual(result.info["diagnostics"]["power_balance_residual_max_w"], 0.0, places=8)

    def test_grid_import_cost_and_operational_carbon(self):
        config = EnvironmentConfig(
            facility_id="carbon-test",
            grid_profile=(GridPoint("t0", tariff_per_kwh=0.2, carbon_kg_per_kwh=0.5),),
            equipment=(EquipmentConfig("pump", "min", (0.0, 15.0), rated_power_w=100.0,
                                       actuator_tau_seconds=1.0),),
        )
        env = HydroponicEnvironment(config)
        env.reset(seed=1)
        result = env.step({"pump": 15.0})

        self.assertAlmostEqual(result.info["resources"]["grid_import_kwh"], 0.025, delta=0.0002)
        self.assertAlmostEqual(result.info["resources"]["carbon_kg"], 0.0125, delta=0.0001)
        self.assertAlmostEqual(result.info["resources"]["cost"], 0.005, delta=0.0001)

    def test_battery_rejects_simultaneous_charge_and_discharge(self):
        env = HydroponicEnvironment(EnvironmentConfig(facility_id="battery-action-test"))
        env.reset(seed=1)
        with self.assertRaisesRegex(ValueError, "simultaneously"):
            env.step({"battery_charge_w": 10.0, "battery_discharge_w": 10.0})


if __name__ == "__main__":
    unittest.main()
