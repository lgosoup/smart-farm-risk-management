from __future__ import annotations

import json
import unittest

from hydroponic_env.contract import (
    SCHEMA_VERSION,
    BatteryCapability,
    BatteryCommand,
    CapabilitySet,
    CommandOutcome,
    ContractValidationError,
    ControllerDecision,
    ControllerRunInfo,
    DecisionContext,
    DeviceCapability,
    DeviceCommand,
    ForecastBundle,
    ForecastPoint,
    ObservationFrame,
    SignalObservation,
    TransitionFeedback,
    controller_decision_from_dict,
    controller_run_info_from_dict,
    decision_context_from_dict,
    observation_from_dict,
    to_json,
    transition_feedback_from_dict,
    validate_decision,
)
from hydroponic_env.controller_adapters import (
    HydroponicEnvironmentContractAdapter,
    LegacyControllerAdapter,
    VirtualFarmContractAdapter,
    forecast_bundle_at,
    make_decision_context,
    legacy_observation_values,
)
from hydroponic_env import NetZeroAdapter
from hydroponic_env import SafeDefaultController
from hydroponic_env.config import netzero_facility_for_interval
from hydroponic_env.scenarios import build_climate_scenario
from netzero.controllers import Context, make_controller
from netzero.facility import load_facility, simulator_truth
from netzero.fuzzy import get_crop_model
from netzero.grid import load_grid
from netzero.simulator import VirtualFarm, load_climate
from netzero.experiment import _IssuedGridView, _IssuedWeatherView
from netzero.model import LearnedDynamics

NOW = "2026-12-13T03:00:00Z"
FUTURE = "2026-12-13T04:00:00Z"


def _context(*, future_issue: str = NOW) -> DecisionContext:
    observation = ObservationFrame(
        decision_id="ep-1:step-12",
        timestamp=NOW,
        signals={
            "water_temperature": SignalObservation(22.4, "Cel", True, 0.0, 0.1, "probe-1"),
            "flow": SignalObservation(None, "L/min", False, 900.0, None, "flow-meter"),
        },
    )
    forecast_now = ForecastPoint(
        issued_at=NOW,
        valid_time=NOW,
        signals={"outdoor_temperature": SignalObservation(28.0, "Cel", True, 0.0, 0.0, "scenario")},
        quality="perfect_profile",
        source="test-scenario",
    )
    forecast_future = ForecastPoint(
        issued_at=future_issue,
        valid_time=FUTURE,
        signals={"outdoor_temperature": SignalObservation(30.0, "Cel", True, 0.0, 0.0, "scenario")},
        quality="perfect_profile",
        source="test-scenario",
    )
    return DecisionContext(
        decision_id="ep-1:step-12",
        timestamp=NOW,
        decision_interval_seconds=900,
        observation=observation,
        capabilities=CapabilitySet(
            devices={
                "peltier": DeviceCapability(
                    "peltier", ("water_temp_down",), True, "min", 0.0,
                    allowed_values=(0.0, 5.0, 10.0),
                ),
                "pump": DeviceCapability(
                    "pump", ("flow_up",), True, "min", 0.0, minimum=0.0, maximum=30.0,
                ),
                "fan": DeviceCapability(
                    "fan", ("air_exchange",), True, "fraction", 0.0,
                    minimum=0.0, maximum=1.0,
                ),
                "offline_fan": DeviceCapability(
                    "offline_fan", ("air_exchange",), False, "fraction", 0.0,
                    minimum=0.0, maximum=1.0,
                ),
            },
            battery=BatteryCapability(True, max_charge_w=100.0, max_discharge_w=50.0),
        ),
        forecasts=ForecastBundle(current=forecast_now, records=(forecast_future,)),
        facility_id="rack-1",
    )


class ControllerContractTests(unittest.TestCase):
    def test_observation_context_and_decision_json_round_trip(self):
        context = _context()
        context_copy = decision_context_from_dict(json.loads(to_json(context)))
        self.assertEqual(context_copy, context)

        decision = ControllerDecision(
            decision_id=context.decision_id,
            issued_at=NOW,
            valid_for_seconds=900,
            commands={"peltier": DeviceCommand("peltier", "set", 5.0, "min")},
            battery=BatteryCommand(charge_w=20.0),
            diagnostics={"mode": "test"},
        )
        decision_copy = controller_decision_from_dict(json.loads(to_json(decision)))
        self.assertEqual(decision_copy, decision)
        run_info = ControllerRunInfo("run-1", "rack-1", "basil", 900)
        self.assertEqual(controller_run_info_from_dict(json.loads(to_json(run_info))), run_info)

        feedback = TransitionFeedback(
            decision_id=context.decision_id,
            interval_start=NOW,
            interval_end=FUTURE,
            next_observation=ObservationFrame(
                context.decision_id, FUTURE,
                {"water_temperature": SignalObservation(22.5, "Cel", True, 0.0, 0.1, "probe-1")},
            ),
            commands={"peltier": CommandOutcome(
                requested=decision.commands["peltier"],
                feasible=decision.commands["peltier"],
                actual_output=0.8,
                actual_unit="fraction",
                physical_effects={"water_temperature_delta": -0.1},
            )},
            resources={"device_load_kwh": 0.03},
            diagnostics={"substeps": 3},
        )
        self.assertEqual(transition_feedback_from_dict(json.loads(to_json(feedback))), feedback)
        self.assertEqual(SCHEMA_VERSION, "1.0")

    def test_invalid_sensor_is_distinct_from_zero(self):
        valid_zero = SignalObservation(0.0, "L/min", True, 0.0, 0.0, "flow-meter")
        missing = SignalObservation(None, "L/min", False, 900.0, None, "flow-meter")
        self.assertEqual(valid_zero.value, 0.0)
        self.assertTrue(valid_zero.valid)
        self.assertIsNone(missing.value)
        self.assertFalse(missing.valid)

    def test_stale_invalid_sensor_does_not_look_valid_to_legacy_controller(self):
        facility = load_facility("small_rack")
        controller = make_controller("A", facility, get_crop_model("basil"))
        stale_frame = ObservationFrame(
            decision_id="stale:step-0",
            timestamp=NOW,
            signals={
                "water_temperature": SignalObservation(22.4, "Cel", False, 900.0, 0.2, "probe"),
                "flow_ratio": SignalObservation(1.0, "fraction", True, 0.0, 0.0, "sim"),
                "EC": SignalObservation(1.5, "mS/cm", True, 0.0, 0.0, "proxy"),
                "turbidity": SignalObservation(0.5, "NTU", True, 0.0, 0.0, "proxy"),
                "pH": SignalObservation(6.15, "1", True, 0.0, 0.0, "proxy"),
            },
        )
        legacy_obs = legacy_observation_values(stale_frame)
        climate = load_climate("summer_south")
        scenario = build_climate_scenario(climate, days=1)
        context = Context(0, _IssuedWeatherView(scenario, 0, 800.0), _IssuedGridView(scenario, 0))

        control, info = controller.decide(legacy_obs, context)
        self.assertEqual(control, facility.idle_control())
        self.assertFalse(legacy_obs.valid_mask["water_temperature"])
        self.assertEqual(legacy_obs["water_temperature"], 22.4)
        self.assertEqual(info["mode"], "sensor_invalid")

    def test_decoder_rejects_coercion_of_invalid_boolean_and_number(self):
        payload = json.loads(to_json(_context().observation))
        payload["signals"]["flow"]["valid"] = "false"
        with self.assertRaisesRegex(ContractValidationError, "boolean"):
            observation_from_dict(payload)
        payload["signals"]["flow"]["valid"] = False
        payload["signals"]["flow"]["age_seconds"] = "900"
        with self.assertRaisesRegex(ContractValidationError, "number"):
            observation_from_dict(payload)
        with self.assertRaisesRegex(ContractValidationError, "unsupported unit"):
            SignalObservation(1.0, "banana", True, 0.0, 0.0, "test")

    def test_future_unissued_forecast_is_rejected(self):
        with self.assertRaisesRegex(ContractValidationError, "issued after"):
            _context(future_issue=FUTURE)

    def test_validation_clips_values_and_materializes_safe_defaults(self):
        context = _context()
        decision = ControllerDecision(
            decision_id=context.decision_id,
            issued_at=NOW,
            valid_for_seconds=900,
            commands={
                "peltier": DeviceCommand("peltier", "set", 6.0, "min"),
                "pump": DeviceCommand("pump", "set", 40.0, "min"),
            },
        )
        result = validate_decision(decision, context)

        self.assertTrue(result.accepted)
        self.assertEqual(result.commands["peltier"].value, 5.0)
        self.assertEqual(result.commands["pump"].value, 30.0)
        self.assertEqual(result.commands["fan"].value, 0.0)
        self.assertNotIn("offline_fan", result.commands)
        issue_codes = {issue.code for issue in result.issues}
        self.assertIn("value_clipped", issue_codes)
        self.assertIn("safe_default_applied", issue_codes)

    def test_contract_native_safe_default_controller(self):
        context = _context()
        controller = SafeDefaultController()
        decision = controller.decide(context)
        result = validate_decision(decision, context)

        self.assertTrue(result.accepted)
        self.assertEqual(result.commands["peltier"].value, 0.0)
        self.assertEqual(result.commands["pump"].value, 0.0)
        self.assertNotIn("offline_fan", result.commands)

    def test_unknown_unavailable_and_wrong_unit_commands_are_rejected(self):
        context = _context()
        decision = ControllerDecision(
            decision_id=context.decision_id,
            issued_at=NOW,
            valid_for_seconds=900,
            commands={
                "ghost": DeviceCommand("ghost", "set", 1.0, "1"),
                "offline_fan": DeviceCommand("offline_fan", "set", 0.5, "fraction"),
                "peltier": DeviceCommand("peltier", "set", 5.0, "W"),
            },
        )
        result = validate_decision(decision, context)

        self.assertFalse(result.accepted)
        self.assertEqual(
            {issue.code for issue in result.issues},
            {"unknown_device", "unavailable_device", "unit_mismatch", "safe_default_applied"},
        )
        self.assertNotIn("ghost", result.commands)
        self.assertNotIn("offline_fan", result.commands)

    def test_hold_semantics_schema_version_and_nonfinite_values(self):
        context = _context()
        decision = ControllerDecision(
            decision_id=context.decision_id,
            issued_at=NOW,
            valid_for_seconds=900,
            commands={"peltier": DeviceCommand("peltier", "hold")},
        )
        validated = validate_decision(decision, context)
        self.assertEqual(validated.commands["peltier"].mode, "hold")
        with self.assertRaisesRegex(ContractValidationError, "schema_version"):
            ObservationFrame("x", NOW, {"x": SignalObservation(1.0, "1", True, 0.0, 0.0, "test")}, "0.9")
        with self.assertRaisesRegex(ContractValidationError, "finite"):
            DeviceCommand("peltier", "set", float("nan"), "min")

    def test_battery_limits_are_clipped_and_simultaneous_power_is_invalid(self):
        context = _context()
        decision = ControllerDecision(
            decision_id=context.decision_id,
            issued_at=NOW,
            valid_for_seconds=900,
            commands={},
            battery=BatteryCommand(charge_w=200.0),
        )
        result = validate_decision(decision, context)
        self.assertTrue(result.accepted)
        self.assertEqual(result.battery.charge_w, 100.0)
        self.assertIn("battery_power_clipped", {issue.code for issue in result.issues})
        with self.assertRaisesRegex(ContractValidationError, "simultaneously"):
            BatteryCommand(charge_w=1.0, discharge_w=1.0)

    def test_decision_must_match_context_id_interval_and_timestamp(self):
        context = _context()
        wrong_id = ControllerDecision("other", NOW, 900, {})
        with self.assertRaisesRegex(ContractValidationError, "decision_id"):
            validate_decision(wrong_id, context)
        wrong_interval = ControllerDecision(context.decision_id, NOW, 60, {})
        with self.assertRaisesRegex(ContractValidationError, "decision interval"):
            validate_decision(wrong_interval, context)

    def test_existing_controllers_use_contract_bridge_on_both_environment_adapters(self):
        facility = load_facility("small_rack")
        crop = get_crop_model("basil")
        climate = load_climate("summer_south", seed=19)
        grid = load_grid("kr_stylized")

        for interval, physical in ((60, False), (15, True)):
            with self.subTest(environment="physical" if physical else "legacy"):
                scenario = build_climate_scenario(
                    climate,
                    grid=grid,
                    days=1,
                    decision_interval_minutes=interval,
                    solar_peak_w_m2=800.0 if physical else 1.0,
                    forecast_lead_steps=4 if physical else 0,
                    forecast_horizon_steps=32 if physical else 24,
                )
                if physical:
                    netzero_adapter = NetZeroAdapter(facility, decision_interval_minutes=15)
                    environment = HydroponicEnvironmentContractAdapter(netzero_adapter)
                    facility_for_controller = netzero_adapter.facility
                    observation = environment.reset(
                        seed=19,
                        decision_id="bridge:step-0",
                        timestamp=scenario.weather_at(0).timestamp,
                        weather=scenario.weather_at(0),
                    )
                else:
                    farm = VirtualFarm(facility, simulator_truth("small_rack"), climate, seed=19)
                    environment = VirtualFarmContractAdapter(farm, facility, decision_interval_seconds=3600)
                    facility_for_controller = facility
                    observation = environment.reset(
                        decision_id="bridge:step-0", timestamp=scenario.weather_at(0).timestamp
                    )

                context = make_decision_context(
                    observation=observation,
                    capabilities=environment.capabilities,
                    forecasts=forecast_bundle_at(scenario, 0),
                    facility_id=facility.facility_id,
                    decision_interval_seconds=interval * 60,
                )
                legacy_context = Context(
                    t=0,
                    climate=_IssuedWeatherView(scenario, 0, 800.0 if physical else 1.0, interval),
                    grid=_IssuedGridView(scenario, 0, interval),
                )
                for label in ("A", "B", "C", "D"):
                    with self.subTest(controller=label):
                        delegate = make_controller(label, facility_for_controller, crop)
                        controller = LegacyControllerAdapter(delegate, lambda _context: legacy_context)
                        decision = controller.decide(context)
                        transition = environment.step(
                            decision,
                            context,
                            **({
                                "weather": scenario.weather_at(0),
                                "grid_point": scenario.grid_at(0),
                            } if physical else {}),
                        )
                        controller.observe(transition.feedback)

                        self.assertTrue(transition.feedback.commands)
                        self.assertEqual(transition.feedback.decision_id, context.decision_id)
                        self.assertEqual(transition.feedback.next_observation.timestamp,
                                         transition.feedback.interval_end)
                        feedback_json = to_json(transition.feedback)
                        self.assertNotIn("simulator_truth", feedback_json)
                        self.assertNotIn("physical_state", feedback_json)

    def test_future_weather_grid_view_is_issued_gated_across_midnight_and_expiry(self):
        scenario = build_climate_scenario(
            load_climate("summer_south", seed=4),
            grid=load_grid("kr_stylized"),
            days=2,
            decision_interval_minutes=15,
            forecast_lead_steps=4,
            forecast_horizon_steps=32,
        )
        step = 92
        weather_view = _IssuedWeatherView(scenario, step, 800.0, 15)
        grid_view = _IssuedGridView(scenario, step, 15)

        self.assertAlmostEqual(weather_view.outdoor_temp(24), scenario.weather_at(96).outdoor_temperature_c)
        self.assertAlmostEqual(grid_view.ef(24), scenario.grid_at(96).carbon_kg_per_kwh)
        self.assertEqual(weather_view.outdoor_temp(40), scenario.weather_at(step).outdoor_temperature_c)
        self.assertEqual(grid_view.ef(40), scenario.grid_at(step).carbon_kg_per_kwh)

    def test_contract_feedback_does_not_include_environment_truth(self):
        context = _context()
        feedback = TransitionFeedback(
            decision_id=context.decision_id,
            interval_start=NOW,
            interval_end=FUTURE,
            next_observation=ObservationFrame(
                context.decision_id, FUTURE,
                {"water_temperature": SignalObservation(22.5, "Cel", True, 0.0, 0.1, "probe")},
            ),
            commands={},
            resources={"device_load_kwh": 0.01},
            diagnostics={"water_balance_residual_l": 0.0},
        )
        for encoded in (to_json(context), to_json(feedback)):
            self.assertNotIn("simulator_truth", encoded)
            self.assertNotIn("ion_mass_g", encoded)
            self.assertNotIn("physical_state", encoded)

    def test_controllers_fall_back_when_required_contract_signals_are_invalid(self):
        facility = load_facility("small_rack")
        crop = get_crop_model("basil")
        controller = make_controller("A", facility, crop)
        frame = ObservationFrame(
            decision_id="missing:step-0",
            timestamp=NOW,
            signals={
                "water_temperature": SignalObservation(None, "Cel", False, 0.0, None, "probe"),
                "flow_ratio": SignalObservation(1.0, "fraction", True, 0.0, None, "model"),
                "EC": SignalObservation(1.5, "mS/cm", True, 0.0, None, "proxy"),
                "turbidity": SignalObservation(0.5, "NTU", True, 0.0, None, "proxy"),
            },
        )
        climate = load_climate("summer_south")
        control, info = controller.decide(
            legacy_observation_values(frame),
            Context(0, _IssuedWeatherView(
                build_climate_scenario(climate, days=1), 0, 800.0
            ), _IssuedGridView(build_climate_scenario(climate, days=1), 0)),
        )

        self.assertEqual(control, facility.idle_control())
        self.assertEqual(info["mode"], "sensor_invalid")
        self.assertEqual(info["invalid_inputs"], ["water_temperature"])

    def test_rls_hourly_drift_priors_scale_to_adapted_decision_interval(self):
        hourly = load_facility("small_rack")
        quarter_hour = netzero_facility_for_interval(hourly, 15)
        hourly_model = LearnedDynamics(hourly, learn=False)
        quarter_model = LearnedDynamics(quarter_hour, learn=False)

        self.assertAlmostEqual(
            hourly_model.coefficients()["water_temperature"]["ambient"], 0.1
        )
        self.assertAlmostEqual(
            quarter_model.coefficients()["water_temperature"]["ambient"], 0.025
        )
        self.assertAlmostEqual(
            hourly_model.device_effect("water_temperature", "peltier_bank"),
            quarter_model.device_effect("water_temperature", "peltier_bank"),
        )


if __name__ == "__main__":
    unittest.main()
