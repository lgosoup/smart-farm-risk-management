"""Contract adapters for the existing controller and both environment APIs.

These adapters convert data at existing runner boundaries. They do not own an
episode loop, controller policy, environment truth, or evaluation metrics.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Callable, Dict, Optional

from netzero.facility import Facility
from netzero.simulator import VirtualFarm

from .adapter import NetZeroAdapter
from .config import GridPoint, WeatherPoint
from .contract import (
    ActionValidationResult,
    BatteryCapability,
    CapabilitySet,
    CommandOutcome,
    ContractValidationError,
    ControllerDecision,
    DecisionContext,
    DeviceCapability,
    DeviceCommand,
    ForecastBundle,
    ForecastPoint,
    ObservationFrame,
    SignalObservation,
    TransitionFeedback,
    exclusive_group_conflicts,
    validate_decision,
)
from .observations import Observation, StepResult
from .scenarios import WeatherGridScenario

SIGNAL_UNITS = {
    "air_temperature": "Cel",
    "outdoor_temperature": "Cel",
    "water_temperature": "Cel",
    "canopy_temperature": "Cel",
    "battery_temperature": "Cel",
    "RH": "%",
    "humidity": "%",
    "flow_ratio": "fraction",
    "pH": "1",
    "EC": "mS/cm",
    "turbidity": "NTU",
    "reservoir_volume_l": "L",
    "VPD": "kPa",
    "DO": "mg/L",
    "DLI": "mol/m2/day",
    "CO2": "ppm",
    "battery_soc": "fraction",
}
DEVICE_UNIT_ALIASES = {"ml": "mL"}


def _unit_for_signal(name: str) -> str:
    return SIGNAL_UNITS.get(name, "1")


def _device_unit(unit: str) -> str:
    return DEVICE_UNIT_ALIASES.get(unit, unit)


def _to_native_unit(value: float, unit: str) -> tuple[float, str]:
    for native, canonical in DEVICE_UNIT_ALIASES.items():
        if canonical == unit:
            return float(value), native
    return float(value), unit


def capabilities_from_facility(
    facility: Facility, *, battery: Optional[BatteryCapability] = None
) -> CapabilitySet:
    devices = {}
    for device in facility.devices:
        devices[device.id] = DeviceCapability(
            device_id=device.id,
            functions=tuple(device.functions or ("generic",)),
            available=True,
            unit=_device_unit(device.unit),
            safe_default=float(device.min_level),
            allowed_values=tuple(sorted(set(float(level) for level in device.levels))),
            minimum=min(device.levels),
            maximum=max(device.levels),
            exclusive_group=device.exclusive_group,
        )
    return CapabilitySet(devices=devices, battery=battery)


def observation_from_mapping(
    values: Mapping[str, float],
    *,
    decision_id: str,
    timestamp: str,
    source: str,
    uncertainty: Optional[Mapping[str, float]] = None,
    valid_mask: Optional[Mapping[str, bool]] = None,
    age_seconds: Optional[Mapping[str, float]] = None,
) -> ObservationFrame:
    uncertainty = uncertainty or {}
    valid_mask = valid_mask or {}
    age_seconds = age_seconds or {}
    signals = {}
    for key, value in values.items():
        signals[key] = SignalObservation(
            value=float(value) if value is not None else None,
            unit=_unit_for_signal(key),
            valid=bool(valid_mask.get(key, value is not None)),
            age_seconds=float(age_seconds.get(key, 0.0)),
            uncertainty=uncertainty.get(key),
            source=source,
        )
    return ObservationFrame(decision_id, timestamp, signals)


def observation_from_physical(
    observation: Observation, *, decision_id: str, timestamp: str
) -> ObservationFrame:
    signals = {}
    for key, value in observation.values.items():
        signals[key] = SignalObservation(
            value=float(value),
            unit=_unit_for_signal(key),
            valid=bool(observation.valid_mask.get(key, False)),
            age_seconds=float(observation.age_seconds.get(key, 0.0)),
            uncertainty=float(observation.uncertainty.get(key, 0.0)),
            source=str(observation.source.get(key, "unknown")),
        )
    return ObservationFrame(decision_id, timestamp, signals)


def legacy_observation_values(frame: ObservationFrame) -> "LegacyObservationView":
    return LegacyObservationView(frame)


def _source_tags(source: str) -> Dict[str, str]:
    return dict(part.split("=", 1) for part in str(source).split(";")[1:] if "=" in part)


def ec25_signal(frame: ObservationFrame) -> Optional[SignalObservation]:
    """EC at 25 degC for the controller (step 14), or None when the reading is used as is.

    The EC source carries its basis as tags (environment._observe):
      no ec_basis tag            legacy (VirtualFarm, model basis): used as is -> None
      ec_basis=ec25              the sensor already compensates: used as is -> None
      ec_basis=solution_temperature with a finite alpha >= 0:
                                 EC25 = EC_raw / (1 + alpha * (T_observed - 25))
      anything else (unknown basis, alpha missing / not finite / negative):
                                 an invalid EC: never guessed as compensated
    With no valid water temperature (alpha > 0) the result is invalid, not assumed.
    The derived signal's source is tagged ec_basis=ec25, so it is never converted again."""
    raw = frame.signals.get("EC")
    if raw is None:
        return None
    tags = _source_tags(raw.source)
    basis = tags.get("ec_basis")
    if basis is None or basis == "ec25":
        return None
    origin = str(raw.source).split(";", 1)[0]
    alpha: Optional[float] = None
    if basis == "solution_temperature":
        try:
            alpha = float(tags["ec_alpha"])
        except (KeyError, ValueError):
            alpha = None
        if alpha is not None and not (math.isfinite(alpha) and alpha >= 0):
            alpha = None
    if alpha is None:
        reason = "unknown ec_basis" if basis != "solution_temperature" else "missing or invalid ec_alpha"
        return SignalObservation(value=raw.value, unit=raw.unit, valid=False, age_seconds=raw.age_seconds,
                                 uncertainty=raw.uncertainty,
                                 source=f"derived:EC25 not possible ({reason}) from {origin};ec_basis=ec25")
    temp = frame.signals.get("water_temperature")
    temp_value = temp.value if temp is not None else None
    factor = 1.0 + alpha * ((temp_value if temp_value is not None else 25.0) - 25.0)
    valid = bool(raw.valid and (alpha == 0.0 or (temp is not None and temp.valid and temp_value is not None))
                 and factor > 0)
    value = raw.value / factor if raw.value is not None and factor > 0 else None
    return SignalObservation(
        value=value,
        unit=raw.unit,
        valid=valid,
        age_seconds=max(raw.age_seconds, temp.age_seconds if temp is not None and alpha else 0.0),
        uncertainty=(raw.uncertainty / factor if raw.uncertainty is not None and factor > 0 else raw.uncertainty),
        source=f"derived:EC25 from {origin} and water_temperature (alpha={alpha});ec_basis=ec25",
    )


class LegacyObservationView(Mapping[str, float]):
    """Mapping-compatible values with validity metadata retained as attributes.

    "EC" is EC25 (converted from a raw solution-temperature reading when needed)
    and "EC_raw" keeps the raw sensor value."""

    def __init__(self, frame: ObservationFrame):
        self.frame = frame
        signals = dict(frame.signals)
        ec25 = ec25_signal(frame)
        if ec25 is not None:
            signals["EC_raw"] = frame.signals["EC"]
            signals["EC"] = ec25
        self._signals = signals

    @property
    def valid_mask(self) -> Dict[str, bool]:
        return {key: signal.valid for key, signal in self._signals.items()}

    @property
    def age_seconds(self) -> Dict[str, float]:
        return {key: signal.age_seconds for key, signal in self._signals.items()}

    @property
    def uncertainty(self) -> Dict[str, Optional[float]]:
        return {key: signal.uncertainty for key, signal in self._signals.items()}

    def __getitem__(self, key: str) -> float:
        signal = self._signals[key]
        if signal.value is None:
            raise KeyError(key)
        return signal.value

    def __iter__(self) -> Iterator[str]:
        return iter(key for key, signal in self._signals.items() if signal.value is not None)

    def __len__(self) -> int:
        return sum(signal.value is not None for signal in self._signals.values())


def _forecast_signals(weather: WeatherPoint, grid: Optional[GridPoint]) -> Dict[str, SignalObservation]:
    values = {
        "outdoor_temperature": (weather.outdoor_temperature_c, "Cel"),
        "relative_humidity": (weather.relative_humidity_pct, "%"),
        "solar_radiation": (weather.solar_w_m2, "W/m2"),
        "wind_speed": (weather.wind_speed_m_s, "m/s"),
        "rainfall": (weather.rainfall_mm_h, "mm/h"),
        "outdoor_co2": (weather.outdoor_co2_ppm, "ppm"),
    }
    if grid is not None:
        values.update({
            "grid_tariff": (grid.tariff_per_kwh, "KRW/kWh"),
            "grid_carbon_intensity": (grid.carbon_kg_per_kwh, "kgCO2e/kWh"),
            "grid_availability": (grid.availability_fraction, "fraction"),
        })
    return {
        key: SignalObservation(float(value), unit, True, 0.0, None, "scenario")
        for key, (value, unit) in values.items()
    }


def forecast_bundle_at(scenario: WeatherGridScenario, step: int) -> ForecastBundle:
    current_weather = scenario.weather_at(step)
    current_grid = scenario.grid_at(step)
    current_time = current_weather.timestamp or f"step-{step}"
    current = ForecastPoint(
        issued_at=current_time,
        valid_time=current_time,
        signals=_forecast_signals(current_weather, current_grid),
        quality="current_scenario_input",
        source=scenario.scenario_id,
    )
    records = []
    for record in scenario.forecasts_issued_at(step):
        if record.valid_at_step <= step:
            continue
        records.append(ForecastPoint(
            issued_at=record.issued_at,
            valid_time=record.valid_time,
            signals=_forecast_signals(record.weather, record.grid),
            quality="perfect_profile",
            source=scenario.scenario_id,
        ))
    return ForecastBundle(current=current, records=tuple(records))


def make_decision_context(
    *,
    observation: ObservationFrame,
    capabilities: CapabilitySet,
    forecasts: ForecastBundle,
    facility_id: str,
    decision_interval_seconds: int,
) -> DecisionContext:
    return DecisionContext(
        decision_id=observation.decision_id,
        timestamp=observation.timestamp,
        decision_interval_seconds=decision_interval_seconds,
        observation=observation,
        capabilities=capabilities,
        forecasts=forecasts,
        facility_id=facility_id,
    )


def learning_inputs(
    requested_control: Mapping[str, float],
    feedback: TransitionFeedback,
    capabilities: CapabilitySet,
    native_units: Mapping[str, str],
) -> tuple[Dict[str, float], list]:
    """Actual per-device inputs in controller (native) units, plus devices without one.

    Returns (control, missing). control falls back to the requested value only for
    devices listed in missing; callers must not learn from it when missing is set.
    """
    control: Dict[str, float] = dict(requested_control)
    missing = []
    for device_id in requested_control:
        outcome = feedback.commands.get(device_id)
        capability = capabilities.devices.get(device_id)
        actual = outcome.actual_output if outcome is not None else None
        if outcome is None or capability is None:
            missing.append({"device": device_id, "reason": "결과 없음"})
            continue
        if actual is None or not math.isfinite(float(actual)):
            missing.append({"device": device_id, "reason": "실제 출력 없음"})
            continue
        unit = outcome.actual_unit
        if unit == "fraction":
            # average output as a share of this interval's maximum command
            value_cap_unit = float(actual) * float(capability.maximum)
        elif unit is not None and _to_native_unit(0.0, unit)[1] == _to_native_unit(0.0, capability.unit)[1]:
            value_cap_unit = float(actual)  # already in the device unit; no re-conversion
        else:
            missing.append({"device": device_id, "reason": f"단위 불일치({unit} ≠ {capability.unit})"})
            continue
        value, native_unit = _to_native_unit(value_cap_unit, capability.unit)
        expected = native_units.get(device_id, native_unit)
        if native_unit != expected:
            missing.append({"device": device_id, "reason": f"단위 불일치({native_unit} ≠ {expected})"})
            continue
        control[device_id] = value
    return control, missing


class LegacyControllerAdapter:
    """Wrap a legacy decide(obs, ctx) controller as the v1 typed protocol."""

    def __init__(self, controller, context_factory: Callable[[DecisionContext], object]):
        self.controller = controller
        self.context_factory = context_factory
        self._pending = None
        self._native_units: Dict[str, str] = {}
        self.last_info: Mapping[str, object] = {}
        self.last_learning: Mapping[str, object] = {}

    def reset(self, run_info) -> None:
        self._pending = None
        if hasattr(self.controller, "reset"):
            self.controller.reset(run_info)

    def decide(self, context: DecisionContext) -> ControllerDecision:
        legacy_obs = legacy_observation_values(context.observation)
        legacy_context = self.context_factory(context)
        unavailable = sorted(
            device_id for device_id, capability in context.capabilities.devices.items() if not capability.available
        )
        if hasattr(self.controller, "set_unavailable"):
            self.controller.set_unavailable(unavailable)
        control, info = self.controller.decide(legacy_obs, legacy_context)
        commands = {}
        self._native_units = {}
        dropped = []
        for device_id, value in control.items():
            if device_id in unavailable:
                dropped.append(device_id)  # failed device: never commanded
                continue
            capability = context.capabilities.devices.get(device_id)
            unit = capability.unit if capability is not None else "1"
            self._native_units[device_id] = _to_native_unit(0.0, unit)[1]
            commands[device_id] = DeviceCommand(device_id, "set", float(value), unit)
        self.last_info = info if isinstance(info, Mapping) else {"legacy_info": str(info)}
        if dropped:
            self.last_info = {**self.last_info, "unavailable_not_commanded": dropped}
        self._pending = (legacy_obs, dict(control), legacy_context, context.capabilities)
        return ControllerDecision(
            decision_id=context.decision_id,
            issued_at=context.timestamp,
            valid_for_seconds=context.decision_interval_seconds,
            commands=commands,
            diagnostics=self.last_info,
        )

    def observe(self, feedback: TransitionFeedback) -> None:
        """Pass the transition to the controller with what the devices actually did.

        Learning input per device = actual average output over the interval, in the
        controller's device unit: a "fraction" output is multiplied by that
        interval's maximum command (15-min heat pump: 0.2 x 15 min = 3 min); an
        output already in the device unit (mL, L, min) is used as is. Outage, lag
        and min-on/off holds therefore reach the model as the input that really
        happened, not as a weaker device effect.

        Update policy (recorded in last_learning):
        - any device without a usable actual output (missing, non-finite, unknown
          unit) -> the transition is not learned; requested or allowed commands are
          never substituted, because their gap to reality would be learned as a
          device-performance change;
        - invalid observation before/after -> the controller skips the update
          (Controller.observe);
        - environment diagnostics (degraded devices, true effects) are not passed.
        """
        if self._pending is None:
            raise RuntimeError("decide() must be called before observe()")
        before, requested_control, legacy_context, capabilities = self._pending
        control, missing = learning_inputs(
            requested_control, feedback, capabilities, self._native_units
        )
        record: Dict[str, object] = {
            "interval_start": feedback.interval_start,
            "interval_end": feedback.interval_end,
            "inputs": dict(control),
        }
        self._pending = None
        if missing:
            record.update({"updated": False, "reason": "실제 출력 없음", "missing": missing})
            self.last_learning = record
            return
        after = legacy_observation_values(feedback.next_observation)
        self.controller.observe(before, control, legacy_context, after)
        update = getattr(self.controller, "last_update", None)
        record.update(update if isinstance(update, Mapping) else {"updated": None})
        self.last_learning = record

    def set_facility(self, facility: Facility) -> None:
        if hasattr(self.controller, "set_facility"):
            self.controller.set_facility(facility)


@dataclass(frozen=True)
class AdaptedTransition:
    feedback: TransitionFeedback
    native_result: object
    validation: ActionValidationResult
    applied_commands: Mapping[str, float]


class VirtualFarmContractAdapter:
    """Expose the legacy VirtualFarm through contract observation/transition types."""

    def __init__(self, farm: VirtualFarm, facility: Facility, *, decision_interval_seconds: int = 3600):
        self.farm = farm
        self.facility = facility
        self.decision_interval_seconds = decision_interval_seconds
        self.capabilities = capabilities_from_facility(facility)
        self.last_commands = facility.idle_control()

    def reset(self, *, decision_id: str, timestamp: str) -> ObservationFrame:
        self.last_commands = self.facility.idle_control()
        return self.observe(decision_id=decision_id, timestamp=timestamp)

    def set_facility(self, facility: Facility) -> None:
        self.facility = facility
        self.capabilities = capabilities_from_facility(facility)
        self.last_commands = {
            device.id: self.last_commands.get(device.id, device.min_level)
            for device in facility.devices
        }

    def observe(self, *, decision_id: str, timestamp: str) -> ObservationFrame:
        return observation_from_mapping(
            self.farm.observe(), decision_id=decision_id, timestamp=timestamp,
            source="legacy_virtual_sensor",
        )

    def step(self, decision: ControllerDecision, context: DecisionContext) -> AdaptedTransition:
        validation = validate_decision(decision, context)
        if not validation.accepted:
            raise ContractValidationError("legacy action rejected: " + "; ".join(i.message for i in validation.issues if i.severity == "error"))
        applied = resolve_final_commands(
            self.last_commands, validation, context.capabilities, self.facility, "legacy"
        )
        native = self.farm.step(applied)
        self.last_commands = dict(applied)
        next_timestamp = _plus_seconds(context.timestamp, context.decision_interval_seconds)
        next_id = _next_decision_id(context.decision_id)
        next_observation = self.observe(decision_id=next_id, timestamp=next_timestamp)
        outcomes = {}
        for device_id, capability in context.capabilities.devices.items():
            requested = decision.commands.get(device_id)
            feasible = validation.commands.get(device_id)
            outcomes[device_id] = CommandOutcome(
                requested=requested,
                feasible=feasible,
                actual_output=applied.get(device_id),
                actual_unit=capability.unit,
                reasons=("legacy VirtualFarm applies requested level directly; actuator lag is not modeled",),
            )
        feedback = TransitionFeedback(
            decision_id=context.decision_id,
            interval_start=context.timestamp,
            interval_end=next_timestamp,
            next_observation=next_observation,
            commands=outcomes,
            resources={key: float(value) for key, value in native.items() if isinstance(value, (int, float))},
            diagnostics={"adapter_issues": [issue.__dict__ for issue in validation.issues]},
        )
        return AdaptedTransition(feedback, native, validation, applied)


class HydroponicEnvironmentContractAdapter:
    """Expose NetZeroAdapter/HydroponicEnvironment using the same contract DTOs."""

    def __init__(self, adapter: NetZeroAdapter):
        self.adapter = adapter
        self.environment = adapter.environment
        self.facility = adapter.facility
        self.capabilities = self._capabilities()
        self.last_commands = self.facility.idle_control()

    def _capabilities(self) -> CapabilitySet:
        base = capabilities_from_facility(self.facility)
        devices = {
            key: replace(
                capability,
                available=capability.available and self.environment._availability_override.get(key, True),
            )
            for key, capability in base.devices.items()
        }
        energy = self.environment.config.energy
        battery = BatteryCapability(
            available=energy.battery_capacity_wh > 0,
            max_charge_w=energy.battery_max_charge_w,
            max_discharge_w=energy.battery_max_discharge_w,
        )
        return CapabilitySet(devices, battery)

    def refresh_capabilities(self) -> None:
        self.capabilities = self._capabilities()

    def reset(
        self, *, seed: int, decision_id: str, timestamp: str, weather: Optional[WeatherPoint] = None
    ) -> ObservationFrame:
        self.adapter.reset(seed=seed, weather=weather)
        observation = self.adapter.last_observation
        return observation_from_physical(observation, decision_id=decision_id, timestamp=timestamp)

    def step(
        self,
        decision: ControllerDecision,
        context: DecisionContext,
        *,
        weather: Optional[WeatherPoint] = None,
        grid_point: Optional[GridPoint] = None,
        water_available_l_per_hour: Optional[float] = None,
    ) -> AdaptedTransition:
        validation = validate_decision(decision, context)
        if not validation.accepted:
            raise ContractValidationError("physical action rejected: " + "; ".join(i.message for i in validation.issues if i.severity == "error"))
        control = resolve_final_commands(
            self.last_commands, validation, context.capabilities, self.facility, "physical"
        )
        if validation.battery is not None:
            control["battery_charge_w"] = validation.battery.charge_w
            control["battery_discharge_w"] = validation.battery.discharge_w
        native: StepResult = self.adapter.step(
            control,
            weather=weather,
            grid_point=grid_point,
            water_available_l_per_hour=water_available_l_per_hour,
        )
        self.last_commands = {key: value for key, value in control.items() if key in self.capabilities.devices}
        next_timestamp = _plus_seconds(context.timestamp, context.decision_interval_seconds)
        next_observation = observation_from_physical(
            native.observation,
            decision_id=_next_decision_id(context.decision_id),
            timestamp=next_timestamp,
        )
        actual = native.info["action"]["actual_average_output"]
        protection = native.info["diagnostics"].get("pump_protection") or {"reason": None, "devices": []}
        outcomes = {}
        for device_id, capability in context.capabilities.devices.items():
            outcomes[device_id] = CommandOutcome(
                requested=decision.commands.get(device_id),
                feasible=validation.commands.get(device_id),
                # a missing actual output stays missing (no learning), never a real 0
                actual_output=float(actual[device_id]) if actual.get(device_id) is not None else None,
                actual_unit="fraction",
                reasons=tuple(issue.message for issue in validation.issues if issue.device_id == device_id)
                + ((protection["reason"],) if protection["reason"] and device_id in protection["devices"] else ()),
            )
        resources = native.info["resources"]
        feedback = TransitionFeedback(
            decision_id=context.decision_id,
            interval_start=context.timestamp,
            interval_end=next_timestamp,
            next_observation=next_observation,
            commands=outcomes,
            resources={key: float(value) for key, value in resources.items() if isinstance(value, (int, float))},
            diagnostics={
                **native.info["diagnostics"],
                "physical_effects": native.info.get("physical_effects", {}),
                "adapter_issues": [issue.__dict__ for issue in validation.issues],
            },
        )
        return AdaptedTransition(feedback, native, validation, control)


def resolve_final_commands(
    last_commands: Mapping[str, float],
    validation: ActionValidationResult,
    capabilities: CapabilitySet,
    facility: Facility,
    label: str,
) -> Dict[str, float]:
    """The device levels that will actually run this interval, checked before the step.

    validate_decision checks the decision as sent. What runs also depends on
    the previous levels: a "hold" keeps the last value, an omitted unavailable
    device keeps nothing. This resolves the final combination (previous levels,
    hold, set values and safe defaults from validation, failed devices at 0)
    and rejects it if an exclusive group would run two devices, so a held
    heater plus a new cooling command cannot slip through.
    """
    control = dict(last_commands)
    for device_id, capability in capabilities.devices.items():
        if not capability.available:
            control[device_id] = 0.0  # a failed device delivers nothing, whatever ran before
    for device_id, command in validation.commands.items():
        if command.mode != "set":
            continue  # hold: previous level stays (from last_commands)
        value, native_unit = _to_native_unit(command.value, command.unit)
        device = facility.device(device_id)
        if native_unit != device.unit:
            raise ContractValidationError(f"cannot convert {command.unit} to {label} unit {device.unit}")
        control[device_id] = value
    final = {
        device_id: DeviceCommand(device_id, "set", float(control[device_id]), capability.unit)
        for device_id, capability in capabilities.devices.items()
        if device_id in control
    }
    conflicts = exclusive_group_conflicts(final, capabilities)
    if conflicts:
        raise ContractValidationError(
            f"{label} action rejected after resolving hold/defaults: " + "; ".join(sorted({i.message for i in conflicts}))
        )
    return control


def _plus_seconds(timestamp: str, seconds: int) -> str:
    from datetime import datetime, timedelta

    value = datetime.fromisoformat(timestamp.replace("Z", "+00:00")) + timedelta(seconds=seconds)
    return value.isoformat().replace("+00:00", "Z")


def _next_decision_id(decision_id: str) -> str:
    prefix, marker, suffix = decision_id.rpartition(":step-")
    if marker and suffix.isdigit():
        return f"{prefix}:step-{int(suffix) + 1}"
    return f"{decision_id}:next"
