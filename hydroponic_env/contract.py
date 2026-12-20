"""Versioned, controller-facing input/output contract (schema v1.0)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from typing import Mapping, Optional, Protocol, Sequence, Tuple

SCHEMA_VERSION = "1.0"

# Canonical unit identifiers used by the initial controller contract.
UNIT_REGISTRY = frozenset({
    "1", "fraction", "%", "Cel", "K", "s", "min", "h", "L", "mL", "m3",
    "L/min", "L/h", "m3/s", "g", "mg", "mol", "meq", "g/L", "mg/L", "meq/L",
    "kg", "kg/s", "kg/m2", "m2/kg", "m2/m2", "m", "mm/h", "m/s", "deg",
    "Pa", "kPa", "ppm", "kg/kg", "1/h", "W", "kW", "Wh", "kWh", "J", "J/K", "W/K",
    "W/m2", "g/MJ", "mS/cm", "NTU", "umol/m2/s", "mol/m2/day", "kgCO2e", "kgCO2e/kWh",
    "currency/kWh", "KRW/kWh", "currency", "degree_C_day",
})


class ContractValidationError(ValueError):
    """Raised when a payload cannot be interpreted under schema v1.0."""


def _finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{field_name} must be a number")
    if not math.isfinite(float(value)):
        raise ContractValidationError(f"{field_name} must be finite")


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ContractValidationError(f"{field_name} must be a string")
    return value


def _boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{field_name} must be a boolean")
    return value


def _integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(f"{field_name} must be an integer")
    return value


def _timestamp(value: str, field_name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ContractValidationError(f"{field_name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractValidationError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ContractValidationError(f"{field_name} must include a timezone")
    return parsed


def _unit(value: str, field_name: str) -> None:
    _text(value, field_name)
    if value not in UNIT_REGISTRY:
        raise ContractValidationError(f"{field_name} has unsupported unit {value!r}")


@dataclass(frozen=True)
class SignalObservation:
    value: Optional[float]
    unit: str
    valid: bool
    age_seconds: float
    uncertainty: Optional[float]
    source: str

    def __post_init__(self) -> None:
        _unit(self.unit, "signal.unit")
        if self.value is not None:
            _finite(self.value, "signal.value")
        if not isinstance(self.valid, bool):
            raise ContractValidationError("signal.valid must be a boolean")
        if self.valid and self.value is None:
            raise ContractValidationError("valid signal requires a value")
        _finite(self.age_seconds, "signal.age_seconds")
        if self.age_seconds < 0:
            raise ContractValidationError("signal.age_seconds must be finite and non-negative")
        if self.uncertainty is not None:
            _finite(self.uncertainty, "signal.uncertainty")
            if self.uncertainty < 0:
                raise ContractValidationError("signal.uncertainty must be non-negative when supplied")
        if not isinstance(self.source, str) or not self.source:
            raise ContractValidationError("signal.source is required")


@dataclass(frozen=True)
class ObservationFrame:
    decision_id: str
    timestamp: str
    signals: Mapping[str, SignalObservation]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _timestamp(self.timestamp, "observation.timestamp")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(f"unsupported schema_version {self.schema_version!r}")
        if not isinstance(self.decision_id, str) or not self.decision_id or not self.signals:
            raise ContractValidationError("observation decision_id and signals are required")
        if any(not key for key in self.signals):
            raise ContractValidationError("observation signal names must be non-empty")
        if any(not isinstance(signal, SignalObservation) for signal in self.signals.values()):
            raise ContractValidationError("observation signals must be SignalObservation records")


@dataclass(frozen=True)
class ForecastPoint:
    issued_at: str
    valid_time: str
    signals: Mapping[str, SignalObservation]
    quality: str
    source: str

    def __post_init__(self) -> None:
        issued = _timestamp(self.issued_at, "forecast.issued_at")
        valid = _timestamp(self.valid_time, "forecast.valid_time")
        if valid < issued:
            raise ContractValidationError("forecast.valid_time cannot precede issued_at")
        if (not self.signals or not isinstance(self.quality, str) or not self.quality
                or not isinstance(self.source, str) or not self.source):
            raise ContractValidationError("forecast signals, quality, and source are required")
        if any(not isinstance(signal, SignalObservation) for signal in self.signals.values()):
            raise ContractValidationError("forecast signals must be SignalObservation records")


@dataclass(frozen=True)
class ForecastBundle:
    current: ForecastPoint
    records: Tuple[ForecastPoint, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.current, ForecastPoint):
            raise ContractValidationError("forecast bundle current must be a ForecastPoint")
        if any(not isinstance(point, ForecastPoint) for point in self.records):
            raise ContractValidationError("forecast bundle records must be ForecastPoint records")

    def validate_for(self, decision_timestamp: str) -> None:
        decision_time = _timestamp(decision_timestamp, "decision.timestamp")
        points = (self.current,) + self.records
        for point in points:
            issued = _timestamp(point.issued_at, "forecast.issued_at")
            valid = _timestamp(point.valid_time, "forecast.valid_time")
            if issued > decision_time:
                raise ContractValidationError("forecast issued after the decision time is not allowed")
            if valid < decision_time:
                raise ContractValidationError("expired forecast is not allowed in DecisionContext")


@dataclass(frozen=True)
class DeviceCapability:
    device_id: str
    functions: Tuple[str, ...]
    available: bool
    unit: str
    safe_default: float
    allowed_values: Tuple[float, ...] = ()
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    limits: Mapping[str, float] = field(default_factory=dict)
    # devices sharing one group (e.g. heating and cooling of one outdoor unit)
    # may not run (value > 0) at the same time
    exclusive_group: Optional[str] = None

    def __post_init__(self) -> None:
        if self.exclusive_group is not None and (not isinstance(self.exclusive_group, str) or not self.exclusive_group):
            raise ContractValidationError("capability exclusive_group must be a non-empty string")
        if (not isinstance(self.device_id, str) or not self.device_id or not self.functions
                or any(not isinstance(function, str) or not function for function in self.functions)):
            raise ContractValidationError("capability device_id and functions are required")
        _boolean(self.available, "capability.available")
        _unit(self.unit, f"capability.{self.device_id}.unit")
        _finite(self.safe_default, f"capability.{self.device_id}.safe_default")
        if self.minimum is not None:
            _finite(self.minimum, "capability.minimum")
        if self.maximum is not None:
            _finite(self.maximum, "capability.maximum")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ContractValidationError("capability minimum cannot exceed maximum")
        if self.allowed_values:
            values = tuple(self.allowed_values)
            for value in values:
                _finite(value, "capability.allowed_values")
            if values != tuple(sorted(set(values))):
                raise ContractValidationError("allowed_values must be unique, sorted, and finite")
            if self.safe_default not in values:
                raise ContractValidationError("safe_default must be one of allowed_values")
        if self.minimum is not None and self.safe_default < self.minimum:
            raise ContractValidationError("safe_default is below capability minimum")
        if self.maximum is not None and self.safe_default > self.maximum:
            raise ContractValidationError("safe_default is above capability maximum")
        for name, value in self.limits.items():
            _finite(value, f"capability.limits.{name}")


@dataclass(frozen=True)
class BatteryCapability:
    available: bool
    max_charge_w: float
    max_discharge_w: float

    def __post_init__(self) -> None:
        _boolean(self.available, "battery capability available")
        _finite(self.max_charge_w, "battery capability max_charge_w")
        _finite(self.max_discharge_w, "battery capability max_discharge_w")
        if self.max_charge_w < 0 or self.max_discharge_w < 0:
            raise ContractValidationError("battery capability power limits must be non-negative")


@dataclass(frozen=True)
class CapabilitySet:
    devices: Mapping[str, DeviceCapability]
    battery: Optional[BatteryCapability] = None

    def __post_init__(self) -> None:
        if any(not isinstance(capability, DeviceCapability) for capability in self.devices.values()):
            raise ContractValidationError("capabilities.devices values must be DeviceCapability records")
        if any(key != capability.device_id for key, capability in self.devices.items()):
            raise ContractValidationError("capability mapping keys must match device_id")


@dataclass(frozen=True)
class DecisionContext:
    decision_id: str
    timestamp: str
    decision_interval_seconds: int
    observation: ObservationFrame
    capabilities: CapabilitySet
    forecasts: ForecastBundle
    facility_id: str
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _timestamp(self.timestamp, "decision.timestamp")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(f"unsupported schema_version {self.schema_version!r}")
        if (not isinstance(self.decision_id, str) or not self.decision_id
                or not isinstance(self.facility_id, str) or not self.facility_id):
            raise ContractValidationError("decision_id and facility_id are required")
        if not isinstance(self.observation, ObservationFrame):
            raise ContractValidationError("decision observation must be an ObservationFrame")
        if not isinstance(self.capabilities, CapabilitySet) or not isinstance(self.forecasts, ForecastBundle):
            raise ContractValidationError("decision capabilities and forecasts have invalid types")
        _integer(self.decision_interval_seconds, "decision_interval_seconds")
        if self.decision_interval_seconds <= 0:
            raise ContractValidationError("decision_interval_seconds must be positive")
        if self.observation.decision_id != self.decision_id:
            raise ContractValidationError("observation decision_id does not match context")
        if _timestamp(self.observation.timestamp, "observation.timestamp") != _timestamp(self.timestamp, "decision.timestamp"):
            raise ContractValidationError("observation timestamp does not match context")
        self.forecasts.validate_for(self.timestamp)


@dataclass(frozen=True)
class ControllerRunInfo:
    run_id: str
    facility_id: str
    crop_id: str
    decision_interval_seconds: int
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(f"unsupported schema_version {self.schema_version!r}")
        if any(not isinstance(value, str) or not value for value in (self.run_id, self.facility_id, self.crop_id)):
            raise ContractValidationError("run_id, facility_id, and crop_id are required")
        _integer(self.decision_interval_seconds, "decision_interval_seconds")
        if self.decision_interval_seconds <= 0:
            raise ContractValidationError("decision_interval_seconds must be positive")


@dataclass(frozen=True)
class DeviceCommand:
    device_id: str
    mode: str
    value: Optional[float] = None
    unit: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not self.device_id:
            raise ContractValidationError("command.device_id is required")
        if not isinstance(self.mode, str) or self.mode not in {"set", "hold"}:
            raise ContractValidationError("command.mode must be 'set' or 'hold'")
        if self.mode == "set":
            if self.value is None or self.unit is None:
                raise ContractValidationError("set command requires value and unit")
            _finite(self.value, "command.value")
            _unit(self.unit, "command.unit")
        elif self.value is not None or self.unit is not None:
            raise ContractValidationError("hold command cannot include value or unit")


@dataclass(frozen=True)
class BatteryCommand:
    charge_w: float = 0.0
    discharge_w: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.charge_w, "battery.charge_w")
        _finite(self.discharge_w, "battery.discharge_w")
        if self.charge_w < 0 or self.discharge_w < 0:
            raise ContractValidationError("battery power commands must be non-negative")
        if self.charge_w > 0 and self.discharge_w > 0:
            raise ContractValidationError("battery cannot charge and discharge simultaneously")


@dataclass(frozen=True)
class ControllerDecision:
    decision_id: str
    issued_at: str
    valid_for_seconds: int
    commands: Mapping[str, DeviceCommand]
    battery: Optional[BatteryCommand] = None
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _timestamp(self.issued_at, "decision.issued_at")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(f"unsupported schema_version {self.schema_version!r}")
        _integer(self.valid_for_seconds, "valid_for_seconds")
        if not isinstance(self.decision_id, str) or not self.decision_id or self.valid_for_seconds <= 0:
            raise ContractValidationError("decision_id and positive valid_for_seconds are required")
        if any(not isinstance(command, DeviceCommand) for command in self.commands.values()):
            raise ContractValidationError("commands must contain DeviceCommand records")
        if self.battery is not None and not isinstance(self.battery, BatteryCommand):
            raise ContractValidationError("battery must be a BatteryCommand when supplied")
        if any(key != command.device_id for key, command in self.commands.items()):
            raise ContractValidationError("command mapping keys must match device_id")


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str
    device_id: Optional[str] = None


@dataclass(frozen=True)
class ActionValidationResult:
    commands: Mapping[str, DeviceCommand]
    battery: Optional[BatteryCommand]
    issues: Tuple[ValidationIssue, ...]

    @property
    def accepted(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


@dataclass(frozen=True)
class CommandOutcome:
    requested: Optional[DeviceCommand]
    feasible: Optional[DeviceCommand]
    actual_output: Optional[float]
    actual_unit: Optional[str]
    physical_effects: Mapping[str, float] = field(default_factory=dict)
    reasons: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.requested is not None and not isinstance(self.requested, DeviceCommand):
            raise ContractValidationError("command outcome requested must be a DeviceCommand")
        if self.feasible is not None and not isinstance(self.feasible, DeviceCommand):
            raise ContractValidationError("command outcome feasible must be a DeviceCommand")
        if self.actual_output is not None:
            _finite(self.actual_output, "command outcome actual_output")
        if self.actual_unit is not None:
            _unit(self.actual_unit, "command outcome actual_unit")
        for name, value in self.physical_effects.items():
            _finite(value, f"physical_effects.{name}")


@dataclass(frozen=True)
class TransitionFeedback:
    decision_id: str
    interval_start: str
    interval_end: str
    next_observation: ObservationFrame
    commands: Mapping[str, CommandOutcome]
    resources: Mapping[str, float]
    diagnostics: Mapping[str, object]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        start = _timestamp(self.interval_start, "feedback.interval_start")
        end = _timestamp(self.interval_end, "feedback.interval_end")
        if end < start:
            raise ContractValidationError("feedback interval_end precedes interval_start")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractValidationError(f"unsupported schema_version {self.schema_version!r}")
        if not isinstance(self.next_observation, ObservationFrame):
            raise ContractValidationError("feedback next_observation must be an ObservationFrame")
        if any(not isinstance(outcome, CommandOutcome) for outcome in self.commands.values()):
            raise ContractValidationError("feedback commands must be CommandOutcome records")
        if _timestamp(self.next_observation.timestamp, "feedback observation timestamp") != end:
            raise ContractValidationError("next observation timestamp must match interval_end")
        for name, value in self.resources.items():
            _finite(value, f"feedback.resources.{name}")


class Controller(Protocol):
    def reset(self, run: ControllerRunInfo) -> None: ...

    def decide(self, context: DecisionContext) -> ControllerDecision: ...

    def observe(self, feedback: TransitionFeedback) -> None: ...


def exclusive_group_conflicts(
    commands: Mapping[str, DeviceCommand], capabilities: CapabilitySet
) -> list[ValidationIssue]:
    """Error per device when two or more devices of one exclusive group run (value > 0)."""
    active: dict[str, list[str]] = {}
    for device_id, command in commands.items():
        capability = capabilities.devices.get(device_id)
        if capability is None or capability.exclusive_group is None or command.mode != "set":
            continue
        if float(command.value) > 0.0:
            active.setdefault(capability.exclusive_group, []).append(device_id)
    issues = []
    for group, devices in sorted(active.items()):
        if len(devices) > 1:
            for device_id in sorted(devices):
                issues.append(ValidationIssue(
                    "exclusive_group_conflict",
                    f"group {group}: {', '.join(sorted(devices))} cannot run together",
                    "error",
                    device_id,
                ))
    return issues


def validate_decision(decision: ControllerDecision, context: DecisionContext) -> ActionValidationResult:
    """Validate IDs/units and materialize declared defaults without hiding issues."""
    if decision.decision_id != context.decision_id:
        raise ContractValidationError("decision_id does not match DecisionContext")
    if _timestamp(decision.issued_at, "decision.issued_at") != _timestamp(context.timestamp, "context.timestamp"):
        raise ContractValidationError("decision.issued_at must match the context timestamp")
    if decision.valid_for_seconds != context.decision_interval_seconds:
        raise ContractValidationError("decision validity must equal the current decision interval")

    accepted: dict[str, DeviceCommand] = {}
    issues: list[ValidationIssue] = []
    for device_id, command in decision.commands.items():
        capability = context.capabilities.devices.get(device_id)
        if capability is None:
            issues.append(ValidationIssue("unknown_device", "device is not in the capability set", "error", device_id))
            continue
        if not capability.available:
            issues.append(ValidationIssue("unavailable_device", "device is unavailable", "error", device_id))
            continue
        if command.mode == "hold":
            accepted[device_id] = command
            continue
        if command.unit != capability.unit:
            issues.append(ValidationIssue(
                "unit_mismatch", f"expected {capability.unit}, received {command.unit}", "error", device_id
            ))
            continue
        value = float(command.value)
        if capability.allowed_values:
            if value not in capability.allowed_values:
                clipped = min(capability.allowed_values, key=lambda allowed: abs(allowed - value))
                accepted[device_id] = DeviceCommand(device_id, "set", clipped, capability.unit)
                issues.append(ValidationIssue(
                    "value_clipped", f"{value} is not allowed; mapped to {clipped}", "warning", device_id
                ))
            else:
                accepted[device_id] = command
            continue
        clipped = value
        if capability.minimum is not None:
            clipped = max(capability.minimum, clipped)
        if capability.maximum is not None:
            clipped = min(capability.maximum, clipped)
        accepted[device_id] = DeviceCommand(device_id, "set", clipped, capability.unit)
        if clipped != value:
            issues.append(ValidationIssue(
                "value_clipped", f"{value} was clipped to {clipped}", "warning", device_id
            ))

    for device_id, capability in context.capabilities.devices.items():
        if device_id not in decision.commands and capability.available:
            accepted[device_id] = DeviceCommand(
                device_id, "set", capability.safe_default, capability.unit
            )
            issues.append(ValidationIssue(
                "safe_default_applied", "omitted command replaced by declared safe default", "info", device_id
            ))

    issues.extend(exclusive_group_conflicts(accepted, context.capabilities))

    battery = decision.battery
    if battery is not None and (battery.charge_w > 0 or battery.discharge_w > 0):
        battery_capability = context.capabilities.battery
        if battery_capability is None or not battery_capability.available:
            issues.append(ValidationIssue("battery_unavailable", "battery action requested without an available battery", "error"))
            battery = None
        else:
            charge = min(battery.charge_w, battery_capability.max_charge_w)
            discharge = min(battery.discharge_w, battery_capability.max_discharge_w)
            if charge != battery.charge_w or discharge != battery.discharge_w:
                issues.append(ValidationIssue("battery_power_clipped", "battery request exceeds its power capability", "warning"))
            battery = BatteryCommand(charge, discharge)
    return ActionValidationResult(accepted, battery, tuple(issues))


def to_json(payload: object) -> str:
    if not is_dataclass(payload):
        raise TypeError("to_json expects a contract dataclass")
    return json.dumps(asdict(payload), sort_keys=True, separators=(",", ":"))


def _signal_from_dict(data: Mapping[str, object]) -> SignalObservation:
    return SignalObservation(
        value=data.get("value"),
        unit=_text(data["unit"], "signal.unit"),
        valid=_boolean(data["valid"], "signal.valid"),
        age_seconds=data["age_seconds"],
        uncertainty=data.get("uncertainty"),
        source=_text(data["source"], "signal.source"),
    )


def observation_from_dict(data: Mapping[str, object]) -> ObservationFrame:
    signals = {key: _signal_from_dict(value) for key, value in data["signals"].items()}
    return ObservationFrame(
        decision_id=_text(data["decision_id"], "observation.decision_id"),
        timestamp=_text(data["timestamp"], "observation.timestamp"),
        signals=signals,
        schema_version=_text(data.get("schema_version", ""), "observation.schema_version"),
    )


def _forecast_from_dict(data: Mapping[str, object]) -> ForecastPoint:
    return ForecastPoint(
        issued_at=_text(data["issued_at"], "forecast.issued_at"),
        valid_time=_text(data["valid_time"], "forecast.valid_time"),
        signals={key: _signal_from_dict(value) for key, value in data["signals"].items()},
        quality=_text(data["quality"], "forecast.quality"),
        source=_text(data["source"], "forecast.source"),
    )


def forecast_bundle_from_dict(data: Mapping[str, object]) -> ForecastBundle:
    return ForecastBundle(
        current=_forecast_from_dict(data["current"]),
        records=tuple(_forecast_from_dict(item) for item in data.get("records", ())),
    )


def decision_context_from_dict(data: Mapping[str, object]) -> DecisionContext:
    devices = {
        key: DeviceCapability(
            device_id=_text(value["device_id"], "capability.device_id"),
            functions=tuple(value["functions"]),
            available=_boolean(value["available"], "capability.available"),
            unit=_text(value["unit"], "capability.unit"),
            safe_default=value["safe_default"],
            allowed_values=tuple(value.get("allowed_values", ())),
            minimum=value.get("minimum"),
            maximum=value.get("maximum"),
            limits=value.get("limits", {}),
            exclusive_group=value.get("exclusive_group"),
        )
        for key, value in data["capabilities"]["devices"].items()
    }
    battery_data = data["capabilities"].get("battery")
    battery_capability = BatteryCapability(**battery_data) if battery_data is not None else None
    capabilities = CapabilitySet(devices=devices, battery=battery_capability)
    forecasts = forecast_bundle_from_dict(data["forecasts"])
    return DecisionContext(
        decision_id=_text(data["decision_id"], "decision.decision_id"),
        timestamp=_text(data["timestamp"], "decision.timestamp"),
        decision_interval_seconds=_integer(data["decision_interval_seconds"], "decision_interval_seconds"),
        observation=observation_from_dict(data["observation"]),
        capabilities=capabilities,
        forecasts=forecasts,
        facility_id=_text(data["facility_id"], "decision.facility_id"),
        schema_version=_text(data.get("schema_version", ""), "decision.schema_version"),
    )


def controller_decision_from_dict(data: Mapping[str, object]) -> ControllerDecision:
    commands = {
        key: DeviceCommand(
            device_id=_text(value["device_id"], "command.device_id"),
            mode=_text(value["mode"], "command.mode"),
            value=value.get("value"),
            unit=None if value.get("unit") is None else _text(value["unit"], "command.unit"),
        )
        for key, value in data["commands"].items()
    }
    battery_data = data.get("battery")
    battery = BatteryCommand(**battery_data) if battery_data is not None else None
    return ControllerDecision(
        decision_id=_text(data["decision_id"], "decision.decision_id"),
        issued_at=_text(data["issued_at"], "decision.issued_at"),
        valid_for_seconds=_integer(data["valid_for_seconds"], "decision.valid_for_seconds"),
        commands=commands,
        battery=battery,
        diagnostics=data.get("diagnostics", {}),
        schema_version=_text(data.get("schema_version", ""), "decision.schema_version"),
    )


def controller_run_info_from_dict(data: Mapping[str, object]) -> ControllerRunInfo:
    return ControllerRunInfo(
        run_id=_text(data["run_id"], "run.run_id"),
        facility_id=_text(data["facility_id"], "run.facility_id"),
        crop_id=_text(data["crop_id"], "run.crop_id"),
        decision_interval_seconds=_integer(data["decision_interval_seconds"], "run.decision_interval_seconds"),
        schema_version=_text(data.get("schema_version", ""), "run.schema_version"),
    )


def transition_feedback_from_dict(data: Mapping[str, object]) -> TransitionFeedback:
    next_observation = observation_from_dict(data["next_observation"])
    outcomes = {}
    for key, value in data["commands"].items():
        requested = DeviceCommand(**value["requested"]) if value.get("requested") is not None else None
        feasible = DeviceCommand(**value["feasible"]) if value.get("feasible") is not None else None
        outcomes[key] = CommandOutcome(
            requested=requested,
            feasible=feasible,
            actual_output=value.get("actual_output"),
            actual_unit=value.get("actual_unit"),
            physical_effects=value.get("physical_effects", {}),
            reasons=tuple(value.get("reasons", ())),
        )
    return TransitionFeedback(
        decision_id=_text(data["decision_id"], "feedback.decision_id"),
        interval_start=_text(data["interval_start"], "feedback.interval_start"),
        interval_end=_text(data["interval_end"], "feedback.interval_end"),
        next_observation=next_observation,
        commands=outcomes,
        resources=data.get("resources", {}),
        diagnostics=data.get("diagnostics", {}),
        schema_version=_text(data.get("schema_version", ""), "feedback.schema_version"),
    )


def from_json(payload: str, parser):
    """Decode JSON through an explicit contract parser."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"invalid JSON: {exc.msg}") from exc
    return parser(data)
