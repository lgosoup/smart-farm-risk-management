"""Substepped physical environment for the initial hydroponic MVP."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import replace
from typing import Dict, Mapping, Optional, Tuple, Union

from .actions import Action
from .config import EnvironmentConfig, EquipmentConfig, GridPoint, WeatherPoint
from .energy import dispatch_power
from .observations import Observation, StepResult
from .rootzone import advance_rootzone_crop, dehumidifier_removal_kg, humidity_ratio_from_rh, sunlight_w_m2, transpiration_demand_l_per_hour
from .state import PhysicalState

ActionInput = Union[Action, Mapping[str, float]]



def _local_seconds_since_midnight(timestamp: str) -> Optional[float]:
    """Seconds since local midnight of an ISO-8601 time; None without a UTC offset."""
    from datetime import datetime

    t = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if t.utcoffset() is None:
        return None
    return t.hour * 3600.0 + t.minute * 60.0 + t.second + t.microsecond / 1e6

def _two_node_step(capacity, conductance, source, start, dt_seconds):
    """Exact step of C dT/dt = g - L T for two nodes, inputs held over the substep.

    capacity (C_a, C_w) > 0; conductance L symmetric, positive semi-definite;
    source g. Returns (T at the end, integral of T over the substep). The system is
    made symmetric with y = C^1/2 T, so its rates are real and >= 0; a zero rate (a
    closed node, nothing to exchange with) is the plain integral, so no division
    by zero. Same result for one long step or many short ones."""
    import numpy as np

    c = np.asarray(capacity, dtype=float)
    root = np.sqrt(c)
    matrix = np.asarray(conductance, dtype=float) / np.outer(root, root)
    rates, vectors = np.linalg.eigh((matrix + matrix.T) / 2.0)
    rates = np.clip(rates, 0.0, None)
    z0 = vectors.T @ (root * np.asarray(start, dtype=float))
    h = vectors.T @ (np.asarray(source, dtype=float) / root)
    t = float(dt_seconds)
    x = rates * t
    small = x < 1e-6
    safe = np.where(small, 1.0, rates)
    # phi1 = (1 - e^-mt)/m, phi2 = integral of phi1 = (t - phi1)/m
    phi1 = np.where(small, t * (1.0 - x / 2.0), -np.expm1(-x) / safe)
    phi2 = np.where(small, t * t * (0.5 - x / 6.0), (t - phi1) / safe)
    end = vectors @ (np.exp(-x) * z0 + phi1 * h) / root
    integral = vectors @ (phi1 * z0 + phi2 * h) / root
    return (float(end[0]), float(end[1])), (float(integral[0]), float(integral[1]))


# heat balance terms reported per decision interval (J); see step 17
HEAT_BALANCE_KEYS = ("air_to_water_j", "air_outdoor_j", "air_source_j", "water_outdoor_j", "water_source_j",
                     "air_storage_j", "water_storage_j", "refill_mixing_j")


class HydroponicEnvironment:
    """Physical state simulator; it contains no controller or reward logic."""

    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.rng = random.Random()
        self.state: Optional[PhysicalState] = None
        self.step_count = 0
        self.trace = []
        self._last_observation: Dict[str, float] = {}
        self._observation_age: Dict[str, float] = {}
        self._command_fraction: Dict[str, float] = {}
        self._delayed_fraction: Dict[str, float] = {}
        self._pending_fraction: Dict[str, float] = {}
        self._pending_seconds: Dict[str, float] = {}
        self._availability_override: Dict[str, bool] = {}
        self._effect_scale: Dict[str, float] = {}
        self._sensor_faults: Dict[str, Dict[str, object]] = {}

    def reset(self, *, seed: int = 0, weather: Optional[WeatherPoint] = None):
        self.rng = random.Random(seed)
        self.step_count = 0
        self.trace = []
        self._last_observation = {}
        self._observation_age = {}
        self._command_fraction = {item.equipment_id: 0.0 for item in self.config.equipment}
        self._delayed_fraction = dict(self._command_fraction)
        self._pending_fraction = dict(self._command_fraction)
        self._pending_seconds = dict(self._command_fraction)
        self._availability_override = {}
        self._effect_scale = {item.equipment_id: 1.0 for item in self.config.equipment}
        self._sensor_faults = {}
        # stored battery energy by origin (step 13): what was there at the start vs
        # what PV put in during the run; discharges draw both in proportion
        self._battery_initial_wh = self.config.energy.battery_initial_soc * self.config.energy.battery_capacity_wh
        self._battery_pv_wh = 0.0
        bias_rng = random.Random(f"sensor-bias:{seed}")
        self._sensor_bias_draw = {
            name: max(-2.0 * sd, min(2.0 * sd, bias_rng.gauss(0.0, sd)))
            for name, sd in sorted(self.config.sensor_bias_sd.items()) if sd > 0
        }
        self._sensor_bias_relative_draw = {
            name: max(-2.0 * sd, min(2.0 * sd, bias_rng.gauss(0.0, sd)))
            for name, sd in sorted(self.config.sensor_bias_relative_sd.items()) if sd > 0
        }
        self.state = PhysicalState(
            time_seconds=0.0,
            air_temperature_c=self.config.initial_air_temperature_c,
            water_temperature_c=self.config.initial_water_temperature_c,
            reservoir_volume_l=self.config.reservoir.initial_volume_l,
            ion_mass_g={key: float(value) for key, value in self.config.reservoir.initial_ions_g.items()},
            flow_ratio=self.config.initial_flow_ratio,
            air_humidity_ratio_kg_kg=humidity_ratio_from_rh(
                self.config.initial_air_temperature_c,
                (weather or self.config.default_weather).relative_humidity_pct,
                self.config.air_pressure_kpa,
            ),
            air_co2_ppm=(weather or self.config.default_weather).outdoor_co2_ppm,
            canopy_temperature_c=self.config.initial_air_temperature_c,
            dissolved_oxygen_mg_l=self.config.reservoir.initial_do_mg_l,
            alkalinity_meq_l=self.config.reservoir.initial_alkalinity_meq_l,
            ph=float(self.config.initial_auxiliary_sensors.get("pH", self.config.reservoir.reference_ph)),
            ec25_mS_cm=float(self.config.initial_auxiliary_sensors.get("EC", 1.5)),
            biomass_kg_m2=(
                self.config.crop.initial_lai / max(self.config.crop.specific_leaf_area_m2_per_kg, 1e-9)
                if self.config.crop is not None else 0.0
            ),
            lai=self.config.crop.initial_lai if self.config.crop is not None else 0.0,
            battery_soc=self.config.energy.battery_initial_soc,
            battery_temperature_c=self.config.initial_air_temperature_c,
            auxiliary_sensors={key: float(value) for key, value in self.config.initial_auxiliary_sensors.items()},
            actuator_output={item.equipment_id: 0.0 for item in self.config.equipment},
            actuator_on_seconds={item.equipment_id: 0.0 for item in self.config.equipment},
            actuator_off_seconds={item.equipment_id: item.min_off_seconds for item in self.config.equipment},
        )
        start_ts = (weather or self.config.default_weather).timestamp
        offset = _local_seconds_since_midnight(start_ts) if start_ts else None
        if offset is not None:
            self.state.local_day_offset_seconds = offset
            self.state.day_boundary_source = f"timestamp {start_ts}"
        self.state.dli_day_index = int(self.state.local_day_offset_seconds // 86400)
        self.state.pump_protected = self.state.reservoir_volume_l <= self.config.reservoir.pump_cutoff_l
        if self.config.flow_reference_l_min is not None and not self.state.pump_protected:
            # A continuously running circulation loop is already primed at reset.
            for item in self.config.equipment:
                if "flow_l_min" in item.effects_per_hour_at_full_output and item.available:
                    self.state.actuator_output[item.equipment_id] = item.min_level / item.max_level
            self.state.flow_ratio = self._flow_ratio(self.config.equipment, self.state.actuator_output)
        if self.state.pump_protected:
            self.state.flow_ratio = 0.0  # tank already at or below the cutoff: nothing circulates
        observation = self._observe(weather or self.config.default_weather)
        return observation, {"seed": seed, "facility_id": self.config.facility_id}

    def observe(self, weather: Optional[WeatherPoint] = None) -> Observation:
        self._require_state()
        return self._observe(weather or self.config.default_weather)

    def degrade_device(self, equipment_id: str, factor: float) -> None:
        if equipment_id not in {item.equipment_id for item in self.config.equipment}:
            raise KeyError(equipment_id)
        if not 0.0 <= factor <= 1.0:
            raise ValueError("degradation factor must be in [0, 1]")
        self._effect_scale[equipment_id] = self._effect_scale.get(equipment_id, 1.0) * factor

    def remove_device(self, equipment_id: str) -> None:
        if equipment_id not in {item.equipment_id for item in self.config.equipment}:
            raise KeyError(equipment_id)
        self._availability_override[equipment_id] = False

    def set_sensor_fault(self, sensor_id: str, kind: str, value: float = 0.0) -> None:
        if kind not in {"dropout", "stuck", "drift", "spike"}:
            raise ValueError(f"unsupported sensor fault: {kind}")
        state = self._require_state()
        self._sensor_faults[sensor_id] = {
            "kind": kind,
            "value": float(value),
            "start_time_seconds": state.time_seconds,
        }

    def clear_sensor_fault(self, sensor_id: str) -> None:
        self._sensor_faults.pop(sensor_id, None)

    def step(
        self,
        action: ActionInput,
        *,
        weather: Optional[WeatherPoint] = None,
        grid_point: Optional[GridPoint] = None,
        water_available_l_per_hour: Optional[float] = None,
    ) -> StepResult:
        state = self._require_state()
        state_before = {
            "air_temperature_c": state.air_temperature_c,
            "water_temperature_c": state.water_temperature_c,
            "flow_ratio": state.flow_ratio,
            "reservoir_volume_l": state.reservoir_volume_l,
        }
        requested = dict(action.requested if isinstance(action, Action) else action)
        active_weather = weather or self.config.default_weather
        if grid_point is None and self.config.grid_profile and self.step_count >= len(self.config.grid_profile):
            raise RuntimeError("grid_profile has no point for the current decision interval")
        grid = grid_point or (self.config.grid_profile[self.step_count] if self.config.grid_profile else None)
        equipment = {
            item.equipment_id: replace(
                item,
                available=item.available and self._availability_override.get(item.equipment_id, True),
                effect_scale=item.effect_scale * self._effect_scale.get(item.equipment_id, 1.0),
                effects_per_hour_at_full_output={
                    key: value * self._effect_scale.get(item.equipment_id, 1.0)
                    for key, value in item.effects_per_hour_at_full_output.items()
                },
            )
            for item in self.config.equipment
        }
        battery_charge_w = float(requested.pop("battery_charge_w", 0.0))
        battery_discharge_w = float(requested.pop("battery_discharge_w", 0.0))
        if not math.isfinite(battery_charge_w) or not math.isfinite(battery_discharge_w):
            raise ValueError("battery power actions must be finite")
        if battery_charge_w < 0 or battery_discharge_w < 0:
            raise ValueError("battery power actions must be non-negative")
        if battery_charge_w > 0 and battery_discharge_w > 0:
            raise ValueError("battery cannot charge and discharge simultaneously")
        unknown = sorted(set(requested) - set(equipment))
        requested_battery = {
            "battery_charge_w": battery_charge_w,
            "battery_discharge_w": battery_discharge_w,
        }

        feasible: Dict[str, float] = {}
        for equipment_id, item in equipment.items():
            raw = float(requested.get(equipment_id, item.min_level))
            if not math.isfinite(raw):
                raise ValueError(f"action.{equipment_id} must be finite")
            bounded = min(max(raw, item.min_level), item.max_level) if item.available else 0.0
            target = bounded / item.max_level if item.max_level > 0 else 0.0
            current = state.actuator_output[equipment_id]
            if target < 0.5 <= current and state.actuator_on_seconds[equipment_id] < item.min_on_seconds:
                target = self._command_fraction[equipment_id]
            elif current < 0.5 <= target and state.actuator_off_seconds[equipment_id] < item.min_off_seconds:
                target = 0.0
            feasible[equipment_id] = target * item.max_level
            self._command_fraction[equipment_id] = target

        interval_seconds = float(self.config.decision_interval_minutes * 60)
        self._heat_balance = {key: 0.0 for key in HEAT_BALANCE_KEYS}
        substep_durations = self.config.physics_substep_durations_seconds
        substeps = len(substep_durations)
        average_outputs = {equipment_id: 0.0 for equipment_id in equipment}
        device_energy_wh = {equipment_id: 0.0 for equipment_id in equipment}
        totals = {
            "device_load_kwh": 0.0,
            "total_load_kwh": 0.0,
            "pv_kwh": 0.0,
            "pv_self_consumption_kwh": 0.0,
            "grid_import_kwh": 0.0,
            "grid_export_kwh": 0.0,
            "battery_charge_kwh": 0.0,
            "battery_discharge_kwh": 0.0,
            "battery_throughput_kwh": 0.0,
            "carbon_kg": 0.0,
            "cost": 0.0,
            "pv_curtailment_kwh": 0.0,
            "unmet_load_kwh": 0.0,
            "essential_unmet_kwh": 0.0,
            "condensate_kg": 0.0,
            "fuel_kwh": 0.0,
            "fuel_co2_kg": 0.0,
            # step 13 energy origins (kWh): PV straight to the load, battery to the load
            # split by the origin of the stored energy, and conversion losses
            "pv_to_load_kwh": 0.0,
            "battery_pv_to_load_kwh": 0.0,
            "battery_initial_to_load_kwh": 0.0,
            "battery_charge_loss_kwh": 0.0,
            "battery_discharge_loss_kwh": 0.0,
        }
        resource_deltas: Dict[str, float] = {}
        ion_residuals: Dict[str, float] = {}
        ion_flows: Dict[str, Dict[str, float]] = {}
        water_residual = 0.0
        vapor_residual = 0.0
        co2_residual = 0.0
        completed_days = []
        pump_ids = self.pump_ids()
        protected_seconds = 0.0
        protection_volume_l: Optional[float] = None
        overflow_l = 0.0
        power_residual_max_w = 0.0
        for step_duration in substep_durations:
            dt_seconds = float(step_duration)
            # dry-run protection: pumps deliver nothing and draw no power this substep;
            # the actuator timers then count the substep once, as off
            forced_off = set(pump_ids) if self._update_pump_protection() else set()
            if forced_off:
                protected_seconds += dt_seconds
                protection_volume_l = state.reservoir_volume_l
            outputs = self._advance_actuators(equipment, dt_seconds, forced_off)
            load_w = self._equipment_load_w(outputs, equipment, interval_seconds, active_weather)
            requested_load_w = load_w
            soc_before = state.battery_soc
            dispatch = dispatch_power(
                load_w=load_w,
                weather=active_weather,
                air_temperature_c=state.air_temperature_c,
                duration_seconds=dt_seconds,
                energy=self.config.energy,
                grid=grid,
                battery_soc=soc_before,
                battery_charge_request_w=battery_charge_w,
                battery_discharge_request_w=battery_discharge_w,
            )
            requested_unmet_w = dispatch["unmet_load_w"]
            device_service_w = max(0.0, dispatch["served_load_w"] - self.config.energy.auxiliary_load_w)
            service_fraction = min(1.0, device_service_w / load_w) if load_w > 0 else 1.0
            if service_fraction < 1.0:
                # Measure curtailed pump power without changing load allocation.
                for key in self.config.essential_ids:
                    before = self._device_power_w(equipment[key], outputs[key], active_weather)
                    after = self._device_power_w(equipment[key], outputs[key] * service_fraction, active_weather)
                    totals["essential_unmet_kwh"] += max(0.0, before - after) * dt_seconds / 3.6e6
                outputs = {equipment_id: output * service_fraction for equipment_id, output in outputs.items()}
                for equipment_id, output in outputs.items():
                    state.actuator_output[equipment_id] = output
                load_w = self._equipment_load_w(outputs, equipment, interval_seconds, active_weather)
                dispatch = dispatch_power(
                    load_w=load_w,
                    weather=active_weather,
                    air_temperature_c=state.air_temperature_c,
                    duration_seconds=dt_seconds,
                    energy=self.config.energy,
                    grid=grid,
                    battery_soc=soc_before,
                    battery_charge_request_w=battery_charge_w,
                    battery_discharge_request_w=battery_discharge_w,
                )
            actual_unmet_w = max(requested_unmet_w, requested_load_w - load_w)
            dispatch["unmet_load_w"] = actual_unmet_w

            state.battery_soc = dispatch["battery_soc"]
            self._settle_battery_origin(dispatch, dt_seconds, totals)
            throughput_kwh = dispatch["battery_throughput_wh"] / 1000.0
            state.battery_health = max(
                0.0,
                state.battery_health - self.config.energy.battery_degradation_per_kwh * throughput_kwh,
            )
            if self.config.energy.battery_capacity_wh > 0:
                state.battery_equivalent_full_cycles += (
                    dispatch["battery_throughput_wh"] / (2.0 * self.config.energy.battery_capacity_wh)
                )
            state.battery_temperature_c += (
                (state.air_temperature_c - state.battery_temperature_c)
                * dt_seconds / (self.config.energy.battery_thermal_time_constant_hours * 3600.0)
                + self.config.energy.battery_heat_c_per_kwh * throughput_kwh
            )
            state.pv_power_w = dispatch["pv_w"]
            state.grid_import_w = dispatch["grid_import_w"]
            state.grid_export_w = dispatch["grid_export_w"]
            state.unmet_load_w = dispatch["unmet_load_w"]
            power_residual_max_w = max(power_residual_max_w, abs(dispatch["power_balance_residual_w"]))
            dt_h = dt_seconds / 3600.0
            totals["device_load_kwh"] += load_w * dt_h / 1000.0
            totals["total_load_kwh"] += dispatch["served_load_w"] * dt_h / 1000.0
            for key, source_key in (
                ("pv_kwh", "pv_w"),
                ("pv_self_consumption_kwh", "pv_self_consumption_w"),
                ("grid_import_kwh", "grid_import_kwh"),
                ("grid_export_kwh", "grid_export_kwh"),
                ("battery_charge_kwh", "battery_charge_w"),
                ("battery_discharge_kwh", "battery_discharge_w"),
                ("battery_throughput_kwh", "battery_throughput_wh"),
                ("pv_curtailment_kwh", "pv_curtailment_w"),
                ("unmet_load_kwh", "unmet_load_w"),
            ):
                value = dispatch[source_key]
                if source_key.endswith("_w"):
                    value *= dt_h / 1000.0
                elif source_key.endswith("_wh"):
                    value /= 1000.0
                elif key == "unmet_load_kwh":
                    value = actual_unmet_w * dt_h / 1000.0
                totals[key] += value
            totals["carbon_kg"] += dispatch["carbon_kg"]
            totals["cost"] += dispatch["cost"]

            for equipment_id, output in outputs.items():
                item = equipment[equipment_id]
                average_outputs[equipment_id] += output * dt_seconds / interval_seconds
                if item.unit == "min":
                    device_energy_wh[equipment_id] += (
                        self._device_power_w(item, output, active_weather) * dt_seconds / 3600.0
                    )
                    fuel_kwh = item.fuel_power_w(output, active_weather.outdoor_temperature_c) * dt_seconds / 3.6e6
                    totals["fuel_kwh"] += fuel_kwh
                    totals["fuel_co2_kg"] += fuel_kwh * item.fuel_co2_kg_per_kwh_fuel
                else:
                    device_energy_wh[equipment_id] += (
                        item.energy_wh_per_unit * item.max_level * output * dt_seconds / interval_seconds
                    )
                for resource, coefficient in item.resource_per_unit.items():
                    amount = coefficient * item.max_level * output * dt_seconds / interval_seconds
                    resource_deltas[resource] = resource_deltas.get(resource, 0.0) + amount

            old_volume = state.reservoir_volume_l
            old_ions = dict(state.ion_mass_g)
            water_in_l = sum(
                item.resource_per_unit.get("water_l", 0.0) * item.max_level * outputs[equipment_id]
                * dt_seconds / interval_seconds
                for equipment_id, item in equipment.items()
            )
            valve_l = self.config.reservoir.float_valve_volume_l
            if valve_l is not None:
                water_in_l += max(0.0, valve_l - old_volume - water_in_l)
            hours = dt_seconds / 3600.0
            max_source_l = (
                water_available_l_per_hour
                if water_available_l_per_hour is not None
                else self.config.water_source.available_l_per_hour
            )
            if max_source_l is not None:
                water_in_l = min(water_in_l, max_source_l * hours)
            source_in_l = 0.0
            net_water_addition = water_in_l + source_in_l

            ion_additions: Dict[str, float] = {}
            source_ions = dict(self.config.reservoir.source_ions_g_per_l)
            source_ions.update(self.config.water_source.ion_concentration_g_per_l)
            for ion, concentration in source_ions.items():
                ion_additions[ion] = concentration * net_water_addition
            for equipment_id, item in equipment.items():
                action_units = item.max_level * outputs[equipment_id] * dt_seconds / interval_seconds
                stock_l = self.config.reservoir.stock_solution_l_per_unit.get(equipment_id, 0.0) * action_units
                net_water_addition += stock_l
                for ion, dose_per_unit in self.config.reservoir.ion_dose_g_per_unit.get(equipment_id, {}).items():
                    ion_additions[ion] = ion_additions.get(ion, 0.0) + dose_per_unit * action_units
            supply_temperature = self.config.water_source.temperature_c
            if supply_temperature is not None and water_in_l > 0:
                # refill water mixes with what is really there: the water left in the tank
                # (0 included) plus the stock solution of the same substep, both at the
                # tank temperature (no basis for another stock temperature). The heat-
                # capacity floor is only for the heat integration, not mixing. A calibrated
                # thermal_capacity_water_j_k (tank and piping) is the mass the refill mixes with.
                c_lk = self.config.WATER_HEAT_CAPACITY_J_LK
                stock_total_l = net_water_addition - water_in_l - source_in_l
                c_tank = (self.config.thermal_capacity_water_j_k
                          if self.config.thermal_capacity_water_j_k is not None
                          else c_lk * (max(0.0, old_volume) + stock_total_l))
                c_in = c_lk * water_in_l
                mixing_j = c_in * (supply_temperature - state.water_temperature_c)
                state.water_temperature_c += mixing_j / (c_tank + c_in)
                self._heat_balance["refill_mixing_j"] += mixing_j

            # Water leaves two ways. Vapour-like losses (evaporation, transpiration,
            # crop water uptake) take pure water and leave ions behind; liquid losses
            # (drain, leak, overflow) take solution at its concentration. When the tank
            # cannot supply every loss, all of them are scaled by the same factor.
            reservoir = self.config.reservoir
            available_l = old_volume + net_water_addition
            requested = {
                "evaporation_l": reservoir.evaporation_l_per_hour * hours,
                "crop_water_uptake_l": reservoir.crop_water_uptake_l_per_hour * hours,
                "transpiration_l": transpiration_demand_l_per_hour(state, self.config) * hours,
                "drain_l": reservoir.drain_l_per_hour * hours,
                "leak_l": reservoir.leak_l_per_hour * hours,
            }
            total_requested = sum(requested.values())
            supply = min(1.0, available_l / total_requested) if total_requested > 0 else 1.0
            losses = {key: value * supply for key, value in requested.items()}
            pure_out_l = losses["evaporation_l"] + losses["crop_water_uptake_l"] + losses["transpiration_l"]
            liquid_out_l = losses["drain_l"] + losses["leak_l"]
            actual_transpiration = losses["transpiration_l"] / hours if hours > 0 else 0.0
            volume_after_losses = max(0.0, available_l - pure_out_l - liquid_out_l)
            overflow = max(0.0, volume_after_losses - reservoir.capacity_l)
            new_volume = volume_after_losses - overflow
            actual_out_l = pure_out_l + liquid_out_l + overflow
            water_residual += available_l - actual_out_l - new_volume
            overflow_l += overflow

            ion_uptake_rates = dict(reservoir.ion_uptake_g_per_hour)
            if self.config.crop is not None:
                # per-kg crop uptake x biomass per m2 x cultivation area = whole tank
                for ion, uptake_per_kg_h in self.config.crop.ion_uptake_g_per_kg_hour.items():
                    ion_uptake_rates[ion] = ion_uptake_rates.get(ion, 0.0) + (
                        uptake_per_kg_h * state.biomass_kg_m2 * self.config.cultivation_area_m2)
            for ion in set(old_ions) | set(ion_additions) | set(ion_uptake_rates):
                mass_before = old_ions.get(ion, 0.0)
                added = ion_additions.get(ion, 0.0)
                mixed = mass_before + added
                # drain and leak leave at the mixed concentration; overflow at the
                # concentration left after all other losses (pure losses concentrate it)
                liquid_removed = mixed / available_l * liquid_out_l if available_l > 1e-12 else 0.0
                remaining = mixed - liquid_removed
                overflow_removed = remaining / volume_after_losses * overflow if volume_after_losses > 1e-12 else 0.0
                remaining -= overflow_removed
                uptake = min(max(0.0, remaining), ion_uptake_rates.get(ion, 0.0) * hours) if new_volume > 1e-12 else 0.0
                mass_after = max(0.0, remaining - uptake)
                state.ion_mass_g[ion] = mass_after
                ion_residuals[ion] = ion_residuals.get(ion, 0.0) + (
                    mass_before + added - liquid_removed - overflow_removed - uptake - mass_after)
                for key, value in (("in", added), ("out_liquid", liquid_removed + overflow_removed), ("uptake", uptake)):
                    ion_flows.setdefault(ion, {"in": 0.0, "out_liquid": 0.0, "uptake": 0.0})[key] += value

            state.reservoir_volume_l = new_volume
            resource_deltas["water_in_l"] = resource_deltas.get("water_in_l", 0.0) + water_in_l + source_in_l
            resource_deltas["stock_solution_l"] = resource_deltas.get("stock_solution_l", 0.0) + (
                net_water_addition - water_in_l - source_in_l)
            resource_deltas["water_out_l"] = resource_deltas.get("water_out_l", 0.0) + actual_out_l
            for key in ("evaporation_l", "crop_water_uptake_l", "drain_l", "leak_l"):
                resource_deltas[key] = resource_deltas.get(key, 0.0) + losses[key]
            resource_deltas["vapor_water_out_l"] = resource_deltas.get("vapor_water_out_l", 0.0) + pure_out_l
            resource_deltas["liquid_discharge_l"] = resource_deltas.get("liquid_discharge_l", 0.0) + liquid_out_l + overflow
            resource_deltas["overflow_l"] = overflow_l

            dehumidified_kg = dehumidifier_removal_kg(state, self.config, outputs, equipment, dt_seconds)
            self._advance_physics(active_weather, outputs, equipment, dt_seconds, actual_transpiration, dehumidified_kg)
            # sync protection with the volume this substep left behind, so the state at
            # the end of the interval is right; the substep's delivered output stays as is
            if self._update_pump_protection():
                for pump_id in pump_ids:
                    state.actuator_output[pump_id] = 0.0
                protection_volume_l = state.reservoir_volume_l
            if state.pump_protected or state.reservoir_volume_l <= 0.0:
                state.flow_ratio = 0.0  # nothing to circulate
            rootzone_info = advance_rootzone_crop(
                state, self.config, active_weather, outputs, equipment, dt_seconds, actual_transpiration,
                dehumidified_kg,
            )
            totals["condensate_kg"] += rootzone_info["condensate_kg"]
            for key in ("vapor_added_kg", "vapor_vented_kg", "vapor_removed_by_cooling_kg", "vapor_removed_by_dehumidifier_kg",
                        "co2_uptake_kg", "co2_respired_kg", "co2_vented_kg"):
                resource_deltas[key] = resource_deltas.get(key, 0.0) + rootzone_info[key]
            vapor_residual += (rootzone_info["vapor_added_kg"] - rootzone_info["vapor_vented_kg"]
                               - rootzone_info["vapor_removed_by_cooling_kg"]
                               - rootzone_info["vapor_removed_by_dehumidifier_kg"]
                               - rootzone_info["condensate_kg"] - rootzone_info["vapor_storage_change_kg"])
            co2_residual += (rootzone_info["co2_respired_kg"] - rootzone_info["co2_uptake_kg"]
                             - rootzone_info["co2_vented_kg"] - rootzone_info["co2_storage_change_kg"])
            resource_deltas["transpiration_l"] = resource_deltas.get("transpiration_l", 0.0) + actual_transpiration * hours
            state.time_seconds += dt_seconds
            closed_day = self._roll_local_day()
            if closed_day is not None:
                completed_days.append(closed_day)

        self.step_count += 1
        observation = self._observe(active_weather)
        terminated = False
        truncated = self.config.max_episode_steps is not None and self.step_count >= self.config.max_episode_steps
        info = {
            "action": {
                "requested": requested,
                "feasible": feasible,
                "battery_requested": requested_battery,
                "battery_actual_average_w": {
                    "charge": totals["battery_charge_kwh"] * 3600.0 / interval_seconds * 1000.0,
                    "discharge": totals["battery_discharge_kwh"] * 3600.0 / interval_seconds * 1000.0,
                },
                "actual_average_output": average_outputs,
            },
            # heat flows over the interval (J). residuals: storage change minus the sum of
            # flows; refill mixing is reported separately (it changes the stored mass)
            "heat_balance": {
                **self._heat_balance,
                "air_residual_j": self._heat_balance["air_storage_j"] - (
                    self._heat_balance["air_outdoor_j"] + self._heat_balance["air_source_j"]
                    - self._heat_balance["air_to_water_j"]),
                "water_residual_j": self._heat_balance["water_storage_j"] - (
                    self._heat_balance["water_outdoor_j"] + self._heat_balance["water_source_j"]
                    + self._heat_balance["air_to_water_j"]),
            },
            "resources": {
                **resource_deltas,
                **totals,
                "energy_wh": totals["device_load_kwh"] * 1000.0,
                "carbon_kg": totals["carbon_kg"],
                "cost": totals["cost"],
                "device_energy_wh": device_energy_wh,
            },
            "diagnostics": {
                "water_balance_residual_l": water_residual,
                "vapor_balance_residual_kg": vapor_residual,
                "co2_balance_residual_kg": co2_residual,
                "completed_days": completed_days,
                "day_boundary_source": state.day_boundary_source,
                "air_dry_mass_kg": self.config.effective_air_dry_mass_kg,
                "pump_protection": {
                    "devices": list(pump_ids),
                    "protected_seconds": protected_seconds,
                    "active_at_end": state.pump_protected,
                    "reason": self._pump_protection_reason(protection_volume_l)
                    if (protected_seconds > 0 or state.pump_protected) else None,
                },
                "ion_balance_residual_g": ion_residuals,
                "ion_flows_g": ion_flows,
                "dry_residue_g": (
                    {ion: mass for ion, mass in state.ion_mass_g.items() if mass > 0}
                    if state.reservoir_volume_l <= 1e-12 else {}
                ),
                "unknown_action_ids": unknown,
                "substeps": substeps,
                "overflow_l": overflow_l,
                "power_balance_residual_max_w": power_residual_max_w,
            },
            "rootzone": rootzone_info if substeps == 1 else {
                "daily_dli_mol_m2": state.daily_dli_mol_m2,
                "biomass_kg_m2": state.biomass_kg_m2,
                "lai": state.lai,
                "gdd_c_days": state.gdd_c_days,
            },
            "energy_metrics": {
                "pv_self_consumption_ratio": (
                    totals["pv_self_consumption_kwh"] / totals["pv_kwh"]
                    if totals["pv_kwh"] > 0 else None
                ),
                "operational_emissions_boundary": "grid_import_only",
                "grid_data_available": grid is not None,
                "grid_carbon_kg_per_kwh": grid.carbon_kg_per_kwh if grid else None,
                "grid_tariff_per_kwh": grid.tariff_per_kwh if grid else None,
            },
            "faults": {
                "degraded_devices": {key: value for key, value in self._effect_scale.items() if value < 1.0},
                "removed_devices": sorted(key for key, available in self._availability_override.items() if not available),
                "sensor": {key: dict(value) for key, value in self._sensor_faults.items()},
            },
            "physical_effects": {
                key: getattr(state, key) - value for key, value in state_before.items()
            },
        }
        if self.record_trace:
            self._append_trace(state, observation, info)
        return StepResult(observation, terminated, truncated, info)

    # Evaluation trace (truth-bearing). Set record_trace = False when nobody reads it:
    # the per-step deep copy is then skipped entirely.
    record_trace: bool = True

    def _append_trace(self, state, observation, info) -> None:
        self.trace.append({
            "episode_step": self.step_count,
            "state": state.as_evaluation_dict(),
            "observation": {
                "values": dict(observation.values),
                "valid_mask": dict(observation.valid_mask),
                "age_seconds": dict(observation.age_seconds),
                "source": dict(observation.source),
            },
            **copy.deepcopy(info),
        })

    def evaluation_trace(self):
        """Return a copy of truth-bearing trace; do not pass it to a controller."""
        return copy.deepcopy(self.trace)

    def latest_evaluation_record(self, deep: bool = True) -> Optional[dict]:
        """A copy of the newest trace row only (evaluation_trace()[-1] without copying
        the whole history every step). None when nothing was recorded.

        deep=False returns a new top-level dict whose values are shared with the
        recorded row (already a deep copy of the step's info): for a caller that only
        adds keys and does not change nested values."""
        if not self.trace:
            return None
        return copy.deepcopy(self.trace[-1]) if deep else dict(self.trace[-1])

    def _roll_local_day(self) -> Optional[dict]:
        """Close the daily light total at local midnight. A day the run did not
        cover in full (started after midnight) is marked incomplete."""
        state = self._require_state()
        day = int((state.time_seconds + state.local_day_offset_seconds) // 86400)
        if day == state.dli_day_index:
            return None
        hours = state.dli_day_seconds / 3600.0
        record = {"day_index": state.dli_day_index, "dli_mol_m2": state.daily_dli_mol_m2,
                  "hours": hours, "complete": hours >= 24.0 - 1e-6}
        state.daily_dli_days.append(record)
        state.daily_dli_history.append(state.daily_dli_mol_m2)
        state.daily_dli_mol_m2 = 0.0
        state.dli_day_seconds = 0.0
        state.dli_day_index = day
        return dict(record)

    def pump_ids(self) -> Tuple[str, ...]:
        """Circulation pumps: devices that move solution (flow effects)."""
        return tuple(
            item.equipment_id for item in self.config.equipment
            if {"flow_l_min", "flow_delta_per_hour"} & set(item.effects_per_hour_at_full_output)
        )

    def _pump_protection_reason(self, volume_l: Optional[float]) -> str:
        reservoir = self.config.reservoir
        volume = self._require_state().reservoir_volume_l if volume_l is None else volume_l
        cutoff, restart = reservoir.pump_cutoff_l, reservoir.pump_restart_l
        if volume <= cutoff:
            return f"저수위 보호: 잔량 {volume:.2f} L ≤ 차단 {cutoff:.2f} L, {restart:.2f} L 초과 시 재가동"
        return f"저수위 보호 유지: 잔량 {volume:.2f} L, 재가동 {restart:.2f} L 초과 전"

    def _update_pump_protection(self) -> bool:
        state = self._require_state()
        reservoir = self.config.reservoir
        if state.pump_protected:
            if state.reservoir_volume_l > reservoir.pump_restart_l:
                state.pump_protected = False
        elif state.reservoir_volume_l <= reservoir.pump_cutoff_l:
            state.pump_protected = True
        return state.pump_protected

    def _settle_battery_origin(self, dispatch: Mapping[str, float], dt_seconds: float,
                               totals: Dict[str, float]) -> None:
        """Book one substep's PV and battery flows by origin, without double counting.

        PV splits into: to the load, into the battery, exported, curtailed (the
        battery charges from PV surplus only, never from the grid). A discharge
        delivers `battery_discharge_w` to the load and takes delivered / efficiency
        out of the store, from the initial and the PV-charged energy in proportion
        to what each holds. Charge loss = charge x (1 - efficiency)."""
        energy = self.config.energy
        h = dt_seconds / 3600.0
        charge_wh = dispatch["battery_charge_w"] * h
        delivered_wh = dispatch["battery_discharge_w"] * h
        pv_direct_w = max(0.0, dispatch["pv_w"] - dispatch["battery_charge_w"]
                          - dispatch["grid_export_w"] - dispatch["pv_curtailment_w"])
        totals["pv_to_load_kwh"] += pv_direct_w * h / 1000.0
        if energy.battery_capacity_wh <= 0:
            return
        stored_in = charge_wh * energy.battery_charge_efficiency
        totals["battery_charge_loss_kwh"] += (charge_wh - stored_in) / 1000.0
        self._battery_pv_wh += stored_in
        taken = delivered_wh / energy.battery_discharge_efficiency if delivered_wh > 0 else 0.0
        totals["battery_discharge_loss_kwh"] += (taken - delivered_wh) / 1000.0
        held = self._battery_initial_wh + self._battery_pv_wh
        pv_share = self._battery_pv_wh / held if held > 0 else 0.0
        totals["battery_pv_to_load_kwh"] += delivered_wh * pv_share / 1000.0
        totals["battery_initial_to_load_kwh"] += delivered_wh * (1.0 - pv_share) / 1000.0
        self._battery_pv_wh -= taken * pv_share
        self._battery_initial_wh -= taken * (1.0 - pv_share)
        # keep the two stores consistent with the SOC the dispatch reports (clamping)
        content = self._require_state().battery_soc * energy.battery_capacity_wh
        held = max(0.0, self._battery_initial_wh) + max(0.0, self._battery_pv_wh)
        if held > 0:
            scale = content / held
            self._battery_initial_wh = max(0.0, self._battery_initial_wh) * scale
            self._battery_pv_wh = max(0.0, self._battery_pv_wh) * scale
        else:
            self._battery_initial_wh, self._battery_pv_wh = content, 0.0

    def battery_origin_wh(self) -> Dict[str, float]:
        """Energy now in the battery by origin (Wh): initial store and PV-charged."""
        return {"initial_wh": self._battery_initial_wh, "pv_wh": self._battery_pv_wh}

    def _indoor_temperature_for(self, item: EquipmentConfig) -> float:
        state = self._require_state()
        return state.water_temperature_c if item.thermal_target == "water" else state.air_temperature_c

    def _device_power_w(self, item: EquipmentConfig, output: float, weather: WeatherPoint) -> float:
        return item.electric_power_w(output, self._indoor_temperature_for(item), weather.outdoor_temperature_c)

    def _equipment_load_w(
        self,
        outputs: Mapping[str, float],
        equipment: Mapping[str, EquipmentConfig],
        interval_seconds: float,
        weather: WeatherPoint,
    ) -> float:
        load_w = 0.0
        for equipment_id, item in equipment.items():
            output = outputs[equipment_id]
            if item.unit == "min":
                load_w += self._device_power_w(item, output, weather)
            elif interval_seconds > 0:
                load_w += item.energy_wh_per_unit * item.max_level * output * 3600.0 / interval_seconds
        return load_w

    def _advance_actuators(
        self, equipment: Mapping[str, EquipmentConfig], dt_seconds: float, forced_off=frozenset()
    ) -> Dict[str, float]:
        state = self._require_state()
        outputs = {}
        for equipment_id, item in equipment.items():
            if equipment_id in forced_off:
                # protection cuts the device at once; timers count this substep as off
                state.actuator_output[equipment_id] = 0.0
                state.actuator_off_seconds[equipment_id] += dt_seconds
                state.actuator_on_seconds[equipment_id] = 0.0
                outputs[equipment_id] = 0.0
                continue
            command = self._command_fraction[equipment_id]
            if command != self._pending_fraction[equipment_id]:
                self._pending_fraction[equipment_id] = command
                self._pending_seconds[equipment_id] = item.dead_time_seconds
            if self._pending_seconds[equipment_id] <= 0:
                self._delayed_fraction[equipment_id] = self._pending_fraction[equipment_id]
            else:
                self._pending_seconds[equipment_id] = max(0.0, self._pending_seconds[equipment_id] - dt_seconds)
            target = self._delayed_fraction[equipment_id] if item.available else 0.0
            current = state.actuator_output[equipment_id]
            if current < 0.5 <= target and state.actuator_off_seconds[equipment_id] < item.min_off_seconds:
                # a restart inside the interval (e.g. after pump protection) still waits
                # for min_off; at a decision boundary the same rule is applied in step()
                target = 0.0
            result = target + (current - target) * math.exp(-dt_seconds / item.actuator_tau_seconds)
            if item.actuator_ramp_per_second is not None:
                max_delta = item.actuator_ramp_per_second * dt_seconds
                result = min(current + max_delta, max(current - max_delta, result))
            state.actuator_output[equipment_id] = min(1.0, max(0.0, result))
            if result >= 0.5:
                state.actuator_on_seconds[equipment_id] += dt_seconds
                state.actuator_off_seconds[equipment_id] = 0.0
            else:
                state.actuator_off_seconds[equipment_id] += dt_seconds
                state.actuator_on_seconds[equipment_id] = 0.0
            outputs[equipment_id] = state.actuator_output[equipment_id]
        return outputs

    def _flow_ratio(self, devices, outputs):
        delivered = sum(
            item.effects_per_hour_at_full_output.get("flow_l_min", 0.0) * outputs[item.equipment_id]
            for item in devices
        )
        return delivered / self.config.flow_reference_l_min

    def _advance_physics(
        self,
        weather: WeatherPoint,
        outputs: Mapping[str, float],
        equipment: Mapping[str, EquipmentConfig],
        dt_seconds: float,
        transpiration_l_per_hour: float,
        dehumidified_kg: float = 0.0,
    ) -> None:
        state = self._require_state()
        dt_hours = dt_seconds / 3600.0
        c_vent = self.config.thermal_capacity_air_j_k
        c_air = c_vent + self.config.structure_heat_capacity_j_k
        c_water = self.config.water_heat_capacity_j_k(state.reservoir_volume_l)
        self._heat_start = (state.air_temperature_c, state.water_temperature_c)

        air_exchange_per_hour = sum(
            item.effects_per_hour_at_full_output.get("air_exchange_per_hour", 0.0) * outputs[equipment_id]
            for equipment_id, item in equipment.items()
        )
        ventilation_ua = c_vent * air_exchange_per_hour / 3600.0
        air_ua = self.config.envelope_ua_w_k + ventilation_ua
        sun_w_m2 = sunlight_w_m2(weather, outputs, equipment)
        if self.config.solar_floor_area_m2 is not None:
            # sun through the cover, less the part transpiration carries off as vapour
            air_source_w = (
                self.config.cover_solar_transmittance * sun_w_m2 * self.config.solar_floor_area_m2
                - transpiration_l_per_hour / 3600.0 * self.config.latent_heat_vaporization_j_kg)
        else:
            air_source_w = self.config.air_solar_gain_m2 * sun_w_m2
        # heat of condensation given off by a dehumidifier (its electricity is counted as waste heat)
        air_source_w += dehumidified_kg * self.config.latent_heat_vaporization_j_kg / dt_seconds
        water_device_w = 0.0
        for equipment_id, item in equipment.items():
            output = outputs[equipment_id]
            heat = item.heat_w(output, weather.outdoor_temperature_c) if item.is_thermal else 0.0
            if item.thermal_target == "air":
                air_source_w += heat
            elif item.thermal_target == "water":
                water_device_w += heat
            if item.waste_heat_target is not None and item.unit == "min":
                waste = self._device_power_w(item, output, weather) * item.waste_heat_fraction
                if item.waste_heat_target == "air":
                    air_source_w += waste
                else:
                    water_device_w += waste
        # water side: device heat, water-only exchange with outside (legacy "exchange"
        # effect), solar gain
        water_source_w = self.config.water_solar_gain_w + water_device_w
        water_outdoor_ua = 0.0
        for equipment_id, item in equipment.items():
            output = outputs[equipment_id]
            effects = item.effects_per_hour_at_full_output
            water_source_w += effects.get("water_heat_delta_c_per_hour", 0.0) * output * c_water / 3600.0
            water_outdoor_ua += effects.get("water_exchange_per_hour", 0.0) * output * c_water / 3600.0

        # Air and water exchange heat through water_air_ua. Both nodes are solved
        # together (step 17), so what the water gains the air loses:
        #   C_a dTa/dt = air_ua (To - Ta) + S_a - Q,  C_w dTw/dt = Q + wo_ua (To - Tw) + S_w,
        #   Q = water_air_ua (Ta - Tw)
        # exactly over the substep (constant inputs), as before for each node alone.
        coupling = self.config.water_air_ua_w_k
        t_out = weather.outdoor_temperature_c
        (state.air_temperature_c, state.water_temperature_c), integral = _two_node_step(
            (c_air, c_water),
            ((air_ua + coupling, -coupling), (-coupling, coupling + water_outdoor_ua)),
            (air_ua * t_out + air_source_w, water_outdoor_ua * t_out + water_source_w),
            (state.air_temperature_c, state.water_temperature_c),
            dt_seconds,
        )
        air_to_water_j = coupling * (integral[0] - integral[1])
        balance = self._heat_balance
        balance["air_to_water_j"] += air_to_water_j
        balance["air_outdoor_j"] += air_ua * (t_out * dt_seconds - integral[0])
        balance["air_source_j"] += air_source_w * dt_seconds
        balance["water_outdoor_j"] += water_outdoor_ua * (t_out * dt_seconds - integral[1])
        balance["water_source_j"] += water_source_w * dt_seconds
        balance["air_storage_j"] += c_air * (state.air_temperature_c - self._heat_start[0])
        balance["water_storage_j"] += c_water * (state.water_temperature_c - self._heat_start[1])

        if self.config.flow_reference_l_min is not None:
            state.flow_ratio = self._flow_ratio(equipment.values(), outputs)
            return
        dflow = -self.config.flow_decay_per_hour * (state.flow_ratio - self.config.flow_floor_ratio) * dt_hours
        dflow += sum(item.effects_per_hour_at_full_output.get("flow_delta_per_hour", 0.0) * outputs[equipment_id] * dt_hours
                     for equipment_id, item in equipment.items())
        state.flow_ratio = min(self.config.flow_max_ratio, max(0.0, state.flow_ratio + dflow))

    def _observe(self, weather: WeatherPoint) -> Observation:
        state = self._require_state()
        pressure = self.config.air_pressure_kpa
        vapor_pressure = state.air_humidity_ratio_kg_kg * pressure / (0.622 + state.air_humidity_ratio_kg_kg)
        sat_air = 0.6108 * math.exp(17.27 * state.air_temperature_c / (state.air_temperature_c + 237.3))
        sat_canopy = 0.6108 * math.exp(17.27 * state.canopy_temperature_c / (state.canopy_temperature_c + 237.3))
        rh = min(100.0, max(0.0, 100.0 * vapor_pressure / max(sat_air, 1e-9)))
        ec_temp_factor = 1.0 + self.config.reservoir.ec_temperature_coefficient_per_c * (state.water_temperature_c - 25.0)
        truth = {
            "air_temperature": state.air_temperature_c,
            "water_temperature": state.water_temperature_c,
            "reservoir_volume_l": state.reservoir_volume_l,
            "flow_ratio": state.flow_ratio,
            "RH": rh,
            "canopy_temperature": state.canopy_temperature_c,
            "VPD": max(0.0, sat_canopy - vapor_pressure),
            "DO": state.dissolved_oxygen_mg_l,
            "pH": state.ph,
            # raw sensor at the solution temperature, or EC25 if the sensor compensates itself
            "EC": max(0.0, state.ec25_mS_cm * (
                1.0 if self.config.sensor_ec_basis == "ec25" else ec_temp_factor)),
            "DLI": state.daily_dli_mol_m2,
            "battery_soc": state.battery_soc,
            "battery_temperature": state.battery_temperature_c,
            "turbidity": state.auxiliary_sensors.get("turbidity", 0.0),
            "CO2": state.air_co2_ppm,
        }
        values: Dict[str, float] = {}
        valid: Dict[str, bool] = {}
        ages: Dict[str, float] = {}
        uncertainty: Dict[str, float] = {}
        source: Dict[str, str] = {}
        for name, actual in truth.items():
            noise_sd = (float(self.config.sensor_noise_sd.get(name, 0.0))
                        + abs(actual) * float(self.config.sensor_noise_relative.get(name, 0.0)))
            dropout_p = float(self.config.sensor_dropout_probability.get(name, 0.0))
            fault = self._sensor_faults.get(name)
            kind = fault.get("kind") if fault else None
            missing = kind == "dropout" or self.rng.random() < dropout_p
            if missing:
                valid[name] = False
                self._observation_age[name] = self._observation_age.get(name, 0.0) + self.config.decision_interval_minutes * 60
                if name in self._last_observation:
                    values[name] = self._last_observation[name]
                ages[name] = self._observation_age[name]
            else:
                if kind == "stuck" and name in self._last_observation:
                    reading = self._last_observation[name]
                else:
                    reading = (
                        actual
                        + float(self.config.sensor_bias.get(name, 0.0))
                        + self._sensor_bias_draw.get(name, 0.0)
                        + actual * self._sensor_bias_relative_draw.get(name, 0.0)
                    )
                    elapsed_days = state.time_seconds / 86400.0
                    reading += float(self.config.sensor_drift_per_day.get(name, 0.0)) * elapsed_days
                    reading += actual * float(self.config.sensor_drift_relative_per_day.get(name, 0.0)) * elapsed_days
                if kind == "drift":
                    elapsed_h = (state.time_seconds - float(fault["start_time_seconds"])) / 3600.0
                    reading += float(fault["value"]) * elapsed_h
                elif kind == "spike":
                    reading += float(fault["value"])
                if noise_sd:
                    reading += self.rng.gauss(0.0, noise_sd)
                values[name] = reading
                valid[name] = True
                ages[name] = 0.0
                self._observation_age[name] = 0.0
                self._last_observation[name] = reading
            uncertainty[name] = noise_sd
            source[name] = f"sensor_fault:{kind}" if kind else (
                "assumed_proxy"
                if name == "turbidity"
                or (name == "pH" and self.config.reservoir.ph_buffer_capacity_meq_l_per_ph is None)
                or (name == "EC" and not self.config.reservoir.ion_ec_factor_mS_cm_per_g_l)
                else "simulated_sensor"
            )
        if "EC" in source:
            # the basis and the public coefficient travel with the reading, so the
            # controller side can convert to EC25 with its own water-temperature reading
            source["EC"] += (f";ec_basis={self.config.sensor_ec_basis}"
                             f";ec_alpha={self.config.reservoir.ec_temperature_coefficient_per_c}")
        return Observation(values, valid, ages, uncertainty, source)

    def _require_state(self) -> PhysicalState:
        if self.state is None:
            raise RuntimeError("call reset() before observing or stepping the environment")
        return self.state
