"""Candidate energy, purchase and carbon estimate for the controller (task 07).

The controller used to cost a candidate at the device's rated power
(power_w x minutes on). The plant settles something else:

- heat pumps draw heat / COP, and COP depends on the indoor and outdoor
  temperature (hydroponic_env.config.EquipmentConfig.electric_power_w)
- a fuel heater burns fuel (heat / efficiency) and draws only its burner and
  blower electricity (fuel_aux_electric_fraction)
- PV, the battery and the auxiliary load sit between the devices and the grid
  (hydroponic_env.energy.dispatch_power): only the purchased part costs money
  and grid carbon, the battery charges from PV surplus only, nothing is sold
  unless the site allows export, and an outage leaves load unmet

This module estimates one candidate for one decision interval from what the
controller may know: the public equipment specification (the same
EquipmentConfig the plant is built from, without fault overrides), the energy
system specification (EnergyConfig), the observed battery SOC and indoor
temperatures, and the issued weather and grid data. It runs the same dispatch
function as the plant over the same substeps, carrying the SOC in a local
variable: the observation and the plant are never changed.

Electricity emissions (purchase x grid factor) and fuel emissions
(fuel energy x fuel factor) are computed separately and then added.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence

from hydroponic_env.config import EnergyConfig, EquipmentConfig, GridPoint, WeatherPoint
from hydroponic_env.energy import dispatch_power


@dataclass(frozen=True)
class CandidateEnergy:
    """Estimated settlement of one candidate over one decision interval."""

    device_electric_kwh: float  # electricity the devices draw once served (COP, fuel auxiliaries)
    requested_electric_kwh: float  # what the commanded outputs would draw
    auxiliary_kwh: float
    pv_kwh: float
    grid_import_kwh: float  # purchased electricity
    grid_export_kwh: float
    battery_charge_kwh: float
    battery_discharge_kwh: float
    unmet_kwh: float  # load the PV, battery and grid could not serve
    curtailment_kwh: float
    fuel_kwh: float  # fuel energy burnt
    electricity_co2_kg: float
    fuel_co2_kg: float
    cost: float
    soc_before: float
    soc_after: float  # estimate only; the observed SOC is not changed
    soc_source: str
    per_device_electric_kwh: Dict[str, float] = field(default_factory=dict)
    # time-averaged level each device can actually run at (command x service fraction)
    served_control: Dict[str, float] = field(default_factory=dict)

    @property
    def co2_kg(self) -> float:
        return self.electricity_co2_kg + self.fuel_co2_kg

    @property
    def purchased_kwh(self) -> float:
        """Purchased energy: grid electricity plus fuel."""
        return self.grid_import_kwh + self.fuel_kwh


class EnergyEstimator:
    def __init__(
        self,
        equipment: Sequence[EquipmentConfig],
        energy: EnergyConfig,
        *,
        interval_seconds: float,
        substep_seconds: Sequence[float],
    ):
        if interval_seconds <= 0 or not substep_seconds:
            raise ValueError("energy estimate needs a positive interval and its substeps")
        if not math.isclose(sum(substep_seconds), interval_seconds, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("substeps must add up to the decision interval")
        self.equipment = {item.equipment_id: item for item in equipment}
        self.energy = energy
        self.interval_seconds = float(interval_seconds)
        self.substep_seconds = tuple(float(s) for s in substep_seconds)

    # ------------------------------------------------------------------
    def _fraction(self, item: EquipmentConfig, level: float) -> float:
        if not item.available or item.max_level <= 0:
            return 0.0
        return min(max(float(level), item.min_level), item.max_level) / item.max_level

    def _power_at(self, fractions: Mapping[str, float], *, air_c: float, water_c: float,
                  outdoor_c: float) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for equipment_id, item in self.equipment.items():
            fraction = fractions[equipment_id]
            if item.unit == "min":
                indoor = water_c if item.thermal_target == "water" else air_c
                electric = item.electric_power_w(fraction, indoor, outdoor_c)
                fuel = item.fuel_power_w(fraction, outdoor_c)
            else:
                electric = item.energy_wh_per_unit * item.max_level * fraction * 3600.0 / self.interval_seconds
                fuel = 0.0
            out[equipment_id] = {"electric_w": electric, "fuel_w": fuel,
                                 "fuel_co2_kg_per_kwh": item.fuel_co2_kg_per_kwh_fuel}
        return out

    def command_fractions(self, control: Mapping[str, float],
                          unavailable: Iterable[str] = ()) -> Dict[str, float]:
        """A device not in the control stays at its minimum level, as in the plant.
        A failed or removed device (reported unavailable) runs at 0, even an
        always-on one whose minimum level is above 0."""
        off = set(unavailable)
        return {equipment_id: 0.0 if equipment_id in off
                else self._fraction(item, control.get(equipment_id, item.min_level))
                for equipment_id, item in self.equipment.items()}

    def device_power(
        self, control: Mapping[str, float], *, air_c: float, water_c: float, outdoor_c: float,
        unavailable: Iterable[str] = (),
    ) -> Dict[str, Dict[str, float]]:
        """Per device: electric W, fuel W and fuel CO2 factor at the commanded output
        (mirrors HydroponicEnvironment._equipment_load_w)."""
        return self._power_at(self.command_fractions(control, unavailable),
                              air_c=air_c, water_c=water_c, outdoor_c=outdoor_c)

    def estimate(
        self,
        control: Mapping[str, float],
        *,
        weather: WeatherPoint,
        grid: Optional[GridPoint],
        soc: Optional[float],
        air_c: float,
        water_c: float,
        unavailable: Iterable[str] = (),
    ) -> CandidateEnergy:
        """Settle one candidate as HydroponicEnvironment.step does, substep by substep:
        dispatch the commanded load; if the supply cannot serve it, the auxiliary load
        is served first and every device output is scaled by the same service
        fraction, then the scaled load is dispatched again from the same starting
        SOC. Fuel follows the scaled output. Unmet load keeps the requested shortfall
        (max of the first dispatch's unmet load and the load removed by scaling)."""
        energy = self.energy
        if soc is None or not math.isfinite(float(soc)):
            # no SOC reading: assume nothing can be drawn from the battery
            soc_now, soc_source = energy.battery_min_soc, "assumed: battery at its minimum (no SOC reading)"
        else:
            soc_now = min(energy.battery_max_soc, max(energy.battery_min_soc, float(soc)))
            soc_source = "observed"
        soc_before = soc_now
        outdoor = weather.outdoor_temperature_c
        command = self.command_fractions(control, unavailable)
        requested = self._power_at(command, air_c=air_c, water_c=water_c, outdoor_c=outdoor)
        requested_load_w = sum(p["electric_w"] for p in requested.values())
        totals = dict.fromkeys(("pv", "import", "export", "charge", "discharge", "unmet", "curtail",
                                "elec_co2", "cost", "device", "fuel", "fuel_co2"), 0.0)
        served_avg = dict.fromkeys(command, 0.0)
        per_device = dict.fromkeys(command, 0.0)

        def dispatch(load_w, dt, soc_start):
            return dispatch_power(load_w=load_w, weather=weather, air_temperature_c=air_c, duration_seconds=dt,
                                  energy=energy, grid=grid, battery_soc=soc_start)

        for dt in self.substep_seconds:
            outputs, power, load_w = command, requested, requested_load_w
            d = dispatch(load_w, dt, soc_now)
            requested_unmet_w = d["unmet_load_w"]
            device_service_w = max(0.0, d["served_load_w"] - energy.auxiliary_load_w)
            service_fraction = min(1.0, device_service_w / load_w) if load_w > 0 else 1.0
            if service_fraction < 1.0:
                outputs = {k: v * service_fraction for k, v in command.items()}
                power = self._power_at(outputs, air_c=air_c, water_c=water_c, outdoor_c=outdoor)
                load_w = sum(p["electric_w"] for p in power.values())
                d = dispatch(load_w, dt, soc_now)
            unmet_w = max(requested_unmet_w, requested_load_w - load_w)
            soc_now = d["battery_soc"]
            h = dt / 3600.0
            totals["pv"] += d["pv_w"] * h / 1000.0
            totals["import"] += d["grid_import_kwh"]
            totals["export"] += d["grid_export_kwh"]
            totals["charge"] += d["battery_charge_w"] * h / 1000.0
            totals["discharge"] += d["battery_discharge_w"] * h / 1000.0
            totals["unmet"] += unmet_w * h / 1000.0
            totals["curtail"] += d["pv_curtailment_w"] * h / 1000.0
            totals["elec_co2"] += d["carbon_kg"]
            totals["cost"] += d["cost"]
            totals["device"] += load_w * h / 1000.0
            for k, p in power.items():
                per_device[k] += p["electric_w"] * h / 1000.0
                totals["fuel"] += p["fuel_w"] * h / 1000.0
                totals["fuel_co2"] += p["fuel_w"] * p["fuel_co2_kg_per_kwh"] * h / 1000.0
                served_avg[k] += outputs[k] * dt / self.interval_seconds
        hours = self.interval_seconds / 3600.0
        served_control = {k: served_avg[k] * self.equipment[k].max_level for k in served_avg}
        return CandidateEnergy(
            device_electric_kwh=totals["device"],
            requested_electric_kwh=requested_load_w * hours / 1000.0,
            auxiliary_kwh=energy.auxiliary_load_w * hours / 1000.0,
            pv_kwh=totals["pv"],
            grid_import_kwh=totals["import"],
            grid_export_kwh=totals["export"],
            battery_charge_kwh=totals["charge"],
            battery_discharge_kwh=totals["discharge"],
            unmet_kwh=totals["unmet"],
            curtailment_kwh=totals["curtail"],
            fuel_kwh=totals["fuel"],
            electricity_co2_kg=totals["elec_co2"],
            fuel_co2_kg=totals["fuel_co2"],
            cost=totals["cost"],
            soc_before=soc_before,
            soc_after=soc_now,
            soc_source=soc_source,
            per_device_electric_kwh=per_device,
            served_control=served_control,
        )
