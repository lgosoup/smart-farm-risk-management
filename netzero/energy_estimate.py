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
from typing import Dict, Mapping, Optional, Sequence

from hydroponic_env.config import EnergyConfig, EquipmentConfig, GridPoint, WeatherPoint
from hydroponic_env.energy import dispatch_power


@dataclass(frozen=True)
class CandidateEnergy:
    """Estimated settlement of one candidate over one decision interval."""

    device_electric_kwh: float  # electricity the devices draw (COP, fuel auxiliaries)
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

    def device_power(
        self, control: Mapping[str, float], *, air_c: float, water_c: float, outdoor_c: float,
    ) -> Dict[str, Dict[str, float]]:
        """Per device: electric W, fuel W and fuel CO2 factor at the commanded output.

        Mirrors HydroponicEnvironment._equipment_load_w: a device not in the
        control stays at its minimum level, as in the plant."""
        out: Dict[str, Dict[str, float]] = {}
        for equipment_id, item in self.equipment.items():
            fraction = self._fraction(item, control.get(equipment_id, item.min_level))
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

    def estimate(
        self,
        control: Mapping[str, float],
        *,
        weather: WeatherPoint,
        grid: Optional[GridPoint],
        soc: Optional[float],
        air_c: float,
        water_c: float,
    ) -> CandidateEnergy:
        energy = self.energy
        if soc is None or not math.isfinite(float(soc)):
            # no SOC reading: assume nothing can be drawn from the battery
            soc_now, soc_source = energy.battery_min_soc, "assumed: battery at its minimum (no SOC reading)"
        else:
            soc_now = min(energy.battery_max_soc, max(energy.battery_min_soc, float(soc)))
            soc_source = "observed"
        soc_before = soc_now
        power = self.device_power(control, air_c=air_c, water_c=water_c, outdoor_c=weather.outdoor_temperature_c)
        load_w = sum(p["electric_w"] for p in power.values())
        totals = dict.fromkeys(("pv", "import", "export", "charge", "discharge", "unmet", "curtail",
                                "elec_co2", "cost"), 0.0)
        for dt in self.substep_seconds:
            d = dispatch_power(load_w=load_w, weather=weather, air_temperature_c=air_c, duration_seconds=dt,
                               energy=energy, grid=grid, battery_soc=soc_now)
            soc_now = d["battery_soc"]
            h = dt / 3600.0
            totals["pv"] += d["pv_w"] * h / 1000.0
            totals["import"] += d["grid_import_kwh"]
            totals["export"] += d["grid_export_kwh"]
            totals["charge"] += d["battery_charge_w"] * h / 1000.0
            totals["discharge"] += d["battery_discharge_w"] * h / 1000.0
            totals["unmet"] += d["unmet_load_w"] * h / 1000.0
            totals["curtail"] += d["pv_curtailment_w"] * h / 1000.0
            totals["elec_co2"] += d["carbon_kg"]
            totals["cost"] += d["cost"]
        hours = self.interval_seconds / 3600.0
        fuel_kwh = sum(p["fuel_w"] for p in power.values()) * hours / 1000.0
        fuel_co2 = sum(p["fuel_w"] * p["fuel_co2_kg_per_kwh"] for p in power.values()) * hours / 1000.0
        return CandidateEnergy(
            device_electric_kwh=load_w * hours / 1000.0,
            auxiliary_kwh=energy.auxiliary_load_w * hours / 1000.0,
            pv_kwh=totals["pv"],
            grid_import_kwh=totals["import"],
            grid_export_kwh=totals["export"],
            battery_charge_kwh=totals["charge"],
            battery_discharge_kwh=totals["discharge"],
            unmet_kwh=totals["unmet"],
            curtailment_kwh=totals["curtail"],
            fuel_kwh=fuel_kwh,
            electricity_co2_kg=totals["elec_co2"],
            fuel_co2_kg=fuel_co2,
            cost=totals["cost"],
            soc_before=soc_before,
            soc_after=soc_now,
            soc_source=soc_source,
            per_device_electric_kwh={k: p["electric_w"] * hours / 1000.0 for k, p in power.items()},
        )
