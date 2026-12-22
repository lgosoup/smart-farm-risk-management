"""Physical state that is private to the environment transition model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class PhysicalState:
    time_seconds: float
    air_temperature_c: float
    water_temperature_c: float
    reservoir_volume_l: float
    ion_mass_g: Dict[str, float]
    flow_ratio: float
    air_humidity_ratio_kg_kg: float = 0.0
    air_co2_ppm: float = 420.0
    canopy_temperature_c: float = 22.0
    dissolved_oxygen_mg_l: float = 8.0
    alkalinity_meq_l: float = 2.0
    ph: float = 6.15
    ec25_mS_cm: float = 1.5
    biomass_kg_m2: float = 0.0
    lai: float = 0.0
    gdd_c_days: float = 0.0
    daily_dli_mol_m2: float = 0.0
    dli_day_index: int = 0
    daily_dli_history: list[float] = field(default_factory=list)
    # local day boundary: seconds from local midnight at the run start, and where that came from
    local_day_offset_seconds: float = 0.0
    day_boundary_source: str = "assumed: run starts at local midnight"
    dli_day_seconds: float = 0.0
    # closed days: {"day_index", "dli_mol_m2", "hours", "complete"}
    daily_dli_days: list[dict] = field(default_factory=list)
    stress_dose: Dict[str, float] = field(default_factory=dict)
    battery_soc: float = 0.5
    battery_health: float = 1.0
    battery_temperature_c: float = 25.0
    battery_equivalent_full_cycles: float = 0.0
    pv_power_w: float = 0.0
    grid_import_w: float = 0.0
    grid_export_w: float = 0.0
    unmet_load_w: float = 0.0
    auxiliary_sensors: Dict[str, float] = field(default_factory=dict)
    actuator_output: Dict[str, float] = field(default_factory=dict)
    actuator_on_seconds: Dict[str, float] = field(default_factory=dict)
    actuator_off_seconds: Dict[str, float] = field(default_factory=dict)
    pump_protected: bool = False  # circulation pumps held off by low reservoir level

    def as_evaluation_dict(self) -> Dict[str, object]:
        return {
            "time_seconds": self.time_seconds,
            "air_temperature_c": self.air_temperature_c,
            "water_temperature_c": self.water_temperature_c,
            "reservoir_volume_l": self.reservoir_volume_l,
            "ion_mass_g": dict(self.ion_mass_g),
            "flow_ratio": self.flow_ratio,
            "air_humidity_ratio_kg_kg": self.air_humidity_ratio_kg_kg,
            "air_co2_ppm": self.air_co2_ppm,
            "canopy_temperature_c": self.canopy_temperature_c,
            "dissolved_oxygen_mg_l": self.dissolved_oxygen_mg_l,
            "alkalinity_meq_l": self.alkalinity_meq_l,
            "ph": self.ph,
            "ec25_mS_cm": self.ec25_mS_cm,
            "biomass_kg_m2": self.biomass_kg_m2,
            "lai": self.lai,
            "gdd_c_days": self.gdd_c_days,
            "daily_dli_mol_m2": self.daily_dli_mol_m2,
            "stress_dose": dict(self.stress_dose),
            "battery_soc": self.battery_soc,
            "battery_health": self.battery_health,
            "battery_temperature_c": self.battery_temperature_c,
            "battery_equivalent_full_cycles": self.battery_equivalent_full_cycles,
            "pv_power_w": self.pv_power_w,
            "grid_import_w": self.grid_import_w,
            "grid_export_w": self.grid_export_w,
            "unmet_load_w": self.unmet_load_w,
            "auxiliary_sensors": dict(self.auxiliary_sensors),
            "actuator_output": dict(self.actuator_output),
            "pump_protected": self.pump_protected,
        }
