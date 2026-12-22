"""Typed configuration and adapter for existing netzero facility profiles."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import Dict, Mapping, Optional, Tuple

from netzero.facility import Facility

QUALITY_LABELS = {"measured", "manufacturer", "literature", "estimated", "assumed"}


@dataclass(frozen=True)
class ParameterValue:
    value: float
    unit: str
    quality: str
    source: str
    calibration_version: str = "unversioned"

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("parameter value must be finite")
        if self.quality not in QUALITY_LABELS:
            raise ValueError(f"quality must be one of {sorted(QUALITY_LABELS)}")
        if not self.unit:
            raise ValueError("parameter unit is required")
        if not self.source:
            raise ValueError("parameter source is required")


@dataclass(frozen=True)
class SiteConfig:
    site_id: str = "unspecified"
    latitude_deg: Optional[float] = None
    longitude_deg: Optional[float] = None
    elevation_m: Optional[float] = None
    timezone: str = "UTC"


@dataclass(frozen=True)
class WeatherPoint:
    outdoor_temperature_c: float = 25.0
    relative_humidity_pct: float = 60.0
    solar_w_m2: float = 0.0
    wind_speed_m_s: float = 0.0
    rainfall_mm_h: float = 0.0
    outdoor_co2_ppm: float = 420.0
    timestamp: Optional[str] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.relative_humidity_pct <= 100.0:
            raise ValueError("weather.relative_humidity_pct must be in [0, 100]")
        if self.solar_w_m2 < 0 or self.wind_speed_m_s < 0 or self.rainfall_mm_h < 0:
            raise ValueError("weather radiation, wind, and rainfall must be non-negative")
        if not (math.isfinite(self.outdoor_co2_ppm) and self.outdoor_co2_ppm >= 0):
            raise ValueError("weather.outdoor_co2_ppm must be a finite, non-negative number")


@dataclass(frozen=True)
class GridPoint:
    timestamp: str
    tariff_per_kwh: float
    carbon_kg_per_kwh: float
    availability_fraction: float = 1.0

    def __post_init__(self) -> None:
        if not self.timestamp:
            raise ValueError("grid.timestamp is required")
        if self.carbon_kg_per_kwh < 0:
            raise ValueError("grid.carbon_kg_per_kwh must be non-negative")
        if not 0.0 <= self.availability_fraction <= 1.0:
            raise ValueError("grid.availability_fraction must be in [0, 1]")


@dataclass(frozen=True)
class CropConfig:
    crop_id: str
    cultivar: str = "unspecified"
    growth_stage: str = "unspecified"
    target_ranges: Mapping[str, Tuple[float, float]] = field(default_factory=dict)
    base_temperature_c: float = 5.0
    upper_temperature_c: float = 35.0
    gas_exchange: bool = True  # photosynthesis and respiration (hydroponic_env.photosynthesis)
    specific_leaf_area_m2_per_kg: float = 20.0
    extinction_coefficient: float = 0.7
    max_lai: float = 8.0
    initial_lai: float = 0.1
    transpiration_l_per_m2_h_kpa: float = 0.05
    stress_recovery_tau_hours: float = 72.0
    ion_uptake_g_per_kg_hour: Mapping[str, float] = field(default_factory=dict)
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.crop_id:
            raise ValueError("crop.crop_id is required")
        for name, bounds in self.target_ranges.items():
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(f"crop.target_ranges.{name} must be an ordered pair")
        if self.upper_temperature_c <= self.base_temperature_c:
            raise ValueError("crop.upper_temperature_c must exceed base temperature")
        if self.specific_leaf_area_m2_per_kg <= 0:
            raise ValueError("crop.specific_leaf_area_m2_per_kg must be positive")
        if self.extinction_coefficient <= 0 or self.max_lai < 0 or not 0 <= self.initial_lai <= self.max_lai:
            raise ValueError("crop canopy parameters are invalid")
        if self.transpiration_l_per_m2_h_kpa < 0 or self.stress_recovery_tau_hours <= 0:
            raise ValueError("crop transpiration and recovery parameters are invalid")


@dataclass(frozen=True)
class WaterSourceConfig:
    source_id: str = "unspecified"
    available_l_per_hour: Optional[float] = None
    ion_concentration_g_per_l: Mapping[str, float] = field(default_factory=dict)
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)
    # temperature of the refill water (degC). None: not known, the refill is taken at
    # the tank temperature (no mixing heat). Only a measured value should be given.
    temperature_c: Optional[float] = None

    def __post_init__(self) -> None:
        if self.available_l_per_hour is not None and self.available_l_per_hour < 0:
            raise ValueError("water_source.available_l_per_hour must be non-negative")
        if self.temperature_c is not None and not (math.isfinite(self.temperature_c)
                                                   and -5.0 < self.temperature_c < 100.0):
            raise ValueError("water_source.temperature_c must be a finite liquid-water temperature")
        if any(value < 0 for value in self.ion_concentration_g_per_l.values()):
            raise ValueError("water_source ion concentrations must be non-negative")


@dataclass(frozen=True)
class ReservoirConfig:
    capacity_l: float = 100.0
    initial_volume_l: float = 100.0
    level_volume_curve: Tuple[Tuple[float, float], ...] = ()
    initial_ions_g: Mapping[str, float] = field(default_factory=dict)
    source_ions_g_per_l: Mapping[str, float] = field(default_factory=dict)
    ion_uptake_g_per_hour: Mapping[str, float] = field(default_factory=dict)
    ion_ec_factor_mS_cm_per_g_l: Mapping[str, float] = field(default_factory=dict)
    ec_temperature_coefficient_per_c: float = 0.019
    ph_buffer_capacity_meq_l_per_ph: Optional[float] = None
    initial_alkalinity_meq_l: float = 2.0
    reference_alkalinity_meq_l: float = 2.0
    reference_ph: float = 6.15
    alkalinity_dose_meq_per_unit: Mapping[str, float] = field(default_factory=dict)
    alkalinity_uptake_meq_l_per_hour: float = 0.0
    initial_do_mg_l: float = 8.0
    oxygen_transfer_per_hour_by_equipment: Mapping[str, float] = field(default_factory=dict)
    oxygen_demand_mg_l_per_hour_per_kg_m2: float = 0.05
    crop_water_uptake_l_per_hour: float = 0.0
    evaporation_l_per_hour: float = 0.0
    drain_l_per_hour: float = 0.0
    leak_l_per_hour: float = 0.0
    stock_solution_l_per_unit: Mapping[str, float] = field(default_factory=dict)
    ion_dose_g_per_unit: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    # Dry-run protection of circulation pumps: off at or below the cutoff volume,
    # back on only above the restart volume (hysteresis). None = fraction of capacity.
    pump_cutoff_volume_l: Optional[float] = None
    pump_restart_volume_l: Optional[float] = None
    # Float valve: plain water tops the tank up to this volume, without power or control. None = no valve.
    float_valve_volume_l: Optional[float] = None
    # Water heat capacity never uses less than this share of capacity (empty tank guard).
    min_thermal_volume_fraction: float = 0.01
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)

    PUMP_CUTOFF_FRACTION = 0.05
    PUMP_RESTART_FRACTION = 0.10

    @property
    def pump_cutoff_l(self) -> float:
        if self.pump_cutoff_volume_l is not None:
            return self.pump_cutoff_volume_l
        return self.capacity_l * self.PUMP_CUTOFF_FRACTION

    @property
    def pump_restart_l(self) -> float:
        if self.pump_restart_volume_l is not None:
            return self.pump_restart_volume_l
        return max(self.pump_cutoff_l, self.capacity_l * self.PUMP_RESTART_FRACTION)

    def __post_init__(self) -> None:
        if self.capacity_l <= 0:
            raise ValueError("reservoir.capacity_l must be positive")
        for name in ("pump_cutoff_volume_l", "pump_restart_volume_l", "float_valve_volume_l"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and 0.0 <= value <= self.capacity_l):
                raise ValueError(f"reservoir.{name} must be within [0, capacity]")
        if self.pump_restart_l < self.pump_cutoff_l:
            raise ValueError("reservoir.pump_restart_volume_l must not be below the cutoff")
        if not 0.0 < self.min_thermal_volume_fraction <= 1.0:
            raise ValueError("reservoir.min_thermal_volume_fraction must be in (0, 1]")
        if not 0 <= self.initial_volume_l <= self.capacity_l:
            raise ValueError("reservoir.initial_volume_l must be within capacity")
        if self.crop_water_uptake_l_per_hour < 0 or self.evaporation_l_per_hour < 0:
            raise ValueError("reservoir uptake and evaporation rates must be non-negative")
        if self.ph_buffer_capacity_meq_l_per_ph is not None and self.ph_buffer_capacity_meq_l_per_ph <= 0:
            raise ValueError("reservoir.ph_buffer_capacity_meq_l_per_ph must be positive")
        if not (math.isfinite(self.ec_temperature_coefficient_per_c) and self.ec_temperature_coefficient_per_c >= 0):
            raise ValueError("reservoir.ec_temperature_coefficient_per_c must be finite and non-negative")
        if self.initial_do_mg_l < 0 or self.oxygen_demand_mg_l_per_hour_per_kg_m2 < 0:
            raise ValueError("reservoir dissolved oxygen parameters must be non-negative")
        previous_level = previous_volume = None
        for level, volume in self.level_volume_curve:
            if not 0 <= volume <= self.capacity_l:
                raise ValueError("reservoir.level_volume_curve volume must be within capacity")
            if previous_level is not None and (level <= previous_level or volume <= previous_volume):
                raise ValueError("reservoir.level_volume_curve must increase in both level and volume")
            previous_level, previous_volume = level, volume
        for key, value in self.initial_ions_g.items():
            if value < 0:
                raise ValueError(f"reservoir.initial_ions_g.{key} must be non-negative")

    def volume_at_level(self, level: float) -> float:
        """Linearly interpolate a calibrated level-volume curve."""
        if not self.level_volume_curve:
            raise ValueError("reservoir level-volume curve is not configured")
        points = self.level_volume_curve
        level = float(level)
        if level <= points[0][0]:
            return points[0][1]
        if level >= points[-1][0]:
            return points[-1][1]
        for (l0, v0), (l1, v1) in zip(points, points[1:]):
            if l0 <= level <= l1:
                return v0 + (v1 - v0) * (level - l0) / (l1 - l0)
        raise ValueError("level is outside the configured curve")

    def level_at_volume(self, volume_l: float) -> float:
        """Linearly invert the configured monotonic level-volume curve."""
        if not self.level_volume_curve:
            raise ValueError("reservoir level-volume curve is not configured")
        volume_l = min(self.capacity_l, max(0.0, float(volume_l)))
        points = self.level_volume_curve
        if volume_l <= points[0][1]:
            return points[0][0]
        if volume_l >= points[-1][1]:
            return points[-1][0]
        for (l0, v0), (l1, v1) in zip(points, points[1:]):
            if v0 <= volume_l <= v1:
                return l0 + (l1 - l0) * (volume_l - v0) / (v1 - v0)
        raise ValueError("volume is outside the configured curve")


def _interp(points: Tuple[Tuple[float, float], ...], x: float) -> float:
    """Piecewise-linear interpolation, clamped at both ends."""
    if not points:
        return 0.0
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1e-9)
    return points[-1][1]


def _bilinear(rows_x: Tuple[float, ...], cols_x: Tuple[float, ...], table, row_value: float, col_value: float) -> float:
    columns = [_interp(tuple(zip(cols_x, row)), col_value) for row in table]
    return _interp(tuple(zip(rows_x, columns)), row_value)


@dataclass(frozen=True)
class EquipmentConfig:
    equipment_id: str
    unit: str
    levels: Tuple[float, ...]
    rated_power_w: float = 0.0
    power_curve: Tuple[Tuple[float, float], ...] = ()
    energy_wh_per_unit: float = 0.0
    resource_per_unit: Mapping[str, float] = field(default_factory=dict)
    effects_per_hour_at_full_output: Mapping[str, float] = field(default_factory=dict)
    effect_quality: str = "assumed"
    effect_source: str = "temporary profile prior"
    actuator_tau_seconds: float = 60.0
    actuator_ramp_per_second: Optional[float] = None
    available: bool = True
    min_on_seconds: float = 0.0
    min_off_seconds: float = 0.0
    dead_time_seconds: float = 0.0
    # --- heat in watts (R-011): used instead of the degC/h effects when thermal_target is set ---
    thermal_target: Optional[str] = None  # "air" | "water"
    thermal_capacity_w: float = 0.0  # signed heat at full output (+ heating, - cooling)
    capacity_curve_outdoor: Tuple[Tuple[float, float], ...] = ()  # (outdoor degC, signed W at full output)
    nominal_capacity_curve_outdoor: Tuple[Tuple[float, float], ...] = ()  # (outdoor degC, |W| at rated point)
    cop: Optional[float] = None  # constant COP when no table is given
    cop_table_indoor_c: Tuple[float, ...] = ()
    cop_table_outdoor_c: Tuple[float, ...] = ()
    cop_table: Tuple[Tuple[float, ...], ...] = ()  # rows = indoor, columns = outdoor (nominal COP)
    cop_max_curve_outdoor: Tuple[Tuple[float, float], ...] = ()  # (outdoor degC, COP at full output)
    cop_scale: float = 1.0  # premium 1.0 / typical 0.85 / budget 0.70
    sensible_heat_ratio: float = 1.0  # cooling: electric = |Q_sensible| / (SHR * COP)
    fuel_efficiency: Optional[float] = None  # fuel heater: fuel energy = heat / efficiency
    fuel_co2_kg_per_kwh_fuel: float = 0.0
    fuel_aux_electric_fraction: float = 0.0  # burner/blower electricity per unit fuel energy
    waste_heat_target: Optional[str] = None  # electric input that ends up as heat ("air" | "water")
    waste_heat_fraction: float = 1.0
    effect_scale: float = 1.0  # degradation of delivered heat; electricity is unchanged

    def __post_init__(self) -> None:
        for name in ("thermal_target", "waste_heat_target"):
            if getattr(self, name) not in (None, "air", "water"):
                raise ValueError(f"equipment.{self.equipment_id}.{name} must be 'air', 'water' or None")
        if self.cop is not None and self.cop <= 0:
            raise ValueError(f"equipment.{self.equipment_id}.cop must be positive")
        if self.cop_table:
            if len(self.cop_table) != len(self.cop_table_indoor_c) or any(
                len(row) != len(self.cop_table_outdoor_c) for row in self.cop_table
            ):
                raise ValueError(f"equipment.{self.equipment_id}.cop_table shape must match its axes")
        if self.cop_scale <= 0 or not 0 < self.sensible_heat_ratio <= 1:
            raise ValueError(f"equipment.{self.equipment_id} cop_scale/sensible_heat_ratio are invalid")
        if self.fuel_efficiency is not None and not 0 < self.fuel_efficiency <= 1:
            raise ValueError(f"equipment.{self.equipment_id}.fuel_efficiency must be in (0, 1]")
        if not 0 <= self.waste_heat_fraction <= 1:
            raise ValueError(f"equipment.{self.equipment_id}.waste_heat_fraction must be in [0, 1]")
        if not self.equipment_id:
            raise ValueError("equipment.equipment_id is required")
        if not self.levels or any(level < 0 for level in self.levels):
            raise ValueError(f"equipment.{self.equipment_id}.levels must be non-empty and non-negative")
        if tuple(sorted(set(self.levels))) != self.levels:
            raise ValueError(f"equipment.{self.equipment_id}.levels must be unique and sorted")
        if self.unit not in {"min", "ml", "L", "g", "mol", "s", "fraction", "level"}:
            raise ValueError(f"equipment.{self.equipment_id}.unit is unsupported: {self.unit}")
        if self.rated_power_w < 0 or self.energy_wh_per_unit < 0:
            raise ValueError(f"equipment.{self.equipment_id} energy parameters must be non-negative")
        previous_output = -1.0
        for output, power in self.power_curve:
            if not 0.0 <= output <= 1.0 or power < 0 or output <= previous_output:
                raise ValueError(f"equipment.{self.equipment_id}.power_curve must increase by output in [0, 1]")
            previous_output = output
        if any(value < 0 for value in self.resource_per_unit.values()):
            raise ValueError(f"equipment.{self.equipment_id}.resource_per_unit values must be non-negative")
        if self.actuator_tau_seconds <= 0:
            raise ValueError(f"equipment.{self.equipment_id}.actuator_tau_seconds must be positive")
        if self.actuator_ramp_per_second is not None and self.actuator_ramp_per_second <= 0:
            raise ValueError(f"equipment.{self.equipment_id}.actuator_ramp_per_second must be positive")
        if self.effect_quality not in QUALITY_LABELS:
            raise ValueError(f"equipment.{self.equipment_id}.effect_quality is invalid")

    @property
    def min_level(self) -> float:
        return self.levels[0]

    @property
    def max_level(self) -> float:
        return self.levels[-1]

    # --- heat, COP and fuel (R-011) ---
    @property
    def is_thermal(self) -> bool:
        return self.thermal_target is not None and (bool(self.capacity_curve_outdoor) or self.thermal_capacity_w != 0.0)

    def rated_heat_w(self, output: float, outdoor_c: float) -> float:
        """Signed heat at this output before degradation."""
        full = (_interp(self.capacity_curve_outdoor, outdoor_c)
                if self.capacity_curve_outdoor else self.thermal_capacity_w)
        return full * min(1.0, max(0.0, output))

    def heat_w(self, output: float, outdoor_c: float) -> float:
        """Signed heat delivered to thermal_target, after degradation."""
        return self.rated_heat_w(output, outdoor_c) * self.effect_scale

    def cop_at(self, output: float, indoor_c: float, outdoor_c: float) -> Optional[float]:
        if self.cop_table:
            nominal = _bilinear(self.cop_table_indoor_c, self.cop_table_outdoor_c, self.cop_table, indoor_c, outdoor_c)
        elif self.cop is not None:
            nominal = self.cop
        else:
            return None
        if self.cop_max_curve_outdoor and self.nominal_capacity_curve_outdoor:
            q = abs(self.rated_heat_w(output, outdoor_c))
            q_nom = _interp(self.nominal_capacity_curve_outdoor, outdoor_c)
            q_max = abs(self.rated_heat_w(1.0, outdoor_c))
            if q > q_nom and q_max > q_nom:
                cop_max = _interp(self.cop_max_curve_outdoor, outdoor_c)
                nominal += (cop_max - nominal) * (q - q_nom) / (q_max - q_nom)
        return max(nominal * self.cop_scale, 1e-6)

    def fuel_power_w(self, output: float, outdoor_c: float) -> float:
        if self.fuel_efficiency is None:
            return 0.0
        return abs(self.rated_heat_w(output, outdoor_c)) / self.fuel_efficiency

    def electric_power_w(self, output: float, indoor_c: float, outdoor_c: float) -> float:
        """Electric input; for heat devices it follows heat and COP, otherwise the power curve."""
        if self.fuel_efficiency is not None:
            return self.fuel_power_w(output, outdoor_c) * self.fuel_aux_electric_fraction
        if self.is_thermal:
            cop = self.cop_at(output, indoor_c, outdoor_c)
            if cop is not None:
                return abs(self.rated_heat_w(output, outdoor_c)) / (self.sensible_heat_ratio * cop)
        return self.power_at(output)

    def power_at(self, output: float) -> float:
        if not self.power_curve:
            return self.rated_power_w * min(1.0, max(0.0, output))
        output = min(1.0, max(0.0, output))
        points = ((0.0, 0.0),) + self.power_curve
        if output <= points[0][0]:
            return points[0][1]
        for (u0, p0), (u1, p1) in zip(points, points[1:]):
            if output <= u1:
                return p0 + (p1 - p0) * (output - u0) / max(u1 - u0, 1e-9)
        return points[-1][1]


@dataclass(frozen=True)
class EnvironmentConfig:
    facility_id: str
    site: SiteConfig = field(default_factory=SiteConfig)
    crop: Optional[CropConfig] = None
    water_source: WaterSourceConfig = field(default_factory=WaterSourceConfig)
    grid_profile: Tuple[GridPoint, ...] = ()
    energy: "EnergyConfig" = field(default_factory=lambda: EnergyConfig())
    decision_interval_minutes: int = 15
    physics_step_minutes: int = 5
    reservoir: ReservoirConfig = field(default_factory=ReservoirConfig)
    equipment: Tuple[EquipmentConfig, ...] = ()
    initial_air_temperature_c: float = 25.0
    initial_water_temperature_c: float = 22.0
    initial_flow_ratio: float = 1.0
    flow_reference_l_min: Optional[float] = None
    essential_ids: Tuple[str, ...] = ()
    initial_auxiliary_sensors: Mapping[str, float] = field(
        default_factory=lambda: {"pH": 6.15, "EC": 1.5, "turbidity": 0.5}
    )
    thermal_capacity_air_j_k: float = 100000.0
    # structure and floor surface that warm and cool with the air; ventilation replaces only the air
    structure_heat_capacity_j_k: float = 0.0
    thermal_capacity_water_j_k: Optional[float] = None
    envelope_ua_w_k: float = 30.0
    # Sunlight. With solar_floor_area_m2 set, the sun entering through the cover is
    # transmittance x outdoor sun x floor area; it heats the air except for what
    # transpiration takes up as latent heat (ASAE EP406.3 eq. 4). Without it, the legacy
    # effective gain area air_solar_gain_m2 is used. The transmittance also applies to crop light.
    air_solar_gain_m2: float = 1.0
    solar_floor_area_m2: Optional[float] = None
    cover_solar_transmittance: float = 1.0
    # Air leaking through the cover. Its sensible heat is already in envelope_ua_w_k;
    # this rate carries only the moisture.
    infiltration_per_hour: float = 0.0
    water_solar_gain_w: float = 0.0
    water_air_ua_w_k: float = 5.0
    flow_decay_per_hour: float = 0.05
    flow_floor_ratio: float = 0.4
    flow_max_ratio: float = 1.06
    # Dry air in the house. An explicit (calibrated) mass wins; otherwise volume x
    # dry-air density at air_pressure_kpa and 20 degC; otherwise the legacy 1000 kg.
    air_dry_mass_kg: Optional[float] = None
    air_volume_m3: Optional[float] = None
    # Crop area the per-m2 crop model (LAI, transpiration, biomass) is multiplied by.
    cultivation_area_m2: float = 1.0
    air_pressure_kpa: float = 101.325
    solar_par_fraction: float = 0.48
    # umol per J of PAR (400-700 nm) for sunlight, applied after solar_par_fraction.
    # About 2 umol/J is the factor for total sunlight: it already contains the PAR share.
    par_to_ppfd_umol_per_j: float = 4.57
    photon_energy_j_per_umol: float = 1.0 / 4.57
    # canopy energy balance is per m2 of cultivation area (J/(K m2), W/(K m2))
    canopy_heat_capacity_j_k: float = 10000.0
    canopy_convective_ua_w_k: float = 20.0
    canopy_radiative_absorptivity: float = 0.5
    latent_heat_vaporization_j_kg: float = 2450000.0
    sensor_noise_sd: Mapping[str, float] = field(default_factory=dict)
    sensor_dropout_probability: Mapping[str, float] = field(default_factory=dict)
    sensor_bias: Mapping[str, float] = field(default_factory=dict)
    # R-011 sensor model: noise SD can scale with the reading; a per-run bias is drawn once at reset
    # from N(0, sd^2) and clipped at +/-2 sd (= datasheet accuracy a); drift grows linearly per day.
    sensor_noise_relative: Mapping[str, float] = field(default_factory=dict)
    sensor_bias_sd: Mapping[str, float] = field(default_factory=dict)
    sensor_bias_relative_sd: Mapping[str, float] = field(default_factory=dict)
    sensor_drift_per_day: Mapping[str, float] = field(default_factory=dict)
    sensor_drift_relative_per_day: Mapping[str, float] = field(default_factory=dict)
    # what the EC sensor reports (step 14): "solution_temperature" = conductivity at the
    # water temperature (uncompensated); "ec25" = the sensor already compensates to 25 degC
    # with the public coefficient (reservoir.ec_temperature_coefficient_per_c)
    sensor_ec_basis: str = "solution_temperature"
    default_weather: WeatherPoint = field(default_factory=WeatherPoint)
    max_episode_steps: Optional[int] = None
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sensor_ec_basis not in ("solution_temperature", "ec25"):
            raise ValueError("sensor_ec_basis must be 'solution_temperature' or 'ec25'")
        if not self.facility_id:
            raise ValueError("facility_id is required")
        if self.flow_reference_l_min is not None and (
            not math.isfinite(self.flow_reference_l_min) or self.flow_reference_l_min <= 0
        ):
            raise ValueError("flow_reference_l_min must be positive")
        if self.decision_interval_minutes <= 0 or self.physics_step_minutes <= 0:
            raise ValueError("decision and physics intervals must be positive")
        if self.thermal_capacity_air_j_k <= 0:
            raise ValueError("thermal_capacity_air_j_k must be positive")
        if not (math.isfinite(self.structure_heat_capacity_j_k) and self.structure_heat_capacity_j_k >= 0):
            raise ValueError("structure_heat_capacity_j_k must be finite and nonnegative")
        if self.thermal_capacity_water_j_k is not None and self.thermal_capacity_water_j_k <= 0:
            raise ValueError("thermal_capacity_water_j_k must be positive")
        if self.envelope_ua_w_k < 0 or self.water_air_ua_w_k < 0:
            raise ValueError("thermal UA values must be non-negative")
        if self.air_pressure_kpa <= 0:
            raise ValueError("air pressure must be positive")
        for name in ("air_dry_mass_kg", "air_volume_m3"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive")
        if not (math.isfinite(self.cultivation_area_m2) and self.cultivation_area_m2 > 0):
            raise ValueError("cultivation_area_m2 must be positive")
        if self.canopy_heat_capacity_j_k <= 0 or self.canopy_convective_ua_w_k < 0:
            raise ValueError("canopy thermal parameters are invalid")
        if not 0.0 <= self.solar_par_fraction <= 1.0:
            raise ValueError("solar_par_fraction must be in [0, 1]")
        if not 0.0 < self.cover_solar_transmittance <= 1.0:
            raise ValueError("cover_solar_transmittance must be in (0, 1]")
        if self.solar_floor_area_m2 is not None and not (
                math.isfinite(self.solar_floor_area_m2) and self.solar_floor_area_m2 > 0):
            raise ValueError("solar_floor_area_m2 must be positive")
        if not (math.isfinite(self.infiltration_per_hour) and self.infiltration_per_hour >= 0):
            raise ValueError("infiltration_per_hour must be finite and nonnegative")
        ids = [equipment.equipment_id for equipment in self.equipment]
        if len(ids) != len(set(ids)):
            raise ValueError("equipment ids must be unique")
        timestamps = [point.timestamp for point in self.grid_profile]
        if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
            raise ValueError("grid_profile timestamps must be unique and chronological")
        for name, probability in self.sensor_dropout_probability.items():
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"sensor_dropout_probability.{name} must be in [0, 1]")

    @property
    def substeps_per_decision(self) -> int:
        return len(self.physics_substep_durations_seconds)

    @property
    def physics_substep_durations_seconds(self) -> Tuple[int, ...]:
        interval_s = self.decision_interval_minutes * 60
        nominal_s = self.physics_step_minutes * 60
        full_steps, remainder_s = divmod(interval_s, nominal_s)
        return (nominal_s,) * full_steps + ((remainder_s,) if remainder_s else ())

    def balance_basis(self) -> Dict[str, object]:
        """What the heat, water and oxygen balances rest on, and where they stop (step 17).

        A record, not a calibration: no coefficient is added or tuned here."""
        def quality(name: str) -> str:
            value = self.parameters.get(name)
            return value.quality if value is not None else "default (not configured)"

        both_paths = sorted(
            item.equipment_id for item in self.equipment
            if item.effects_per_hour_at_full_output.get("air_exchange_per_hour", 0.0) > 0
            and item.effects_per_hour_at_full_output.get("water_exchange_per_hour", 0.0) > 0)
        reservoir = self.reservoir
        return {
            "air_water_heat": {
                "treatment": "one exchange term, solved for air and water together: the water's gain is the air's loss",
                "water_air_ua_w_k": self.water_air_ua_w_k, "quality": quality("water_air_ua_w_k"),
            },
            "refill_temperature": (
                {"value_c": self.water_source.temperature_c,
                 "treatment": "energy-weighted mixing with the tank (heat_balance.refill_mixing_j)"}
                if self.water_source.temperature_c is not None else
                {"value_c": None, "treatment": "unknown: refill taken at the tank temperature, no mixing heat"}),
            "stock_solution_temperature": "taken at the tank temperature (no basis for another)",
            "water_heat_capacity": (
                {"treatment": "explicit value, fixed (does not follow the tank level)",
                 "value_j_k": self.thermal_capacity_water_j_k}
                if self.thermal_capacity_water_j_k is not None else
                {"treatment": "current volume x 4186 J/(L K), floor min_thermal_volume_fraction x capacity",
                 "floor_l": reservoir.capacity_l * reservoir.min_thermal_volume_fraction}),
            "level_independent": ["water_air_ua_w_k", "water_solar_gain_w"],
            "oxygen": {
                "kla_per_hour_at_full_tank": dict(reservoir.oxygen_transfer_per_hour_by_equipment),
                "kla_basis": "aerator_kla_per_hour: 0.92 /h for a 4 W pump in 100 L at SOTE 1 % (research E, "
                             "range 0.33-2.95), scaled by power / volume; assumed",
                "demand_mg_l_h_per_kg_m2": reservoir.oxygen_demand_mg_l_per_hour_per_kg_m2,
                "demand_quality": "assumed",
                "level_dependence": "kLa and demand x capacity / volume (same air flow and roots, less water); "
                                    "empty tank keeps the last DO",
                "integration": "exact exponential per substep",
            },
            "fan_paths": {
                "air_exchange": "ventilation conductance in the air heat balance and the same rate in the vapour balance",
                "devices_with_direct_water_exchange": both_paths,
                "note": ("these devices also exchange water heat with outside directly (legacy prior), "
                         "on top of the path through the air: possible double effect, kept as configured"
                         if both_paths else "none"),
            },
            "sunlight": (
                {"treatment": "transmittance x sun x floor area enters; all of it heats the air except the "
                              "latent heat of transpiration (canopy heat storage neglected)",
                 "floor_area_m2": self.solar_floor_area_m2, "cover_transmittance": self.cover_solar_transmittance,
                 "quality": quality("cover_solar_transmittance")}
                if self.solar_floor_area_m2 is not None else
                {"treatment": "legacy effective gain area; transpiration does not cool the air",
                 "air_solar_gain_m2": self.air_solar_gain_m2, "quality": "assumed"}),
            "heat_capacity": {
                "air_j_k": self.thermal_capacity_air_j_k, "structure_j_k": self.structure_heat_capacity_j_k,
                "quality": quality("structure_heat_capacity_j_k")},
            "indoor_co2": {
                "treatment": "photosynthesis, respiration, leaks and fan exchange; outdoor air at the weather's ppm",
                "source": "van Henten lettuce greenhouse model, coefficients in hydroponic_env.photosynthesis",
                "not_modelled": ["CO2 enrichment", "heater flue gas indoors (vented outside)"]},
            "infiltration": {
                "per_hour": self.infiltration_per_hour,
                "treatment": "moisture only; its sensible heat is part of envelope_ua_w_k"},
            "cooling_dehumidification": {
                "treatment": "latent capacity = sensible x (1/SHR - 1), reduced linearly below the rating "
                             "humidity to zero at the coil's saturation humidity; the condensate is drained",
                "devices": sorted(i.equipment_id for i in self.equipment
                                  if i.thermal_target == "air" and i.sensible_heat_ratio < 1.0)},
            "latent_heat": {
                "transpiration": "latent heat taken from the canopy balance; the vapour enters the air humidity",
                "not_in_air_temperature": (
                    ["condensation latent heat on the cover"] if self.solar_floor_area_m2 is not None else
                    ["canopy sensible heat to air", "condensation latent heat",
                     "vapour latent heat on entering or leaving"]),
                "tank_evaporation": "removes water only; its latent heat is not taken from the water",
            },
        }

    def state_support(self) -> Dict[str, str]:
        """How each reported state is produced in this configuration.

        dynamic: integrated from mass/energy balances; fixed: held at its initial
        value because no measured coefficient is configured (do not read it as a
        control result); temperature_only: a fixed quantity shown through a
        temperature correction, so it moves with water temperature alone;
        unsupported: not modelled.

        EC25 is the conductivity at 25 degC derived from ion masses. The sensor EC
        is EC25 x (1 + coefficient x (water temperature - 25)).
        """
        reservoir = self.reservoir
        ions = bool(reservoir.initial_ions_g or reservoir.source_ions_g_per_l or reservoir.ion_dose_g_per_unit
                    or self.water_source.ion_concentration_g_per_l)
        ec_ions = set(reservoir.ion_ec_factor_mS_cm_per_g_l)
        dosed_ions = {ion for doses in reservoir.ion_dose_g_per_unit.values() for ion in doses}
        ec25_dynamic = bool(ec_ions)
        return {
            "water_temperature": "dynamic",
            "air_temperature": "dynamic",
            "RH": "dynamic",
            "VPD": "dynamic",
            "reservoir_volume_l": "dynamic",
            "flow_ratio": "dynamic",
            "DO": "dynamic",
            "ion_mass_g": "dynamic" if ions else "unsupported",
            "EC25": "dynamic" if ec25_dynamic else "fixed",
            "EC_sensor": "dynamic" if ec25_dynamic else (
                # only a raw (solution-temperature) sensor moves with water temperature;
                # a sensor that reports EC25 shows the fixed value as it is
                "temperature_only"
                if reservoir.ec_temperature_coefficient_per_c > 0 and self.sensor_ec_basis == "solution_temperature"
                else "fixed"),
            "pH": "dynamic" if reservoir.ph_buffer_capacity_meq_l_per_ph is not None else "fixed",
            "turbidity": "fixed",
            # a dose changes EC only through ions that have a conductivity coefficient
            "nutrient_dose_to_EC": "dynamic" if dosed_ions & ec_ions else "unsupported",
        }

    LEGACY_AIR_DRY_MASS_KG = 1000.0
    WATER_HEAT_CAPACITY_J_LK = 4186.0

    @property
    def effective_air_dry_mass_kg(self) -> float:
        if self.air_dry_mass_kg is not None:
            return self.air_dry_mass_kg
        if self.air_volume_m3 is not None:
            from .equipment_data import dry_air_density_kg_m3
            return self.air_volume_m3 * dry_air_density_kg_m3(self.air_pressure_kpa)
        return self.LEGACY_AIR_DRY_MASS_KG

    @property
    def air_dry_mass_source(self) -> str:
        if self.air_dry_mass_kg is not None:
            return "explicit"
        if self.air_volume_m3 is not None:
            return "volume x dry-air density (20 degC)"
        return "legacy default 1000 kg"

    def water_heat_capacity_j_k(self, volume_l: float) -> float:
        """Heat capacity of the nutrient solution that is actually in the tank.

        An explicit thermal_capacity_water_j_k (calibrated, e.g. tank and piping
        included) is used as is. Otherwise volume x 4186 J/(L K), never below
        min_thermal_volume_fraction of capacity so an empty tank cannot divide by 0.
        """
        if self.thermal_capacity_water_j_k is not None:
            return self.thermal_capacity_water_j_k
        floor = self.reservoir.capacity_l * self.reservoir.min_thermal_volume_fraction
        return max(float(volume_l), floor) * self.WATER_HEAT_CAPACITY_J_LK

    @property
    def effective_water_heat_capacity_j_k(self) -> float:
        """Heat capacity at the initial volume (kept for callers without state)."""
        return self.water_heat_capacity_j_k(self.reservoir.initial_volume_l)


@dataclass(frozen=True)
class EnergyConfig:
    pv_kwp: float = 0.0
    pv_area_m2: float = 0.0
    pv_efficiency_ref: float = 0.2
    pv_temperature_coefficient_per_c: float = -0.0037
    pv_reference_temperature_c: float = 25.0
    pv_inverter_limit_w: Optional[float] = None
    auxiliary_load_w: float = 0.0
    battery_capacity_wh: float = 0.0
    battery_initial_soc: float = 0.5
    battery_min_soc: float = 0.1
    battery_max_soc: float = 0.9
    battery_max_charge_w: float = 0.0
    battery_max_discharge_w: float = 0.0
    battery_charge_efficiency: float = 0.922
    battery_discharge_efficiency: float = 0.922
    battery_degradation_per_kwh: float = 0.00001
    battery_thermal_time_constant_hours: float = 24.0
    battery_heat_c_per_kwh: float = 0.05
    grid_import_limit_w: Optional[float] = None
    grid_export_limit_w: float = 0.0
    grid_available_fraction: float = 1.0
    parameters: Mapping[str, ParameterValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pv_kwp < 0 or self.pv_area_m2 < 0 or self.auxiliary_load_w < 0:
            raise ValueError("PV area and auxiliary load must be non-negative")
        if not 0 <= self.pv_efficiency_ref <= 1:
            raise ValueError("pv_efficiency_ref must be in [0, 1]")
        if self.pv_inverter_limit_w is not None and self.pv_inverter_limit_w < 0:
            raise ValueError("pv_inverter_limit_w must be non-negative")
        if self.battery_capacity_wh < 0 or self.battery_max_charge_w < 0 or self.battery_max_discharge_w < 0:
            raise ValueError("battery capacity and power limits must be non-negative")
        if not 0 <= self.battery_min_soc <= self.battery_initial_soc <= self.battery_max_soc <= 1:
            raise ValueError("battery SOC values must satisfy min <= initial <= max within [0, 1]")
        if not 0 < self.battery_charge_efficiency <= 1 or not 0 < self.battery_discharge_efficiency <= 1:
            raise ValueError("battery efficiencies must be in (0, 1]")
        if self.battery_degradation_per_kwh < 0 or self.battery_thermal_time_constant_hours <= 0:
            raise ValueError("battery degradation and thermal parameters are invalid")
        if self.battery_heat_c_per_kwh < 0:
            raise ValueError("battery_heat_c_per_kwh must be non-negative")
        if self.grid_import_limit_w is not None and not (
            math.isfinite(self.grid_import_limit_w) and self.grid_import_limit_w >= 0
        ):
            raise ValueError("grid_import_limit_w must be a finite, non-negative number of watts (or None)")
        if (not math.isfinite(self.grid_export_limit_w) or self.grid_export_limit_w < 0
                or not 0 <= self.grid_available_fraction <= 1):
            raise ValueError("grid limits and availability are invalid")


def config_to_dict(config: EnvironmentConfig) -> Dict[str, object]:
    """Return a JSON-compatible episode configuration with parameter metadata."""
    def convert(value):
        if is_dataclass(value):
            return {key: convert(item) for key, item in asdict(value).items()}
        if isinstance(value, Mapping):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [convert(item) for item in value]
        return value

    return convert(config)


def _physical_preset(device, block: Mapping[str, object], hp_curve: str) -> Dict[str, object]:
    """Expand a facility-JSON "physical" block into EquipmentConfig fields (values: equipment_data)."""
    from . import equipment_data as ed

    preset = str(block.get("preset", ""))
    out: Dict[str, object] = {}
    if preset == "heat_pump_heating":
        out = dict(
            thermal_target="air",
            capacity_curve_outdoor=ed.HP_HEAT_MAX_W,
            nominal_capacity_curve_outdoor=ed.HP_HEAT_NOMINAL_W,
            cop_table_indoor_c=ed.HP_HEAT_COP_INDOOR_C,
            cop_table_outdoor_c=ed.HP_HEAT_COP_OUTDOOR_C,
            cop_table=ed.HP_HEAT_COP_TABLE,
            cop_max_curve_outdoor=ed.HP_HEAT_COP_MAX,
            cop_scale=ed.HP_CURVE_SCALE[hp_curve],
            effect_quality="manufacturer" if hp_curve == "premium" else "estimated",
            effect_source=f"item 2 research A 0.1, 3.5 kW air-to-air heat pump, {hp_curve} curve",
        )
    elif preset == "heat_pump_cooling":
        out = dict(
            thermal_target="air",
            capacity_curve_outdoor=ed.HP_COOL_SENSIBLE_W,
            cop_table_indoor_c=(27.0,),
            cop_table_outdoor_c=ed.HP_COOL_OUTDOOR_C,
            cop_table=(ed.HP_COOL_COP,),
            cop_scale=ed.HP_CURVE_SCALE[hp_curve],
            sensible_heat_ratio=ed.HP_COOL_SHR,
            effect_quality="manufacturer" if hp_curve == "premium" else "estimated",
            effect_source=f"item 2 research A 0.1, 3.5 kW air-to-air heat pump cooling, {hp_curve} curve",
        )
    elif preset == "fuel_heater":
        fuel = str(block.get("fuel", "diesel"))
        out = dict(
            thermal_target="air",
            thermal_capacity_w=float(block["heat_output_w"]),
            fuel_efficiency=float(block.get("efficiency", ed.FUEL_EFFICIENCY)),
            fuel_co2_kg_per_kwh_fuel=ed.FUEL_CO2_KG_PER_KWH_FUEL[fuel],
            fuel_aux_electric_fraction=ed.FUEL_AUX_ELECTRIC_FRACTION,
            effect_quality="literature",
            effect_source=f"item 2 research A 0.2, {fuel} hot-air heater",
        )
    elif preset in {"electric_heater_air", "electric_heater_water"}:
        out = dict(
            thermal_target="air" if preset.endswith("air") else "water",
            thermal_capacity_w=float(device.power_w),
            cop=ed.ELECTRIC_HEATER_COP,
            effect_quality="literature",
            effect_source="item 2 research A 0.3, resistance heater (COP 1)",
        )
    elif preset in {"chiller", "peltier"}:
        cop = float(block.get("cop", ed.CHILLER_COP if preset == "chiller" else ed.PELTIER_COP))
        out = dict(
            thermal_target="water",
            thermal_capacity_w=-float(device.power_w) * cop,
            cop=cop,
            effect_quality="manufacturer",
            effect_source=f"item 2 research A 0.4, {preset} COP {cop}",
        )
    elif preset == "led":
        out = dict(waste_heat_target="air", waste_heat_fraction=1.0,
                   effect_source="item 2 research B: LED light and heat end up as room heat")
    elif preset == "dehumidifier":
        # its electricity and the heat of condensation both stay in the room
        out = dict(waste_heat_target="air", waste_heat_fraction=1.0,
                   effect_source="compressor dehumidifier; condensate leaves the house")
    elif preset:
        raise ValueError(f"device {device.id}: unknown physical preset {preset!r}")
    for key, value in block.items():
        if key in {"preset", "fuel", "heat_output_w", "efficiency"}:
            continue
        out[key] = tuple(tuple(v) if isinstance(v, list) else v for v in value) if isinstance(value, list) else value
    return out


def config_from_netzero_facility(
    facility: Facility,
    *,
    decision_interval_minutes: int = 15,
    physics_step_minutes: int = 5,
    reservoir: Optional[ReservoirConfig] = None,
    hp_curve: str = "typical",
    aeration_scale: float = 1.0,
    sensor_bias: bool = True,
) -> EnvironmentConfig:
    """Adapt a legacy profile and scale its per-step command levels.

    Legacy device effects are model priors, not validated physical parameters.
    They are converted to approximate full-output changes per hour and labeled
    as assumed. A device may carry a "physical" block (or preset) with heat in
    watts, COP and fuel data from the item 2 research; those replace the
    degC/h prior for that device. Reservoir and thermal defaults are assumed
    unless the facility gives an "envelope" block.
    """
    from . import equipment_data as ed

    if facility.step_minutes <= 0:
        raise ValueError("legacy facility step_minutes must be positive")
    if hp_curve not in ed.HP_CURVE_SCALE:
        raise ValueError(f"hp_curve must be one of {sorted(ed.HP_CURVE_SCALE)}")
    raw_devices = {str(d.get("id")): d for d in (facility.raw.get("devices") or []) if isinstance(d, Mapping)}
    envelope = facility.raw.get("envelope") if isinstance(facility.raw.get("envelope"), Mapping) else None
    volume_m3 = float(envelope["volume_m3"]) if envelope else None
    reference = facility.raw.get("flow_reference_l_min")
    ratio = decision_interval_minutes / facility.step_minutes
    equipment = []
    oxygen_transfer: Dict[str, float] = {}
    stock_l_per_unit: Dict[str, float] = {}
    res_capacity_l = reservoir.capacity_l if reservoir else 100.0
    for device in facility.devices:
        levels = tuple(sorted({round(level * ratio, 8) for level in device.levels}))
        physical = _physical_preset(device, raw_devices.get(device.id, {}).get("physical") or {}, hp_curve)
        effects: Dict[str, float] = {}
        if not physical.get("thermal_target"):
            for effect in device.effects:
                if effect.var == "water_temperature" and effect.model == "direct":
                    effects["water_heat_delta_c_per_hour"] = effect.prior * max(device.levels)
                elif effect.var == "water_temperature" and effect.model == "exchange":
                    effects["water_exchange_per_hour"] = effect.prior * max(device.levels)
        for effect in device.effects:
            if effect.var == "flow_ratio":
                effects["flow_delta_per_hour"] = effect.prior * max(device.levels)
        if "air_exchange" in device.functions:
            # fan airflow ~15 m3/h per W (item 2 research A 0.5, E) when the house volume is known
            airflow = raw_devices.get(device.id, {}).get("airflow_m3_h")
            effects["air_exchange_per_hour"] = (
                float(airflow if airflow is not None else device.power_w * 15.0) / volume_m3 if volume_m3 else 0.5
            )
            if airflow is not None:
                # a stated airflow cools through the air only; the legacy direct water exchange is dropped
                effects.pop("water_exchange_per_hour", None)
        if device.resource_per_unit.get("nutrient_ml"):
            # dosing pump: the concentrate adds volume; its ion content is not measured,
            # so no ion dose is invented (EC stays fixed unless ions are configured)
            stock_l_per_unit[device.id] = float(device.resource_per_unit["nutrient_ml"]) / 1000.0
        if "oxygen_supply" in device.functions:
            oxygen_transfer[device.id] = ed.aerator_kla_per_hour(device.power_w, res_capacity_l, aeration_scale)
        if device.type == "circulation_pump":
            if reference is not None:
                rate = float(raw_devices[device.id]["flow_l_min"])
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("pump flow_l_min must be positive")
                effects.pop("flow_delta_per_hour", None)
                effects["flow_l_min"] = rate
            physical.setdefault("waste_heat_target", "water")  # submersible pump heat ends up in the water
        kwargs = dict(
            equipment_id=device.id,
            unit=device.unit,
            levels=levels,
            rated_power_w=device.power_w,
            energy_wh_per_unit=device.energy_wh_per_unit,
            resource_per_unit=copy.deepcopy(device.resource_per_unit),
            effects_per_hour_at_full_output=effects,
            effect_quality="assumed",
            effect_source=f"legacy prior from facility {facility.raw.get('basic_facility_id', facility.facility_id)}",
            available=True,
        )
        kwargs.update(physical)
        equipment.append(EquipmentConfig(**kwargs))

    if reservoir is not None:
        res = reservoir
        if oxygen_transfer and not res.oxygen_transfer_per_hour_by_equipment:
            res = replace(res, oxygen_transfer_per_hour_by_equipment=oxygen_transfer)
        if stock_l_per_unit and not res.stock_solution_l_per_unit:
            res = replace(res, stock_solution_l_per_unit=stock_l_per_unit)
    else:
        res = ReservoirConfig(
            capacity_l=100.0,
            initial_volume_l=100.0,
            oxygen_transfer_per_hour_by_equipment=oxygen_transfer,
            stock_solution_l_per_unit=stock_l_per_unit,
            parameters={
                "capacity_l": ParameterValue(100.0, "L", "assumed", "adapter default; replace with tank calibration"),
                "initial_volume_l": ParameterValue(100.0, "L", "assumed", "adapter default; replace with level reading"),
                "aerator_kla_per_hour": ParameterValue(
                    ed.AERATOR_KLA_PER_HOUR_REF * aeration_scale, "1/h", "estimated",
                    "item 2 research B S2: 4 W pump in 100 L, SOTE 1 %, scaled by W/L",
                ),
            },
        )
    if facility.raw.get("float_valve_share") is not None and res.float_valve_volume_l is None:
        res = replace(res, float_valve_volume_l=float(facility.raw["float_valve_share"]) * res.capacity_l)
    if envelope:
        u = float(envelope.get("u_cover_w_m2k", ed.U_COVER_W_M2K[str(envelope.get("cover", "double_pe"))]))
        ua = ed.envelope_ua_w_k(float(envelope["cover_area_m2"]), u, float(envelope.get("ach_per_hour", 0.5)), volume_m3)
        air_capacity = ed.AIR_HEAT_CAPACITY_J_M3K * volume_m3
        envelope_source = "item 2 research A 0.7: UA = U*A_cover + 0.335*ACH*V; facility envelope block"
        envelope_quality = "estimated"
    else:
        ua, air_capacity = 30.0, 100000.0
        envelope_source = "adapter MVP default (about 7.5 m2 of double-PE cover)"
        envelope_quality = "assumed"
    # dry air: explicit calibrated mass (with its source) > house volume x density
    air_volume = volume_m3 if volume_m3 else air_capacity / ed.AIR_HEAT_CAPACITY_J_M3K
    explicit_mass = envelope.get("air_dry_mass_kg") if envelope else None
    if explicit_mass is not None:
        mass_source = envelope.get("air_dry_mass_source")
        if not mass_source:
            raise ValueError("envelope.air_dry_mass_kg needs envelope.air_dry_mass_source")
        air_mass_param = ParameterValue(float(explicit_mass), "kg", "measured", str(mass_source))
    else:
        mass = air_volume * ed.dry_air_density_kg_m3(101.325)
        air_mass_param = ParameterValue(
            mass, "kg", envelope_quality if volume_m3 else "assumed",
            ("envelope volume_m3" if volume_m3 else "volume implied by the default air heat capacity")
            + " x dry-air density 1.204 kg/m3 (101.325 kPa, 20 degC)",
        )
    area = facility.raw.get("cultivation_area_m2")
    area_m2 = float(area) if area is not None else 1.0
    area_param = ParameterValue(
        area_m2, "m2", "estimated" if area is not None else "assumed",
        "facility cultivation_area_m2" if area is not None else "no cultivation_area_m2 in profile; 1 m2 keeps per-m2 values",
    )
    floor_area = envelope.get("floor_area_m2") if envelope else None
    floor_area = float(floor_area) if floor_area is not None else None
    infiltration = float(envelope.get("ach_per_hour", 0.5)) if envelope else 0.0
    transmittance, structure, solar_params = 1.0, 0.0, {}
    if floor_area is not None:
        transmittance = float(envelope["solar_transmittance"])
        structure = max(0.0, ed.GREENHOUSE_HEAT_CAPACITY_J_M2K * floor_area - air_capacity)
        solar_params = {
            "structure_heat_capacity_j_k": ParameterValue(
                structure, "J/K", "literature",
                "van Henten model: air and construction 30 kJ/(m2 K) of floor, less the air"),
            "cover_solar_transmittance": ParameterValue(
                transmittance, "1", "literature", str(envelope["solar_transmittance_source"])),
            "solar_floor_area_m2": ParameterValue(floor_area, "m2", "estimated", "facility envelope block"),
        }
    return EnvironmentConfig(
        facility_id=facility.facility_id,
        decision_interval_minutes=decision_interval_minutes,
        physics_step_minutes=physics_step_minutes,
        reservoir=res,
        equipment=tuple(equipment),
        flow_reference_l_min=float(reference) if reference is not None else None,
        essential_ids=tuple(d.id for d in facility.devices if d.type in ("circulation_pump", "aerator")),
        initial_air_temperature_c=25.0,
        initial_water_temperature_c=22.0,
        thermal_capacity_air_j_k=air_capacity,
        air_volume_m3=air_volume,
        air_dry_mass_kg=float(explicit_mass) if explicit_mass is not None else None,
        cultivation_area_m2=area_m2,
        envelope_ua_w_k=ua,
        solar_floor_area_m2=floor_area,
        structure_heat_capacity_j_k=structure,
        cover_solar_transmittance=transmittance,
        infiltration_per_hour=infiltration,
        water_air_ua_w_k=5.0,
        sensor_noise_sd=dict(ed.SENSOR_NOISE_SD),
        sensor_noise_relative=dict(ed.SENSOR_NOISE_RELATIVE),
        sensor_bias_sd=dict(ed.SENSOR_BIAS_SD) if sensor_bias else {},
        sensor_bias_relative_sd=dict(ed.SENSOR_BIAS_RELATIVE_SD) if sensor_bias else {},
        parameters={
            **solar_params,
            "infiltration_per_hour": ParameterValue(
                infiltration, "1/h", envelope_quality, "envelope ach_per_hour, the rate already in the UA"),
            "thermal_capacity_air_j_k": ParameterValue(air_capacity, "J/K", envelope_quality, envelope_source),
            "envelope_ua_w_k": ParameterValue(ua, "W/K", envelope_quality, envelope_source),
            "air_dry_mass_kg": air_mass_param,
            "cultivation_area_m2": area_param,
            "water_air_ua_w_k": ParameterValue(5.0, "W/K", "assumed", "adapter MVP default"),
            "air_exchange_per_hour": ParameterValue(0.5, "1/h", "assumed", "legacy air_exchange capability default"),
            "sensor_noise_and_bias": ParameterValue(
                1.0 if sensor_bias else 0.0, "1", "literature",
                "item 6 research C: datasheet accuracy a, bias ~ N(0,(a/2)^2) clipped at +/-a, noise = repeatability",
            ),
        },
    )


def apply_sensor_stress(config: EnvironmentConfig, level: str) -> EnvironmentConfig:
    """Add drift and dropout from the item 6 stress presets ("mild" | "severe")."""
    from . import equipment_data as ed

    if level in ("", "none"):
        return config
    preset = ed.SENSOR_STRESS[level]
    dropout = {
        name: ed.dropout_per_observation(p, config.decision_interval_minutes)
        for name, p in preset["dropout_per_5min"].items()
    }
    return replace(
        config,
        sensor_drift_per_day=dict(preset["drift_per_day"]),
        sensor_drift_relative_per_day=dict(preset["drift_relative_per_day"]),
        sensor_dropout_probability=dropout,
    )


def netzero_facility_for_interval(facility: Facility, decision_interval_minutes: int = 15) -> Facility:
    """Return a copied legacy facility whose command levels fit the new interval."""
    if facility.step_minutes <= 0 or decision_interval_minutes <= 0:
        raise ValueError("step intervals must be positive")
    adapted = copy.deepcopy(facility)
    ratio = decision_interval_minutes / facility.step_minutes
    for device in adapted.devices:
        device.levels = sorted({round(level * ratio, 8) for level in device.levels})
        device.min_level *= ratio
    adapted.step_minutes = decision_interval_minutes
    return adapted
