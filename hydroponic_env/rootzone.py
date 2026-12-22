"""Root-zone, canopy, sensor-derived chemistry, and crop proxy dynamics."""

from __future__ import annotations

import math
from typing import Mapping

from . import photosynthesis
from .equipment_data import (
    DEHUMIDIFIER_COIL_HUMIDITY_KG_KG, DEHUMIDIFIER_RATED_HUMIDITY_KG_KG, DO_THETA, HP_COOL_COIL_HUMIDITY_KG_KG, HP_COOL_RATED_HUMIDITY_KG_KG, do_saturation_mg_l,
)
from .config import EnvironmentConfig, EquipmentConfig, WeatherPoint
from .state import PhysicalState


def saturation_vapor_pressure_kpa(temp_c: float) -> float:
    return 0.6108 * math.exp(17.27 * temp_c / (temp_c + 237.3))


def humidity_ratio_from_rh(temp_c: float, rh_pct: float, pressure_kpa: float) -> float:
    vapor_pressure = max(0.0, min(1.0, rh_pct / 100.0)) * saturation_vapor_pressure_kpa(temp_c)
    vapor_pressure = min(vapor_pressure, pressure_kpa * 0.99)
    return 0.622 * vapor_pressure / (pressure_kpa - vapor_pressure)


def relative_humidity_pct(temp_c: float, humidity_ratio: float, pressure_kpa: float) -> float:
    vapor_pressure = humidity_ratio * pressure_kpa / (0.622 + humidity_ratio)
    return min(100.0, max(0.0, 100.0 * vapor_pressure / saturation_vapor_pressure_kpa(temp_c)))


def vapor_pressure_deficit_kpa(canopy_temp_c: float, air_humidity_ratio: float, pressure_kpa: float) -> float:
    vapor_pressure = air_humidity_ratio * pressure_kpa / (0.622 + air_humidity_ratio)
    return max(0.0, saturation_vapor_pressure_kpa(canopy_temp_c) - vapor_pressure)


def transpiration_demand_l_per_m2_hour(state: PhysicalState, config: EnvironmentConfig) -> float:
    """Per m2 of cultivation area: coefficient (L per m2 leaf per h per kPa) x LAI x VPD."""
    crop = config.crop
    if crop is None or state.lai <= 0:
        return 0.0
    vpd = vapor_pressure_deficit_kpa(state.canopy_temperature_c, state.air_humidity_ratio_kg_kg,
                                     config.air_pressure_kpa)
    return crop.transpiration_l_per_m2_h_kpa * state.lai * vpd


def transpiration_demand_l_per_hour(state: PhysicalState, config: EnvironmentConfig) -> float:
    """Whole facility. The only place the per-m2 crop model is multiplied by area."""
    return transpiration_demand_l_per_m2_hour(state, config) * config.cultivation_area_m2


# states the growth proxy compares with crop.target_ranges (the stress term); any
# other target range name has no effect on growth (see growth_proxy_interpretation)
GROWTH_STRESS_STATES = ("water_temperature", "RH", "VPD", "DO", "EC", "pH")


def _oxygen_step(do: float, do_sat: float, kla_per_hour: float, demand: float, dt_hours: float) -> float:
    """dC/dt = kLa (Cs - C) - D, exact over the substep (step 17).

    Explicit Euler overshoots once kLa dt > 1 (a strong aerator on a low tank) and
    diverges once kLa dt > 2; the exact step cannot. When the demand empties the
    water first (C would go below 0) the concentration stops at 0."""
    if kla_per_hour > 1e-12:
        equilibrium = do_sat - demand / kla_per_hour
        value = equilibrium + (do - equilibrium) * math.exp(-kla_per_hour * dt_hours)
    else:
        value = do - demand * dt_hours
    return max(0.0, value)


def sunlight_w_m2(weather: WeatherPoint, outputs: Mapping[str, float], equipment: Mapping[str, EquipmentConfig]) -> float:
    """Outdoor sunlight left after the outside shade curtains."""
    sun = weather.solar_w_m2
    for equipment_id, item in equipment.items():
        sun *= 1.0 - item.effects_per_hour_at_full_output.get("shade_fraction", 0.0) * outputs[equipment_id]
    return sun


def dehumidifier_removal_kg(state: PhysicalState, config: EnvironmentConfig, outputs: Mapping[str, float],
                            equipment: Mapping[str, EquipmentConfig], dt_seconds: float) -> float:
    """Water a dehumidifier condenses in this substep, from the air at its start."""
    rated_kg = sum(item.effects_per_hour_at_full_output.get("dehumidifier_l_per_hour", 0.0) * outputs[equipment_id]
                   for equipment_id, item in equipment.items()) * dt_seconds / 3600.0
    excess_kg = (state.air_humidity_ratio_kg_kg - DEHUMIDIFIER_COIL_HUMIDITY_KG_KG) * config.effective_air_dry_mass_kg
    if rated_kg <= 0 or excess_kg <= 0:
        return 0.0
    span_kg = (DEHUMIDIFIER_RATED_HUMIDITY_KG_KG - DEHUMIDIFIER_COIL_HUMIDITY_KG_KG) * config.effective_air_dry_mass_kg
    return min(rated_kg, excess_kg * -math.expm1(-rated_kg / span_kg))


def advance_rootzone_crop(
    state: PhysicalState,
    config: EnvironmentConfig,
    weather: WeatherPoint,
    equipment_outputs: Mapping[str, float],
    equipment: Mapping[str, EquipmentConfig],
    dt_seconds: float,
    transpiration_l_per_hour: float,
    dehumidified_kg: float = 0.0,
) -> dict[str, float]:
    """`transpiration_l_per_hour` is the whole-facility water actually taken from
    the reservoir (1 L = 1 kg of vapour). Air vapour uses it as is; the canopy
    energy balance is per m2 and divides it by the cultivation area."""
    dt_hours = dt_seconds / 3600.0
    crop = config.crop
    pressure = config.air_pressure_kpa
    rh_out = humidity_ratio_from_rh(weather.outdoor_temperature_c, weather.relative_humidity_pct, pressure)
    vpd = vapor_pressure_deficit_kpa(state.canopy_temperature_c, state.air_humidity_ratio_kg_kg, pressure)

    # leaks carry moisture like the fan does (their heat is in the envelope UA)
    ventilation = config.infiltration_per_hour + sum(
        item.effects_per_hour_at_full_output.get("air_exchange_per_hour", 0.0) * equipment_outputs[equipment_id]
        for equipment_id, item in equipment.items()
    )
    moisture_kg_per_hour = sum(
        item.effects_per_hour_at_full_output.get("moisture_kg_per_hour", 0.0) * equipment_outputs[equipment_id]
        for equipment_id, item in equipment.items()
    )
    air_mass = config.effective_air_dry_mass_kg
    source_kg_per_hour = max(0.0, transpiration_l_per_hour) + moisture_kg_per_hour
    vapor_added_kg = source_kg_per_hour * dt_hours
    w_start = state.air_humidity_ratio_kg_kg
    # The dehumidifier takes its water from the air at the start of the substep. That amount never
    # exceeds what the air holds, so it is used as is here and for the condensation heat.
    w0 = w_start - dehumidified_kg / air_mass
    # m dw/dt = S - n m (w - w_out), solved exactly over the substep so the result
    # does not depend on the substep length and cannot overshoot w_out. Written with
    # expm1 so a fan that has nearly stopped (n ~ 1e-100) does not cancel catastrophically.
    x = max(0.0, ventilation) * dt_hours
    decay = -math.expm1(-x)                      # 1 - exp(-x)
    phi = decay / x if x > 1e-12 else 1.0         # (1 - exp(-x)) / x -> 1 as x -> 0
    w1 = w0 + (rh_out - w0) * decay + vapor_added_kg / air_mass * phi
    w1 = max(0.0, w1)
    vapor_vented_kg = vapor_added_kg - (w1 - w0) * air_mass   # negative when outside air is wetter
    # cooling coils: moisture falls towards the coil's saturation humidity, no faster than the rated latent capacity
    latent_capacity_w = sum(
        -item.heat_w(equipment_outputs[equipment_id], weather.outdoor_temperature_c)
        * (1.0 / item.sensible_heat_ratio - 1.0)
        for equipment_id, item in equipment.items()
        if item.thermal_target == "air" and item.sensible_heat_ratio < 1.0
    )
    vapor_removed_kg = 0.0
    excess = w1 - HP_COOL_COIL_HUMIDITY_KG_KG
    if latent_capacity_w > 0 and excess > 0:
        limit_kg = latent_capacity_w * dt_seconds / config.latent_heat_vaporization_j_kg
        span_kg = (HP_COOL_RATED_HUMIDITY_KG_KG - HP_COOL_COIL_HUMIDITY_KG_KG) * air_mass
        vapor_removed_kg = min(limit_kg, excess * air_mass * -math.expm1(-limit_kg / span_kg))
        w1 -= vapor_removed_kg / air_mass
    saturation_ratio = humidity_ratio_from_rh(state.air_temperature_c, 100.0, pressure)
    condensate_kg = max(0.0, w1 - saturation_ratio) * air_mass
    state.air_humidity_ratio_kg_kg = min(w1, saturation_ratio)
    vapor_storage_change_kg = (state.air_humidity_ratio_kg_kg - w_start) * air_mass

    ppfd_sun = (sunlight_w_m2(weather, equipment_outputs, equipment) * config.cover_solar_transmittance
                * config.solar_par_fraction * config.par_to_ppfd_umol_per_j)
    ppfd_led = sum(
        item.effects_per_hour_at_full_output.get("led_ppfd_umol_m2_s", 0.0) * equipment_outputs[equipment_id]
        for equipment_id, item in equipment.items()
    )
    ppfd_total = max(0.0, ppfd_sun + ppfd_led)
    canopy_cover = 1.0 - math.exp(-crop.extinction_coefficient * max(0.0, state.lai)) if crop else 0.0
    absorbed_par_w = ppfd_total * config.photon_energy_j_per_umol * canopy_cover
    # per m2 of cultivation area: absorbed PAR is already W/m2, so latent heat is too
    latent_w = (max(0.0, transpiration_l_per_hour) / config.cultivation_area_m2
                / 3600.0 * config.latent_heat_vaporization_j_kg)
    # C dTc/dt = P - L - UA (Tc - Ta) with P, L and Ta held over the substep: exact
    # exponential step (explicit Euler drifted with 5-minute steps, tau = C/UA = 500 s)
    canopy_source_w = absorbed_par_w * config.canopy_radiative_absorptivity - latent_w
    ua = config.canopy_convective_ua_w_k
    if ua > 0:
        canopy_eq = state.air_temperature_c + canopy_source_w / ua
        state.canopy_temperature_c = canopy_eq + (state.canopy_temperature_c - canopy_eq) * math.exp(
            -ua * dt_seconds / config.canopy_heat_capacity_j_k)
    else:
        state.canopy_temperature_c += canopy_source_w * dt_seconds / config.canopy_heat_capacity_j_k

    do_sat = do_saturation_mg_l(state.water_temperature_c)
    reservoir = config.reservoir
    # kLa and the root demand are per litre at the full tank (capacity_l): the same air
    # flow and the same roots act on less water when the tank is lower, so both scale
    # with capacity / volume (aerator_kla_per_hour is ~ air flow / volume). The floor is
    # the one used for the heat capacity; an empty tank keeps its last DO (no solution).
    volume = state.reservoir_volume_l
    if volume > 1e-12:
        scale = reservoir.capacity_l / max(volume, reservoir.capacity_l * reservoir.min_thermal_volume_fraction)
        kla_per_hour = scale * DO_THETA ** (state.water_temperature_c - 20.0) * sum(
            reservoir.oxygen_transfer_per_hour_by_equipment.get(equipment_id, 0.0)
            * equipment_outputs[equipment_id]
            for equipment_id in equipment
        )
        oxygen_demand = scale * reservoir.oxygen_demand_mg_l_per_hour_per_kg_m2 * state.biomass_kg_m2
        state.dissolved_oxygen_mg_l = _oxygen_step(
            state.dissolved_oxygen_mg_l, do_sat, kla_per_hour, oxygen_demand, dt_hours)

    # EC is derived only when ion-specific conductivity coefficients are configured.
    ec_factors = config.reservoir.ion_ec_factor_mS_cm_per_g_l
    # an empty tank has no concentration: EC keeps its last value (ions stay as residue)
    if ec_factors and state.reservoir_volume_l > 1e-12:
        ec25 = sum(
            state.ion_mass_g.get(ion, 0.0) / max(state.reservoir_volume_l, 1e-9) * factor
            for ion, factor in ec_factors.items()
        )
        state.ec25_mS_cm = max(0.0, ec25)
    ec_temp_factor = 1.0 + config.reservoir.ec_temperature_coefficient_per_c * (state.water_temperature_c - 25.0)
    # despite the name, this is the conductivity at the solution temperature (what an
    # uncompensated sensor reads); EC25 is state.ec25_mS_cm
    ec_temp_compensated = max(0.0, state.ec25_mS_cm * ec_temp_factor)

    buffer = config.reservoir.ph_buffer_capacity_meq_l_per_ph
    if buffer is not None:
        dose_meq = 0.0
        for equipment_id, output in equipment_outputs.items():
            item = equipment[equipment_id]
            dose_meq += (config.reservoir.alkalinity_dose_meq_per_unit.get(equipment_id, 0.0)
                         * item.max_level * output * dt_seconds / max(config.decision_interval_minutes * 60.0, 1.0))
        state.alkalinity_meq_l = max(
            0.0,
            state.alkalinity_meq_l + dose_meq / max(state.reservoir_volume_l, 1e-9)
            - config.reservoir.alkalinity_uptake_meq_l_per_hour * dt_hours,
        )
        state.ph = min(14.0, max(0.0, config.reservoir.reference_ph +
                                  (state.alkalinity_meq_l - config.reservoir.reference_alkalinity_meq_l) / buffer))

    stress_severity: dict[str, float] = {}
    metrics = {
        "water_temperature": state.water_temperature_c,
        "RH": relative_humidity_pct(state.air_temperature_c, state.air_humidity_ratio_kg_kg, pressure),
        "VPD": vpd,
        "DO": state.dissolved_oxygen_mg_l,
        # crop EC ranges are EC25 (the basis of the evaluation and the controller input)
        "EC": state.ec25_mS_cm,
        "pH": state.ph,
    }
    # light of this substep belongs to the local day it starts in; the environment
    # closes the day at local midnight (HydroponicEnvironment._roll_local_day)
    state.daily_dli_mol_m2 += ppfd_total * dt_seconds * 1e-6
    state.dli_day_seconds += dt_seconds

    if crop is not None:
        for name, (lower, upper) in crop.target_ranges.items():
            if name not in metrics:
                continue
            width = max(upper - lower, 1e-6)
            distance = max(0.0, lower - metrics[name], metrics[name] - upper)
            severity = distance / width
            stress_severity[name] = severity
            old_dose = state.stress_dose.get(name, 0.0)
            state.stress_dose[name] = old_dose * math.exp(-dt_hours / crop.stress_recovery_tau_hours) + severity * dt_hours

        mean_temp = min(crop.upper_temperature_c, state.air_temperature_c)
        gdd = max(0.0, mean_temp - crop.base_temperature_c) * dt_hours / 24.0
        state.gdd_c_days += gdd
        stress_factor = math.exp(-sum(stress_severity.values()))
        exchanging = crop.gas_exchange
    else:
        stress_factor, exchanging = 0.0, False
    state.air_co2_ppm, new_biomass, co2_flows = photosynthesis.step(
        state.air_co2_ppm, state.biomass_kg_m2 if exchanging else 0.0, outdoor_ppm=weather.outdoor_co2_ppm,
        par_w_m2=ppfd_total * config.photon_energy_j_per_umol, air_c=state.air_temperature_c,
        growth_factor=stress_factor, exchange_per_hour=ventilation, air_dry_mass_kg=air_mass,
        area_m2=config.cultivation_area_m2, dt_seconds=dt_seconds)
    if exchanging:
        state.biomass_kg_m2 = new_biomass
        state.lai = min(crop.max_lai, state.biomass_kg_m2 * crop.specific_leaf_area_m2_per_kg)

    return {
        "ppfd_umol_m2_s": ppfd_total,
        "vpd_kpa": vpd,
        "relative_humidity_pct": metrics["RH"],
        "transpiration_l_per_hour": transpiration_l_per_hour,
        "condensate_kg": condensate_kg,
        "vapor_added_kg": vapor_added_kg,
        "vapor_vented_kg": vapor_vented_kg,
        "vapor_removed_by_cooling_kg": vapor_removed_kg,
        "vapor_removed_by_dehumidifier_kg": dehumidified_kg,
        "vapor_storage_change_kg": vapor_storage_change_kg,
        **co2_flows,
        "do_saturation_mg_l": do_sat,
        "ec_temperature_compensated_mS_cm": ec_temp_compensated,
    }
