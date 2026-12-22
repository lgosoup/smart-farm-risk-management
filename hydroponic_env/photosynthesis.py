"""Crop gas exchange: photosynthesis, respiration and the CO2 of the indoor air.

Equations and coefficients of the van Henten lettuce greenhouse model (van Henten 1994,
2003), as listed in Table A.1 of arXiv:2612.26788. It was fitted to lettuce: its
photosynthesis peaks near 22.5 degC, so for basil the result is a relative indicator.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

YIELD_KG_PER_KG_CO2 = 0.544            # dry matter per CO2 taken up
RESPIRATION_DRY_MATTER_PER_S = 2.65e-7  # at 25 degC, doubles every 10 degC
RESPIRATION_CO2_PER_S = 4.87e-7
CANOPY_SURFACE_M2_PER_KG = 53.0        # light interception: 1 - exp(-53 X)
CO2_DIFFUSION = (5.11e-6, 2.3e-4, 6.29e-4)  # -a T^2 + b T - c, m/s
CO2_COMPENSATION_KG_M3 = 5.2e-5
# The published 3.55e-9 kg/J is per J of outdoor sun. Taking half as PAR and half of that
# through the glass (assumed) gives 14.2e-9 per J of indoor PAR, 0.07 mol CO2 per mol of
# photons, near the known maximum quantum yield.
LIGHT_USE_KG_PER_J_PAR = 3.55e-9 / (0.5 * 0.5)
CO2_TO_AIR_MASS = 44.01 / 28.96
DRY_AIR_KG_M3 = 1.204


def co2_kg(ppm: float, air_dry_mass_kg: float) -> float:
    return ppm * 1e-6 * CO2_TO_AIR_MASS * air_dry_mass_kg


def gross_photosynthesis_kg_m2_s(par_w_m2: float, air_c: float, co2_kg_m3: float, biomass_kg_m2: float) -> float:
    """CO2 taken up per m2 of cultivation area; 0 in the dark or below the compensation point."""
    a, b, c = CO2_DIFFUSION
    diffusion = max(0.0, -a * air_c ** 2 + b * air_c - c) * max(0.0, co2_kg_m3 - CO2_COMPENSATION_KG_M3)
    light = LIGHT_USE_KG_PER_J_PAR * max(0.0, par_w_m2)
    if light <= 0 or diffusion <= 0:
        return 0.0
    return -math.expm1(-CANOPY_SURFACE_M2_PER_KG * biomass_kg_m2) * light * diffusion / (light + diffusion)


def respiration_factor(air_c: float) -> float:
    return 2.0 ** (0.1 * air_c - 2.5)


def step(co2_ppm: float, biomass_kg_m2: float, *, outdoor_ppm: float, par_w_m2: float, air_c: float,
         growth_factor: float, exchange_per_hour: float, air_dry_mass_kg: float, area_m2: float,
         dt_seconds: float) -> Tuple[float, float, Dict[str, float]]:
    """New indoor CO2 (ppm), new biomass (kg/m2) and the CO2 flows (kg, whole house).

    dK/dt = respiration - uptake - n (K - K_out). The uptake is taken proportional to
    (C - compensation point) over the substep, which makes the step exact and keeps the
    crop from drawing CO2 below that point.
    """
    volume = air_dry_mass_kg / DRY_AIR_KG_M3
    k0, k_out = co2_kg(co2_ppm, air_dry_mass_kg), co2_kg(outdoor_ppm, air_dry_mass_kg)
    n = max(0.0, exchange_per_hour) / 3600.0
    factor = respiration_factor(air_c)
    respired_rate = RESPIRATION_CO2_PER_S * biomass_kg_m2 * factor * area_m2
    above = k0 / volume - CO2_COMPENSATION_KG_M3
    uptake_rate = growth_factor * area_m2 * gross_photosynthesis_kg_m2_s(par_w_m2, air_c, k0 / volume, biomass_kg_m2)
    conductance = uptake_rate / above if uptake_rate > 0 else 0.0   # m3/s
    decay = n + conductance / volume
    source = respired_rate + n * k_out + conductance * CO2_COMPENSATION_KG_M3
    if decay > 1e-15:
        equilibrium = source / decay
        gone = -math.expm1(-decay * dt_seconds)
        k1 = equilibrium + (k0 - equilibrium) * (1.0 - gone)
        integral = equilibrium * dt_seconds + (k0 - equilibrium) * gone / decay
    else:
        k1 = k0 + source * dt_seconds
        integral = k0 * dt_seconds + source * dt_seconds ** 2 / 2
    uptake = conductance * (integral / volume - CO2_COMPENSATION_KG_M3 * dt_seconds)
    vented = n * (integral - k_out * dt_seconds)
    respired = respired_rate * dt_seconds
    biomass = max(0.0, biomass_kg_m2 + YIELD_KG_PER_KG_CO2 * uptake / area_m2
                  - RESPIRATION_DRY_MATTER_PER_S * biomass_kg_m2 * factor * dt_seconds)
    return k1 / co2_kg(1.0, air_dry_mass_kg), biomass, {
        "co2_uptake_kg": uptake, "co2_respired_kg": respired, "co2_vented_kg": vented,
        "co2_storage_change_kg": k1 - k0}
