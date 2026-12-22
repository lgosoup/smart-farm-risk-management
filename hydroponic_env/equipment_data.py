"""Equipment and sensor values from the item 2/6 research (협업/계약.md 1.5, R-011).

Sources: 다낭 해커톤/2회차-자료조사/GROOT_Research_Items2-6_Austin.docx, appendices A-C.
Labels follow ParameterValue quality: manufacturer (M), literature (L), estimated (E).
These are defaults for simulation; a real facility replaces them with its own data.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

# ---------------------------------------------------------------------------
# Air-source heat pump, 3.5 kW class, inverter, air-to-air (appendix A 0.1, premium unit = M).
# Outdoor temperatures are dry bulb (wet bulb + 1, E).
# ---------------------------------------------------------------------------
HP_CURVE_SCALE = {"premium": 1.0, "typical": 0.85, "budget": 0.70}  # typical/budget: E

HP_HEAT_COP_INDOOR_C: Tuple[float, ...] = (15.0, 20.0, 22.0, 24.0, 25.0, 27.0)
HP_HEAT_COP_OUTDOOR_C: Tuple[float, ...] = (-14.0, -9.0, -4.0, 1.0, 7.0, 11.0)
HP_HEAT_COP_TABLE: Tuple[Tuple[float, ...], ...] = (
    (3.08, 3.47, 3.73, 3.81, 4.48, 4.66),
    (2.62, 2.98, 3.33, 3.40, 4.04, 4.18),
    (2.46, 2.82, 3.16, 3.24, 3.88, 4.02),
    (2.30, 2.65, 3.01, 3.10, 3.75, 3.86),
    (2.20, 2.58, 2.93, 3.03, 3.72, 3.79),
    (2.06, 2.43, 2.78, 2.90, 3.60, 3.64),
)
HP_HEAT_MAX_W: Tuple[Tuple[float, float], ...] = (
    (-14.0, 2650.0), (-9.0, 3260.0), (-4.0, 3460.0), (1.0, 3710.0), (7.0, 5200.0), (11.0, 5280.0), (21.0, 5010.0),
)
HP_HEAT_NOMINAL_W: Tuple[Tuple[float, float], ...] = (
    (-14.0, 2100.0), (-9.0, 2530.0), (-4.0, 2960.0), (1.0, 3160.0), (7.0, 4000.0), (11.0, 4260.0),
)
HP_HEAT_COP_MAX: Tuple[Tuple[float, float], ...] = (
    (-14.0, 1.75), (-9.0, 1.99), (-4.0, 1.97), (1.0, 1.96), (7.0, 2.55), (11.0, 3.05), (21.0, 4.11),
)
# Cooling at indoor 27 degC: sensible capacity (kW) and total-capacity COP vs outdoor dry bulb.
HP_COOL_OUTDOOR_C: Tuple[float, ...] = (20.0, 25.0, 30.0, 32.0, 35.0, 40.0)
HP_COOL_COP: Tuple[float, ...] = (6.14, 5.47, 4.81, 4.53, 4.25, 3.77)
HP_COOL_SENSIBLE_W: Tuple[Tuple[float, float], ...] = (
    (20.0, -2710.0), (25.0, -2680.0), (30.0, -2650.0), (32.0, -2650.0), (35.0, -2640.0), (40.0, -2650.0),
)
HP_COOL_SHR = 0.76  # 0.70-0.82 over the table; one value keeps the model simple (E)
# Moisture removal of the cooling coil. SHR holds at the rating point (27 degC dry bulb,
# 19 degC wet bulb, ISO 5151 T1: 10.5 g/kg); drier air condenses less, none below the coil's saturation
# humidity. 10 degC coil surface is assumed (7.6 g/kg).
HP_COOL_RATED_HUMIDITY_KG_KG = 0.0105
HP_COOL_COIL_HUMIDITY_KG_KG = 0.0076
# Dehumidifier. Rated at 18.3 degC (65 degF) and 60 % RH (7.9 g/kg), the rating point assumed for
# portable units; drier air gives less water, none below a 5 degC coil's saturation humidity (5.4 g/kg).
DEHUMIDIFIER_RATED_HUMIDITY_KG_KG = 0.0079
DEHUMIDIFIER_COIL_HUMIDITY_KG_KG = 0.0054

# Fuel backup hot-air heater (appendix A 0.2). Diesel default.
FUEL_EFFICIENCY = 0.75  # range 0.70-0.87 (E from L)
FUEL_CO2_KG_PER_KWH_FUEL = {"diesel": 0.267, "kerosene": 0.259, "lpg": 0.227}  # IPCC 2006, Korean NCV (L)
FUEL_AUX_ELECTRIC_FRACTION = 0.063 / (35.3 / 3.6)  # 0.063 kWh_e per L diesel / 9.81 kWh per L (L)

# Other heat devices (appendix A 0.3-0.4).
ELECTRIC_HEATER_COP = 1.0
CHILLER_COP = 2.0  # 1.9-2.1, retailer listings (M, weak)
PELTIER_COP = 1.0  # 0.9-1.4 at zero temperature lift; falls toward 0 as the lift grows (M)

# ---------------------------------------------------------------------------
# Water side (appendix B).
# ---------------------------------------------------------------------------
AERATOR_KLA_PER_HOUR_REF = 0.92  # 4 W pump, 100 L, SOTE 1 % (E; 0.33-2.95)
AERATOR_REF_POWER_W = 4.0
AERATOR_REF_VOLUME_L = 100.0
DO_THETA = 1.024
DO_MIN_MG_L = 4.0
DO_TARGET_SATURATION_FRACTION = 0.85
WATER_TEMP_LIMIT_C = 24.0  # must not exceed; 22 recommended, 20 for sensitivity


def do_saturation_mg_l(water_temperature_c: float) -> float:
    """Benson-Krause DO solubility in fresh water at 1 atm (APHA 4500-O, USGS)."""
    import math

    t = water_temperature_c + 273.15
    ln_c = (-139.34411 + 1.575701e5 / t - 6.642308e7 / t ** 2
            + 1.243800e10 / t ** 3 - 8.621949e11 / t ** 4)
    return math.exp(ln_c)


def aerator_kla_per_hour(power_w: float, volume_l: float, scale: float = 1.0) -> float:
    """kLa scaled from the reference pump by air flow (~power) per litre; scale = SOTE / 1 %."""
    if power_w <= 0 or volume_l <= 0:
        return 0.0
    return AERATOR_KLA_PER_HOUR_REF * (power_w / AERATOR_REF_POWER_W) * (AERATOR_REF_VOLUME_L / volume_l) * scale


# ---------------------------------------------------------------------------
# Envelope (appendix A 0.7): UA = U_cover * A_cover + 0.335 * ACH * V  (W/K).
# ---------------------------------------------------------------------------
U_COVER_W_M2K = {"double_pe": 4.0, "single_glass": 6.2}
AIR_HEAT_CAPACITY_J_M3K = 1.2 * 1005.0
GREENHOUSE_HEAT_CAPACITY_J_M2K = 30000.0  # air and construction per m2 of floor (van Henten; arXiv:2612.26788 Table A.1)
DRY_AIR_GAS_CONSTANT_J_KG_K = 287.05
AIR_MASS_REFERENCE_TEMPERATURE_C = 20.0


def dry_air_density_kg_m3(pressure_kpa: float, temperature_c: float = AIR_MASS_REFERENCE_TEMPERATURE_C) -> float:
    """Ideal-gas dry-air density rho = p / (R_d T); 1.204 kg/m3 at 101.325 kPa and 20 degC."""
    return pressure_kpa * 1000.0 / (DRY_AIR_GAS_CONSTANT_J_KG_K * (temperature_c + 273.15))


def envelope_ua_w_k(cover_area_m2: float, u_cover_w_m2k: float, ach_per_hour: float, volume_m3: float) -> float:
    return u_cover_w_m2k * cover_area_m2 + 0.335 * ach_per_hour * volume_m3


def ventilation_ua_w_k(ach_per_hour: float, volume_m3: float) -> float:
    return 0.335 * ach_per_hour * volume_m3


# ---------------------------------------------------------------------------
# Sensors (appendix C). Keys are observation names of HydroponicEnvironment.
# Absolute values unless the dict name says relative (fraction of the reading).
# ---------------------------------------------------------------------------
SENSOR_NOISE_SD: Mapping[str, float] = {
    "air_temperature": 0.01, "RH": 0.1, "water_temperature": 0.02, "pH": 0.01,
    "DO": 0.005, "reservoir_volume_l": 0.5,
    "CO2": 5.0,   # assumed, infrared (NDIR) greenhouse sensor
}
SENSOR_NOISE_RELATIVE: Mapping[str, float] = {"EC": 0.002, "DLI": 0.0025}
SENSOR_BIAS_SD: Mapping[str, float] = {
    "air_temperature": 0.05, "RH": 0.5, "water_temperature": 0.25, "pH": 0.05,
    "DO": 0.025, "reservoir_volume_l": 1.25,
    "CO2": 15.0,  # assumed
}
SENSOR_BIAS_RELATIVE_SD: Mapping[str, float] = {"EC": 0.01, "DLI": 0.025}

# Stress scenarios only: drift per day and dropout probability per 5-minute sample (E).
SENSOR_STRESS: Dict[str, Dict[str, Mapping[str, float]]] = {
    "mild": {
        "drift_per_day": {"pH": 0.003},
        "drift_relative_per_day": {"EC": 0.0002, "DO": -0.0005, "DLI": -0.000055},
        "dropout_per_5min": {
            "air_temperature": 0.01, "RH": 0.01, "water_temperature": 0.01, "pH": 0.01, "EC": 0.01,
            "DO": 0.02, "DLI": 0.01, "reservoir_volume_l": 0.03,
        },
    },
    "severe": {
        "drift_per_day": {"pH": 0.01},
        "drift_relative_per_day": {"EC": 0.001, "DO": -0.005, "DLI": -0.001},
        "dropout_per_5min": {
            "air_temperature": 0.05, "RH": 0.05, "water_temperature": 0.05, "pH": 0.05, "EC": 0.05,
            "DO": 0.10, "DLI": 0.05, "reservoir_volume_l": 0.10,
        },
    },
}


def dropout_per_observation(p_5min: float, interval_minutes: int) -> float:
    """Probability that a reading taken every `interval_minutes` is missing."""
    samples = max(1.0, interval_minutes / 5.0)
    return 1.0 - (1.0 - p_5min) ** samples
