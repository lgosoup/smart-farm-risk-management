"""Small explicit SI conversion helpers used by the physical core."""


def celsius_to_kelvin(value_c: float) -> float:
    return float(value_c) + 273.15


def liters_to_cubic_meters(value_l: float) -> float:
    return float(value_l) / 1000.0


def liters_per_minute_to_cubic_meters_per_second(value_l_min: float) -> float:
    return float(value_l_min) * 1e-3 / 60.0


def watts_to_kilowatts(value_w: float) -> float:
    return float(value_w) / 1000.0


def power_kw_seconds_to_kwh(power_kw: float, duration_seconds: float) -> float:
    return float(power_kw) * float(duration_seconds) / 3600.0


def ppm_to_mole_fraction(value_ppm: float) -> float:
    return float(value_ppm) * 1e-6


def micromoles_to_moles(value_umol: float) -> float:
    return float(value_umol) * 1e-6
