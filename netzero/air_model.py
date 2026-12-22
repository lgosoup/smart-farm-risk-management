"""Learned one-step model of the indoor air: temperature, humidity and CO2 (step 26).

The form follows the physics, the coefficients are learned from observed transitions with the
estimator of netzero.model (same spike, covariance and coefficient guards):

  temperature  outdoor and water difference, sunlight, heaters, coolers, fan x outdoor difference
  humidity     water content of the air (g/kg): outdoor difference, fan, sunlight, drying of the
               air on a cooling coil, evaporation toward saturation; RH follows from both
  CO2          outdoor difference, fan, uptake in sunlight (proportional to CO2), night respiration

Inputs are the public ones only: the readings, the outputs the devices really had, and the outdoor
air observed now or issued as a forecast. Priors are rough assumptions with wide uncertainty.
A variable is `ready` after MIN_UPDATES accepted transitions; before that the controller keeps
its direction rules for it.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from hydroponic_env.rootzone import humidity_ratio_from_rh, relative_humidity_pct

from .facility import Facility, shade_fractions
from .model import BOUNDS, NOISE_SD, LearnedDynamics, _VarModel

AIR_VARS = ("air_temperature", "vapor_g_kg", "CO2")
MIN_UPDATES = 12          # three hours of 15-minute steps
PRESSURE_KPA = 101.325
COIL_TEMPERATURE_C = 10.0   # assumed surface of a cooling coil, for the sign of drying only
COIL_G_KG = 1000.0 * humidity_ratio_from_rh(COIL_TEMPERATURE_C, 100.0, PRESSURE_KPA)

DRYER_COIL_G_KG = 1000.0 * humidity_ratio_from_rh(5.0, 100.0, PRESSURE_KPA)   # assumed, as above

BOUNDS.update({"air_temperature": (-30.0, 80.0), "vapor_g_kg": (0.0, 80.0), "CO2": (0.0, 5000.0)})
# expected one-step model error, which is larger than the sensor noise
NOISE_SD.update({"air_temperature": 0.5, "vapor_g_kg": 0.4, "CO2": 10.0})

# (prior, 1-sigma) per 15-minute step; device terms at full output
_PRIORS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "air_temperature": {"bias": (0.0, 0.5), "ambient": (0.25, 0.25), "water": (0.05, 0.1), "sun": (5.0, 5.0),
                        "heater": (5.0, 4.0), "cooler": (-4.0, 3.0), "fan": (0.2, 0.2),
                        "dryer": (1.0, 1.0), "lamp": (0.5, 0.5)},
    "vapor_g_kg": {"bias": (0.0, 0.3), "ambient": (0.1, 0.1), "sun": (0.5, 1.0), "evaporation": (0.02, 0.05),
                   "cooler": (-0.1, 0.2), "fan": (0.4, 0.3), "dryer": (-0.5, 0.4)},
    "CO2": {"bias": (0.0, 5.0), "ambient": (0.1, 0.1), "sun": (-20.0, 60.0), "fan": (0.4, 0.3)},
}


class OutdoorAir(NamedTuple):
    temperature_c: float
    vapor_g_kg: float
    co2_ppm: float

    @classmethod
    def from_weather(cls, weather) -> "OutdoorAir":
        t = float(weather.outdoor_temperature_c)
        return cls(t, 1000.0 * humidity_ratio_from_rh(t, float(weather.relative_humidity_pct), PRESSURE_KPA),
                   float(weather.outdoor_co2_ppm))


DEVICE_KINDS = ("heater", "cooler", "fan", "dryer", "lamp")


def _kind(device) -> Optional[str]:
    if device.type in ("dehumidifier", "grow_light"):
        return "dryer" if device.type == "dehumidifier" else "lamp"
    if device.type == "ventilation_fan":
        return "fan"
    if "air_temp_up" in device.functions:
        return "heater"
    return "cooler" if "air_temp_down" in device.functions else None


class AirModel(LearnedDynamics):
    def rebuild(self, facility: Facility) -> None:
        """Feature sets from the device kinds; coefficients of devices that remain are kept."""
        old = self.models
        self.facility, self.models = facility, {}
        scale = float(facility.step_minutes) / 15.0
        self._full = {d.id: max(max(d.levels), 1e-9) for d in facility.devices}
        self._shade = shade_fractions(facility)
        devices = [(kind, d.id) for d in facility.devices for kind in [_kind(d)] if kind]
        for var in AIR_VARS:
            priors = _PRIORS[var]
            feats: List[Tuple[str, Optional[str]]] = [(k, None) for k in priors if k not in DEVICE_KINDS]
            feats += [(kind, dev) for kind, dev in devices if kind in priors]
            theta = np.array([priors[k][0] for k, _ in feats]) * scale
            P0 = np.diag((np.array([priors[k][1] for k, _ in feats]) * scale / NOISE_SD[var]) ** 2)
            names = [dev or k for k, dev in feats]
            vm = _VarModel(var, feats, theta.copy(), P0.copy(), names)
            vm.P0, vm.theta0 = P0, theta.copy()
            vm.s1, vm.s2 = np.zeros(len(feats)), np.zeros((len(feats), len(feats)))
            if var in old:
                for i, name in enumerate(names):
                    if name in old[var].names:
                        j = old[var].names.index(name)
                        vm.theta[i], vm.P[i, i] = old[var].theta[j], old[var].P[j, j]
            self.models[var] = vm

    def ready(self, var: str) -> bool:
        return self.learn and self.models[var].n >= MIN_UPDATES

    def _phi(self, vm, x, u, outdoor: OutdoorAir, sun: float) -> np.ndarray:   # type: ignore[override]
        air = float(x["air_temperature"]) if vm.var != "CO2" else 0.0
        value = float(x[vm.var])
        difference = {"air_temperature": outdoor.temperature_c, "vapor_g_kg": outdoor.vapor_g_kg,
                      "CO2": outdoor.co2_ppm}[vm.var] - value
        for curtain, fraction in self._shade.items():
            sun *= 1.0 - fraction * float(u.get(curtain, 0.0)) / self._full[curtain]
        out = []
        for kind, dev in vm.features:
            share = float(u.get(dev, 0.0)) / self._full[dev] if dev else 0.0
            if kind == "bias":
                out.append(1.0)
            elif kind == "ambient":
                out.append(difference)
            elif kind == "water":
                out.append(float(x["water_temperature"]) - air)
            elif kind == "sun":
                out.append(sun * value / 420.0 if vm.var == "CO2" else sun)
            elif kind == "evaporation":
                out.append(max(0.0, 1000.0 * humidity_ratio_from_rh(air, 100.0, PRESSURE_KPA) - value))
            elif kind == "fan":
                out.append(share * difference)
            elif kind in ("cooler", "dryer") and vm.var == "vapor_g_kg":
                out.append(share * max(0.0, value - (COIL_G_KG if kind == "cooler" else DRYER_COIL_G_KG)))
            else:
                out.append(share)
        return np.array(out, dtype=float)

    @staticmethod
    def state(readings: Mapping[str, Optional[float]]) -> Dict[str, float]:
        """Model state from readings that are present; a missing one stays missing."""
        x = {k: float(readings[k]) for k in ("air_temperature", "water_temperature", "CO2")   # type: ignore[arg-type]
             if readings.get(k) is not None}
        if "air_temperature" in x and readings.get("RH") is not None:
            x["vapor_g_kg"] = 1000.0 * humidity_ratio_from_rh(x["air_temperature"], float(readings["RH"]), PRESSURE_KPA)   # type: ignore[arg-type]
        return x

    def predict_air(self, readings: Mapping[str, Optional[float]], u: Mapping[str, float], outdoor: OutdoorAir,
                    sun: float) -> Dict[str, float]:
        """air_temperature, RH and CO2 one step ahead, for the readings that are present."""
        x = self.state(readings)
        nxt: Dict[str, float] = {}
        for var, vm in self.models.items():
            if var not in x or (var == "air_temperature" and "water_temperature" not in x):
                continue
            lo, hi = BOUNDS[var]
            nxt[var] = min(max(x[var] + float(vm.theta @ self._phi(vm, x, u, outdoor, sun)), lo), hi)
        vapor = nxt.pop("vapor_g_kg", None)
        if vapor is not None and "air_temperature" in nxt:
            nxt["RH"] = relative_humidity_pct(nxt["air_temperature"], vapor / 1000.0, PRESSURE_KPA)
        return nxt

    def learn_from(self, before: Mapping[str, Optional[float]], u: Mapping[str, float], outdoor: OutdoorAir,
                   sun: float, after: Mapping[str, Optional[float]]) -> Dict[str, Dict[str, object]]:
        x, y = self.state(before), self.state(after)
        if "water_temperature" not in x or "air_temperature" not in x:
            self.note_skipped("invalid_observation")
            return {}
        return self.update(x, u, outdoor, sun, y)   # type: ignore[arg-type]
